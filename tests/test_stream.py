"""Leakage guards for the data split and the test stream (fixes 3, 4, 11, 12)."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nomad_copilot.config import Config, deep_update, load_config
from nomad_copilot.data import discover_files, read_rows
from nomad_copilot.stream import build_stream


@pytest.fixture(scope="module")
def sd(cfg):
    return build_stream(discover_files(cfg.data.dir), cfg, seed=0)


def _row_set(X):
    return {r.tobytes() for r in np.ascontiguousarray(X)}


def test_attack_bank_not_in_stream(sd):
    """Fix 3: no attack-bank row may appear in the test stream."""
    assert len(sd.X_bank) > 0
    assert not (_row_set(sd.X_bank) & _row_set(sd.X[sd.y == 1]))


def test_train_and_calibration_not_in_stream(sd):
    """Fix 4: training and calibration rows never appear in the test stream."""
    stream = _row_set(sd.X)
    assert not (_row_set(sd.X_train) & stream)
    assert not (_row_set(sd.X_cal) & stream)
    assert not (_row_set(sd.X_train) & _row_set(sd.X_cal))


def _assert_no_copies(sd):
    """No row content is shared between bank, train, calibration and test stream."""
    stream, bank = _row_set(sd.X), _row_set(sd.X_bank)
    train, cal = _row_set(sd.X_train), _row_set(sd.X_cal)
    assert bank and train and cal
    assert not (bank & stream)
    assert not (train & stream)
    assert not (cal & stream)
    assert not (train & cal)
    assert len(bank) == len(sd.X_bank)   # no repeated rows inside the bank


@pytest.fixture(scope="module")
def repeated_cfg(cfg, fake_dir, tmp_path_factory):
    """Fake data with repeated rows, like the real N-BaIoT files.

    Every 3rd attack row is one of 5 fixed rows (the same on all devices), and every
    10th benign row is one of the first 5 rows of its file.
    """
    out = tmp_path_factory.mktemp("nbaiot_repeated")
    shared = {}
    for path in sorted(Path(fake_dir).glob("*.csv")):
        df = pd.read_csv(path)
        _, kind = path.stem.split(".", 1)
        step = 10 if kind == "benign" else 3
        source = df.iloc[:5].to_numpy() if kind == "benign" else shared.setdefault(kind, df.iloc[:5].to_numpy())
        idx = np.arange(0, len(df), step)
        df.iloc[idx] = source[np.arange(len(idx)) % 5]
        df.to_csv(out / path.name, index=False)
    return Config(deep_update(cfg, {"data": {"dir": str(out)}}))


def test_repeated_rows_do_not_leak(repeated_cfg):
    """Fix 3 and 4 with repeated rows: different row positions, same content."""
    files = discover_files(repeated_cfg["data"]["dir"])
    sd = build_stream(files, repeated_cfg, seed=0)

    # the planted copies must really be there, otherwise this test proves nothing
    dcfg, stream = repeated_cfg["data"], _row_set(sd.X)
    known = [f for f in files if f.device in dcfg["train_devices"]]
    by_position = {"attack": dcfg["attack_bank_frac"], "benign": dcfg["split"][0]}
    for kind, frac in by_position.items():
        assert any(_row_set(read_rows(f.path, 0, int(f.n_rows * frac))) & stream for f in known if f.kind == kind)

    _assert_no_copies(sd)


REAL_DATA = Path(__file__).resolve().parents[1] / "data" / "nbaiot"


@pytest.mark.skipif(not any(REAL_DATA.glob("*/benign_traffic.csv")) and not (REAL_DATA / "1.benign.csv").exists(),
                    reason="the real N-BaIoT data is not downloaded")
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_leak_in_the_real_data(seed):
    """The same check on the real files with the default config (about 40 s per seed)."""
    real = load_config(REAL_DATA.parents[1] / "configs" / "default.yaml")
    _assert_no_copies(build_stream(discover_files(REAL_DATA), real, seed))


def test_episodes_start_after_bank_part(sd, cfg):
    files = {str(f.path): f for f in discover_files(cfg.data.dir)}
    for ep in sd.episodes:
        f = files[ep["path"]]
        if f.device in cfg.data.train_devices:
            assert ep["start"] >= int(f.n_rows * cfg.data.attack_bank_frac)


def test_new_devices_only_after_drift(sd, cfg):
    """Fix 12: new devices appear only after the drift point."""
    before = set(np.unique(sd.device[: sd.drift_index]))
    after = set(np.unique(sd.device[sd.drift_index:][sd.y[sd.drift_index:] == 0]))
    assert before <= set(cfg.data.train_devices)
    assert set(cfg.data.new_devices) <= after


def test_recorded_order_is_kept(sd, cfg):
    """Fix 11: benign rows of a device keep the order of the CSV file."""
    f = [f for f in discover_files(cfg.data.dir) if f.device == 1 and f.kind == "benign"][0]
    X = read_rows(f.path)
    b = int(round(len(X) * sum(cfg.data.split[:2])))
    stream_dev1 = sd.X[(sd.device == 1) & (sd.y == 0)]
    np.testing.assert_array_equal(stream_dev1[:50], X[b:b + 50])


def test_stream_is_mostly_normal(sd, cfg):
    share = sd.y.mean()
    assert 0.5 * cfg.stream.attack_ratio < share < 2.0 * cfg.stream.attack_ratio
    assert (sd.episode >= 0).sum() == sd.y.sum()


def test_reads_the_official_uci_folder_layout(fake_dir, tmp_path):
    """The UCI download has one folder per device and the attacks in sub-folders."""
    from nomad_copilot.data import UCI_DEVICES

    flat = discover_files(fake_dir)
    for f in flat:
        dev_dir = tmp_path / UCI_DEVICES[f.device - 1]
        if f.kind == "benign":
            target = dev_dir / "benign_traffic.csv"
        else:
            target = dev_dir / f"{f.family}_attacks" / f"{f.attack}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f.path, target)
    uci = discover_files(tmp_path)
    key = lambda f: (f.device, f.kind, f.family, f.attack, f.n_rows)  # noqa: E731
    assert sorted(map(key, uci)) == sorted(map(key, flat))
