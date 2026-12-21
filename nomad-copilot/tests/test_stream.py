"""Leakage guards for the data split and the test stream (fixes 3, 4, 11, 12)."""
import numpy as np
import pytest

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
    import shutil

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
