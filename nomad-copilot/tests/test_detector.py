"""Checks for the detector fixes (1, 2, 5-10, 17)."""
import inspect

import numpy as np

from nomad_copilot.adwin import ADWIN
from nomad_copilot.calibrate import calibrate
from nomad_copilot.detector import Adaptation, FusionDetector, StreamingDetector
from nomad_copilot.scorers import NOMADScorer, NOMADsScorer

FAISS = {"ivf_mult": 6.0, "nprobe": 16, "hnsw_m": 16, "hnsw_ef_search": 64}


def _nomad(X):
    return NOMADScorer(k=10, gamma=2.0, alpha=0.05, faiss_cfg=FAISS).fit(X)


def _shifted_stream(rng, n=4000, d=8, shift=0.8):
    """Normal rows, then the same normal rows moved a little (a new 'device')."""
    a = rng.normal(size=(n // 2, d))
    b = rng.normal(size=(n // 2, d)) + shift
    return np.vstack([a, b]).astype(np.float32)


def test_detectors_never_receive_labels():
    """Fixes 1 and 2: run() only takes the feature rows, no y_test / mask."""
    assert list(inspect.signature(StreamingDetector.run).parameters) == ["self", "X"]
    assert list(inspect.signature(FusionDetector.run).parameters) == ["self", "X"]


def test_adwin_finds_a_real_change_and_ignores_noise():
    rng = np.random.default_rng(0)
    quiet = ADWIN(delta=0.001, min_window=100, max_window=5000)
    assert not any(quiet.add(v) for v in rng.normal(0, 1, 4000))
    step = ADWIN(delta=0.001, min_window=100, max_window=5000)
    hits = [step.add(v) for v in np.r_[rng.normal(0, 1, 2000), rng.normal(3, 1, 2000)]]
    assert any(hits[2000:]) and not any(hits[:2000])


def test_reference_level_really_changes(gauss, dcfg):
    """Fix 5: with incremental learning L_K moves; without it L_K stays fixed."""
    rng = np.random.default_rng(1)
    scorer = _nomad(gauss)
    cal = calibrate(scorer, rng.normal(size=(1500, 8)).astype(np.float32), dcfg)
    X = _shifted_stream(rng)

    static = StreamingDetector(scorer.clone(), cal, dcfg, Adaptation())
    static.run(X)
    assert static.c == static.c0

    adaptive = StreamingDetector(scorer.clone(), cal, dcfg, Adaptation(incremental=True))
    adaptive.run(X)
    assert adaptive.c != adaptive.c0
    assert adaptive.stats()["L_K_change_pct"] != 0.0


def test_buffer_adds_and_removes_rows(gauss, dcfg):
    """Fix 8: the buffer really grows the FAISS index, and keeps at most buffer_max rows."""
    rng = np.random.default_rng(2)
    scorer = _nomad(gauss)
    cal = calibrate(scorer, rng.normal(size=(1500, 8)).astype(np.float32), dcfg)
    det = StreamingDetector(scorer.clone(), cal, {**dcfg, "buffer_every": 1}, Adaptation(buffer=True))
    det.run(rng.normal(size=(6000, 8)).astype(np.float32))
    assert det.n_buffer_updates > 0
    assert len(gauss) < det.scorer.nominal.ntotal <= len(gauss) + dcfg["buffer_max"]


def test_each_run_starts_fresh(gauss, dcfg):
    """Fix 10: an adaptive run must not change the fitted scorer that other runs use."""
    rng = np.random.default_rng(3)
    scorer = _nomad(gauss)
    n0, c0 = scorer.nominal.ntotal, scorer.c0
    cal = calibrate(scorer, rng.normal(size=(1500, 8)).astype(np.float32), dcfg)
    full = Adaptation(threshold=True, incremental=True, buffer=True)
    StreamingDetector(scorer.clone(), cal, {**dcfg, "buffer_every": 1}, full).run(_shifted_stream(rng))
    assert scorer.nominal.ntotal == n0 and scorer.c0 == c0


def test_gamma_is_fixed(gauss, dcfg):
    """Fix 7: gamma is never tuned automatically."""
    rng = np.random.default_rng(4)
    scorer = _nomad(gauss)
    cal = calibrate(scorer, rng.normal(size=(1500, 8)).astype(np.float32), dcfg)
    det = StreamingDetector(scorer.clone(), cal, dcfg, Adaptation(True, True, True))
    det.run(_shifted_stream(rng))
    assert det.scorer.gamma == 2.0


def test_threshold_has_a_floor(gauss, dcfg):
    """Fix 17: the calibrated threshold never becomes 0."""
    rng = np.random.default_rng(5)
    bank = (rng.normal(size=(500, 8)) + 6).astype(np.float32)
    scorer = NOMADsScorer(k=10, gamma=1.0, faiss_cfg=FAISS).fit(gauss, bank)
    cal = calibrate(scorer, rng.normal(size=(1500, 8)).astype(np.float32), dcfg)
    assert cal["h"] >= dcfg["min_threshold"] > 0


def test_adaptation_lowers_false_alarms_after_a_shift(gauss, dcfg):
    """Sanity check: after normal traffic moves, the full adaptive model gives fewer
    false alarms on the moved part than the static model."""
    rng = np.random.default_rng(6)
    scorer = _nomad(gauss)
    cal = calibrate(scorer, rng.normal(size=(1500, 8)).astype(np.float32), dcfg)
    X = _shifted_stream(rng, n=12000, shift=0.6)
    cfg = {**dcfg, "buffer_every": 2}
    a_static = StreamingDetector(scorer.clone(), cal, cfg, Adaptation()).run(X)["alarm"]
    a_full = StreamingDetector(scorer.clone(), cal, cfg, Adaptation(True, True, True)).run(X)["alarm"]
    late = slice(9000, None)
    assert a_full[late].mean() < a_static[late].mean()


def test_incremental_learning_does_not_run_away(gauss, dcfg):
    """On unchanged normal traffic, L_K must stay close to its trained value
    (the first version tracked the mean and ran away to the 10x bound)."""
    rng = np.random.default_rng(7)
    scorer = _nomad(gauss)
    cal = calibrate(scorer, rng.normal(size=(3000, 8)).astype(np.float32), dcfg)
    det = StreamingDetector(scorer.clone(), cal, dcfg, Adaptation(threshold=True, incremental=True))
    det.run(rng.normal(size=(20000, 8)).astype(np.float32))
    assert det.incremental_active
    assert abs(det.stats()["L_K_change_pct"]) < 30


def test_alarm_ends_soon_after_an_attack(gauss, dcfg):
    """Capped evidence: after a burst of very strange rows, the alarm stops quickly."""
    rng = np.random.default_rng(8)
    scorer = _nomad(gauss)
    cal = calibrate(scorer, rng.normal(size=(1500, 8)).astype(np.float32), dcfg)
    normal = rng.normal(size=(3000, 8))
    attack = rng.normal(size=(500, 8)) + 25.0
    X = np.vstack([normal[:1500], attack, normal[1500:]]).astype(np.float32)
    alarm = StreamingDetector(scorer.clone(), cal, dcfg, Adaptation()).run(X)["alarm"]
    assert alarm[1500:2000].mean() > 0.95
    tail = int(np.argmin(alarm[2000:]))  # rows until the first row without alarm
    assert tail < 30
