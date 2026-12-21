"""Calibrate the static threshold on the benign CALIBRATION split (fix 4).

The threshold h is the smallest value that keeps the false alarm rate on the
calibration rows at or below `target_far`. It never goes below `min_threshold`
(fix 17: in the thesis code the NOMADs threshold became 0.0000).

The evidence of one row is capped at `evidence_cap * h` before smoothing. Without
the cap, the smoothed score is still huge when an attack ends, and it needs about
100 normal rows to fall below the threshold, which gives false alarms after every
attack. The cap also stops one single strange row from raising an alarm.
"""
from __future__ import annotations

import numpy as np

from .detector import ewma_scores, hysteresis_alarms


def raw_in_batches(scorer, X: np.ndarray, batch: int = 8192) -> np.ndarray:
    return np.concatenate([scorer.raw(X[i:i + batch]) for i in range(0, len(X), batch)])


def calibrate(scorer, X_cal: np.ndarray, dcfg: dict) -> dict:
    r = raw_in_batches(scorer, X_cal).astype(np.float64)
    dt = r - scorer.c0
    beta, cap_k = dcfg["ewma_beta"], dcfg["evidence_cap"]
    down, min_len = dcfg["hyst_down"], dcfg["hyst_min_len"]
    target, h_min = dcfg["target_far"], dcfg["min_threshold"]

    def alarms_for(h: float) -> tuple[np.ndarray, np.ndarray]:
        s = ewma_scores(dt, beta, cap_k * h)
        return s, hysteresis_alarms(s, h, down, min_len)

    dt_max = float(np.max(dt)) if len(dt) else 0.0
    if dt_max <= h_min or alarms_for(h_min)[1].mean() <= target:
        h = h_min
    else:
        lo, hi = np.log(h_min), np.log(max(dt_max, h_min) * 1.01)
        for _ in range(40):  # binary search in log space (fewer alarms when h grows)
            mid = 0.5 * (lo + hi)
            if alarms_for(np.exp(mid))[1].mean() > target:
                lo = mid
            else:
                hi = mid
        h = max(float(np.exp(hi)), h_min)

    s, alarms = alarms_for(h)
    # same "safe row" rule as the streaming detector
    safe = np.zeros(len(s), dtype=bool)
    since = 10**9
    for i in range(len(s)):
        if alarms[i]:
            since = 0
            continue
        since += 1
        safe[i] = since > dcfg["safe_cooldown"] and s[i] < dcfg["safe_ratio"] * h
    if safe.sum() < 10:  # very small calibration set: fall back to all non-alarm rows
        safe = ~alarms
    rs = r[safe]
    return {
        "h": float(h),
        "far_calibration": float(alarms.mean()),
        "s_ref": float(s[safe].mean()),                          # typical smoothed score of normal rows
        "alpha_safe": float(np.mean(rs > scorer.c0)),            # share of safe rows above the reference level
        "r_teach": float(np.quantile(rs, dcfg["teach_quantile"])),  # "clearly normal" raw score (NOMADo)
    }
