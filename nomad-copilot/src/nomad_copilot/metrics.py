"""Evaluation. Labels are used ONLY here, after a run is finished (fix 14)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def confusion(y: np.ndarray, a: np.ndarray) -> tuple[int, int, int, int]:
    y, a = y.astype(bool), a.astype(bool)
    tp = int(np.sum(a & y)); fp = int(np.sum(a & ~y))
    fn = int(np.sum(~a & y)); tn = int(np.sum(~a & ~y))
    return tp, fp, fn, tn


def _div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0


def detection_metrics(y: np.ndarray, alarm: np.ndarray, score: np.ndarray | None = None) -> dict:
    tp, fp, fn, tn = confusion(y, alarm)
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    m = {
        "precision": prec,
        "recall": rec,  # = detection rate
        "f1": _div(2 * prec * rec, prec + rec),
        "far": _div(fp, fp + tn),
        "accuracy": _div(tp + tn, len(y)),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }
    if score is not None and 0 < y.sum() < len(y):
        sc = np.nan_to_num(np.asarray(score, dtype=np.float64), nan=0.0, posinf=1e12, neginf=-1e12)
        m["roc_auc"] = float(roc_auc_score(y, sc))
        m["pr_auc"] = float(average_precision_score(y, sc))
    return m


def episode_metrics(alarm: np.ndarray, episodes: list[dict]) -> dict:
    """Per attack episode: was it detected, and after how many rows (detection delay)."""
    delays, caught = [], 0
    for ep in episodes:
        seg = alarm[ep["stream_start"]: ep["stream_start"] + ep["length"]]
        hits = np.flatnonzero(seg)
        if hits.size:
            caught += 1
            delays.append(int(hits[0]))
    return {
        "episodes_detected": _div(caught, len(episodes)),
        "mean_delay_rows": float(np.mean(delays)) if delays else float("nan"),
        "median_delay_rows": float(np.median(delays)) if delays else float("nan"),
    }


def phase_far(y: np.ndarray, alarm: np.ndarray, drift_index: int) -> dict:
    """False alarm rate before and after the new devices join (the real drift)."""
    out = {}
    for name, sl in (("far_before_drift", slice(0, drift_index)), ("far_after_drift", slice(drift_index, None))):
        _, fp, _, tn = confusion(y[sl], alarm[sl])
        out[name] = _div(fp, fp + tn)
    return out


def device_far(y, alarm, device) -> dict:
    """False alarm rate on the benign rows of every device."""
    out = {}
    for dev in np.unique(device):
        benign = (device == dev) & (y == 0)
        out[int(dev)] = _div(int(np.sum(alarm & benign)), int(benign.sum()))
    return out


def evaluate(y, alarm, score, episodes, drift_index, device=None, new_devices=()) -> dict:
    m = detection_metrics(y, alarm, score)
    m.update(episode_metrics(alarm, episodes))
    m.update(phase_far(y, alarm, drift_index))
    if device is not None and len(new_devices):
        new = np.isin(device, list(new_devices)) & (y == 0)
        m["far_new_devices"] = _div(int(np.sum(alarm & new)), int(new.sum()))
        m["far_worst_device"] = max(device_far(y, alarm, device).values())
    return m


def episode_table(alarm_by_run: dict, episodes: list[dict]) -> "list[dict]":
    """Share of attack rows detected, per episode and per run."""
    rows = []
    for i, ep in enumerate(episodes):
        sl = slice(ep["stream_start"], ep["stream_start"] + ep["length"])
        row = {"episode": i, "device": ep["device"], "attack": ep["source"],
               "phase": "after drift" if ep["phase"] else "before drift", "rows": ep["length"]}
        for run, alarm in alarm_by_run.items():
            row[run] = round(float(np.mean(alarm[sl])), 3)
        rows.append(row)
    return rows


def always_alarm_baseline(y, episodes, drift_index) -> dict:
    """A useless model that always says 'attack'. Shows what F1 means on this stream."""
    a = np.ones(len(y), dtype=bool)
    m = detection_metrics(y, a)
    m.update(episode_metrics(a, episodes))
    m.update(phase_far(y, a, drift_index))
    m["roc_auc"], m["pr_auc"] = 0.5, float(np.mean(y))
    return m
