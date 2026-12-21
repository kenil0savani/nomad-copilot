"""ADWIN-style drift detector (adaptive windowing).

Keeps a window of recent values. For every split of the window into an older and
a newer part it compares the two means. If they differ more than a statistical
bound (which depends on delta and the part sizes), it reports drift and drops the
older part. Cumulative sums make one check O(window size).
"""
from __future__ import annotations

import numpy as np


class ADWIN:
    def __init__(self, delta: float = 0.001, min_window: int = 500, max_window: int = 10000,
                 min_drift_gap: int = 500):
        self.delta = float(delta)
        self.min_window = int(min_window)
        self.max_window = int(max_window)
        self.min_drift_gap = int(min_drift_gap)
        self.window: list[float] = []
        self.n_seen = 0
        self.last_drift = -10**9
        self.drift_points: list[int] = []

    def add(self, value: float) -> bool:
        """Add one value. Returns True if drift was detected at this value."""
        self.n_seen += 1
        self.window.append(float(value))
        if len(self.window) > self.max_window:
            del self.window[: len(self.window) - self.max_window]
        if len(self.window) < 2 * self.min_window:
            return False
        if self.n_seen - self.last_drift < self.min_drift_gap:
            return False
        cut = self._find_cut()
        if cut is None:
            return False
        self.window = self.window[cut:]
        self.last_drift = self.n_seen
        self.drift_points.append(self.n_seen)
        return True

    def _find_cut(self) -> int | None:
        x = np.asarray(self.window, dtype=np.float64)
        n = x.size
        c1, c2 = np.cumsum(x), np.cumsum(x * x)
        idx = np.arange(self.min_window, n - self.min_window + 1)
        nl, nr = idx.astype(float), (n - idx).astype(float)
        sl = c1[idx - 1]
        sr = c1[-1] - sl
        ml, mr = sl / nl, sr / nr
        ql = c2[idx - 1]
        qr = c2[-1] - ql
        vl = np.maximum((ql - nl * ml * ml) / np.maximum(nl - 1, 1), 0.0)
        vr = np.maximum((qr - nr * mr * mr) / np.maximum(nr - 1, 1), 0.0)
        m_harm = 1.0 / (1.0 / nl + 1.0 / nr)
        # Bernstein-style bound: variance term + range-free term (as in ADWIN2 with variance)
        var = (vl * nl + vr * nr) / n
        log_term = np.log(4.0 * n / self.delta)
        eps = np.sqrt(2.0 * var * log_term / m_harm) + 2.0 * log_term / (3.0 * m_harm) * np.sqrt(var + 1e-12)
        hit = np.flatnonzero(np.abs(ml - mr) > eps)
        return int(idx[hit[0]]) if hit.size else None

    @property
    def mean(self) -> float:
        return float(np.mean(self.window)) if self.window else 0.0
