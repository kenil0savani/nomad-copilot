"""Burst check: finds floods that look normal row by row.

In a gafgyt TCP or UDP flood every packet opens a new socket, so each row looks like the
normal first packet of a connection, and a detector that scores single rows cannot see it.
What is not normal is a long run of such rows. For every device this check looks at the last
`window` rows and measures how many belong to a socket with only one packet so far.

* Only the current and earlier rows of the same device are used, and no labels.
* The threshold comes from the benign calibration rows: halfway between the highest share
  seen there and 100%.
* Only rows that are part of the burst raise the alarm, so it stops when the flood stops.
"""
from __future__ import annotations

import numpy as np

from .data import NBAIOT_COLUMNS

SOCKET_COUNT = "HpHp_L0.1_weight"   # packets on one socket (IP and port pair) in the last ~10 s


def single_packet_sockets(X_raw: np.ndarray, columns: list[str] | None = None) -> np.ndarray:
    names = columns if columns and SOCKET_COUNT in columns else NBAIOT_COLUMNS
    return X_raw[:, names.index(SOCKET_COUNT)] <= 1.001


def rolling_share(flag: np.ndarray, device: np.ndarray, window: int) -> np.ndarray:
    """Share of True in the last `window` rows of the same device (missing rows count as False)."""
    out = np.zeros(len(flag), dtype=np.float64)
    for dev in np.unique(device):
        m = device == dev
        c = np.cumsum(np.r_[0.0, flag[m]])
        end = np.arange(1, len(c))
        out[m] = (c[end] - c[np.maximum(end - window, 0)]) / window
    return out


class BurstCheck:
    def __init__(self, window: int, columns: list[str] | None = None):
        self.window, self.columns = window, columns
        self.max_normal = self.h = None

    def fit(self, X_cal_raw: np.ndarray, device: np.ndarray) -> "BurstCheck":
        share = rolling_share(single_packet_sockets(X_cal_raw, self.columns), device, self.window)
        self.max_normal = float(share.max())
        self.h = 0.5 * (1.0 + self.max_normal)
        return self

    def run(self, X_raw: np.ndarray, device: np.ndarray) -> dict:
        flag = single_packet_sockets(X_raw, self.columns)
        share = rolling_share(flag, device, self.window)
        return {"score": share.astype(np.float32), "alarm": (share >= self.h) & flag,
                "margin": ((share - self.h) / self.h).astype(np.float32)}

    def describe(self) -> dict:
        return {"window": self.window, "max_normal_share": round(self.max_normal, 3), "threshold": round(self.h, 3)}
