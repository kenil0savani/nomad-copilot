"""Create small FAKE files with the same names and shape as N-BaIoT (115 columns).

Only for testing the code without the real dataset:
    python scripts/make_fake_data.py --out data/fake
"""
from __future__ import annotations

import argparse
from pathlib import Path

import sys

import numpy as np
import pandas as pd
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nomad_copilot.data import NBAIOT_COLUMNS  # noqa: E402

N_FEATURES = 115
GAFGYT = ["combo", "junk", "scan", "tcp", "udp"]
MIRAI = ["ack", "scan", "syn", "udp", "udpplain"]
NO_MIRAI = {3, 7}  # like the real dataset


def _rows(rng, n, center, scale, ar=0.98):
    """Positive, heavy-tailed rows with time correlation (like ordered traffic)."""
    e = rng.normal(size=(n, N_FEATURES)) * np.sqrt(1 - ar**2)
    z = lfilter([1.0], [1.0, -ar], e, axis=0)  # AR(1) process: z_t = ar * z_(t-1) + e_t
    X = np.exp(center + scale * z)
    X[:, -15:] = center[-15:] + 0.5 * z[:, -15:]  # some columns can be negative (like covariances)
    return X


def main(out: str, scale_rows: float = 1.0, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = list(NBAIOT_COLUMNS)  # same column names as the real files
    for dev in range(1, 10):
        center = rng.normal(2.0, 0.6, N_FEATURES) + 0.25 * dev
        n_benign = int(rng.integers(2500, 7000) * scale_rows)
        pd.DataFrame(_rows(rng, n_benign, center, 0.3), columns=cols).to_csv(
            out_dir / f"{dev}.benign.csv", index=False)
        families = [("gafgyt", GAFGYT)] + ([] if dev in NO_MIRAI else [("mirai", MIRAI)])
        for family, names in families:
            for name in names:
                shift = np.zeros(N_FEATURES)
                idx = rng.choice(N_FEATURES - 15, 25, replace=False)
                shift[idx] = rng.uniform(0.8, 2.5, 25)
                n = int(rng.integers(1500, 3500) * scale_rows)
                pd.DataFrame(_rows(rng, n, center + shift, 0.4), columns=cols).to_csv(
                    out_dir / f"{dev}.{family}.{name}.csv", index=False)
    print(f"Fake N-BaIoT-like files written to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake")
    ap.add_argument("--scale-rows", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.scale_rows, a.seed)
