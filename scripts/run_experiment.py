"""Run the full Adaptive NOMAD experiment.

Examples:
    python scripts/run_experiment.py                          # real data, 3 seeds
    python scripts/run_experiment.py --resume                 # continue after an interrupted run
    python scripts/run_experiment.py --quick                  # 1 seed, smaller stream (first check)
    python scripts/run_experiment.py --seeds 4 --save-arrays-seeds 4 --out-dir results/seed4   # an extra seed
    python scripts/run_experiment.py --data-dir data/fake --fake   # fake data, only to test the code
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nomad_copilot.config import load_config  # noqa: E402
from nomad_copilot.experiment import run_experiment  # noqa: E402

# quick check: smaller stream and seed 0 (the development seed)
QUICK = {"data": {"max_rows_per_new_device": 5000}, "experiment": {"seeds": [0], "save_arrays_seeds": [0], "out_dir": "results/quick"}}
# settings for the tiny fake files (the real files are much bigger)
FAKE = {
    "data": {"max_rows_per_new_device": 3000, "attack_bank_size": 2000},
    "stream": {"warmup_rows": 500, "episode_len": [150, 500], "chunk_rows": 100},
    "features": {"ae_epochs": 5},
    "detector": {"adwin_min_window": 100, "buffer_update_size": 200, "buffer_max": 2000},
    "experiment": {"seeds": [0], "save_arrays_seeds": [0], "out_dir": "results/fake"},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--data-dir", default=None, help="folder with the N-BaIoT CSV files")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--quick", action="store_true", help="1 seed and a smaller stream")
    ap.add_argument("--fake", action="store_true", help="settings for the small fake test files")
    ap.add_argument("--features", choices=["autoencoder", "pca"], default=None)
    ap.add_argument("--save-arrays-seeds", type=int, nargs="*", default=None,
                    help="save the full score arrays of these seeds (needed for Part 2)")
    ap.add_argument("--resume", action="store_true", help="skip seeds that an interrupted run already finished")
    a = ap.parse_args()

    overrides: dict = {}
    from nomad_copilot.config import deep_update
    if a.quick:
        overrides = deep_update(overrides, QUICK)
    if a.fake:
        overrides = deep_update(overrides, FAKE)
    if a.data_dir:
        overrides = deep_update(overrides, {"data": {"dir": a.data_dir}})
    if a.out_dir:
        overrides = deep_update(overrides, {"experiment": {"out_dir": a.out_dir}})
    if a.features:
        overrides = deep_update(overrides, {"features": {"method": a.features}})
    if a.save_arrays_seeds is not None:
        overrides = deep_update(overrides, {"experiment": {"save_arrays_seeds": a.save_arrays_seeds}})

    cfg = load_config(a.config, overrides)
    # relative paths are relative to the repo root
    for section, key in (("data", "dir"), ("experiment", "out_dir")):
        p = Path(cfg[section][key])
        if not p.is_absolute():
            cfg[section][key] = str(ROOT / p)
    run_experiment(cfg, a.seeds if a.seeds else None, resume=a.resume)


if __name__ == "__main__":
    main()
