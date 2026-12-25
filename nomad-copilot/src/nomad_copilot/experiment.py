"""Run the full experiment: all models, the ablation study and several seeds.

Fix 13: instead of cutting one run at 25% / 30% and calling the parts "before" and
"after", every adaptive part is switched OFF and ON on the SAME stream:

    static -> +threshold -> +incremental -> full (+buffer)

Fix 14: an "always alarm" baseline, PR-AUC, detection delay, FAR before and after
the drift, and mean +- std over several seeds.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import calibrate
from .data import check_same_columns, discover_files
from .detector import Adaptation, FusionDetector, StreamingDetector
from .features import FeaturePipeline
from .metrics import always_alarm_baseline, device_far, episode_table, evaluate
from .scorers import NOMADScorer, NOMADsScorer
from .stream import build_stream

ABLATION = [
    ("static", Adaptation()),
    ("+threshold", Adaptation(threshold=True)),
    ("+incremental", Adaptation(threshold=True, incremental=True)),
    ("full", Adaptation(threshold=True, incremental=True, buffer=True)),
    # each part alone (not cumulative), to see its own effect
    ("only_incremental", Adaptation(incremental=True)),
    ("only_buffer", Adaptation(buffer=True)),
]
FUSION_VARIANTS = [
    ("static", Adaptation()),
    ("full", Adaptation(threshold=True, incremental=True, buffer=True)),
    ("full+bank_growth", Adaptation(threshold=True, incremental=True, buffer=True, bank_growth=True)),
    ("full+cross_teach", Adaptation(threshold=True, incremental=True, buffer=True, cross_teach=True)),
]
KEY_METRICS = ["f1", "precision", "recall", "far", "far_before_drift", "far_after_drift",
               "far_new_devices", "far_worst_device", "roc_auc", "pr_auc", "episodes_detected",
               "mean_delay_rows"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_seed(files, cfg, seed: int, out_dir: Path, save_arrays: bool) -> list[dict]:
    dcfg = dict(cfg["detector"])
    t0 = time.time()
    log(f"seed {seed}: building stream")
    sd = build_stream(files, cfg, seed)
    log(f"seed {seed}: {sd.summary()}")

    log(f"seed {seed}: fitting features ({cfg['features']['method']}) on benign train rows")
    fp = FeaturePipeline(dict(cfg["features"]), seed).fit(sd.X_train)
    Z_train, Z_cal = fp.transform(sd.X_train), fp.transform(sd.X_cal)
    Z_bank, Z = fp.transform(sd.X_bank), fp.transform(sd.X)
    log(f"seed {seed}: features {fp.describe()}")

    nomad = NOMADScorer(cfg["nomad"]["k"], cfg["nomad"]["gamma"], cfg["nomad"]["alpha"], dict(cfg["faiss"])).fit(Z_train)
    nomads = NOMADsScorer(cfg["nomads"]["k"], cfg["nomads"]["gamma"], dict(cfg["faiss"])).fit(Z_train, Z_bank)
    cal = {"NOMAD": calibrate(nomad, Z_cal, dcfg), "NOMADs": calibrate(nomads, Z_cal, dcfg)}
    log(f"seed {seed}: calibration {json.dumps(cal)}")

    rows, arrays = [], {}
    new_devs = list(cfg["data"]["new_devices"])

    def score(out):
        return evaluate(sd.y, out["alarm"], out["margin"], sd.episodes, sd.drift_index, sd.device, new_devs)

    base = always_alarm_baseline(sd.y, sd.episodes, sd.drift_index)
    rows.append({"seed": seed, "model": "baseline", "variant": "always_alarm", **base})

    scorers = {"NOMAD": nomad, "NOMADs": nomads}
    for name, scorer in scorers.items():
        for variant, adapt in ABLATION:
            t = time.time()
            det = StreamingDetector(scorer.clone(), cal[name], dcfg, adapt)  # fresh copy (fix 10)
            out = det.run(Z)
            m = score(out)
            rows.append({"seed": seed, "model": name, "variant": variant, **m, **det.stats(),
                         "runtime_s": round(time.time() - t, 1)})
            arrays[f"{name}|{variant}"] = out
            log(f"seed {seed}: {name:6s} {variant:13s} F1={m['f1']:.3f} FAR={m['far']:.4f} "
                f"FAR_after_drift={m['far_after_drift']:.4f} PR-AUC={m.get('pr_auc', float('nan')):.3f}")

    for variant, adapt in FUSION_VARIANTS:
        t = time.time()
        comp_adapt = Adaptation(adapt.threshold, adapt.incremental, adapt.buffer, False)
        d1 = StreamingDetector(nomad.clone(), cal["NOMAD"], dcfg, comp_adapt)
        d2 = StreamingDetector(nomads.clone(), cal["NOMADs"], dcfg, adapt)
        fus = FusionDetector(d1, d2, dict(cfg["nomado"]), seed)
        out = fus.run(Z)
        m = score(out)
        rows.append({"seed": seed, "model": "NOMADo", "variant": variant, **m, **fus.stats(),
                     "runtime_s": round(time.time() - t, 1)})
        arrays[f"NOMADo|{variant}"] = out
        log(f"seed {seed}: NOMADo {variant:16s} F1={m['f1']:.3f} FAR={m['far']:.4f} "
            f"FAR_after_drift={m['far_after_drift']:.4f} PR-AUC={m.get('pr_auc', float('nan')):.3f}")

    alarms = {k: v["alarm"] for k, v in arrays.items()}
    pd.DataFrame(episode_table(alarms, sd.episodes)).to_csv(out_dir / f"episodes_detected_seed_{seed}.csv", index=False)
    pd.DataFrame({k: device_far(sd.y, a, sd.device) for k, a in alarms.items()}).T.to_csv(
        out_dir / f"far_per_device_seed_{seed}.csv", index_label="run")

    info = {"seed": seed, "data": sd.summary(), "features": fp.describe(), "calibration": cal,
            "runtime_s": round(time.time() - t0, 1)}
    (out_dir / f"seed_{seed}_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    if save_arrays:
        payload = {"y": sd.y, "device": sd.device, "source": sd.source, "episode": sd.episode,
                   "drift_index": np.array(sd.drift_index)}
        for key, out in arrays.items():
            for field, arr in out.items():
                payload[f"{key}|{field}"] = arr
        np.savez_compressed(out_dir / f"stream_seed_{seed}.npz", **payload)
        (out_dir / f"episodes_seed_{seed}.json").write_text(json.dumps(sd.episodes, indent=1), encoding="utf-8")
        log(f"seed {seed}: saved score arrays")
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in KEY_METRICS if c in df.columns]
    g = df.groupby(["model", "variant"], sort=False)[cols]
    mean, std = g.mean(), g.std(ddof=0).fillna(0.0)
    out = mean.copy()
    for c in cols:
        out[c] = [f"{m:.3f} ± {s:.3f}" if c != "mean_delay_rows" else f"{m:.0f} ± {s:.0f}"
                  for m, s in zip(mean[c], std[c])]
    return out.reset_index()


def run_experiment(cfg, seeds: list[int] | None = None) -> pd.DataFrame:
    out_dir = Path(cfg["experiment"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    files = discover_files(cfg["data"]["dir"])
    check_same_columns(files)
    log(f"found {len(files)} N-BaIoT files in {cfg['data']['dir']}")
    (out_dir / "config_used.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    seeds = seeds if seeds is not None else list(cfg["experiment"]["seeds"])
    all_rows = []
    for seed in seeds:
        all_rows += run_seed(files, cfg, seed, out_dir, seed == cfg["experiment"]["save_arrays_seed"])
        pd.DataFrame(all_rows).to_csv(out_dir / "metrics_per_seed.csv", index=False)  # save after every seed

    df = pd.DataFrame(all_rows)
    summary = summarize(df)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")
    (out_dir / "summary.md").write_text(
        f"# Results (mean ± std over {len(seeds)} seed(s))\n\n" + summary.to_markdown(index=False) + "\n", encoding="utf-8")
    log(f"done. results in {out_dir}")
    print(summary.to_string(index=False))
    return df
