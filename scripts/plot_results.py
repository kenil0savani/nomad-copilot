"""Make the result figures from a finished experiment.

    python scripts/plot_results.py --results results/main

Creates in <results>/figures/:
  ablation.png        - F1, FAR after the drift and PR-AUC for every model and variant
  far_over_time.png   - false alarm rate over time, static vs adaptive (drift marked)
  score_timeline.png  - score and threshold over time with attack episodes shaded
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# fixed colour per variant (validated categorical order, never cycled)
VARIANT_COLOURS = {
    "static": "#257de0",
    "+threshold": "#f47230",
    "+incremental": "#00b894",
    "full": "#f2a600",
    "full+bank_growth": "#ee7fac",
    "full+cross_teach": "#008a17",
    "static+burst": "#7a4fd0",
    "full+burst": "#b3372f",
    "full+cross_teach+burst": "#5a5a5a",
}
TEXT, TEXT2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#ececec"
MODELS = ["NOMAD", "NOMADs", "NOMADo"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def ablation(df: pd.DataFrame, out: Path) -> None:
    metrics = [("f1", "F1"), ("far_after_drift", "False alarm rate after drift"), ("pr_auc", "PR-AUC")]
    base = df[df.variant == "always_alarm"].mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (col, title) in zip(axes, metrics):
        x = 0.0
        ticks, labels = [], []
        for model in MODELS:
            sub = df[df.model == model]
            variants = [v for v in dict.fromkeys(sub.variant) if v in VARIANT_COLOURS]
            g = sub.groupby("variant")[col]
            start = x
            for v in variants:
                ax.bar(x, g.mean()[v], width=0.8, color=VARIANT_COLOURS[v], yerr=g.std(ddof=0)[v],
                       error_kw=dict(ecolor=TEXT2, lw=1, capsize=2), edgecolor="white", linewidth=2)
                x += 1
            ticks.append((start + x - 1) / 2)
            labels.append(model)
            x += 0.8
        if col.startswith("far"):
            top = float(df[df.model != "baseline"][col].max())
            ax.set_ylim(0, top * 1.35 if top > 0 else 0.01)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
        else:
            if col in base:
                ax.axhline(base[col], color=TEXT2, lw=1, ls="--")
            ax.set_ylim(0, 1.05)
        ax.set_xticks(ticks, labels)
        ax.set_title(title, color=TEXT, loc="left")
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in VARIANT_COLOURS.values()]
    handles.append(plt.Line2D([0], [0], color=TEXT2, lw=1, ls="--"))
    fig.legend(handles, list(VARIANT_COLOURS) + ["always-alarm baseline"], loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out / "ablation.png", dpi=150)
    plt.close(fig)


def _rolling_far(y, alarm, window):
    benign = (y == 0).astype(float)
    fa = (alarm & (y == 0)).astype(float)
    k = np.ones(window)
    num, den = np.convolve(fa, k, "same"), np.convolve(benign, k, "same")
    return np.where(den > window * 0.2, num / np.maximum(den, 1), np.nan)


def far_over_time(arr, out: Path, window: int) -> None:
    y, drift = arr["y"], int(arr["drift_index"])
    pairs = {"NOMAD": ("static", "full"), "NOMADs": ("static", "static+burst"), "NOMADo": ("static", "full+cross_teach")}
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    t = np.arange(len(y))
    step = max(1, len(y) // 3000)
    for ax, model in zip(axes, MODELS):
        for v in pairs[model]:
            key = f"{model}|{v}|alarm"
            if key not in arr:
                continue
            far = _rolling_far(y, arr[key].astype(bool), window)
            ax.plot(t[::step], far[::step], color=VARIANT_COLOURS[v], lw=2, label=v)
        ax.axvline(drift, color=TEXT2, lw=1, ls="--")
        ax.set_ylabel("FAR")
        ax.set_title(model, loc="left", color=TEXT)
        ax.legend(loc="upper left")
    axes[0].annotate("new devices join", (drift, 0), color=TEXT2, fontsize=8,
                     xytext=(4, 4), textcoords="offset points")
    axes[-1].set_xlabel(f"stream row (FAR in a moving window of {window} rows)")
    fig.tight_layout()
    fig.savefig(out / "far_over_time.png", dpi=150)
    plt.close(fig)


def score_timeline(arr, episodes, out: Path, model: str = "NOMAD") -> None:
    y, drift = arr["y"], int(arr["drift_index"])
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    t = np.arange(len(y))
    for ax, v in zip(axes, ("static", "full")):
        s, h = arr[f"{model}|{v}|score"], arr[f"{model}|{v}|threshold"]
        for ep in episodes:
            ax.axvspan(ep["stream_start"], ep["stream_start"] + ep["length"], color=SHADE, lw=0)
        step = max(1, len(y) // 6000)
        ax.plot(t[::step], s[::step], color=VARIANT_COLOURS[v], lw=1, label="score")
        ax.plot(t, h, color=TEXT, lw=1.5, ls="--", label="threshold")
        ax.axvline(drift, color=TEXT2, lw=1, ls=":")
        top = np.nanpercentile(s, 99.5) * 1.3
        ax.set_ylim(0, max(top, float(np.nanmax(h)) * 1.2))
        ax.set_title(f"{model} {v}  (grey bands = attack episodes, dotted line = new devices join)",
                     loc="left", color=TEXT, fontsize=10)
        ax.legend(loc="upper left")
    axes[-1].set_xlabel("stream row")
    fig.tight_layout()
    fig.savefig(out / "score_timeline.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/main")
    ap.add_argument("--seed", type=int, default=None, help="seed with saved arrays (found automatically)")
    ap.add_argument("--window", type=int, default=2000)
    a = ap.parse_args()
    res = Path(a.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)

    ablation(pd.read_csv(res / "metrics_per_seed.csv"), out)
    seed = a.seed
    if seed is None:
        found = sorted(res.glob("stream_seed_*.npz"))
        seed = int(found[0].stem.split("_")[-1]) if found else 0
    npz = res / f"stream_seed_{seed}.npz"
    if npz.exists():
        arr = dict(np.load(npz, allow_pickle=False))
        episodes = json.loads((res / f"episodes_seed_{seed}.json").read_text())
        far_over_time(arr, out, a.window)
        score_timeline(arr, episodes, out)
    else:
        print(f"no {npz.name}: only the ablation figure was made")
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
