"""Part 2: triage the detector's alerts with a local LLM (Ollama) and score the answers.

Examples:
    python scripts/run_copilot.py --max-alerts 0        # only the 3 check alerts (not scored), ~10 min
    python scripts/run_copilot.py                       # check alerts + 40 scored alerts (resumes if stopped)
    python scripts/run_copilot.py --fresh               # delete old answers first (after changing prompts)
    python scripts/run_copilot.py --eval-only           # only rebuild the evaluation tables
    python scripts/run_copilot.py --llm fake --embedder tfidf   # offline test without Ollama

Run it from a normal terminal (not inside PyCharm) to keep the laptop fast.
You can stop with Ctrl+C at any time. Run the same command again to continue.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nomad_copilot.config import Config, load_config  # noqa: E402
from nomad_copilot.copilot.alerts import build_alerts, evidence_text  # noqa: E402
from nomad_copilot.copilot.evaluate import evaluate_all, incident_report, markdown_table  # noqa: E402
from nomad_copilot.copilot.llm import FakeLLM, OllamaClient, OllamaEmbedder  # noqa: E402
from nomad_copilot.copilot.rag import KnowledgeBase, TfidfEmbedder, load_notes  # noqa: E402
from nomad_copilot.copilot.triage import LLMTriage, apply_safety_rule, rule_triage  # noqa: E402
from nomad_copilot.data import check_same_columns, discover_files  # noqa: E402
from nomad_copilot.stream import build_stream  # noqa: E402


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def find_seed(results_dir: Path) -> int:
    found = sorted(results_dir.glob("stream_seed_*.npz"))
    if not found:
        raise FileNotFoundError(f"No stream_seed_X.npz in {results_dir}. Run scripts/run_experiment.py first.")
    return int(found[0].stem.split("_")[-1])


def make_alerts(results_dir: Path, seed: int, ccfg: dict, data_dir: str | None):
    """Rebuild the same test stream (same config + seed) to get the raw traffic rows."""
    arrays = np.load(results_dir / f"stream_seed_{seed}.npz", allow_pickle=False)
    for key in (ccfg["detector"], ccfg["second_detector"]):
        if f"{key}|alarm" not in arrays.files:
            raise KeyError(f"'{key}' is not in the saved results.")
    cfg = Config(json.loads((results_dir / "config_used.json").read_text(encoding="utf-8")))
    d = Path(data_dir) if data_dir else Path(cfg["data"]["dir"])
    if not d.exists():
        d = ROOT / "data" / "nbaiot"
    cfg["data"]["dir"] = str(d)
    log(f"rebuilding the test stream of seed {seed} from {d} (a few minutes)")
    files = discover_files(d)
    columns = check_same_columns(files)
    sd = build_stream(files, cfg, seed)
    if len(sd.y) != len(arrays["y"]) or not np.array_equal(sd.y, arrays["y"]) \
            or not np.array_equal(sd.device, arrays["device"]):
        raise RuntimeError("The rebuilt stream does not match the saved results. "
                           "Use the same data folder and config that Part 1 used.")
    det, sec = ccfg["detector"], ccfg["second_detector"]
    alerts, truth = build_alerts(
        sd.X, arrays[f"{det}|alarm"], arrays[f"{det}|margin"], sd.device, cfg["data"]["train_devices"],
        second_alarm=arrays[f"{sec}|alarm"], columns=columns, merge_gap=ccfg["merge_gap"],
        min_rows=ccfg["min_alarm_rows"], baseline_rows=ccfg["baseline_rows"], detector=det,
        y=sd.y, source=sd.source)
    return alerts, truth


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--max-alerts", type=int, default=None)
    ap.add_argument("--dev-alerts", type=int, default=None, help="check alerts that are not scored (0 for a new seed)")
    ap.add_argument("--modes", nargs="*", default=None, help="llm_rag llm_only")
    ap.add_argument("--llm", choices=["ollama", "fake"], default="ollama")
    ap.add_argument("--model", default=None)
    ap.add_argument("--embedder", choices=["ollama", "tfidf"], default="ollama")
    ap.add_argument("--rebuild-alerts", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="delete old triage answers before starting")
    a = ap.parse_args()

    ccfg = dict(load_config(a.config)["copilot"])
    if a.max_alerts is not None:
        ccfg["max_alerts"] = a.max_alerts
    if a.dev_alerts is not None:
        ccfg["dev_alerts"] = a.dev_alerts
    if a.modes is not None:
        ccfg["modes"] = a.modes
    if a.model:
        ccfg["llm_model"] = a.model
    results_dir = Path(a.results_dir or ccfg["results_dir"])
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    seed = find_seed(results_dir)
    out = results_dir / "copilot"
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1) alerts (built once, then reused)
    alerts_path, truth_path = out / "alerts.json", out / "truth.json"
    if a.rebuild_alerts or not alerts_path.exists():
        alerts, truth = make_alerts(results_dir, seed, ccfg, a.data_dir)
        alerts_path.write_text(json.dumps(alerts, indent=1), encoding="utf-8")
        truth_path.write_text(json.dumps(truth, indent=1), encoding="utf-8")   # kept apart from the alerts
        (out / "example_alert.txt").write_text(evidence_text(alerts[0]), encoding="utf-8")
    alerts = json.loads(alerts_path.read_text(encoding="utf-8"))
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    log(f"{len(alerts)} alerts from {alerts[0]['detector'] if alerts else '-'}")

    if a.fresh:
        for f in out.glob("triage_*.jsonl"):
            f.unlink()
        log("old triage answers deleted")
    # The first `dev_alerts` alerts of a fixed random order were used to check and improve the
    # prompts, so they are never scored (like seed 0 in Part 1).
    perm = [alerts[i] for i in np.random.default_rng(seed).permutation(len(alerts))]
    n_dev = int(ccfg.get("dev_alerts", 0))
    dev_ids = {al["id"] for al in perm[:n_dev]}
    order = perm[:n_dev + ccfg["max_alerts"]]
    modes = ["rules"] + [m for m in ccfg["modes"] if m != "rules"]

    # ---- 2) triage (appends one line per alert, so it can be stopped and resumed)
    if not a.eval_only:
        workers = {"rules": rule_triage}
        if any(m.startswith("llm") for m in modes):
            if a.llm == "fake":
                llm = FakeLLM()
            else:
                llm = OllamaClient(ccfg["llm_model"], ccfg["ollama_host"], ccfg["num_ctx"], ccfg["num_predict"])
                llm.check(ccfg["llm_model"], *([ccfg["embed_model"]] if a.embedder == "ollama" else []))
            kb = None
            if "llm_rag" in modes:
                emb = TfidfEmbedder() if a.embedder == "tfidf" else OllamaEmbedder(ccfg["embed_model"], ccfg["ollama_host"])
                kb = KnowledgeBase(load_notes(ROOT / "knowledge", tuple(ccfg.get("skip_notes", ()))), emb,
                                   cache_dir=out)
                log(f"knowledge base: {len(kb.notes)} notes, embedder {emb.name}")
                workers["llm_rag"] = LLMTriage(llm, kb, ccfg["top_k_notes"])
            if "llm_only" in modes:
                workers["llm_only"] = LLMTriage(llm, None)
        done = {m: {r["id"] for r in read_jsonl(out / f"triage_{m}.jsonl")} for m in modes}
        todo = sum(1 for al in order for m in modes if m != "rules" and al["id"] not in done[m])
        log(f"{todo} LLM answers to make (modes {modes[1:]}); each takes about 30 to 90 s on a laptop")
        t0, n_done = time.time(), 0
        try:
            for i, al in enumerate(order, start=1):
                for m in modes:
                    if al["id"] in done[m]:
                        continue
                    r = workers[m](al)
                    with open(out / f"triage_{m}.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(r) + "\n")
                    done[m].add(al["id"])
                    if m != "rules":
                        n_done += 1
                        eta = (time.time() - t0) / n_done * (todo - n_done) / 60
                        log(f"[{i}/{len(order)}] {al['id']} {m:8s} {r['verdict']:11s} {r['attack_type']:9s} "
                            f"{r['risk']:6s} {r['seconds']:5.0f} s   about {eta:.0f} min left")
        except KeyboardInterrupt:
            log("stopped. Run the same command again to continue.")

    # ---- 3) evaluation (all modes on the same alerts)
    results = {m: read_jsonl(out / f"triage_{m}.jsonl") for m in modes}
    results = {m: r for m, r in results.items() if r}
    by_id = {al["id"]: al for al in alerts}
    for m in [m for m in results if m.startswith("llm")]:   # the safety rule needs no extra LLM call
        safe = [apply_safety_rule(r, by_id[r["id"]], ccfg["safety_min_rate_rise"], ccfg["safety_min_agree"])
                for r in results[m]]
        results[m + "_safe"] = safe
        with open(out / f"safety_{m}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in safe)
    scored = [t for t in truth if t["id"] not in dev_ids]
    dev_truth = [t for t in truth if t["id"] in dev_ids]
    table = evaluate_all(alerts, scored, results, paired=True)
    dev_table = evaluate_all(alerts, dev_truth, results, paired=True)
    table.to_csv(out / "evaluation.csv", index=False)
    md = ["# Triage evaluation", "",
          f"Detector `{ccfg['detector']}`, seed {seed}. All modes are scored on the same alerts. "
          f"The {n_dev} check alerts used while building the prompts are not included.", "",
          markdown_table(table), "", "## Check alerts (not scored)", "", markdown_table(dev_table), ""]
    (out / "evaluation.md").write_text("\n".join(md), encoding="utf-8")
    if "llm_rag_safe" in results:
        (out / "incident_report.md").write_text(
            incident_report(alerts, results["llm_rag_safe"], truth, "Incident report (LLM + notes + safety rule)"),
            encoding="utf-8")
    print("\nScored alerts:\n" + markdown_table(table))
    print("\nCheck alerts (not scored):\n" + markdown_table(dev_table) + "\n")
    log(f"written to {out}")


if __name__ == "__main__":
    main()
