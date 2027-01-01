"""Score the triage answers against the truth records (labels are only used here)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RISK_SCORE = {"high": 2, "medium": 1, "low": 0}


def _auc(y, s):
    y = np.asarray(y, dtype=int)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def score_mode(results: list[dict], truth: dict) -> dict:
    rows = [r for r in results if r["id"] in truth]
    if not rows:
        return {}
    t = [truth[r["id"]] for r in rows]
    is_att = np.array([x["is_attack"] for x in t])
    verdict = np.array([r["verdict"] for r in rows])
    correct = np.where(is_att, verdict == "attack", verdict == "false_alarm")
    out = {
        "alerts": len(rows),
        "real_attacks": int(is_att.sum()),
        "verdict_accuracy": float(correct.mean()),
        "attacks_caught": float((verdict[is_att] == "attack").mean()) if is_att.any() else np.nan,
        "attacks_dismissed": float((verdict[is_att] == "false_alarm").mean()) if is_att.any() else np.nan,
        "false_alarms_dismissed": float((verdict[~is_att] == "false_alarm").mean()) if (~is_att).any() else np.nan,
        "unsure_rate": float((verdict == "unsure").mean()),
        "type_accuracy": (float(np.mean([r["attack_type"] == x["category"]
                                         for r, x in zip(rows, t) if x["is_attack"]]))
                          if is_att.any() else np.nan),
        "risk_auc": _auc(is_att, [RISK_SCORE[r["risk"]] for r in rows]),
        "json_valid": float(np.mean([r["json_valid"] for r in rows])),
        "sec_per_alert": float(np.mean([r["seconds"] for r in rows])),
        "output_tokens": float(np.mean([r["output_tokens"] for r in rows])),
    }
    if any(r["retrieved"] for r in rows):
        out["cites_valid_note"] = float(np.mean([bool(r["notes_used"]) and not r["bad_citations"] for r in rows]))
    return out


def detector_baselines(alerts: list[dict], truth: dict, ids: set) -> list[dict]:
    """What you get without any triage: call every alert an attack, or call every alert a false alarm."""
    al = [a for a in alerts if a["id"] in ids]
    is_att = np.array([truth[a["id"]]["is_attack"] for a in al])
    trust = {"mode": "trust_every_alarm", "alerts": len(al), "real_attacks": int(is_att.sum()),
             "verdict_accuracy": float(is_att.mean()), "attacks_caught": 1.0, "attacks_dismissed": 0.0,
             "false_alarms_dismissed": 0.0, "unsure_rate": 0.0,
             "risk_auc": _auc(is_att, [a["peak_ratio"] for a in al])}
    none = {"mode": "dismiss_every_alarm", "alerts": len(al), "real_attacks": int(is_att.sum()),
            "verdict_accuracy": float((~is_att).mean()), "attacks_caught": 0.0, "attacks_dismissed": 1.0,
            "false_alarms_dismissed": 1.0, "unsure_rate": 0.0}
    return [trust, none]


def evaluate_all(alerts: list[dict], truth_list: list[dict], results: dict[str, list[dict]],
                 paired: bool = True) -> pd.DataFrame:
    """One row per mode. With `paired`, every mode is scored on the same alerts."""
    truth = {t["id"]: t for t in truth_list}
    ids = set(truth)
    if paired:
        for res in results.values():
            ids &= {r["id"] for r in res}
    table = detector_baselines(alerts, truth, ids) if ids else []
    for mode, res in results.items():
        m = score_mode([r for r in res if r["id"] in ids], truth)
        if m:
            table.append({"mode": mode, **m})
    return pd.DataFrame(table)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no results yet_"
    show = df.copy()
    pct = ["verdict_accuracy", "attacks_caught", "attacks_dismissed", "false_alarms_dismissed",
           "unsure_rate", "type_accuracy", "json_valid", "cites_valid_note"]
    for c in show.columns:
        if c in pct:
            show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")
        elif c in ("risk_auc",):
            show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
        elif c in ("sec_per_alert", "output_tokens"):
            show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    return show.fillna("").to_markdown(index=False)


def incident_report(alerts: list[dict], results: list[dict], truth_list: list[dict], title: str) -> str:
    """Readable incident cards. The true label is shown at the end only to check the answer."""
    truth = {t["id"]: t for t in truth_list}
    by_id = {a["id"]: a for a in alerts}
    lines = [f"# {title}", ""]
    for r in results:
        a = by_id[r["id"]]
        lines += [f"## {r['id']} - device {a['device']} ({a['device_name']})",
                  f"- **Verdict** {r['verdict']} | **type** {r['attack_type']} | **risk** {r['risk']}",
                  f"- **Why** {r['explanation'] or '(no explanation)'}"]
        if r["next_steps"]:
            lines.append("- **Next steps** " + "; ".join(r["next_steps"]))
        if r["notes_used"]:
            lines.append("- **Notes used** " + ", ".join(r["notes_used"]))
        if r["id"] in truth:
            t = truth[r["id"]]
            lines.append(f"- _Check (ground truth, not shown to the model): {t['source']}, "
                         f"{t['attack_share']:.0%} attack rows_")
        lines.append(f"- _{r['seconds']:.0f} s, {r['output_tokens']} output tokens_")
        lines.append("")
    return "\n".join(lines)
