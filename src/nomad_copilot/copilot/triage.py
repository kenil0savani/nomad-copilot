"""Alert triage: an LLM (with or without retrieved notes) or a simple rule baseline."""
from __future__ import annotations

import hashlib
import json
import re

from .alerts import evidence_text, retrieval_query

VERDICTS = ["attack", "false_alarm", "unsure"]
TYPES = ["scan", "tcp_flood", "udp_flood", "junk", "combo", "unknown", "none"]
RISKS = ["high", "medium", "low"]

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": VERDICTS},
        "attack_type": {"type": "string", "enum": TYPES},
        "risk": {"type": "string", "enum": RISKS},
        "explanation": {"type": "string"},
        "notes_used": {"type": "array", "items": {"type": "string"}},
        "next_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["verdict", "attack_type", "risk", "explanation", "notes_used", "next_steps"],
}

SYSTEM = (
    "You are a security assistant for an IoT network. You get one alert from an anomaly detector. "
    "Decide if it is a real attack or a false alarm, name the most likely attack type, and give the "
    "next steps. Base your answer on the alert facts{notes_rule}. Read the size of each change "
    "(small, clear, strong, extreme). If the facts are weak or mixed, answer 'unsure'. "
    "Answer only with JSON."
)

TASK = (
    "Return JSON with these fields:\n"
    "verdict: attack, false_alarm or unsure\n"
    "attack_type: scan, tcp_flood, udp_flood, junk, combo, unknown, or none (for a false alarm)\n"
    "risk: high, medium or low\n"
    "explanation: at most 2 short sentences that name the facts you used\n"
    "notes_used: ids of the notes you used, like [\"N1\"] (empty list if none)\n"
    "next_steps: at most 3 short actions"
)


def build_prompt(alert: dict, notes: list | None) -> tuple[str, str, dict]:
    """Return (system, user, note_id_map). `notes` = list of (Note, score) or None for no RAG."""
    system = SYSTEM.format(notes_rule=" and the reference notes" if notes else "")
    parts = ["ALERT", evidence_text(alert)]
    id_map = {}
    if notes:
        parts += ["", "REFERENCE NOTES"]
        for i, (note, _) in enumerate(notes, start=1):
            nid = f"N{i}"
            id_map[nid] = note.id
            parts.append(f"[{nid}] {note.title}. {note.text}")
    parts += ["", TASK]
    return system, "\n".join(parts), id_map


_SYNONYMS = {
    "verdict": {"true_positive": "attack", "real_attack": "attack", "malicious": "attack",
                "false_positive": "false_alarm", "benign": "false_alarm",
                "uncertain": "unsure", "unknown": "unsure"},
    "attack_type": {"port_scan": "scan", "scanning": "scan", "syn_flood": "tcp_flood", "ack_flood": "tcp_flood",
                    "tcp": "tcp_flood", "syn": "tcp_flood", "ack": "tcp_flood", "udp": "udp_flood",
                    "udpplain": "udp_flood", "benign": "none", "false_alarm": "none", "n/a": "none"},
}


def _pick(value, allowed, field, default):
    v = "_".join(str(value or "").strip().lower().replace("-", " ").split())
    v = _SYNONYMS.get(field, {}).get(v, v)
    return (v, True) if v in allowed else (default, False)


def parse_response(text: str, id_map: dict) -> dict:
    """Read the model's JSON. Never crash: bad answers are marked, not dropped."""
    data, valid = None, True
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", flags=re.S)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                data = None
        valid = False
    if not isinstance(data, dict):
        data, valid = {}, False

    out = {}
    for field, allowed, default in (("verdict", VERDICTS, "unsure"), ("attack_type", TYPES, "unknown"),
                                    ("risk", RISKS, "medium")):
        out[field], ok = _pick(data.get(field), allowed, field, default)
        valid &= ok
    if out["verdict"] == "false_alarm":
        out["attack_type"] = "none"
    out["explanation"] = str(data.get("explanation", "")).strip()
    used = data.get("notes_used") or []
    used = [str(u).strip("[] ") for u in (used if isinstance(used, list) else [used])]
    out["notes_used"] = [id_map[u] for u in used if u in id_map]
    out["bad_citations"] = [u for u in used if u not in id_map]
    steps = data.get("next_steps") or []
    out["next_steps"] = [str(s) for s in (steps if isinstance(steps, list) else [steps])][:3]
    out["json_valid"] = bool(valid)
    return out


class LLMTriage:
    def __init__(self, llm, kb=None, top_k: int = 3):
        self.llm, self.kb, self.top_k = llm, kb, top_k
        self.mode = "llm_rag" if kb is not None else "llm_only"

    def key(self, alert: dict) -> str:
        """Changes when the model, its settings, the prompt, the notes or the alert change.

        Saved with every answer, so an old answer is never reused for a different question."""
        kb = None if self.kb is None else [getattr(self.kb.embedder, "name", "?"), self.top_k, retrieval_query(alert),
                                           [[n.id, n.title, n.text] for n in self.kb.notes]]
        parts = [getattr(self.llm, "model", "?"), getattr(self.llm, "options", None),
                 getattr(self.llm, "think", None), SYSTEM, TASK, SCHEMA, evidence_text(alert), kb]
        return hashlib.sha1(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def __call__(self, alert: dict) -> dict:
        notes = self.kb.search(retrieval_query(alert), self.top_k) if self.kb is not None else None
        system, user, id_map = build_prompt(alert, notes)
        res = self.llm.chat(system, user, SCHEMA)
        out = parse_response(res.text, id_map)
        out.update({"id": alert["id"], "key": self.key(alert), "mode": self.mode, "model": getattr(self.llm, "model", "?"),
                    "retrieved": [n.id for n, _ in notes] if notes else [],
                    "seconds": round(res.seconds, 2), "prompt_tokens": res.prompt_tokens,
                    "output_tokens": res.output_tokens, "raw": res.text})
        return out


def rule_triage(alert: dict) -> dict:
    """Baseline without any LLM: fixed rules on the same alert facts.

    The thresholds are set by hand from the general notes, not tuned on the test stream.
    """
    ev = alert["evidence"]

    def ratio(key):
        a, b = ev[key]["alert"], ev[key]["normal"]
        return a / b if b not in (None, 0) and b > 0 else (10.0 if a > 0 else 1.0)

    rate = max(ratio("host_pkts_100ms"), ratio("host_pkts_10s"))
    nc = alert["new_connection_share"]
    new_conn_jump = nc["alert"] - (nc["normal"] or 0.0)
    agree = alert.get("second_detector_agree")
    points = (int(alert["alarm_rows"] >= 20) + int(alert["peak_ratio"] >= 2.0)
              + int(agree is not None and agree >= 0.5) + int(rate >= 5 or new_conn_jump >= 0.5))
    if not alert["known_device"] and rate < 5 and new_conn_jump < 0.5:
        points -= 1                       # new device without a strong traffic change: drift is likely
    verdict = "attack" if points >= 3 else "false_alarm" if points <= 1 else "unsure"

    if verdict == "false_alarm":
        kind = "none"
    elif alert.get("closest_attack"):
        kind = alert["closest_attack"]["type"]
    elif new_conn_jump >= 0.5 and ev["socket_pkts_10s"]["alert"] <= 2:
        kind = "scan" if ev["host_pkt_size"]["alert"] < 80 else "udp_flood"
    elif rate >= 5:
        kind = "tcp_flood" if ratio("conn_size_std") < 0.8 else "junk"
    else:
        kind = "unknown"
    risk = {"attack": "high", "unsure": "medium", "false_alarm": "low"}[verdict]
    return {"id": alert["id"], "mode": "rules", "model": "rules", "verdict": verdict, "attack_type": kind,
            "risk": risk, "explanation": f"{points} of 4 attack signs.", "notes_used": [],
            "bad_citations": [], "next_steps": [], "json_valid": True, "retrieved": [],
            "seconds": 0.0, "prompt_tokens": 0, "output_tokens": 0, "raw": ""}


def strong_agreement(alert: dict, min_agree: float = 0.5, min_rows: int = 20) -> bool:
    """A second check (NOMADs or the burst check) alarmed on enough rows of a longer alert."""
    support = max(alert.get("second_detector_agree") or 0.0, alert.get("burst_share") or 0.0)
    return support >= min_agree and alert["alarm_rows"] >= min_rows


def apply_safety_rule(result: dict, alert: dict, min_agree: float = 0.5, min_rows: int = 20) -> dict:
    """Never dismiss an alert of `min_rows` rows or more that a second check also alarmed on.

    Version 2, designed on the old seed 1 and seed 2 alerts and fixed BEFORE the seed 3 test
    (docs/safety_rule_plan_v2.md). Version 1 needed a packet count rise of 100x, so it could
    not protect weak scans.
    """
    out = dict(result)
    out["mode"] = result["mode"] + "_safe"
    out["safety_override"] = bool(strong_agreement(alert, min_agree, min_rows) and result["verdict"] != "attack")
    if out["safety_override"]:
        out["verdict"], out["risk"] = "attack", "high"
        if out["attack_type"] == "none":
            out["attack_type"] = (alert.get("closest_attack") or {}).get("type", "unknown")
        out["explanation"] = (f"[Safety rule: {alert['alarm_rows']} alarm rows and a second check agrees, "
                              f"so this is not dismissed. Model said: {result['verdict']}.] " + out["explanation"])
    return out


def second_check_triage(alert: dict, min_agree: float = 0.5, min_rows: int = 0) -> dict:
    """Baselines without an LLM: attack if a second check agrees (with min_rows > 0 = the safety rule alone)."""
    attack = strong_agreement(alert, min_agree, min_rows)
    kind = (alert.get("closest_attack") or {}).get("type", "unknown") if attack else "none"
    return {"id": alert["id"], "mode": "safety_rule_only" if min_rows else "second_check_only", "model": "none",
            "verdict": "attack" if attack else "false_alarm", "attack_type": kind,
            "risk": "high" if attack else "low", "explanation": "", "notes_used": [], "bad_citations": [],
            "next_steps": [], "json_valid": True, "retrieved": [], "seconds": 0.0, "prompt_tokens": 0,
            "output_tokens": 0, "raw": ""}
