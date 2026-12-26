"""Part 2 tests: alerts are label-free, look only backwards, and the triage never crashes."""
import json
from pathlib import Path

import numpy as np

from nomad_copilot.copilot.alerts import build_alerts, evidence_text, find_alarm_groups, retrieval_query
from nomad_copilot.copilot.evaluate import evaluate_all, incident_report
from nomad_copilot.copilot.llm import FakeLLM
from nomad_copilot.copilot.rag import KnowledgeBase, TfidfEmbedder, load_notes
from nomad_copilot.copilot.triage import LLMTriage, build_prompt, parse_response, rule_triage
from nomad_copilot.data import NBAIOT_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    device = np.where(np.arange(n) % 2 == 0, 1, 7)
    X = rng.lognormal(1.0, 0.3, size=(n, len(NBAIOT_COLUMNS))).astype(np.float32)
    y = np.zeros(n, np.int8)
    source = np.full(n, "benign", dtype=object)
    attack = (np.arange(n) >= 2000) & (np.arange(n) < 2200) & (device == 1)
    y[attack] = 1
    source[attack] = "mirai.syn"
    X[attack, NBAIOT_COLUMNS.index("MI_dir_L0.1_weight")] *= 50          # a flood: many packets
    alarm = attack.copy()
    alarm[(np.arange(n) >= 1000) & (np.arange(n) < 1040) & (device == 7)] = True   # a false alarm
    margin = np.where(alarm, 1.5, -0.5)
    return X, y, source.astype(str), device, alarm, margin


def test_groups_merge_small_gaps_and_drop_blips():
    device = np.ones(100, int)
    alarm = np.zeros(100, bool)
    alarm[[10, 12, 14]] = True          # one group (gaps of 2)
    alarm[[50]] = True                  # a single-row blip
    groups = find_alarm_groups(alarm, device, merge_gap=5, min_rows=3)
    assert len(groups) == 1 and list(groups[0]["alarm_rows"]) == [10, 12, 14]


def test_alerts_have_no_labels_and_look_only_backwards():
    X, y, source, device, alarm, margin = _toy()
    col = NBAIOT_COLUMNS.index("MI_dir_L0.1_weight")
    X[:, col] = np.arange(len(X))       # the value is the row number, so we can see which rows were used
    alerts, truth = build_alerts(X, alarm, margin, device, known_devices=[1], y=y, source=source)
    assert len(alerts) == 2 and len(truth) == 2
    for a in alerts:
        assert not {"is_attack", "source", "category", "attack_share"} & set(a)
        text = evidence_text(a) + retrieval_query(a)
        assert "mirai" not in text and "benign" not in text
        normal = a["evidence"]["host_pkts_10s"]["normal"]
        assert normal < a["first_row"]  # normal traffic comes only from earlier rows
    flood = next(a for a in alerts if a["device"] == 1)
    assert next(t for t in truth if t["id"] == flood["id"])["category"] == "tcp_flood"
    assert not next(a for a in alerts if a["device"] == 7)["known_device"]


def test_parse_response_is_robust():
    ids = {"N1": "false_alarms#weak"}
    ok = parse_response(json.dumps({"verdict": "False Positive", "attack_type": "syn", "risk": "LOW",
                                    "explanation": "x", "notes_used": ["N1", "N9"], "next_steps": ["a"]}), ids)
    assert ok["verdict"] == "false_alarm" and ok["attack_type"] == "none" and ok["risk"] == "low"
    assert ok["notes_used"] == ["false_alarms#weak"] and ok["bad_citations"] == ["N9"]
    bad = parse_response("sorry, I cannot do that", ids)
    assert bad["json_valid"] is False and bad["verdict"] == "unsure"
    wrapped = parse_response('Here: {"verdict": "attack", "attack_type": "scan", "risk": "high"}', ids)
    assert wrapped["verdict"] == "attack" and wrapped["json_valid"] is False


def test_retrieval_finds_the_right_note():
    kb = KnowledgeBase(load_notes(ROOT / "knowledge"), TfidfEmbedder())
    top = kb.search("many rows are the first packet of a new connection, scanning many ports", k=2)
    assert any("scan" in n.id for n, _ in top)
    top = kb.search("new device recently joined the network, concept drift", k=1)
    assert top[0][0].id.startswith("false_alarms")


def test_end_to_end_with_fake_llm():
    X, y, source, device, alarm, margin = _toy()
    alerts, truth = build_alerts(X, alarm, margin, device, known_devices=[1], second_alarm=alarm,
                                 y=y, source=source)
    kb = KnowledgeBase(load_notes(ROOT / "knowledge"), TfidfEmbedder())
    rag, plain = LLMTriage(FakeLLM(), kb), LLMTriage(FakeLLM(), None)
    _, user, id_map = build_prompt(alerts[0], kb.search(retrieval_query(alerts[0])))
    assert "[N1]" in user and len(id_map) == 3
    results = {"rules": [rule_triage(a) for a in alerts],
               "llm_rag": [rag(a) for a in alerts], "llm_only": [plain(a) for a in alerts]}
    assert all(r["json_valid"] for r in results["llm_rag"])
    table = evaluate_all(alerts, truth, results)
    assert set(table["mode"]) == {"trust_every_alarm", "rules", "llm_rag", "llm_only"}
    assert (table["alerts"] == 2).all()
    assert "ground truth" in incident_report(alerts, results["llm_rag"], truth, "t")


def test_safety_rule_only_overrides_extreme_agreed_alerts():
    X, y, source, device, alarm, margin = _toy()
    alerts, _ = build_alerts(X, alarm, margin, device, known_devices=[1], second_alarm=alarm, y=y, source=source)
    flood = next(a for a in alerts if a["device"] == 1)        # x50 packet rise, second detector agrees
    from nomad_copilot.copilot.triage import apply_safety_rule
    dismissed = {**rule_triage(flood), "verdict": "false_alarm", "attack_type": "none", "risk": "low"}
    assert apply_safety_rule(dismissed, flood, min_rate_rise=100)["verdict"] == "false_alarm"   # x50 < x100
    safe = apply_safety_rule(dismissed, flood, min_rate_rise=10)
    assert safe["verdict"] == "attack" and safe["safety_override"] and safe["mode"] == "rules_safe"
    weak = next(a for a in alerts if a["device"] == 7)          # false alarm: no packet rise
    assert apply_safety_rule({**dismissed, "id": weak["id"]}, weak, min_rate_rise=1.5)["verdict"] == "false_alarm"
