"""Turn detector alarms into alerts that an analyst (or an LLM) can read.

Rules that keep the evaluation honest:
* An alert is built ONLY from things a real system knows: alarms, scores, device ids,
  raw traffic statistics, which devices the detector was trained on, and the known attack
  examples in the NOMADs attack bank (these never appear in the test stream).
* The "normal" comparison uses only rows of the same device that came BEFORE the alert
  and were not alarmed (no look into the future).
* The true labels are written to a separate "truth" record that is used only for scoring.
"""
from __future__ import annotations

import numpy as np

from ..data import NBAIOT_COLUMNS, UCI_DEVICES

# (key, N-BaIoT column, plain description). L0.1 is about a 10 second window.
KEY_FEATURES = [
    ("host_pkts_100ms", "MI_dir_L5_weight", "packets sent by the device, last ~0.1 s"),
    ("host_pkts_10s", "MI_dir_L0.1_weight", "packets sent by the device, last ~10 s"),
    ("host_pkts_1min", "MI_dir_L0.01_weight", "packets sent by the device, last ~1 min"),
    ("host_pkt_size", "MI_dir_L0.1_mean", "average packet size sent by the device (bytes)"),
    ("conn_pkts_10s", "HH_L0.1_weight", "packets on one source-to-destination connection, ~10 s"),
    ("conn_size_std", "HH_L0.1_std", "change in packet size on that connection"),
    ("conn_jitter", "HH_jit_L0.1_mean", "average time gap between packets on that connection"),
    ("socket_pkts_10s", "HpHp_L0.1_weight", "packets on one socket (IP and port pair), ~10 s"),
    ("socket_pkt_size", "HpHp_L0.1_mean", "average packet size on that socket (bytes)"),
]
JITTER_COL = "HH_jit_L0.1_mean"
NEW_CONN_JITTER = 1e6   # the first packet of a new connection gets a huge jitter value

ATTACK_TYPES = ["scan", "tcp_flood", "udp_flood", "junk", "combo"]


def attack_category(source: str) -> str:
    """Map an N-BaIoT label like 'mirai.syn' to a triage category ('none' for benign)."""
    if source == "benign":
        return "none"
    kind = source.split(".")[-1]
    return {"scan": "scan", "ack": "tcp_flood", "syn": "tcp_flood", "tcp": "tcp_flood",
            "udp": "udp_flood", "udpplain": "udp_flood", "junk": "junk", "combo": "combo"}.get(kind, "unknown")


def device_name(dev: int) -> str:
    return UCI_DEVICES[dev - 1] if 1 <= dev <= len(UCI_DEVICES) else f"device_{dev}"


def find_alarm_groups(alarm: np.ndarray, device: np.ndarray, merge_gap: int, min_rows: int) -> list[dict]:
    """Group alarmed rows of each device into alerts.

    Two alarmed rows of the same device belong to the same alert when fewer than
    `merge_gap` rows of that device lie between them. Groups with fewer than
    `min_rows` alarmed rows are dropped (single-row blips).
    """
    alarm = np.asarray(alarm).astype(bool)
    groups = []
    for dev in np.unique(device):
        idx = np.flatnonzero(device == dev)       # stream positions of this device, in order
        on = np.flatnonzero(alarm[idx])            # positions inside the device's own rows
        if len(on) == 0:
            continue
        cut = np.flatnonzero(np.diff(on) > merge_gap)
        starts = np.r_[on[0], on[cut + 1]]
        ends = np.r_[on[cut], on[-1]]
        for s, e in zip(starts, ends):
            rows = idx[s:e + 1]
            alarm_rows = rows[alarm[rows]]
            if len(alarm_rows) >= min_rows:
                groups.append({"device": int(dev), "rows": rows, "alarm_rows": alarm_rows})
    groups.sort(key=lambda g: int(g["rows"][0]))
    return groups


MIN_BASELINE_ROWS = 30


def _baseline_rows(start: int, dev: int, device: np.ndarray, alarm: np.ndarray, n: int) -> np.ndarray:
    """Last `n` non-alarmed rows of this device BEFORE `start` (empty if there are too few)."""
    before = np.flatnonzero((device[:start] == dev) & ~alarm[:start])[-n:]
    return before if len(before) >= MIN_BASELINE_ROWS else before[:0]


def _closest_type(names: np.ndarray) -> dict:
    """Most common attack category among the closest attack-bank rows of the alarmed rows."""
    cats, n = np.unique([attack_category(s) for s in names], return_counts=True)
    return {"type": str(cats[n.argmax()]), "share": float(n.max() / n.sum())}


def _feature_index(columns: list[str] | None) -> dict[str, int]:
    names = columns if columns and set(c for _, c, _ in KEY_FEATURES) <= set(columns) else NBAIOT_COLUMNS
    return {c: names.index(c) for c in names}


def build_alerts(X_raw: np.ndarray, alarm: np.ndarray, margin: np.ndarray, device: np.ndarray,
                 known_devices, second_alarm: np.ndarray | None = None, columns: list[str] | None = None,
                 merge_gap: int = 50, min_rows: int = 3, baseline_rows: int = 500,
                 detector: str = "", burst_alarm: np.ndarray | None = None,
                 closest_attack: np.ndarray | None = None, y: np.ndarray | None = None, source: np.ndarray | None = None):
    """Return (alerts, truth). `y` and `source` are only used for the truth records."""
    alarm = np.asarray(alarm).astype(bool)
    device = np.asarray(device)
    col = _feature_index(columns)
    first_seen = {int(d): int(np.flatnonzero(device == d)[0]) for d in np.unique(device)}
    known = set(int(d) for d in known_devices)

    alerts, truth = [], []
    for i, g in enumerate(find_alarm_groups(alarm, device, merge_gap, min_rows)):
        rows, arows, dev = g["rows"], g["alarm_rows"], g["device"]
        start = int(rows[0])
        base = _baseline_rows(start, dev, device, alarm, baseline_rows)
        ratio = 1.0 + margin[arows].astype(float)          # score / threshold
        evidence = {}
        for key, c, desc in KEY_FEATURES:
            a = float(np.median(X_raw[arows, col[c]]))
            b = float(np.median(X_raw[base, col[c]])) if len(base) else None
            evidence[key] = {"alert": a, "normal": b, "desc": desc}
        jit = X_raw[:, col[JITTER_COL]]
        new_conn = {"alert": float(np.mean(jit[arows] > NEW_CONN_JITTER)),
                    "normal": float(np.mean(jit[base] > NEW_CONN_JITTER)) if len(base) else None}
        alert = {
            "id": f"A{i + 1:03d}",
            "detector": detector,
            "device": dev,
            "device_name": device_name(dev),
            "known_device": dev in known,
            "rows_since_device_first_seen": start - first_seen[dev],
            "first_row": start,
            "last_row": int(rows[-1]),
            "alarm_rows": int(len(arows)),
            "device_rows_in_alert": int(len(rows)),
            "peak_ratio": float(ratio.max()),
            "mean_ratio": float(ratio.mean()),
            "second_detector_agree": (float(np.mean(np.asarray(second_alarm)[arows].astype(bool)))
                                      if second_alarm is not None else None),
            "burst_share": (float(np.mean(np.asarray(burst_alarm)[arows].astype(bool)))
                            if burst_alarm is not None else None),
            "closest_attack": (_closest_type(np.asarray(closest_attack)[arows])
                               if closest_attack is not None else None),
            "normal_rows_used": int(len(base)),
            "evidence": evidence,
            "new_connection_share": new_conn,
        }
        alerts.append(alert)
        if y is not None:
            ya = np.asarray(y)[arows]
            src = np.asarray(source)[arows] if source is not None else np.full(len(arows), "unknown")
            att = src[ya == 1]
            main = max(set(att), key=list(att).count) if len(att) else "benign"
            is_attack = bool(ya.mean() >= 0.5)
            truth.append({"id": alert["id"], "attack_share": float(ya.mean()), "is_attack": is_attack,
                          "source": main if is_attack else "benign",
                          "category": attack_category(main) if is_attack else "none"})
    return alerts, truth


def _fmt(v: float | None) -> str:
    if v is None:
        return "n/a"
    if abs(v) >= 1e6:
        return f"{v:.1e}"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    if abs(v) >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _strength(r: float) -> str:
    r = max(r, 1 / r)
    return ("about the same" if r < 1.25 else "small change" if r < 3 else "clear change" if r < 10
            else "strong change" if r < 100 else "extreme change")


def _change(a: float, b: float | None) -> str:
    if b is None:
        return "no normal history"
    if abs(b) < 1e-3:
        return "was about zero before" if abs(a) > 1e-3 else "about the same"
    r = a / b
    if r <= 0:
        return "changed sign"
    if 0.8 <= r <= 1.25:
        return "about the same"
    times = r if r > 1 else 1 / r
    num = ">10,000" if times > 10_000 else f"{times:,.0f}" if times >= 10 else f"{times:.1f}"
    return f"x{num} {'higher' if r > 1 else 'lower'}, {_strength(r)}"


def evidence_text(alert: dict) -> str:
    """Short, plain text version of an alert for the prompt (no labels inside)."""
    dev = f"device {alert['device']} ({alert['device_name']})"
    if alert["known_device"]:
        dev += ", a device the detector was trained on"
    else:
        dev += f", a NEW device first seen {alert['rows_since_device_first_seen']:,} rows ago"
    lines = [
        f"Alert {alert['id']} on {dev}.",
        f"{alert['alarm_rows']} alarmed rows within {alert['device_rows_in_alert']} rows of this device.",
        f"Anomaly score: peak {alert['peak_ratio']:.1f}x the threshold, average {alert['mean_ratio']:.1f}x.",
    ]
    if alert.get("second_detector_agree") is not None:
        lines.append(f"A second detector also alarmed on {alert['second_detector_agree']:.0%} of these rows.")
    if alert.get("burst_share"):
        lines.append(f"The burst check (a long run of one-packet sockets) alarmed on {alert['burst_share']:.0%} of these rows.")
    if alert.get("closest_attack"):
        c = alert["closest_attack"]
        lines.append(f"If this is an attack, the closest known attack examples are of type {c['type']} "
                     f"({c['share']:.0%} of the rows). This line does not say whether it is an attack.")
    if alert["normal_rows_used"] == 0:
        lines.append("No earlier normal traffic of this device is available for comparison.")
    else:
        lines.append(f"Traffic during the alert vs this device's recent normal traffic (median of "
                     f"{alert['normal_rows_used']} earlier rows):")
    for key, e in alert["evidence"].items():
        lines.append(f"- {e['desc']}: {_fmt(e['alert'])} vs {_fmt(e['normal'])} ({_change(e['alert'], e['normal'])})")
    nc = alert["new_connection_share"]
    normal = f"{nc['normal']:.0%}" if nc["normal"] is not None else "n/a"
    lines.append(f"- rows that look like the first packet of a new connection: {nc['alert']:.0%} vs {normal}")
    lines.append(f"Biggest packet count rise: {_rate_summary(alert)}.")
    return "\n".join(lines)


def _ratio(e: dict) -> float | None:
    a, b = e["alert"], e["normal"]
    if b is None or b <= 1e-3 or a <= 0:
        return None
    return a / b


def _max_rate_rise(alert: dict) -> float:
    ev = alert["evidence"]
    rs = [_ratio(ev[k]) for k in ("host_pkts_100ms", "host_pkts_10s", "conn_pkts_10s")]
    rs = [r for r in rs if r is not None]
    return max(rs) if rs else 1.0


def _rate_summary(alert: dict) -> str:
    r = _max_rate_rise(alert)
    if r < 1.25:
        return "none"
    return f"x{r:,.0f} ({_strength(r)})" if r >= 10 else f"x{r:.1f} ({_strength(r)})"


def retrieval_query(alert: dict) -> str:
    """Describe the alert in the same plain words that the notes use (symptoms, not column names)."""
    ev = alert["evidence"]
    rate = _max_rate_rise(alert)
    size_var = _ratio(ev["conn_size_std"])
    nc = alert["new_connection_share"]
    new_conn_jump = nc["alert"] - (nc["normal"] or 0.0)
    agree = alert.get("second_detector_agree")
    parts = []
    if rate >= 10:
        parts.append("very high packet rate, a flood of many packets in a short time")
        if (_ratio(ev["conn_pkts_10s"]) or 1) >= 10:
            parts.append("many packets on one connection to one target")
    elif rate >= 3:
        parts.append("packet rate clearly higher than normal")
    if size_var is not None and size_var < 0.5:
        parts.append("packet sizes became very regular")
    elif size_var is not None and size_var > 3:
        parts.append("packet sizes vary much more than normal, random content")
    if new_conn_jump >= 0.5:
        parts.append("many rows are the first packet of a new connection, many addresses or ports")
    if not alert["known_device"]:
        parts.append("a new device recently joined the network")
    if alert["peak_ratio"] < 1.5 or alert["alarm_rows"] < 20:
        parts.append("weak or short alarm, score only a little above the threshold")
    if agree is not None and agree < 0.2:
        parts.append("the second detector did not agree")
    if rate < 3 and new_conn_jump < 0.5:
        parts.append("no large change in packet rates")
    return "IoT network alert: " + "; ".join(parts)
