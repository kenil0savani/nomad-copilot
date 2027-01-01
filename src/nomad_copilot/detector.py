"""Online (streaming) detectors: single NOMAD / NOMADs and the NOMADo fusion.

The detectors only ever see the feature rows X, the device id of every row and the result of
the burst check. They never receive test labels.

Every device has its own smoothed score and alarm state, so an attack on one device cannot
raise an alarm on the next row of another device. What is learned (threshold, reference level,
normal index) is shared by all devices.

Fixes from the thesis code:
* Fix 1  - pseudo-labels: the model itself decides which rows are safe to learn
           from (no alarm now, no alarm in the last N rows, score below threshold).
* Fix 2  - no label-based "benign guard" in the fusion.
* Fix 5  - the reference level (L_K for NOMAD) really changes.
* Fix 6  - one online loop: score a batch, decide row by row, learn, then score
           the next batch with the updated model.
* Fix 7  - no automatic gamma tuning (gamma is fixed).
* Fix 8  - the sliding window buffer adds rows to the FAISS normal index and
           removes the oldest added rows.
* Fix 9  - the threshold changes only when ADWIN reports drift, and ADWIN only
           watches scores of safe (normal-looking) rows, so long attacks cannot
           pull the threshold up.
* Fix 10 - every run starts from a fresh copy of the fitted scorer.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .adwin import ADWIN


@dataclass(frozen=True)
class Adaptation:
    """Which adaptive parts are switched on (used for the ablation study)."""
    threshold: bool = False     # ADWIN drift detection -> threshold update
    incremental: bool = False   # online update of the reference level (L_K)
    buffer: bool = False        # sliding window buffer -> FAISS normal index
    bank_growth: bool = False   # NOMADo only: confident alarms go into the attack bank
    cross_teach: bool = False   # NOMADo only: NOMAD learns rows that NOMADs is sure are not attacks

    @property
    def any(self) -> bool:
        return self.threshold or self.incremental or self.buffer or self.bank_growth


def ewma_scores(dt: np.ndarray, beta: float, cap: float = np.inf) -> np.ndarray:
    """s_t = beta * s_(t-1) + (1 - beta) * min(max(D_t, 0), cap)."""
    s = np.empty(len(dt), dtype=np.float64)
    acc = 0.0
    for i, v in enumerate(dt):
        v = 0.0 if v < 0.0 else (cap if v > cap else v)
        acc = beta * acc + (1.0 - beta) * v
        s[i] = acc
    return s


def hysteresis_alarms(s: np.ndarray, h: float, down: float, min_len: int) -> np.ndarray:
    """Alarm segments: start when s >= h, end when s <= down * h (after min_len rows)."""
    alarms = np.zeros(len(s), dtype=bool)
    on, run = False, 0
    for i, v in enumerate(s):
        if not on:
            if v >= h:
                on, run = True, 1
                alarms[i] = True
        else:
            alarms[i] = True
            run += 1
            if v <= down * h and run >= min_len:
                on, run = False, 0
    return alarms


@dataclass
class DeviceState:
    """Smoothed score and alarm state of one device."""
    s: float = 0.0
    on: bool = False
    run_len: int = 0
    since_alarm: int = 10**9


class StreamingDetector:
    """One NOMAD-type detector that scores and (optionally) adapts while streaming."""

    def __init__(self, scorer, calib: dict, dcfg: dict, adapt: Adaptation):
        self.scorer = scorer
        self.cfg = dcfg
        self.adapt = adapt
        self.d = scorer.d

        # reference level (c = d * log L_K for NOMAD). Incremental learning keeps the
        # share of safe rows above c equal to the share seen on the calibration rows.
        self.c0 = float(scorer.c0)
        self.c = self.c0
        self.alpha_safe = calib["alpha_safe"]
        self.incremental_active = adapt.incremental and self.alpha_safe >= dcfg["min_alpha_safe"]
        self.r_teach = calib["r_teach"]

        # threshold state
        self.h0 = calib["h"]
        self.cap = dcfg["evidence_cap"] * self.h0   # bounded evidence per row
        self.h = self.h0
        self.h_target = self.h0
        self.s_ref = calib["s_ref"]          # mean EWMA score of safe calibration rows
        self.adwin = ADWIN(dcfg["adwin_delta"], dcfg["adwin_min_window"], dcfg["adwin_max_window"])

        # streaming state
        self.states: dict[int, DeviceState] = {}
        self.n_safe = 0
        self.n_learned = 0

        # sliding window buffer state
        self.pending: list[np.ndarray] = []
        self.added_ids: deque = deque()
        self.n_added = 0
        self.n_buffer_updates = 0
        self.n_drifts = 0

    # ---------------------------------------------------------------- one row
    def state(self, dev: int = 0) -> DeviceState:
        return self.states.setdefault(dev, DeviceState())

    def step(self, r: float, dev: int = 0) -> tuple[float, float, bool]:
        """Score one row (raw statistic r). Returns (smoothed score, threshold, own alarm)."""
        cfg, st = self.cfg, self.state(dev)
        dt = r - self.c
        dt = 0.0 if dt < 0.0 else (self.cap if dt > self.cap else dt)
        beta = cfg["ewma_beta"]
        st.s = beta * st.s + (1.0 - beta) * dt

        if self.adapt.threshold:
            self.h += cfg["thr_step"] * (self.h_target - self.h)

        if not st.on:
            if st.s >= self.h:
                st.on, st.run_len = True, 1
            alarm = st.on
        else:
            alarm = True
            st.run_len += 1
            if st.s <= cfg["hyst_down"] * self.h and st.run_len >= cfg["hyst_min_len"]:
                st.on, st.run_len = False, 0
        return st.s, self.h, alarm

    def learn(self, x: np.ndarray, r: float, final_alarm: bool, teacher_ok: bool = False, dev: int = 0) -> bool:
        """Update the model from one row, using only the model's own decision.

        teacher_ok (NOMADo "cross-teaching" only): the attack-aware NOMADs is very sure
        this row does not look like an attack, so NOMAD may learn it as new normal
        traffic even while it still raises an alarm. This is how unknown-but-harmless
        traffic (for example a new device) can become "normal" without any labels.
        """
        cfg, st = self.cfg, self.state(dev)
        if teacher_ok and (self.adapt.incremental or self.adapt.buffer):
            st.since_alarm = 0 if final_alarm else st.since_alarm + 1
            self._learn_reference_and_buffer(x, r)
            return True
        if final_alarm:
            st.since_alarm = 0
            return False
        st.since_alarm += 1
        safe = st.since_alarm > cfg["safe_cooldown"] and st.s < cfg["safe_ratio"] * self.h
        if not safe or not self.adapt.any:
            return safe
        self.n_safe += 1

        if self.adapt.threshold and self.n_safe % cfg["adwin_every"] == 0:
            if self.adwin.add(st.s):
                self.n_drifts += 1
                eps = 0.1 * self.h0
                ratio = (self.adwin.mean + eps) / (self.s_ref + eps)
                lo, hi = cfg["thr_bounds"]
                self.h_target = float(np.clip(self.h0 * ratio, lo * self.h0, hi * self.h0))

        self._learn_reference_and_buffer(x, r)
        return safe

    def _learn_reference_and_buffer(self, x: np.ndarray, r: float) -> None:
        cfg = self.cfg
        self.n_learned += 1
        if self.incremental_active:
            # online quantile tracking (thesis Eq. 3.11 idea, made stable): if more safe
            # rows than expected lie above L_K, L_K goes up; if fewer, it goes down.
            # This corrects itself, unlike tracking the mean (which ran away to the bound).
            step = cfg["lk_eta"] * self.d * ((1.0 if r > self.c else 0.0) - self.alpha_safe)
            lo, hi = cfg["lk_bounds"]
            self.c = float(np.clip(self.c + step, self.c0 + self.d * np.log(lo),
                                   self.c0 + self.d * np.log(hi)))
        if self.adapt.buffer and self.n_learned % cfg["buffer_every"] == 0:
            self.pending.append(x)

    def end_batch(self) -> None:
        """Called between batches: push the buffer into the FAISS normal index."""
        cfg = self.cfg
        if not self.adapt.buffer or len(self.pending) < cfg["buffer_update_size"]:
            return
        ids = self.scorer.add_nominal(np.stack(self.pending))
        self.pending = []
        self.added_ids.append(ids)
        self.n_added += len(ids)
        self.n_buffer_updates += 1
        while self.n_added > cfg["buffer_max"] and self.added_ids:
            old = self.added_ids.popleft()
            self.scorer.remove_nominal(old)
            self.n_added -= len(old)

    # ---------------------------------------------------------------- full stream
    def run(self, X: np.ndarray, device: np.ndarray | None = None, burst: dict | None = None) -> dict:
        n = len(X)
        dev = np.zeros(n, dtype=int) if device is None else np.asarray(device).astype(int)
        out = {k: np.empty(n, dtype=np.float32) for k in ("score", "threshold", "ref")}
        out["alarm"] = np.zeros(n, dtype=bool)
        bs = self.cfg["batch_size"]
        for start in range(0, n, bs):
            Xb = X[start:start + bs]
            r = self.scorer.raw(Xb)  # scored with the CURRENT model
            for j in range(len(Xb)):
                i = start + j
                s, h, a = self.step(float(r[j]), dev[i])
                if burst is not None:
                    a = a or bool(burst["alarm"][i])   # rows of a burst are never learned as normal
                self.learn(Xb[j], float(r[j]), a, dev=dev[i])
                out["score"][i], out["threshold"][i], out["ref"][i], out["alarm"][i] = s, h, self.c, a
            self.end_batch()
        out["margin"] = _with_burst((out["score"] - out["threshold"]) / np.maximum(out["threshold"], 1e-12), burst)
        return out

    def stats(self) -> dict:
        st = {
            "incremental_active": bool(self.incremental_active),
            "drifts_detected": self.n_drifts,
            "buffer_updates": self.n_buffer_updates,
            "final_threshold_ratio": round(self.h / self.h0, 4),
            "reference_shift": round(self.c - self.c0, 4),
        }
        if self.scorer.name == "NOMAD":
            st["L_K_change_pct"] = round(100 * (np.exp((self.c - self.c0) / self.d) - 1), 3)
        return st


def _with_burst(margin: np.ndarray, burst: dict | None) -> np.ndarray:
    """On rows where the burst check alarms, use the larger of the two margins."""
    return margin if burst is None else np.where(burst["alarm"], np.maximum(margin, burst["margin"]), margin)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


class FusionDetector:
    """NOMADo: online fusion of an adaptive NOMAD and an adaptive NOMADs (thesis Alg. 2).

    Margins are relative to each detector's own threshold: m = (s - h) / h.
    Final alarm = consensus OR supported NOMADs alarm OR fused-margin alarm (OR burst check).
    No labels are used anywhere.
    """

    def __init__(self, det1: StreamingDetector, det2: StreamingDetector, ncfg: dict, seed: int):
        self.det1, self.det2 = det1, det2
        self.cfg = ncfg
        self.rng = np.random.default_rng(seed)
        self.recent_m2: deque = deque(maxlen=2000)
        self.bank_added = 0
        self.taught = 0

    def run(self, X: np.ndarray, device: np.ndarray | None = None, burst: dict | None = None) -> dict:
        n = len(X)
        dev = np.zeros(n, dtype=int) if device is None else np.asarray(device).astype(int)
        d1, d2, cfg, dcfg = self.det1, self.det2, self.cfg, self.det1.cfg
        out = {k: np.empty(n, dtype=np.float32) for k in ("score", "threshold", "s1", "h1", "s2", "h2")}
        out["alarm"] = np.zeros(n, dtype=bool)
        down = -(1.0 - dcfg["hyst_down"])  # fused margin must fall below this to end an alarm
        bs = dcfg["batch_size"]
        grow = d2.adapt.bank_growth
        teach = d2.adapt.cross_teach
        states: dict[int, DeviceState] = {}   # fused alarm; since_alarm = rows since NOMADs' own last alarm
        for start in range(0, n, bs):
            Xb = X[start:start + bs]
            r1, r2 = d1.scorer.raw(Xb), d2.scorer.raw(Xb)
            new_bank = []
            for j in range(len(Xb)):
                i = start + j
                st = states.setdefault(dev[i], DeviceState())
                s1, h1, a1 = d1.step(float(r1[j]), dev[i])
                s2, h2, a2 = d2.step(float(r2[j]), dev[i])
                m1 = (s1 - h1) / max(h1, 1e-12)
                m2 = (s2 - h2) / max(h2, 1e-12)
                w2 = float(np.clip(cfg["w2"] - 0.10 + 0.25 * _sigmoid(m2 - m1), 0.60, 0.90))
                mf = (1.0 - w2) * m1 + w2 * m2

                if not st.on:
                    if mf >= 0.0:
                        st.on, st.run_len = True, 1
                    af = st.on
                else:
                    af = True
                    st.run_len += 1
                    if mf <= down and st.run_len >= dcfg["hyst_min_len"]:
                        st.on, st.run_len = False, 0

                consensus = a1 and a2
                supported = a2 and m1 > -cfg["support_q"]
                in_burst = burst is not None and bool(burst["alarm"][i])
                final = consensus or supported or af or in_burst

                st.since_alarm = 0 if a2 or in_burst else st.since_alarm + 1
                teacher_ok = (teach and not a2 and not in_burst and st.since_alarm > dcfg["safe_cooldown"]
                              and float(r2[j]) <= d2.r_teach)
                self.taught += int(teacher_ok)
                d1.learn(Xb[j], float(r1[j]), final, teacher_ok=teacher_ok, dev=dev[i])
                d2.learn(Xb[j], float(r2[j]), final, dev=dev[i])

                if final and consensus:
                    self.recent_m2.append(m2)
                    if grow and len(self.recent_m2) >= 50 \
                            and m2 >= np.quantile(self.recent_m2, cfg["bank_update_quantile"]) \
                            and self.rng.random() < cfg["bank_update_rate"]:
                        new_bank.append(Xb[j])

                out["score"][i], out["threshold"][i] = mf, 0.0
                out["s1"][i], out["h1"][i], out["s2"][i], out["h2"][i] = s1, h1, s2, h2
                out["alarm"][i] = final
            d1.end_batch()
            d2.end_batch()
            if new_bank:
                d2.scorer.add_bank(np.stack(new_bank))
                self.bank_added += len(new_bank)
        out["margin"] = _with_burst(out["score"], burst)
        return out

    def stats(self) -> dict:
        st = {f"NOMAD_{k}": v for k, v in self.det1.stats().items()}
        st.update({f"NOMADs_{k}": v for k, v in self.det2.stats().items()})
        st["bank_rows_added"] = self.bank_added
        st["rows_cross_taught"] = self.taught
        return st
