"""Build honest train / calibration / test data and a realistic test stream.

Fixes from the thesis code:
* Fix 3  - attack-bank rows and test attack rows never overlap. N-BaIoT repeats
           identical rows inside files and across devices, so separate row positions
           are not enough: rows are also compared by content. Copies are dropped from
           the bank / train / calibration side, so the test stream itself is unchanged.
* Fix 4  - thresholds are calibrated on a separate benign calibration split.
* Fix 11 - the test stream is mostly normal traffic with short attack episodes,
           and rows inside each file keep their recorded order (no shuffling).
* Fix 12 - real concept drift: the normal model only knows the "train devices";
           benign traffic of "new devices" starts in the middle of the stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import blake2b

import numpy as np

from .data import DataFile, read_rows


@dataclass
class StreamData:
    X_train: np.ndarray          # benign, train devices, first 70% of each file
    X_cal: np.ndarray            # benign, train devices, next 10% of each file
    cal_device: np.ndarray       # device id of every calibration row
    X_bank: np.ndarray           # attacks for the NOMADs attack bank (never in the stream)
    bank_source: np.ndarray      # attack type of every bank row, e.g. "mirai.ack"
    X: np.ndarray                # test stream
    y: np.ndarray                # 0 = benign, 1 = attack (ONLY used for evaluation)
    device: np.ndarray           # device id of every stream row
    source: np.ndarray           # "benign" or e.g. "mirai.ack"
    episode: np.ndarray          # attack episode id, -1 for benign rows
    drift_index: int             # first stream row of the "new devices" phase
    episodes: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "train_rows": len(self.X_train),
            "calibration_rows": len(self.X_cal),
            "attack_bank_rows": len(self.X_bank),
            "stream_rows": len(self.X),
            "stream_attack_rows": int(self.y.sum()),
            "stream_attack_share": round(float(self.y.mean()), 4),
            "attack_episodes": len(self.episodes),
            "drift_index": self.drift_index,
        }


def _split_points(n: int, fracs) -> tuple[int, int]:
    a = int(round(n * fracs[0]))
    b = int(round(n * (fracs[0] + fracs[1])))
    return a, b


def _row_keys(X: np.ndarray) -> list[bytes]:
    """A short hash of the content of every row (equal rows get equal keys)."""
    X = np.ascontiguousarray(X, dtype=np.float32) + 0.0   # + 0.0 turns -0.0 into 0.0
    return [blake2b(row, digest_size=16).digest() for row in X]


def _drop_seen(X: np.ndarray, seen: set[bytes]) -> tuple[np.ndarray, list[bytes], np.ndarray]:
    """Remove the rows whose content is in `seen`. Returns the kept rows, their keys and the mask."""
    keys = _row_keys(X)
    keep = np.array([k not in seen for k in keys], dtype=bool)
    return X[keep], [k for k in keys if k not in seen], keep


def _pick_bank(cands: np.ndarray, order: np.ndarray, size: int, seen: set[bytes]) -> np.ndarray:
    """Positions of the first `size` candidates (in `order`) that are neither in `seen` nor repeated."""
    taken, picked = set(seen), []
    for i in range(0, len(order), 4096):
        part = order[i:i + 4096]
        for j, key in zip(part, _row_keys(cands[part])):
            if key not in taken:
                taken.add(key)
                picked.append(j)
                if len(picked) == size:
                    return np.array(picked, dtype=int)
    return np.array(picked, dtype=int)


def _interleave(blocks: list[tuple[np.ndarray, int]], chunk: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Mix rows of several devices like a shared network.

    Chunks are picked at random, with probability proportional to the rows left,
    so every device is spread over the whole phase. Order inside a device is kept.
    """
    pos = [0] * len(blocks)
    left = np.array([len(b[0]) for b in blocks], dtype=float)
    parts, devs = [], []
    while left.sum() > 0:
        i = rng.choice(len(blocks), p=left / left.sum())
        X, dev = blocks[i]
        take = int(min(chunk, left[i]))
        parts.append(X[pos[i]:pos[i] + take])
        devs.append(np.full(take, dev, dtype=np.int16))
        pos[i] += take
        left[i] -= take
    return np.concatenate(parts), np.concatenate(devs)


def build_stream(files: list[DataFile], cfg, seed: int) -> StreamData:
    rng = np.random.default_rng(seed)
    dcfg, scfg = cfg["data"], cfg["stream"]
    train_devs = set(dcfg["train_devices"])
    new_devs = set(dcfg["new_devices"])
    benign = {f.device: f for f in files if f.kind == "benign"}
    attacks = [f for f in files if f.kind == "attack" and f.device in train_devs | new_devs]

    missing = (train_devs | new_devs) - set(benign)
    if missing:
        raise FileNotFoundError(f"No benign file for device(s): {sorted(missing)}")

    # ---- 1) benign rows of known devices: train / calibration / test, in recorded order
    X_train, X_cal, cal_dev, test_before, test_after = [], [], [], [], []
    for dev in sorted(train_devs):
        X = read_rows(benign[dev].path)
        a, b = _split_points(len(X), dcfg["split"])
        X_train.append(X[:a])
        X_cal.append(X[a:b])
        cal_dev.append(np.full(b - a, dev, dtype=np.int16))
        test = X[b:]
        half = len(test) // 2
        test_before.append((test[:half], dev))   # phase 1: before new devices join
        test_after.append((test[half:], dev))    # phase 2: known devices keep talking

    # ---- 2) benign rows of new devices (one contiguous block per device)
    for dev in sorted(new_devs):
        f = benign[dev]
        n = min(dcfg["max_rows_per_new_device"], f.n_rows)
        start = int(rng.integers(0, f.n_rows - n + 1))
        test_after.append((read_rows(f.path, start, n), dev))

    phase1, dev1 = _interleave(test_before, scfg["chunk_rows"], rng)
    phase2, dev2 = _interleave(test_after, scfg["chunk_rows"], rng)
    benign_X = np.concatenate([phase1, phase2])
    benign_dev = np.concatenate([dev1, dev2])
    drift_benign_pos = len(phase1)

    # ---- 3) attack bank: first part of each attack file of KNOWN devices only
    bank_parts, bank_labels = [], []
    bank_end = {}
    for f in attacks:
        end = int(f.n_rows * dcfg["attack_bank_frac"]) if f.device in train_devs else 0
        bank_end[f.path] = end
        if end > 0:
            bank_parts.append(read_rows(f.path, 0, end))
            bank_labels += [f.label] * len(bank_parts[-1])
    bank_cands = np.concatenate(bank_parts) if bank_parts else np.empty((0, benign_X.shape[1]), np.float32)
    del bank_parts
    bank_size = dcfg["attack_bank_size"]
    bank_order = np.arange(len(bank_cands))
    if len(bank_cands) > bank_size:
        first_pick = rng.choice(len(bank_cands), bank_size, replace=False)
        # the other candidates replace dropped copies; own rng, so the stream stays the same
        others = np.setdiff1d(bank_order, first_pick)
        bank_order = np.concatenate([first_pick, np.random.default_rng([seed, 3]).permutation(others)])

    # ---- 4) plan attack episodes (rows AFTER bank_end only -> no overlap with the bank)
    n_benign = len(benign_X)
    ratio = scfg["attack_ratio"]
    target_attack_rows = int(ratio / (1 - ratio) * n_benign)
    lo, hi = scfg["episode_len"]
    used: dict = {f.path: [] for f in attacks}
    episodes = []
    total, tries = 0, 0
    while total < target_attack_rows and tries < 10_000:
        tries += 1
        pos = int(rng.integers(scfg["warmup_rows"], n_benign))
        phase = 0 if pos < drift_benign_pos else 1
        allowed = train_devs if phase == 0 else (train_devs | new_devs)
        cands = [f for f in attacks if f.device in allowed]
        f = cands[int(rng.integers(len(cands)))]
        length = int(rng.integers(lo, hi + 1))
        first, last = bank_end[f.path], f.n_rows
        if last - first < lo:
            continue
        length = min(length, last - first)
        start = int(rng.integers(first, last - length + 1))
        if any(start < e and s < start + length for s, e in used[f.path]):
            continue  # do not reuse the same attack rows twice
        used[f.path].append((start, start + length))
        episodes.append(dict(pos=pos, path=f.path, device=f.device, source=f.label,
                             start=start, length=length, phase=phase))
        total += length
    episodes.sort(key=lambda e: e["pos"])

    # ---- 5) assemble the stream: insert each episode at its benign position
    nf = benign_X.shape[1]
    X_parts, y_parts, d_parts, s_parts, e_parts = [], [], [], [], []
    cursor = 0
    drift_index = None
    for ep_id, ep in enumerate(episodes):
        if cursor <= drift_benign_pos <= ep["pos"] and drift_index is None:
            drift_index = sum(len(p) for p in X_parts) + (drift_benign_pos - cursor)
        X_parts.append(benign_X[cursor:ep["pos"]])
        n = ep["pos"] - cursor
        y_parts.append(np.zeros(n, np.int8))
        d_parts.append(benign_dev[cursor:ep["pos"]])
        s_parts.append(np.full(n, "benign", dtype=object))
        e_parts.append(np.full(n, -1, np.int32))
        cursor = ep["pos"]

        Xa = read_rows(ep["path"], ep["start"], ep["length"])
        ep["stream_start"] = sum(len(p) for p in X_parts)
        ep["length"] = len(Xa)
        X_parts.append(Xa)
        y_parts.append(np.ones(len(Xa), np.int8))
        d_parts.append(np.full(len(Xa), ep["device"], np.int16))
        s_parts.append(np.full(len(Xa), ep["source"], dtype=object))
        e_parts.append(np.full(len(Xa), ep_id, np.int32))
    if drift_index is None:
        drift_index = sum(len(p) for p in X_parts) + (drift_benign_pos - cursor)
    X_parts.append(benign_X[cursor:])
    rest = n_benign - cursor
    y_parts.append(np.zeros(rest, np.int8))
    d_parts.append(benign_dev[cursor:])
    s_parts.append(np.full(rest, "benign", dtype=object))
    e_parts.append(np.full(rest, -1, np.int32))

    for ep in episodes:
        ep["path"] = str(ep["path"])

    # ---- 6) no copy of a stream row may be used for training, calibration or the attack bank
    X_stream = np.concatenate(X_parts)
    seen = set(_row_keys(X_stream))
    picked = _pick_bank(bank_cands, bank_order, bank_size, seen)
    X_cal_clean, cal_keys, cal_keep = _drop_seen(np.concatenate(X_cal), seen)
    X_train_clean, _, _ = _drop_seen(np.concatenate(X_train), seen | set(cal_keys))

    return StreamData(
        X_train=X_train_clean,
        X_cal=X_cal_clean,
        cal_device=np.concatenate(cal_dev)[cal_keep],
        X_bank=bank_cands[picked].reshape(-1, nf),
        bank_source=np.array(bank_labels, dtype=str)[picked],
        X=X_stream,
        y=np.concatenate(y_parts),
        device=np.concatenate(d_parts),
        source=np.concatenate(s_parts).astype(str),
        episode=np.concatenate(e_parts),
        drift_index=int(drift_index),
        episodes=episodes,
    )
