"""Find and read the original N-BaIoT CSV files.

Expected file names (Kaggle / UCI CSV version of N-BaIoT):
    1.benign.csv, 1.gafgyt.combo.csv, 1.mirai.ack.csv, ..., 9.mirai.udpplain.csv
Rows inside each file are kept in recorded order. We never shuffle them, because
the order matters for a streaming test.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FILE_RE = re.compile(r"^(\d+)\.(benign|gafgyt|mirai)(?:\.([a-z]+))?\.csv$", re.IGNORECASE)
COUNT_CACHE = ".row_counts.json"


def _nbaiot_columns() -> list[str]:
    """The 115 N-BaIoT column names, in file order.

    Decay windows L5, L3, L1, L0.1, L0.01 are roughly 100 ms, 500 ms, 1.5 s, 10 s and 1 min.
    MI_dir = traffic sent by the device (MAC+IP), H = by its IP, HH = one source-to-destination
    connection, HH_jit = time gaps on that connection, HpHp = one socket (IP and port pair).
    """
    windows = ["L5", "L3", "L1", "L0.1", "L0.01"]
    three = ["weight", "mean", "variance"]
    seven = ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"]
    cols = []
    for prefix, stats in (("MI_dir", three), ("H", three), ("HH", seven), ("HH_jit", three), ("HpHp", seven)):
        for w in windows:
            cols += [f"{prefix}_{w}_{s}" for s in stats]
    return cols


NBAIOT_COLUMNS = _nbaiot_columns()


@dataclass(frozen=True)
class DataFile:
    path: Path
    device: int
    kind: str           # "benign" or "attack"
    family: str | None  # "gafgyt" / "mirai" for attacks
    attack: str | None  # e.g. "combo", "ack"
    n_rows: int

    @property
    def label(self) -> str:
        return "benign" if self.kind == "benign" else f"{self.family}.{self.attack}"


def count_rows(path: Path) -> int:
    """Number of data rows (lines minus the header)."""
    n = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            n += block.count(b"\n")
    # a last line without "\n" still counts as a row
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                n += 1
    return max(n - 1, 0)


# Device numbers used by N-BaIoT (and by the "1.benign.csv" style file names)
UCI_DEVICES = [
    "Danmini_Doorbell", "Ecobee_Thermostat", "Ennio_Doorbell", "Philips_B120N10_Baby_Monitor",
    "Provision_PT_737E_Security_Camera", "Provision_PT_838_Security_Camera",
    "Samsung_SNH_1011_N_Webcam", "SimpleHome_XCS7_1002_WHT_Security_Camera",
    "SimpleHome_XCS7_1003_WHT_Security_Camera",
]


def _flat_candidates(data_dir: Path):
    """Layout A: 1.benign.csv, 1.gafgyt.combo.csv, ... in one folder."""
    for p in sorted(data_dir.iterdir()):
        m = FILE_RE.match(p.name)
        if m:
            yield p, int(m.group(1)), m.group(2).lower(), m.group(3)


def _uci_candidates(data_dir: Path):
    """Layout B (official UCI download): one folder per device with benign_traffic.csv,
    and the extracted gafgyt_attacks/ and mirai_attacks/ folders (combo.csv, ack.csv, ...)."""
    folders = {p.name.lower(): p for p in data_dir.iterdir() if p.is_dir()}
    for dev_id, name in enumerate(UCI_DEVICES, start=1):
        folder = folders.get(name.lower())
        if folder is None:
            continue
        benign = folder / "benign_traffic.csv"
        if benign.exists():
            yield benign, dev_id, "benign", None
        for family in ("gafgyt", "mirai"):
            for sub in sorted(folder.glob(f"{family}*")):
                if sub.is_dir():
                    for csv in sorted(sub.rglob("*.csv")):
                        yield csv, dev_id, family, csv.stem.lower()


def discover_files(data_dir: str | Path) -> list[DataFile]:
    """List all N-BaIoT CSV files and their row counts (counts are cached).

    Works with both layouts: flat files (1.benign.csv, ...) or the UCI device folders.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data folder not found: {data_dir}. See data/README.md for the download steps."
        )
    cache_path = data_dir / COUNT_CACHE
    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except json.JSONDecodeError:
            cache = {}

    candidates = list(_flat_candidates(data_dir)) or list(_uci_candidates(data_dir))
    files: list[DataFile] = []
    changed = False
    for p, device, family, attack in candidates:
        stat = p.stat()
        key = f"{p.relative_to(data_dir).as_posix()}|{stat.st_size}|{int(stat.st_mtime)}"
        if key not in cache:
            cache[key] = count_rows(p)
            changed = True
        kind = "benign" if family == "benign" else "attack"
        files.append(
            DataFile(
                path=p,
                device=device,
                kind=kind,
                family=None if kind == "benign" else family,
                attack=None if kind == "benign" else (attack or "unknown").lower(),
                n_rows=int(cache[key]),
            )
        )
    if changed:
        try:
            cache_path.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass  # read-only folder: counting again next time is fine
    if not files:
        raise FileNotFoundError(f"No N-BaIoT CSV files found in {data_dir}")
    return files


def read_header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def read_rows(path: Path, start: int = 0, n: int | None = None) -> np.ndarray:
    """Read rows [start, start + n) of one CSV file as float32 (header is skipped)."""
    names = read_header(path)
    df = pd.read_csv(
        path,
        header=None,
        names=names,
        skiprows=start + 1,  # +1 for the header line
        nrows=n,
        dtype=np.float64,
    )
    return df.to_numpy(dtype=np.float32)


def check_same_columns(files: list[DataFile]) -> list[str]:
    """All files must have the same 115 feature columns."""
    header = read_header(files[0].path)
    for f in files[1:]:
        if read_header(f.path) != header:
            raise ValueError(f"Columns of {f.path.name} differ from {files[0].path.name}")
    return header
