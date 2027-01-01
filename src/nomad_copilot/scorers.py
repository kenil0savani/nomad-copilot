"""NOMAD and NOMADs nearest-neighbour scores, with FAISS indexes that can grow.

Both scorers return a raw statistic r_t. The detector turns it into the anomaly
evidence D_t = r_t - c, where c is a reference level:

* NOMAD  (thesis Eq. 3.4):  r_t = d * log L_t,                 c = d * log L_K
* NOMADs (thesis Eq. 3.6):  r_t = d * log(Ln / La) + log(N/M), c = 0 at the start

Writing the reference level as an offset c lets the incremental learner update
it for both models (in the thesis code NOMADs had no L_K, so it never adapted).
"""
from __future__ import annotations

import faiss
import numpy as np


def _nlist_for(n: int, mult: float) -> int:
    nlist = int(mult * np.sqrt(max(n, 1)))
    nlist = min(nlist, max(1, n // 39), 4096)  # FAISS wants >= 39 points per cluster
    return max(nlist, 1)


def local_density(D: np.ndarray, gamma: float) -> np.ndarray:
    """L = sum_i (sqrt(D_i))^gamma over the k neighbours (thesis Eq. 3.1).

    FAISS returns squared distances, so sqrt(D)^gamma = D^(gamma/2).
    """
    D = np.maximum(np.nan_to_num(D, nan=0.0, posinf=1e12), 0.0)
    L = np.sum(D ** (gamma / 2.0), axis=1)
    return np.maximum(L, 1e-12)


class GrowingIVFIndex:
    """IVF-Flat index for the normal (nominal) bank. Rows can be added and removed."""

    def __init__(self, d: int, ivf_mult: float, nprobe: int):
        self.d, self.ivf_mult, self.nprobe_cfg = d, ivf_mult, nprobe
        self.index = None
        self.next_id = 0

    def build(self, X: np.ndarray) -> None:
        X = np.ascontiguousarray(X, dtype=np.float32)
        nlist = _nlist_for(len(X), self.ivf_mult)
        quantizer = faiss.IndexFlatL2(self.d)
        self.index = faiss.IndexIVFFlat(quantizer, self.d, nlist, faiss.METRIC_L2)
        self.index.train(X)
        self.index.nprobe = int(min(self.nprobe_cfg, nlist))
        self.add(X)

    def add(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float32)
        ids = np.arange(self.next_id, self.next_id + len(X), dtype=np.int64)
        self.index.add_with_ids(X, ids)
        self.next_id += len(X)
        return ids

    def remove(self, ids: np.ndarray) -> None:
        if len(ids):
            self.index.remove_ids(faiss.IDSelectorBatch(np.asarray(ids, dtype=np.int64)))

    def search(self, X: np.ndarray, k: int) -> np.ndarray:
        D, _ = self.index.search(np.ascontiguousarray(X, dtype=np.float32), k)
        return D

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def clone(self) -> "GrowingIVFIndex":
        new = GrowingIVFIndex(self.d, self.ivf_mult, self.nprobe_cfg)
        new.index = faiss.clone_index(self.index)
        new.index.nprobe = self.index.nprobe
        new.next_id = self.next_id
        return new


class HNSWBank:
    """HNSW index for the attack bank (fast to add new rows, no training needed)."""

    def __init__(self, d: int, m: int, ef_search: int):
        self.d, self.m, self.ef_search = d, m, ef_search
        self.index = faiss.IndexHNSWFlat(d, m)
        self.index.hnsw.efConstruction = max(2 * m, 40)
        self.index.hnsw.efSearch = ef_search

    def add(self, X: np.ndarray) -> None:
        if len(X):
            self.index.add(np.ascontiguousarray(X, dtype=np.float32))

    def search(self, X: np.ndarray, k: int) -> np.ndarray:
        D, _ = self.index.search(np.ascontiguousarray(X, dtype=np.float32), k)
        D[D < 0] = np.nan  # FAISS marks missing neighbours with -1 when the bank is small
        return np.where(np.isnan(D), np.nanmax(D, axis=1, keepdims=True), D)

    def nearest(self, X: np.ndarray) -> np.ndarray:
        """Position of the closest bank row for every row of X."""
        return self.index.search(np.ascontiguousarray(X, dtype=np.float32), 1)[1][:, 0]

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def clone(self) -> "HNSWBank":
        new = HNSWBank(self.d, self.m, self.ef_search)
        new.index = faiss.clone_index(self.index)
        new.index.hnsw.efSearch = self.ef_search
        return new


class NOMADScorer:
    """Single-bank NOMAD (semi-supervised: learns from benign rows only)."""

    name = "NOMAD"

    def __init__(self, k: int, gamma: float, alpha: float, faiss_cfg: dict):
        self.k, self.gamma, self.alpha = k, gamma, alpha
        self.faiss_cfg = faiss_cfg
        self.nominal: GrowingIVFIndex | None = None
        self.d = None
        self.L_K0 = None
        self.c0 = None

    def fit(self, X_train: np.ndarray) -> "NOMADScorer":
        self.d = X_train.shape[1]
        self.nominal = GrowingIVFIndex(self.d, self.faiss_cfg["ivf_mult"], self.faiss_cfg["nprobe"])
        self.nominal.build(X_train)
        # leave-one-out: the nearest neighbour of a training row is itself, so skip column 0
        D = self.nominal.search(X_train, self.k + 1)[:, 1:]
        L = np.sort(local_density(D, self.gamma))
        self.L_K0 = float(L[int(np.floor(len(L) * (1 - self.alpha)))])  # thesis Eq. 3.2
        self.c0 = self.d * np.log(self.L_K0)
        return self

    def raw(self, X: np.ndarray) -> np.ndarray:
        L = local_density(self.nominal.search(X, self.k), self.gamma)
        return self.d * np.log(L)

    def add_nominal(self, X: np.ndarray) -> np.ndarray:
        return self.nominal.add(X)

    def remove_nominal(self, ids: np.ndarray) -> None:
        self.nominal.remove(ids)

    def clone(self) -> "NOMADScorer":
        new = NOMADScorer(self.k, self.gamma, self.alpha, self.faiss_cfg)
        new.nominal, new.d, new.L_K0, new.c0 = self.nominal.clone(), self.d, self.L_K0, self.c0
        return new


class NOMADsScorer:
    """Dual-bank NOMADs. Uses labelled attack rows in its attack bank, so it is
    semi-supervised (not self-supervised). The bank rows never appear in the test stream."""

    name = "NOMADs"

    def __init__(self, k: int, gamma: float, faiss_cfg: dict):
        self.k, self.gamma = k, gamma
        self.faiss_cfg = faiss_cfg
        self.nominal: GrowingIVFIndex | None = None
        self.bank: HNSWBank | None = None
        self.d = None
        self.c0 = 0.0

    def fit(self, X_train: np.ndarray, X_bank: np.ndarray) -> "NOMADsScorer":
        if len(X_bank) == 0:
            raise ValueError("NOMADs needs a non-empty attack bank")
        self.d = X_train.shape[1]
        self.nominal = GrowingIVFIndex(self.d, self.faiss_cfg["ivf_mult"], self.faiss_cfg["nprobe"])
        self.nominal.build(X_train)
        self.bank = HNSWBank(self.d, self.faiss_cfg["hnsw_m"], self.faiss_cfg["hnsw_ef_search"])
        self.bank.add(X_bank)
        return self

    def raw(self, X: np.ndarray) -> np.ndarray:
        Ln = local_density(self.nominal.search(X, self.k), self.gamma)
        La = local_density(self.bank.search(X, min(self.k, self.bank.ntotal)), self.gamma)
        N, M = self.nominal.ntotal, max(self.bank.ntotal, 1)
        return self.d * (np.log(Ln) - np.log(La)) + np.log(N / M)

    def add_nominal(self, X: np.ndarray) -> np.ndarray:
        return self.nominal.add(X)

    def remove_nominal(self, ids: np.ndarray) -> None:
        self.nominal.remove(ids)

    def add_bank(self, X: np.ndarray) -> None:
        self.bank.add(X)

    def clone(self) -> "NOMADsScorer":
        new = NOMADsScorer(self.k, self.gamma, self.faiss_cfg)
        new.nominal, new.bank, new.d, new.c0 = self.nominal.clone(), self.bank.clone(), self.d, self.c0
        return new
