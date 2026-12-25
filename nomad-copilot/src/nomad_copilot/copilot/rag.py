"""Retrieval over the knowledge notes (RAG): split notes, embed them, search with FAISS."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np


@dataclass
class Note:
    id: str        # e.g. "false_alarms#new-devices-and-concept-drift"
    title: str
    text: str


def load_notes(folder: str | Path, skip: tuple = ()) -> list[Note]:
    """Every '## ' section of every .md file (except README.md and `skip`) is one note."""
    notes = []
    for path in sorted(Path(folder).glob("*.md")):
        if path.name.lower() == "readme.md" or path.stem in skip:
            continue
        for block in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = block.partition("\n")
            text = " ".join(body.split())
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
            notes.append(Note(f"{path.stem}#{slug}", title.strip(), text))
    if not notes:
        raise FileNotFoundError(f"No notes found in {folder}")
    return notes


class TfidfEmbedder:
    """Offline embedder (no Ollama needed), used for tests and as a fallback."""

    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)

    def embed_documents(self, texts):
        return self.vec.fit_transform(texts).toarray().astype(np.float32)

    def embed_query(self, text):
        return self.vec.transform([text]).toarray()[0].astype(np.float32)


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.atleast_2d(v).astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class KnowledgeBase:
    def __init__(self, notes: list[Note], embedder, cache_dir: str | Path | None = None):
        self.notes, self.embedder = notes, embedder
        docs = [f"{n.title}. {n.text}" for n in notes]
        vecs = self._load_or_embed(docs, cache_dir)
        self.index = faiss.IndexFlatIP(vecs.shape[1])   # cosine similarity on normalized vectors
        self.index.add(_normalize(vecs))

    def _load_or_embed(self, docs, cache_dir):
        if cache_dir is None or isinstance(self.embedder, TfidfEmbedder):   # tf-idf must be fitted each time
            return self.embedder.embed_documents(docs)
        key = hashlib.sha1(json.dumps([self.embedder.name, docs]).encode("utf-8")).hexdigest()[:12]
        path = Path(cache_dir) / f"kb_embeddings_{key}.npy"
        if path.exists():
            return np.load(path)
        vecs = self.embedder.embed_documents(docs)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        return vecs

    def search(self, query: str, k: int = 3) -> list[tuple[Note, float]]:
        q = _normalize(self.embedder.embed_query(query))
        scores, idx = self.index.search(q, min(k, len(self.notes)))
        return [(self.notes[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
