"""Retrievers: BM25, dense, hybrid (reciprocal rank fusion), and a cross-encoder reranker.

Every retriever implements ``search(query, k) -> list[(chunk_index, score)]``
over a fixed list of chunks, so the evaluator never needs to know which one it
is talking to.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from .corpus import Chunk

# Keeps statute sections and docket numbers intact: "22-410", "12(b)(6)", "3:15-cv-02218".
_TOKEN = re.compile(r"[a-z0-9]+(?:[-:.][a-z0-9]+)*")
_STOP = frozenset(
    "a an and are as at be been but by for from had has have he her his i if in into is it its may "
    "must no not of on or our shall she should so such that the their them then there these they this "
    "to under was we were what when where which who will with would you your".split()
)

CACHE_DIR = Path(os.environ.get("GROUNDTRUTH_CACHE", ".cache"))


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[tuple[int, float]]: ...


class BM25:
    """Okapi BM25 (k1=1.2, b=0.75), implemented over a sparse inverted index."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75):
        self.name = "bm25"
        self.k1, self.b = k1, b
        toks = [tokenize(c.text) for c in chunks]
        self.n = len(toks)
        self.doc_len = np.array([len(t) for t in toks], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, t in enumerate(toks):
            for term, tf in Counter(t).items():
                self.postings.setdefault(term, []).append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, ()):
                s[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[i])
        return s

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]


class Embedder:
    """Sentence-transformers wrapper with an on-disk cache keyed by model, settings and texts."""

    _models: dict = {}

    def __init__(self, model: str, max_seq_length: int | None = None, query_prefix: str = "",
                 passage_prefix: str = "", batch_size: int = 32):
        self.model_name = model
        self.max_seq_length = max_seq_length
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size

    @property
    def model(self):
        key = (self.model_name, self.max_seq_length)
        if key not in Embedder._models:
            from sentence_transformers import SentenceTransformer

            m = SentenceTransformer(self.model_name, device="cpu")
            if self.max_seq_length:
                m.max_seq_length = self.max_seq_length
            Embedder._models[key] = m
        return Embedder._models[key]

    @property
    def effective_max_seq_length(self) -> int:
        return int(self.model.max_seq_length)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        texts = [self.passage_prefix + t for t in texts]
        h = hashlib.sha256()
        h.update(f"{self.model_name}|{self.max_seq_length}|".encode())
        for t in texts:
            h.update(t.encode())
            h.update(b"\x00")
        path = CACHE_DIR / "embeddings" / f"{h.hexdigest()[:24]}.npy"
        if path.exists():
            return np.load(path)
        vecs = self._encode(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        return vecs

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([self.query_prefix + query])[0]


class Dense:
    def __init__(self, chunks: list[Chunk], embedder: Embedder):
        self.name = f"dense({embedder.model_name})"
        self.embedder = embedder
        self.matrix = embedder.encode_passages([c.text for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.matrix @ self.embedder.encode_query(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in top]


class Hybrid:
    """Reciprocal rank fusion of BM25 and dense rankings: score = sum 1 / (rrf_k + rank).

    RRF needs no score calibration between the two systems, which is why it is
    the default fusion method here rather than a weighted sum of raw scores.
    """

    def __init__(self, sparse: BM25, dense: Dense, rrf_k: int = 60, depth: int = 100):
        self.name = f"hybrid(rrf_k={rrf_k})"
        self.sparse, self.dense, self.rrf_k, self.depth = sparse, dense, rrf_k, depth

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in (self.sparse.search(query, self.depth), self.dense.search(query, self.depth)):
            for rank, (i, _) in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


class Reranked:
    """Retrieve ``candidates`` with a first stage, rescore them with a cross-encoder, return top-k."""

    _models: dict = {}

    def __init__(self, base: Retriever, chunks: list[Chunk], model: str, candidates: int = 50):
        self.name = f"{base.name}+rerank({model.split('/')[-1]})"
        self.base, self.chunks, self.model_name, self.candidates = base, chunks, model, candidates

    @property
    def model(self):
        if self.model_name not in Reranked._models:
            from sentence_transformers import CrossEncoder

            Reranked._models[self.model_name] = CrossEncoder(self.model_name, device="cpu")
        return Reranked._models[self.model_name]

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        cands = self.base.search(query, max(k, self.candidates))
        if not cands:
            return []
        scores = self.model.predict([(query, self.chunks[i].text) for i, _ in cands], show_progress_bar=False)
        order = sorted(zip((i for i, _ in cands), scores), key=lambda kv: (-float(kv[1]), kv[0]))
        return [(i, float(s)) for i, s in order[:k]]
