"""Pipeline configuration: one YAML file per retrieval configuration under test."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .corpus import Chunk, Document, chunk_corpus
from .retrievers import BM25, Dense, Embedder, Hybrid, Reranked, Retriever


@dataclass
class EmbedderConfig:
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_seq_length: int | None = None
    query_prefix: str = ""
    passage_prefix: str = ""


@dataclass
class RerankerConfig:
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidates: int = 50


@dataclass
class Config:
    name: str
    description: str = ""
    chunk_size: int = 256
    chunk_overlap: int = 1
    # Prefix chunks with "title | court | docket | date": False, "all" (every index), or "bm25"
    # (lexical index only; dense vectors stay clean). True is accepted as an alias for "all".
    contextual_headers: bool | str = False
    retriever: str = "dense"  # dense | bm25 | hybrid
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    rrf_k: int = 60
    fusion_depth: int = 100
    reranker: RerankerConfig | None = None
    ks: tuple[int, ...] = (1, 3, 5, 10, 20)
    min_coverage: float = 0.5

    @classmethod
    def load(cls, path: Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown config keys {sorted(unknown)}")
        if raw.get("retriever", "dense") not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"{path}: retriever must be dense, bm25 or hybrid")
        ch = raw.get("contextual_headers", False)
        if ch is True:
            raw["contextual_headers"] = "all"
        elif ch not in (False, "all", "bm25"):
            raise ValueError(f"{path}: contextual_headers must be false, 'all' or 'bm25'")
        emb = EmbedderConfig(**(raw.pop("embedder", None) or {}))
        rr = raw.pop("reranker", None)
        ks = tuple(raw.pop("ks", (1, 3, 5, 10, 20)))
        if 10 not in ks:
            raise ValueError(f"{path}: ks must include 10 (the CI gate metric is recall@10)")
        return cls(**raw, embedder=emb, reranker=RerankerConfig(**rr) if rr else None, ks=ks)

    def to_dict(self) -> dict:
        return asdict(self)


def build(cfg: Config, docs: dict[str, Document]) -> tuple[list[Chunk], Retriever, dict]:
    hdr = cfg.contextual_headers
    chunks = chunk_corpus(docs, cfg.chunk_size, cfg.chunk_overlap, hdr == "all")
    # Lexical index may see headed chunks while dense vectors and the generator see plain ones.
    # Same order, same ids and spans, so indices line up.
    lexical = chunk_corpus(docs, cfg.chunk_size, cfg.chunk_overlap, True) if hdr == "bm25" else chunks
    info: dict = {"n_chunks": len(chunks)}
    embedder = None
    if cfg.retriever in ("dense", "hybrid"):
        e = cfg.embedder
        embedder = Embedder(e.model, e.max_seq_length, e.query_prefix, e.passage_prefix)
    if cfg.retriever == "bm25":
        retriever: Retriever = BM25(lexical)
    elif cfg.retriever == "dense":
        retriever = Dense(chunks, embedder)
    else:
        retriever = Hybrid(BM25(lexical), Dense(chunks, embedder), cfg.rrf_k, cfg.fusion_depth)
    if embedder is not None:
        # Surface silent truncation: chunks longer than the encoder's window are only partly embedded.
        limit = embedder.effective_max_seq_length
        tok = embedder.model.tokenizer
        lens = [len(tok(c.text, add_special_tokens=True)["input_ids"]) for c in chunks]
        info["embedder_max_seq_length"] = limit
        info["chunks_truncated_by_embedder"] = sum(n > limit for n in lens)
        info["pct_chunks_truncated"] = round(100 * info["chunks_truncated_by_embedder"] / len(chunks), 1)
    if cfg.reranker:
        retriever = Reranked(retriever, chunks, cfg.reranker.model, cfg.reranker.candidates)
    info["retriever"] = retriever.name
    return chunks, retriever, info
