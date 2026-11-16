"""Run one retrieval configuration over the golden set and write a self-describing result file."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import Config, build
from .corpus import corpus_fingerprint, load_corpus
from .dataset import fingerprint, load_golden, load_reviews, review_summary
from .metrics import aggregate, metric_keys, percentile, score_query

TRACE_DEPTH = 20  # retrieved chunks stored per query, for error analysis


def _git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


def run_eval(cfg: Config, corpus_dir: Path, golden_path: Path, reviews_path: Path | None = None,
             log=print) -> dict:
    docs = load_corpus(corpus_dir)
    queries = load_golden(golden_path, docs)
    if not queries:
        raise ValueError(f"{golden_path}: no queries to evaluate")
    fp = fingerprint(golden_path)

    t0 = time.perf_counter()
    chunks, retriever, info = build(cfg, docs)
    info["index_build_s"] = round(time.perf_counter() - t0, 2)
    log(f"[{cfg.name}] {info['retriever']} | {len(docs)} docs -> {info['n_chunks']} chunks "
        f"| built in {info['index_build_s']}s")
    if info.get("chunks_truncated_by_embedder"):
        log(f"[{cfg.name}] WARNING: {info['chunks_truncated_by_embedder']} chunks "
            f"({info['pct_chunks_truncated']}%) exceed the embedder window of "
            f"{info['embedder_max_seq_length']} tokens and are silently truncated")

    retriever.search(queries[0].query, 1)  # warm-up so model loading is not billed to query 1
    depth = max(max(cfg.ks), TRACE_DEPTH)
    rows, latencies = [], []
    for q in queries:
        t = time.perf_counter()
        hits = retriever.search(q.query, depth)
        latencies.append((time.perf_counter() - t) * 1000)
        ranked = [chunks[i] for i, _ in hits]
        m = score_query(ranked, q.passages, cfg.ks, cfg.min_coverage)
        rows.append({
            "qid": q.qid,
            "category": q.category,
            "query": q.query,
            "metrics": {k: v for k, v in m.items() if k not in ("missed", "first_hit_rank")},
            "first_hit_rank": m["first_hit_rank"],
            "missed_passages": [{"doc_id": q.passages[i].doc_id, "grade": q.passages[i].grade,
                                 "quote": q.passages[i].quote} for i in m["missed"]],
            "retrieved": [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "score": round(s, 5)}
                          for c, (_, s) in zip(ranked[:TRACE_DEPTH], hits)],
            "latency_ms": round(latencies[-1], 2),
        })

    keys = metric_keys(cfg.ks)
    overall = aggregate([r["metrics"] for r in rows], keys)
    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        by_cat[cat] = aggregate([r["metrics"] for r in rows if r["category"] == cat], keys)

    reviews = review_summary(queries, load_reviews(reviews_path), fp) if reviews_path else None
    result = {
        "schema": "groundtruth.run/v1",
        "config": cfg.to_dict(),
        "meta": {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "groundtruth_version": __version__,
            "git_sha": _git_sha(),
            "python": platform.python_version(),
            "dataset": str(golden_path),
            "dataset_fingerprint": fp,
            "corpus_fingerprint": corpus_fingerprint(corpus_dir),
            "n_queries": len(queries),
            "n_documents": len(docs),
            "review_status": reviews,
            **info,
        },
        "overall": overall,
        "by_category": by_cat,
        "latency_ms": {"p50": round(percentile(latencies, 50), 2), "p95": round(percentile(latencies, 95), 2)},
        "queries": rows,
    }
    log(f"[{cfg.name}] recall@10={overall['recall@10']:.3f}  mrr@10={overall['mrr@10']:.3f}  "
        f"ndcg@10={overall['ndcg@10']:.3f}  words@10={overall['words@10']:.0f}  "
        f"p95={result['latency_ms']['p95']}ms")
    return result


def save(result: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "groundtruth.run/v1":
        raise ValueError(f"{path} is not a groundtruth run file")
    return data
