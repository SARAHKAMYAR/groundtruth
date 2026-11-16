"""Retrieval metrics over span-based ground truth.

Definitions (all computed per query, then macro-averaged):

* A retrieved chunk *covers* a gold passage when it is from the same document
  and contains at least ``min_coverage`` (default 0.5) of the passage's
  characters.
* recall@k     fraction of gold passages covered by the top-k chunks.
* hit@k        1 if any gold passage is covered in the top-k, else 0.
* precision@k  fraction of the top-k chunks that cover at least one gold passage.
* mrr@k        1 / rank of the first chunk covering any gold passage (0 if none in top-k).
* ndcg@k       graded nDCG with novelty: each gold passage earns its grade once,
               at the rank where it is first covered. The ideal ranking places
               one passage per rank in grade order. Clipped to 1.0 because one
               large chunk may legitimately cover several passages at rank 1.
* words@k      total words the top-k chunks put into the generator's context.
               This is the cost side of every chunk-size decision.

Recall is passage-based, not chunk-based. A config cannot score higher by
returning five overlapping chunks that contain the same sentence.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import mean

from .corpus import Chunk
from .dataset import GoldPassage

DEFAULT_KS = (1, 3, 5, 10, 20)


def coverage(chunk: Chunk, gold: GoldPassage) -> float:
    if chunk.doc_id != gold.doc_id:
        return 0.0
    overlap = min(chunk.end, gold.end) - max(chunk.start, gold.start)
    return max(0, overlap) / (gold.end - gold.start)


def score_query(ranked: Sequence[Chunk], gold: Sequence[GoldPassage], ks: Sequence[int] = DEFAULT_KS,
                min_coverage: float = 0.5) -> dict:
    if not gold:
        raise ValueError("score_query needs at least one gold passage (recall is undefined otherwise)")
    covers = [[coverage(c, g) >= min_coverage for g in gold] for c in ranked]
    first_cover = [None] * len(gold)
    for rank, row in enumerate(covers, 1):
        for gi, ok in enumerate(row):
            if ok and first_cover[gi] is None:
                first_cover[gi] = rank
    first_hit = next((r for r, row in enumerate(covers, 1) if any(row)), None)

    ideal = sorted((g.grade for g in gold), reverse=True)
    out: dict = {"first_hit_rank": first_hit}
    for k in ks:
        top = covers[:k]
        covered = [fc is not None and fc <= k for fc in first_cover]
        dcg = sum(g.grade / math.log2(fc + 1) for g, fc in zip(gold, first_cover) if fc is not None and fc <= k)
        idcg = sum(gr / math.log2(i + 2) for i, gr in enumerate(ideal[:k]))
        out[f"recall@{k}"] = sum(covered) / len(gold)
        out[f"hit@{k}"] = float(any(covered))
        out[f"precision@{k}"] = (sum(any(r) for r in top) / k) if k else 0.0
        out[f"mrr@{k}"] = 1.0 / first_hit if first_hit and first_hit <= k else 0.0
        out[f"ndcg@{k}"] = min(1.0, dcg / idcg) if idcg else 0.0
        out[f"words@{k}"] = sum(c.n_words for c in ranked[:k])
    # Which gold passages were never found within the deepest cutoff: the raw material for error analysis.
    kmax = max(ks)
    out["missed"] = [i for i, fc in enumerate(first_cover) if fc is None or fc > kmax]
    return out


def aggregate(rows: Sequence[dict], keys: Sequence[str]) -> dict:
    return {k: mean(r[k] for r in rows) for k in keys} | {"n": len(rows)}


def metric_keys(ks: Sequence[int] = DEFAULT_KS) -> list[str]:
    names = ("recall", "hit", "precision", "mrr", "ndcg", "words")
    return [f"{n}@{k}" for n in names for k in ks]


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    idx = (len(s) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], iters: int = 10_000, seed: int = 0) -> dict:
    """95% CI for mean(b) - mean(a) over the same queries, resampling queries with replacement.

    With 100 queries, a one-point recall difference is often noise. This tells
    you whether a change is distinguishable from it.
    """
    if len(a) != len(b) or not a:
        raise ValueError("paired bootstrap needs two equal-length, non-empty samples")
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    lo, hi = boots[int(0.025 * iters)], boots[int(0.975 * iters) - 1]
    return {"delta": sum(diffs) / n, "ci_low": lo, "ci_high": hi, "significant": lo > 0 or hi < 0,
            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs)}
