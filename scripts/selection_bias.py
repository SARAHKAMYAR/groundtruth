"""How optimistic is "best of N configs" on a 100-query set?

All candidate configurations were compared, and the winner chosen, on the same 100 queries, so the
winner's score is biased upward (winner's curse). This simulates honest model selection: split the
queries 50/50 at random, pick the best config on one half by recall@10, and score that choice on the
untouched half. Repeated over many splits, the gap between the selected config's dev score and its
held-out score estimates the optimism in the headline number.

    python scripts/selection_bias.py            # uses runs/<name>.json for the candidate configs
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
# Candidates a team could have shipped. Excludes bad_change (a planted regression) and
# hybrid_bge_ctxlex (identical to production).
CANDIDATES = ["baseline", "chunk_128", "chunk_512", "bm25", "hybrid", "dense_rerank", "hybrid_rerank",
              "dense_bge", "hybrid_bge", "hybrid_bge_128", "hybrid_bge_rerank", "bm25_rerank", "bm25_ctx",
              "hybrid_bge_ctx", "dense_bge_ctx", "production"]


def main(iters: int = 5000, seed: int = 0, metric: str = "recall@10") -> dict:
    per = {}
    for n in CANDIDATES:
        r = json.loads((ROOT / "runs" / f"{n}.json").read_text())
        per[n] = {q["qid"]: q["metrics"][metric] for q in r["queries"]}
    qids = sorted(per["production"])
    rng = random.Random(seed)
    dev_scores, test_scores, picks = [], [], Counter()
    for _ in range(iters):
        rng.shuffle(qids)
        dev, test = qids[:50], qids[50:]
        best = max(CANDIDATES, key=lambda n: (mean(per[n][q] for q in dev), n))
        picks[best] += 1
        dev_scores.append(mean(per[best][q] for q in dev))
        test_scores.append(mean(per[best][q] for q in test))
    full = {n: mean(per[n].values()) for n in CANDIDATES}
    res = {
        "metric": metric, "iters": iters, "n_candidates": len(CANDIDATES),
        "reported_best": max(full, key=full.get), "reported_best_score": max(full.values()),
        "selected_dev_mean": mean(dev_scores), "selected_heldout_mean": mean(test_scores),
        "optimism_points": (mean(dev_scores) - mean(test_scores)) * 100,
        "pick_frequency": {k: round(v / iters, 3) for k, v in picks.most_common()},
    }
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    out = main()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "selection_bias.json").write_text(json.dumps(out, indent=1) + "\n")
    sys.exit(0)
