"""Independent audit of stored run files.

Recomputes recall@k, MRR@k and nDCG@k from each run's stored retrieval trace with code written
separately from groundtruth.metrics (only the chunker is shared, because chunk spans are part of
the system under test, not of the metric). Also checks that all runs were evaluated on identical
queries and labels, that failures add up to the reported means, and that gold quotes are
unambiguous.

    python scripts/audit.py runs/*.json            # exits 1 on any discrepancy
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from groundtruth.corpus import chunk_corpus, load_corpus  # noqa: E402

TOL = 1e-9


def gold_spans(golden: Path, docs) -> dict[str, list[tuple[str, int, int, int]]]:
    out = {}
    for line in golden.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        spans = []
        for p in r["passages"]:
            t = docs[p["doc_id"]].text
            i = t.find(p["quote"])
            spans.append((p["doc_id"], i, i + len(p["quote"]), p["grade"]))
        out[r["qid"]] = spans
    return out


def relevant(chunk, span, min_cov) -> bool:
    d, s, e, _ = span
    if chunk[0] != d:
        return False
    return max(0, min(chunk[2], e) - max(chunk[1], s)) >= min_cov * (e - s)


def metrics(ranked, spans, k, min_cov):
    """Textbook definitions over passages: recall = found/total, RR = 1/first relevant rank,
    nDCG with each passage gaining its grade once at its first covering rank (ideal: one per rank)."""
    first = {}
    rr = 0.0
    for rank, ch in enumerate(ranked[:k], 1):
        hit_any = False
        for j, sp in enumerate(spans):
            if relevant(ch, sp, min_cov):
                hit_any = True
                first.setdefault(j, rank)
        if hit_any and rr == 0.0:
            rr = 1.0 / rank
    recall = len(first) / len(spans)
    dcg = sum(spans[j][3] / math.log2(r + 1) for j, r in first.items())
    ideal = sorted((s[3] for s in spans), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return recall, rr, min(1.0, dcg / idcg)


def main(paths: list[str]) -> int:
    docs = load_corpus(ROOT / "data" / "corpus")
    problems: list[str] = []
    runs = [json.loads(Path(p).read_text()) for p in paths]

    # 1. identical evaluation conditions
    fps = {r["meta"]["dataset_fingerprint"] for r in runs}
    qsets = {tuple(sorted(q["qid"] for q in r["queries"])) for r in runs}
    ndocs = {r["meta"]["n_documents"] for r in runs}
    print(f"runs: {len(runs)} | dataset fingerprints: {fps} | distinct query sets: {len(qsets)} "
          f"| queries per run: {sorted({len(q) for q in qsets})} | documents: {ndocs}")
    if len(fps) != 1 or len(qsets) != 1 or len(ndocs) != 1:
        problems.append("runs were not evaluated on identical queries / labels / corpus")

    golden = ROOT / runs[0]["meta"]["dataset"]
    spans = gold_spans(golden, docs)

    # 2. gold-quote ambiguity
    for line in golden.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        seen = set()
        for p in r["passages"]:
            key = (p["doc_id"], p["quote"])
            if key in seen:
                problems.append(f"{r['qid']}: duplicate gold passage")
            seen.add(key)
            if docs[p["doc_id"]].text.count(p["quote"]) > 1:
                problems.append(f"{r['qid']}: quote occurs more than once in {p['doc_id']}")
            others = [d for d, doc in docs.items() if d != p["doc_id"] and p["quote"] in doc.text]
            if others:
                problems.append(f"{r['qid']}: quote also appears verbatim in {others}")

    # 3. recompute metrics per run
    chunk_cache: dict = {}
    print(f"\n{'config':20} {'recall@10':>10} {'recomputed':>10} {'mrr@10':>8} {'recomp':>8} "
          f"{'ndcg@10':>8} {'recomp':>8}  failures (recall@10<1)")
    for r in runs:
        c = r["config"]
        hdr = c.get("contextual_headers")
        key = (c["chunk_size"], c["chunk_overlap"], hdr in (True, "all"))
        if key not in chunk_cache:
            chunk_cache[key] = {ch.chunk_id: (ch.doc_id, ch.start, ch.end)
                                for ch in chunk_corpus(docs, key[0], key[1], key[2])}
        cmap = chunk_cache[key]
        mc = c.get("min_coverage", 0.5)
        rec, rr, nd, fails, lost = [], [], [], [], 0.0
        for q in r["queries"]:
            ranked = [cmap[x["chunk_id"]] for x in q["retrieved"]]
            a, b, d = metrics(ranked, spans[q["qid"]], 10, mc)
            for name, mine, theirs in (("recall@10", a, q["metrics"]["recall@10"]),
                                       ("mrr@10", b, q["metrics"]["mrr@10"]),
                                       ("ndcg@10", d, q["metrics"]["ndcg@10"])):
                if abs(mine - theirs) > TOL:
                    problems.append(f"{c['name']}/{q['qid']}: {name} stored {theirs} recomputed {mine}")
            rec.append(a); rr.append(b); nd.append(d)
            if a < 1:
                fails.append(q["qid"])
                lost += 1 - a
        n = len(rec)
        R, M, N = sum(rec) / n, sum(rr) / n, sum(nd) / n
        for name, mine, theirs in (("recall@10", R, r["overall"]["recall@10"]),
                                   ("mrr@10", M, r["overall"]["mrr@10"]), ("ndcg@10", N, r["overall"]["ndcg@10"])):
            if abs(mine - theirs) > TOL:
                problems.append(f"{c['name']}: overall {name} stored {theirs} recomputed {mine}")
        if abs((n - lost) / n - R) > TOL:
            problems.append(f"{c['name']}: failures do not add up to the reported recall")
        print(f"{c['name']:20} {r['overall']['recall@10']:10.3f} {R:10.3f} {r['overall']['mrr@10']:8.3f} {M:8.3f} "
              f"{r['overall']['ndcg@10']:8.3f} {N:8.3f}  {len(fails)} queries, {lost:.1f} passages-worth lost")

    print()
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for p in problems:
            print("  -", p)
        return 1
    print("AUDIT OK: every stored metric matches the independent recomputation.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or [str(p) for p in sorted((ROOT / "runs").glob("*.json"))
                                    if not p.name.endswith(".gen.json")]))
