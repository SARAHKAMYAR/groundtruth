"""groundtruth command line.

  groundtruth validate                         check corpus + golden set integrity
  groundtruth eval configs/x.yaml [...]        run one or more configs -> runs/<name>.json
  groundtruth gate --baseline B --candidate C  CI regression gate (exit 1 on regression)
  groundtruth report runs/*.json               comparison report (Markdown + HTML)
  groundtruth failures runs/x.json             queries that still fail, for error analysis
  groundtruth mine                             propose candidate passages for new queries
  groundtruth review --reviewer NAME           human sign-off on golden queries
  groundtruth gen-eval configs/x.yaml          generation layer (faithfulness, relevance)
  groundtruth judge-check                      does the LLM judge catch planted errors?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .corpus import load_corpus
from .dataset import fingerprint, load_golden, load_reviews, review_summary

CORPUS = Path("data/corpus")
GOLDEN = Path("data/golden/golden_v1.jsonl")
REVIEWS = Path("data/golden/reviews_v1.jsonl")
RUNS = Path("runs")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--golden", type=Path, default=GOLDEN)
    p.add_argument("--reviews", type=Path, default=REVIEWS)


def cmd_validate(a) -> int:
    docs = load_corpus(a.corpus)
    qs = load_golden(a.golden, docs)
    fp = fingerprint(a.golden)
    cats: dict[str, int] = {}
    for q in qs:
        cats[q.category] = cats.get(q.category, 0) + 1
    rs = review_summary(qs, load_reviews(a.reviews), fp)
    synthetic = sum(bool(d.meta.get("synthetic")) for d in docs.values())
    print(f"corpus   {len(docs)} documents ({len(docs) - synthetic} authorities, {synthetic} distractors)")
    print(f"golden   {len(qs)} queries, {sum(len(q.passages) for q in qs)} gold passages, fingerprint {fp}")
    print("         " + ", ".join(f"{k}={v}" for k, v in sorted(cats.items())))
    print(f"reviews  {rs['accepted']}/{rs['total']} accepted for this version "
          f"(rejected {rs['rejected']}, needs_edit {rs['needs_edit']}, stale {rs['stale']}, "
          f"unreviewed {rs['unreviewed']})")
    print("OK")
    return 0


def cmd_eval(a) -> int:
    from .evaluate import run_eval, save

    for path in a.configs:
        cfg = Config.load(path)
        result = run_eval(cfg, a.corpus, a.golden, a.reviews)
        out = (a.out if a.out and len(a.configs) == 1 else RUNS / f"{cfg.name}.json")
        save(result, out)
        print(f"[{cfg.name}] wrote {out}")
    return 0


def cmd_gate(a) -> int:
    from .evaluate import load
    from .gate import check

    res = check(load(a.baseline), load(a.candidate), a.metric, a.max_drop, a.allow_dataset_change,
                a.allow_corpus_change)
    print(res.report)
    if not res.passed:
        print(f"\nFAIL: {res.metric} dropped {-res.delta_points:.1f} points (limit {res.max_drop:.1f}).",
              file=sys.stderr)
        return 1
    print(f"\nPASS: {res.metric} delta {res.delta_points:+.1f} points.")
    return 0


def cmd_report(a) -> int:
    from .evaluate import load
    from .report import write_reports

    runs = [load(p) for p in a.runs]
    md, html = write_reports(runs, a.reference, Path(a.out_dir))
    print(f"wrote {md}\nwrote {html}")
    return 0


def cmd_failures(a) -> int:
    from .evaluate import load

    run = load(a.run)
    k = a.k
    rows = sorted(run["queries"], key=lambda r: (r["metrics"][f"recall@{k}"], r["metrics"][f"mrr@{k}"]))
    shown = 0
    for r in rows:
        if r["metrics"][f"recall@{k}"] >= 1.0 or shown >= a.limit:
            continue
        shown += 1
        print(f"\n{r['qid']} [{r['category']}] recall@{k}={r['metrics'][f'recall@{k}']:.2f} "
              f"first_hit={r['first_hit_rank']}")
        print(f"  Q: {r['query']}")
        for m in r["missed_passages"]:
            print(f"  missed (grade {m['grade']}) {m['doc_id']}: {m['quote'][:110]}")
        print("  top-5: " + ", ".join(x["chunk_id"] for x in r["retrieved"][:5]))
    if not shown:
        print(f"no query below recall@{k}=1.0")
    return 0


def cmd_mine(a) -> int:
    from .review import mine, write_candidates

    docs = load_corpus(a.corpus)
    cands = mine(docs, load_golden(a.golden, docs), a.per_doc)
    write_candidates(cands, a.out)
    print(f"wrote {len(cands)} candidate passages to {a.out}. Write a query for each one, set its category, "
          "then append it to the golden file and run `groundtruth review`.")
    return 0


def cmd_review(a) -> int:
    from .review import review

    docs = load_corpus(a.corpus)
    review(load_golden(a.golden, docs), docs, a.reviews, fingerprint(a.golden), a.reviewer, a.only)
    return 0


def _gen_setup(a):
    import os

    from .generation import DEFAULTS, make_provider

    prov = a.provider or os.environ.get("GROUNDTRUTH_PROVIDER", "gemini")
    if prov not in DEFAULTS:
        raise SystemExit(f"unknown provider {prov!r}; choose from {sorted(DEFAULTS)}")
    model = a.model or os.environ.get("GROUNDTRUTH_MODEL") or DEFAULTS[prov]["model"]
    judge = getattr(a, "judge_model", None) or os.environ.get("GROUNDTRUTH_JUDGE_MODEL") or DEFAULTS[prov]["judge"]
    return make_provider(prov), model, judge


def cmd_gen_eval(a) -> int:
    from .evaluate import load
    from .generation import asjson, run_generation

    run = load(a.run or RUNS / f"{Config.load(a.config).name}.json")
    provider, model, judge = _gen_setup(a)
    print(f"provider={provider.name} generator={model} judge={judge} k={a.k} queries={a.limit or len(run['queries'])}")
    prev = json.loads(Path(a.resume).read_text(encoding="utf-8")) if a.resume else None
    res = run_generation(run, a.corpus, a.golden, provider, model, judge, a.k, a.limit, a.rpm, previous=prev)
    out = Path(a.out or RUNS / f"{run['config']['name']}.gen.{provider.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(asjson(res), encoding="utf-8")
    d = res["denominators"]
    print(f"faithfulness={res['faithfulness_mean']} (n={d['queries_with_claims']})  "
          f"answer_relevance={res['answer_relevance_mean']} (n={d['queries_scored']})  "
          f"unsupported={res['unsupported_claims_total']}/{d['claims_total']} claims  "
          f"errors={d['queries_errored']}\nattribution={res['attribution']}\nwrote {out}")
    return 0


def cmd_judge_check(a) -> int:
    from .generation import asjson, judge_check

    a.model = None
    provider, _, judge = _gen_setup(a)
    res = judge_check(a.corpus, a.golden, provider, judge, a.n, a.rpm)
    out = Path(a.out or Path("reports") / f"judge_check.{provider.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(asjson(res), encoding="utf-8")
    print(json.dumps(res["by_case"], indent=1) + f"\nerrors={res['errors']}\nwrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="groundtruth", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate", help="check corpus and golden set integrity"); _common(p)
    p.set_defaults(fn=cmd_validate)

    p = sub.add_parser("eval", help="evaluate retrieval configs"); _common(p)
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("gate", help="fail when a metric regresses past the allowed drop")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--metric", default="recall@10")
    p.add_argument("--max-drop", type=float, default=1.0, help="allowed drop in points (0-100 scale)")
    p.add_argument("--allow-dataset-change", action="store_true")
    p.add_argument("--allow-corpus-change", action="store_true")
    p.set_defaults(fn=cmd_gate)

    p = sub.add_parser("report", help="comparison report across runs")
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--reference", default="baseline", help="config name the others are compared against")
    p.add_argument("--out-dir", default="reports")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("failures", help="list queries that still miss gold passages")
    p.add_argument("run", type=Path)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--limit", type=int, default=15)
    p.set_defaults(fn=cmd_failures)

    p = sub.add_parser("mine", help="propose candidate passages for new golden queries"); _common(p)
    p.add_argument("--out", type=Path, default=Path("data/golden/candidates.jsonl"))
    p.add_argument("--per-doc", type=int, default=4)
    p.set_defaults(fn=cmd_mine)

    p = sub.add_parser("review", help="human sign-off on golden queries"); _common(p)
    p.add_argument("--reviewer")
    p.add_argument("--only", choices=["pending", "all"], default="pending")
    p.set_defaults(fn=cmd_review)

    def _llm(p):
        p.add_argument("--provider", choices=["gemini", "anthropic"],
                       help="LLM provider (default: $GROUNDTRUTH_PROVIDER or gemini)")
        p.add_argument("--judge-model", help="judge model (default per provider)")
        p.add_argument("--rpm", type=float, help="client-side rate limit, requests per minute")
        p.add_argument("--out", type=Path)

    p = sub.add_parser("gen-eval", help="generation layer: faithfulness and answer relevance"); _common(p)
    p.add_argument("config", type=Path)
    p.add_argument("--run", type=Path, help="retrieval run to build on (default runs/<name>.json)")
    p.add_argument("--model", help="generator model (default per provider)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--limit", type=int)
    p.add_argument("--resume", type=Path, help="earlier result file: reuse its scores and saved answers")
    _llm(p)
    p.set_defaults(fn=cmd_gen_eval)

    p = sub.add_parser("judge-check", help="validate the LLM judge on planted faithful/fabricated/off-topic answers")
    _common(p)
    p.add_argument("--n", type=int, default=20)
    _llm(p)
    p.set_defaults(fn=cmd_judge_check)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
