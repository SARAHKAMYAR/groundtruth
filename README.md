# Groundtruth

**A retrieval-evaluation harness for a legal research assistant. It turns "I think the new retriever is better" into a measured, gated, reproducible number.**

> A 60-attorney firm runs a research assistant over 20 years of case files. Every week someone changes a chunk size, swaps an embedding model or adds a reranker, and nobody can say whether last month's version was better. A missed precedent is a malpractice conversation, so opinion isn't evidence.

Groundtruth provides:

- a **golden set**: 100 queries tied to exact passages
- **retrieval metrics**: recall@k, MRR, nDCG, per query category, with confidence intervals
- a separate **generation layer** (faithfulness, answer relevance) with a judge-validity check. It's built and tested; scores are not yet measured
- a **CI gate** that fails a pull request when recall@10 drops by more than 1 point

## Results in 30 seconds

| | today's system | recommended | |
|---|---|---|---|
| retrieval | dense MiniLM, 256-word chunks | hybrid BM25 + BGE-small, 256-word chunks | |
| **recall@10** | 0.695 | **0.960**, expected ≈0.95 on unseen queries¹ | +26.5 pts, 95% CI [+18.5, +35.0] |
| MRR@10 | 0.534 | 0.737 | +20.3 pts |
| citation lookups, recall@10 | 0.21 | 0.87 | statute and docket queries now work |
| p95 retrieval latency (CPU) | 15 ms | 14–23 ms² | |

¹ The winner was chosen on the same 100 queries. Split-half re-selection estimates about 1.7 points of optimism ([details](docs/RECOMMENDATION.md#caveats-that-belong-next-to-the-numbers)).
² Single-machine wall-clock; varies run to run.

**The honest tradeoff:** keyword search with document headers (`bm25_ctx`, 0.945) is statistically tied with the recommended setup on recall. It ranks the first relevant passage higher and needs no model at all. The hybrid earns its cost only on plain-English legal questions: 0.97 vs 0.88 recall@10. → **[Recommendation](docs/RECOMMENDATION.md)**

### `bm25_ctx` vs `production`: why ship the more complex one?

| | `bm25_ctx` (keyword search + document headers) | `production` (keyword + BGE embeddings, fused) |
|---|---|---|
| recall@10 | 0.945 | 0.960 (+1.5 pts, **not significant**: 95% CI [−2.5, +6.0]) |
| MRR@10 | **0.796** | 0.737 (−5.9 pts, borderline: CI [−12.0, +0.0]) |
| doctrine queries (plain-English questions), recall@10 | 0.88 | **0.97** |
| citation queries (statute or docket numbers), recall@10 | **0.95** | 0.87 |
| needs an embedding model and vector index | no | yes |

- **Why BM25 has the higher MRR:** when a query contains rare exact words, such as a statute section or a case name, keyword search puts the matching passage at rank 1. Fusing it with an embedding ranking sometimes pulls boilerplate up beside it, so the first relevant passage lands a little lower.
- **Why recall barely differs:** both find almost every gold passage within the top 10. The +1.5 points is about one query's worth, inside the noise of a 100-query set.
- **Why production was still chosen:** the generator reads all 10 passages, so *finding* the precedent (recall) matters more than its exact rank (MRR). Production finds plain-English legal questions much more reliably (0.97 vs 0.88), which is how attorneys actually ask. If real query logs showed mostly citation lookups, `bm25_ctx` would be the better, cheaper choice. The full argument is in [docs/RECOMMENDATION.md](docs/RECOMMENDATION.md).

### Generation quality: **not yet measured**

The generation layer (Gemini or Claude as generator and judge) is built and tested against mocked APIs (19 tests). One real Gemini run was made, on 2026-11-16:

| what ran | result (measured) |
|---|---|
| generator `gemini-3.5-flash-lite` on all 100 queries | 100/100 answers returned (144,186 input / 8,615 output tokens) |
| judge `gemini-2.5-flash` on those answers | **0/100 scored**: free-tier quota is 20 requests/day/model, which was spent on the judge check |
| judge validity check (planted cases) | **20/21 correct** before the quota hit: fabricated sentence caught 7/7, off-topic answer caught 7/7, faithful answer accepted 6/7 |

**No faithfulness or answer-relevance score is reported**, because none was measured. The judge check is encouraging but small (n=7 per case). Its one "miss" was gt-010, which the [label audit](docs/LABEL_AUDIT.md) had independently flagged as a query the corpus can't fully answer. Raw artifacts: `reports/judge_check.gemini.json` and `reports/generation.gemini.2026-11-16.quota-failure.json`. To complete the evaluation, see [Reproduce](#reproduce).

## All configurations (recall@10 on 100 queries)

| config | what changes | recall@5 | **recall@10** | MRR@10 | nDCG@10 | words@10 | p95 ms |
|---|---|---|---|---|---|---|---|
| `baseline` | dense MiniLM, 256 words (today) | 0.615 | 0.695 | 0.534 | 0.558 | 1628 | 15 |
| `chunk_128` | chunk size → 128 | 0.685 | 0.738 | 0.577 | 0.592 | 1009 | 13 |
| `chunk_512` | chunk size → 512 (silent truncation) | 0.435 | 0.505 | 0.375 | 0.397 | 1801 | 8 |
| `dense_rerank` | + cross-encoder reranker | 0.720 | 0.745 | 0.648 | 0.657 | 1755 | 771 |
| `dense_bge` | embedder → BGE-small | 0.730 | 0.790 | 0.649 | 0.673 | 1771 | 15 |
| `dense_bge_ctx` | + headers in the dense index | 0.687 | 0.760 | 0.598 | 0.630 | 1903 | 13 |
| `hybrid` | BM25 + MiniLM (RRF) | 0.790 | 0.845 | 0.662 | 0.700 | 1759 | 11 |
| `hybrid_bge_ctx` | headers in **both** indexes | 0.807 | 0.870 | 0.700 | 0.740 | 2009 | 12 |
| `hybrid_bge_128` | hybrid BGE, 128 words | 0.795 | 0.875 | 0.676 | 0.719 | 1069 | 22 |
| `hybrid_bge_rerank` | + reranker | 0.870 | 0.895 | 0.754 | 0.782 | 1836 | 980 |
| `hybrid_rerank` | hybrid MiniLM + reranker | 0.860 | 0.900 | 0.760 | 0.787 | 1820 | 920 |
| `bm25_rerank` | BM25 + reranker | 0.875 | 0.905 | 0.761 | 0.789 | 1830 | 847 |
| `bm25` | keyword only | 0.890 | 0.925 | **0.799** | 0.827 | 1867 | 0 |
| `bm25_ctx` | keyword + headers | **0.920** | 0.945 | 0.796 | **0.834** | 2021 | 0 |
| `hybrid_bge` | BM25 + BGE-small (RRF) | 0.895 | 0.950 | 0.740 | 0.795 | 1864 | 16 |
| **`production`** | **hybrid BGE, headers in BM25 only** | 0.885 | **0.960** | 0.737 | 0.794 | 1864 | 14 |
| `bad_change` | planted regression for the CI demo | 0.875 | 0.905 | 0.769 | 0.800 | 2537 | 13 |

16 candidate configurations plus one planted regression. Full table with confidence intervals and per-category scores: [reports/RESULTS.md](reports/RESULTS.md) · [reports/results.html](reports/results.html).

**What the experiments showed**
- **Chunk size:** 512 words is a trap. MiniLM reads only 256 tokens, so most of each chunk is never embedded (−19 pts). 128 words cuts context cost 38% but loses multi-passage answers.
- **Hybrid vs dense:** hybrid wins under both embedders (+15 and +16 pts, both significant). Dense fails citations; BM25 fails paraphrase.
- **Reranker:** a web-search cross-encoder helps a weak first stage but *lowers* recall on the strong hybrid (−5.5 pts) and adds about 950 ms. Off.
- **Error analysis:** 3 of the 5 remaining failures are one retriever finding the passage and rank fusion burying it ([details](docs/ERROR_ANALYSIS.md)).

## How it works

```
data/corpus/*.md ──► sentence-packed chunker (keeps char spans) ──► BM25 │ dense │ hybrid (RRF) │ +reranker
                                                                            │ ranked chunks
data/golden/golden_v1.jsonl ──► quotes → character spans ──► span-overlap relevance ──► recall · MRR · nDCG
                                                                            │
     runs/<config>.json ──► report (MD + HTML) · CI gate · failures · audit · gen-eval (LLM answer + LLM judge)
```

- **Ground truth is spans, not chunk IDs.** A gold passage is an exact quote that resolves to a character span. A chunk is relevant if it covers at least 50% of that span. One golden set therefore scores a 128-word and a 512-word index on equal terms, and a chunker change can't silently invalidate the labels.
- **Metrics are passage-based.** Recall counts gold passages found. nDCG credits each passage once, at its first rank (grade 2 = answers, grade 1 = supports). Returning five overlapping copies of one sentence earns nothing extra.
- **Every comparison has a paired-bootstrap 95% CI.** With 100 queries, differences under about 4 points are usually noise.
- **Results are pinned** to a fingerprint of the golden set **and** of the corpus. Runs on different data can't be compared by accident.

| metric | definition |
|---|---|
| recall@k | gold passages covered by the top k chunks ÷ gold passages. **The CI gate metric (k=10).** |
| MRR@k | 1 / rank of the first relevant chunk (0 if none in the top k) |
| nDCG@k | graded, novelty-aware DCG ÷ ideal DCG (one passage per rank), clipped to 1 |
| precision@k | relevant chunks in the top k ÷ k (a short list counts missing slots as misses) |
| words@k | words the top-k chunks put into the model's context: the cost of a chunk-size choice |

## Dataset

- **Corpus (430 docs):** 30 authoritative documents written for this project (fictional State of Wexford: opinions, memos, a motion, a deposition summary, a client alert), including deliberate traps: an overruled case, a superseded statute, and opposite holdings on the same question. There are also **400 deterministic distractors** (scheduling orders, intake notes, billing, correspondence) that cite the same statutes but answer nothing.
- **Golden set:** 100 queries, 145 graded passages, 6 categories: doctrine 32, fact_pattern 24, citation 19, procedural 12, multi_passage 7, temporal 6.
- **Status:** a seed set written alongside the corpus. **0/100 queries are attorney-reviewed.** The review tooling (`mine` → write → `review`, an append-only sign-off ledger, stale-sign-off detection) is built and tested. An audit found 4 missing labels and 1 ambiguous query, recorded as [proposals](docs/LABEL_AUDIT.md) rather than silent edits. → [docs/DATASET.md](docs/DATASET.md)

## Generation evaluation

`groundtruth gen-eval` scores answers built from each query's top-5 retrieved chunks:

1. A **generator** model answers using only those excerpts.
2. A separate **judge** model extracts every factual claim and marks it supported or unsupported by the excerpts (**faithfulness** = supported ÷ claims). It rates **answer relevance** 1–5 (mapped to 0–1) and flags abstentions.
3. Each query is attributed to **ok**, **retrieval_failure** (a grade-2 passage never reached the model) or **generation_failure** (the evidence was there; the answer wasn't grounded or on point). Provider failures are listed as **excluded**, never scored.

`groundtruth judge-check` validates the judge before you trust it. It feeds the judge planted cases: the gold passage as the answer (should be judged faithful), the gold passage plus one invented sentence (should be caught), and another query's answer (should be judged off-topic). It then reports the judge's accuracy on each.

Providers are interchangeable, with identical prompts, schema and thresholds (`prompt_fingerprint` is recorded):

| provider | key | generator | judge |
|---|---|---|---|
| `gemini` (default) | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` | `gemini-2.5-flash` |
| `anthropic` | `ANTHROPIC_API_KEY` | `claude-opus-5-5` | `claude-opus-5-5` |

The Gemini path handles errors as follows:
- Retries 429, 5xx and timeouts with exponential backoff.
- Doesn't retry other 4xx errors.
- Rejects malformed judge JSON after one retry.
- Supports client-side throttling (`--rpm`).
- Redacts keys from any stored error text.

Keys are read only from the environment.

## Reproduce

```bash
make install            # .venv + dependencies (CPU is fine; first run downloads ~250 MB of models)
make validate           # corpus + golden-set integrity, sign-off count
make test               # full test suite, including end-to-end gate tests
make eval report        # all configurations -> runs/, reports/RESULTS.md, reports/results.html
make audit              # independent recomputation of every metric + selection-bias estimate
make gate               # exactly what CI runs
make demo-bad-change    # the planted regression; exits 1
```

Real generation evaluation (costs API quota; never commit the key):

```bash
export GEMINI_API_KEY=...        # from Google AI Studio
make judge-check                 # 60 judge calls: is the judge trustworthy?
make gen-eval                    # 200 calls: answers + judgments for all 100 queries
```

If the daily quota runs out partway through, the run stops and keeps everything it finished, including generated answers that weren't judged yet. The next day, continue without paying for anything twice:

```bash
.venv/bin/groundtruth gen-eval configs/production.yaml --rpm 8 --resume reports/generation.gemini.json --out reports/generation.gemini.json
```

`make gen-eval` writes `reports/generation.gemini.json` and `make judge-check` writes `reports/judge_check.gemini.json`. Use `PROVIDER=anthropic` to run the same evaluation with Claude.

**Quota note:** a full run needs about 100 generator and 100 judge calls on the same day. The Gemini **free tier caps `gemini-2.5-flash` at 20 requests per day**, so it can't complete a 100-query run. Either enable billing on the Google AI Studio project (the measured token volume is small), or pass a judge with a larger quota, for example `groundtruth gen-eval configs/production.yaml --judge-model gemini-3.5-flash-lite`. That second option means the generator grades its own answers, so record it as a limitation. A daily-quota 429 stops the run immediately and records the remaining queries as not attempted.

## How CI prevents retrieval regressions

`.github/workflows/retrieval-gate.yml` runs on every pull request:
1. validate the dataset
2. run the unit tests
3. evaluate `configs/production.yaml`
4. compare against the committed `baselines/production.json`

The gate **fails the PR if recall@10 drops more than 1.0 point**, and **fails closed** (refuses to give a verdict) if:
- the candidate evaluated zero queries, or a different query set;
- the golden set or corpus fingerprint changed without a re-frozen baseline.

Scores are recomputed from per-query rows, never trusted from a summary. → [CI gate demo](docs/CI_GATE_DEMO.md), where a "cheaper index" PR loses 5.5 points and is blocked.

## Verification

Full audit, with findings by severity and evidence: **[docs/AUDIT.md](docs/AUDIT.md)**.


- **Metrics are independently recomputed.** `scripts/audit.py` recomputes recall@10, MRR@10 and nDCG@10 for every run with separately written code. All 17 runs match to 1e-9, use identical queries, labels and corpus, and their failure lists add up to the reported means.
- **Results are reproducible.** All 18 configs re-run from an empty embedding cache gave identical per-query metrics (0 differences).
- **Tests:** unit tests (metrics, chunking, dataset validation, gate, providers with mocked APIs), plus end-to-end tests that the production config holds its baseline and that the planted regression fails the gate.

## Limitations

- **Small, fictional corpus.** The numbers demonstrate the method; the method transfers to a real archive by pointing `--corpus` at it and replacing the golden set.
- **No attorney review yet.** The golden set is unreviewed. Treat the scores as provisional until it is.
- **100 queries** resolve differences of about 4–5 points. The 1-point CI gate is a tripwire for human review, not proof of a regression.
- **Selection on the test set.** The headline 0.960 is about 1.7 points optimistic. There's no held-out split yet.
- **Missing labels** (4 found) understate MRR and precision. They don't affect recall.
- **Generation quality is unmeasured.** The only real run hit the free-tier quota before any answer was judged. The judge check (20/21 correct) has n=7 per case.
- **The LLM judge** is a model grading a model. Its validity is measured with `judge-check`, but it isn't a substitute for attorney review of answers.
- **Latency** numbers are single-machine wall-clock and vary between runs.

## Layout

```
groundtruth/   corpus · dataset · metrics · retrievers · config · evaluate · gate · report · generation · review · cli
configs/       18 configs (production.yaml is what CI gates; bad_change.yaml is the planted regression)
data/          corpus/ (30 authorities + generated/ 400 distractors) · golden/golden_v1.jsonl
baselines/     production.json: the frozen yardstick CI compares against
reports/       RESULTS.md · results.html · selection_bias.json · generation + judge-check results
docs/          AUDIT · RECOMMENDATION · ERROR_ANALYSIS · DATASET · LABEL_AUDIT · CI_GATE_DEMO
scripts/       generate_distractors.py · audit.py · selection_bias.py
tests/         unit + end-to-end tests
```

## License

MIT, © 2026 Sara Kamyar. See [LICENSE](LICENSE).
