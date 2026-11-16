# Technical audit (2026-11-16/17)

An independent audit of every reported claim: metric math, fairness of the comparison, reproducibility, CI behavior, labels and the generation layer. Claims were re-derived from code and artifacts, not taken from the earlier write-up.

## Verdicts on the ten audit questions

| # | question | verdict | evidence |
|---|---|---|---|
| 1 | recall@k, MRR, nDCG match their definitions | **PASS** | `scripts/audit.py` recomputes all three per query with separately written code: 17/17 runs match to 1e-9. nDCG is the graded, novelty-aware, passage-level variant (documented in `metrics.py`), clipped at 1. |
| 2 | multiple relevant passages, duplicates, missing labels, empty results | **FIXED** | Multiple passages: recall is passage-based, and duplicates earn nothing (tested). Empty ranking scores 0 (tested). A query with no gold raised `ZeroDivisionError` → now a clear error. Duplicate gold passages weren't detected → validator rule added. Missing labels: 4 found, documented in [LABEL_AUDIT](LABEL_AUDIT.md). |
| 3 | all configs evaluated on identical queries and labels | **PASS** | 1 dataset fingerprint, 1 query set (100), 430 documents across all runs. |
| 4 | selection leakage / overfitting | **ISSUE, documented** | The winner was chosen on the test set. Split-half re-selection (5,000 splits) gives 0.948 held-out vs 0.965 in-sample: about 1.7 pts optimism, a lower bound. Now stated next to every headline number. |
| 5 | Recall@10 reproducible | **PASS** | 18 configs re-run from an empty embedding cache: 0 per-query differences. A fresh copy installed from the README reproduces the baseline (gate PASS at +0.0). |
| 6 | the five failures are consistent with the metrics | **PASS** | Production loses 4.0 passages-worth across 5 queries: 1 − 4.0/100 = 0.960. Checked automatically for every run. |
| 7 | the recommendation reflects quality, latency and cost | **PASS, with corrections** | The tradeoff vs `bm25_ctx` was already stated. Added: the selection-bias caveat, and latency as variable single-machine wall-clock (p95 for production measured 12–23 ms across runs). |
| 8 | CI fails when retrieval deteriorates | **PASS** | The planted regression is −5.5 pts and exits 1, both in this checkout and in a fresh install. |
| 9 | CI can pass with zero queries | **FIXED** | It didn't pass, but only by crashing with `ValueError`. Two real holes did pass: a candidate evaluated on only its easy queries (+4.0) and a candidate run on a different corpus. All now fail closed. |
| 10 | ambiguous or incorrect labels | **ISSUE, documented** | No incorrect gold found. 4 missing labels (understate MRR and precision, not recall), 1 ambiguous query (gt-010). Proposals logged; v1 left unchanged pending attorney review. |

## Findings by severity

### CRITICAL
None. No result was invalidated and no secret was committed. The Gemini key supplied in chat was used only as a per-command environment variable. A repo scan for key patterns is clean, including a test fixture changed so it no longer looks like a key to secret scanners. The key has since stopped working (HTTP 401), which is consistent with rotation or revocation.

### HIGH (all fixed, each with a regression test)
| # | finding | fix | test |
|---|---|---|---|
| H1 | Gate passed a candidate evaluated on a subset of queries (+4.0 pts) | requires identical query-id sets; scores from per-query rows, not the stored summary | `test_gate_refuses_candidate_that_skipped_hard_queries`, `test_gate_scores_per_query_rows_not_the_stored_summary` |
| H2 | Corpus not fingerprinted: deleting hard distractors would pass the gate | `corpus_fingerprint` stored in every run; the gate refuses a mismatch or a missing fingerprint | `test_gate_refuses_changed_or_unpinned_corpus`, `test_corpus_fingerprint_changes_when_a_document_is_removed` |
| H3 | gen-eval rebuilt context from whichever config file was passed, so it could silently score a different chunking than the run it claims to use | context is rebuilt from the run's own stored config; refuses if the golden set or corpus changed | `test_run_generation_refuses_a_stale_retrieval_run`, context-ids assertion |
| H4 | gen-eval reported means without denominators; judge failures and no-claim answers vanished silently | full denominators, an excluded list with reasons, unsupported claims kept verbatim, a no-claims answer scored as `None` rather than 1.0 | `test_run_generation_denominators_exclusions_and_context`, `test_no_claims_means_no_faithfulness_score_not_a_perfect_one` |
| H5 | A daily-quota 429 was retried like a transient limit, burning about 1.5 h on 100 doomed queries | daily-quota detection → circuit breaker; remaining queries recorded as not attempted | `test_daily_quota_429_stops_immediately_without_retrying`, `test_run_generation_circuit_breaks_on_quota` |
| H6 | When the judge failed, the generated answer was discarded | the answer is stored before judging | `test_answer_is_kept_when_the_judge_fails` |
| H7 | Gemini requests to `gemini-2.5-flash` failed: system instructions need API `v1beta`, and the SDK sent `v1` | pinned `api_version="v1beta"` | verified live; judge call returned a correct verdict |

### MEDIUM
| finding | status |
|---|---|
| Empty golden file → `IndexError`; zero queries → crash | fixed: explicit `DatasetError` / `ValueError` / `GateError` (tested) |
| `google-genai` not declared as a dependency | fixed in `pyproject.toml` (`llm` extra) |
| README counted the planted `bad_change` as one of "16 configurations" | fixed: 16 candidates plus 1 planted regression |
| 4 missing relevance labels, 1 ambiguous query | documented as proposals ([LABEL_AUDIT](LABEL_AUDIT.md)); v1 unchanged |
| Headline 0.960 is selected on the test set | documented: expected ≈0.95 held-out |

### LOW (not changed)
- The CI workflow runs on GitHub's Linux runners and hasn't been executed there. Embeddings may differ slightly from macOS; the `update_baseline` dispatch input exists for this.
- No `LICENSE` file. Choosing a license is the owner's decision.
- No git repository has been initialised in this folder.

## Generation evaluation: what was and wasn't measured

| item | value |
|---|---|
| date | 2026-11-16 (17:11–18:43 UTC) |
| provider / models | Gemini. Generator `gemini-3.5-flash-lite`; judge `gemini-2.5-flash` (API-reported version `gemini-2.5-flash`) |
| prompts and scoring | `prompt_fingerprint` 1c563b6128d18ee3, temperature 0, k=5, faithful ≥ 0.8, relevant ≥ 0.75 (full text in the artifact) |
| generator | 100/100 answers returned; 144,186 input + 8,615 output tokens (measured) |
| judge | 0/100 scored: `429 RESOURCE_EXHAUSTED`, free tier, `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit 20 |
| judge-validity check | 21/60 planted cases scored before the quota hit: faithful 6/7, fabricated 7/7, off-topic 7/7 |
| cost | free tier, so $0 billed. No paid-price estimate is made, because no price was verified. |
| excluded | all 100 queries (judge quota), listed with reasons in the artifact |

**Judge rubric and limitations.** The judge splits an answer into atomic claims, labels each supported or unsupported strictly against the retrieved excerpts, and rates relevance 1–5. Limitations:
- A model is grading a model.
- "Supported by the excerpts" isn't "legally correct".
- The validity check covers only the error types it plants. n=7 per case is too small for a confidence claim.
- Its one miss (gt-010, relevance 0.25 for the gold passage) matches a query the label audit had already flagged as not fully answerable.

## Tests before and after

| | before audit | after |
|---|---|---|
| test suite | 30 passed | **57 passed** (55 unit, including a CLI subprocess test, + 2 end-to-end model tests) |
| fresh install following the README | not checked | install → validate → all 54 tests at that point passed → gate PASS → planted regression FAIL |
