# CI gate demo: catching a "harmless" PR

The workflow (`.github/workflows/retrieval-gate.yml`) runs on every pull request. It re-evaluates `configs/production.yaml` on the golden set and fails the check if recall@10 drops more than **1.0 point** below the committed `baselines/production.json`. `make gate` runs the same two commands locally.

## The deliberately bad change

`configs/bad_change.yaml` is `production.yaml` with two lines changed. It's the kind of PR that gets approved on a Friday:

```diff
-chunk_size: 256
-chunk_overlap: 1
+chunk_size: 512     # "halve the index and the embedding bill"
+chunk_overlap: 0
```

Nothing in a demo looks wrong. Two problems go unnoticed:

- BGE-small reads at most 512 *tokens*, and a 512-*word* chunk of legal prose is about 650 tokens, so the tail of every long chunk is never embedded.
- With no overlap, holdings that straddle a boundary get split in half.

Even the cost argument backfires: the model's context grows from 1,864 to 2,537 words per query (+36%).

## Unchanged production config: PASS (exit 0)

```text
$ make gate
[production] hybrid(rrf_k=60) | 430 docs -> 460 chunks | built in 5.47s
[production] recall@10=0.960  mrr@10=0.737  ndcg@10=0.794  words@10=1864  p95=20.72ms
## Groundtruth retrieval gate: PASS
| baseline `production`  | 0.960 |
| candidate `production` | 0.960 |
| delta | +0.0 pts (allowed: -1.0) |
PASS: recall@10 delta +0.0 points.
```

## The bad change: FAIL (exit 1)

```text
$ make demo-bad-change
[bad_change] hybrid(rrf_k=60) | 430 docs -> 430 chunks | built in 4.13s
[bad_change] WARNING: 20 chunks (4.7%) exceed the embedder window of 512 tokens and are silently truncated
[bad_change] recall@10=0.905  mrr@10=0.769  ndcg@10=0.800  words@10=2537  p95=21.06ms

FAIL: recall@10 dropped 5.5 points (limit 1.0).
## Groundtruth retrieval gate: FAIL

| | recall@10 |
|---|---|
| baseline `production` | 0.960 |
| candidate `bad_change` | 0.905 |
| delta | -5.5 pts (allowed: -1.0) |
| 95% CI (paired bootstrap) | [-11.5, +0.0] pts |

| category | baseline | candidate | delta |
|---|---|---|---|
| citation | 0.868 | 0.737 | -13.2  ⚠ |
| doctrine | 0.969 | 0.969 | +0.0 |
| fact_pattern | 1.000 | 0.958 | -4.2  ⚠ |
| multi_passage | 0.929 | 0.929 | +0.0 |
| procedural | 1.000 | 0.833 | -16.7  ⚠ |
| temporal | 1.000 | 1.000 | +0.0 |

Queries that lost recall@10 (8): gt-015, gt-021, gt-023, gt-039, gt-058, gt-060, gt-073, gt-090
make: *** [demo-bad-change] Error 1
```

In GitHub Actions, the same table is written to the job summary (`$GITHUB_STEP_SUMMARY`), so the reviewer sees which categories regressed and which queries to look at without opening a log.

## Note the MRR

The bad change *raised* MRR@10 (0.737 to 0.769). A dashboard tracking only "ranking quality" would have shown it as an improvement. The gate deliberately watches recall@10: for a legal research assistant, the cost of a missed precedent is far higher than the cost of a relevant passage sitting at rank 6 instead of rank 2.

## Design notes on the gate

- **A tripwire, not a proof.** On 100 queries, the 95% CI for this drop is [−11.5, +0.0]. A 1-point threshold is tighter than the noise floor on purpose: any drop has to be looked at by a person. The report shows the CI so the reviewer can tell "probably real" from "could be noise".
- **The yardstick stays fixed.** The gate refuses to compare runs from different golden-set fingerprints. A dataset change has to ship with a re-frozen baseline (`make baseline`) in the same PR.
- **The pytest version.** `tests/test_regression.py` asserts both outcomes: production holds the baseline, and `bad_change` fails the gate. A future edit that weakens the gate breaks the test suite.
- **Cross-platform drift.** Embeddings computed on a Linux runner can differ slightly from a laptop's. If the first CI run disagrees with the committed baseline, run the workflow manually with `update_baseline`, download the artifact and commit it as `baselines/production.json`.

## What the gate refuses to compare (added after the audit)

An audit found that the original gate trusted each run's stored summary and only pinned the golden set. Two incomparable candidates could pass:

| candidate | before the fix | now |
|---|---|---|
| evaluated on only its easy queries | **PASS** (+4.0 pts) | refused: query sets differ |
| run against a corpus with the hard distractors deleted | **PASS** | refused: corpus fingerprint differs |
| zero queries evaluated | crashed with a `ValueError` (failed by accident) | refused with an explicit error |
| stored summary disagrees with its per-query rows | used the summary | the summary is ignored; scores are recomputed from per-query rows |

Every refusal exits non-zero, so CI fails closed. Each case has a regression test in `tests/test_gate.py`. A legitimate corpus or golden-set change is still possible: re-freeze the baseline in the same PR (`make baseline`), or pass `--allow-corpus-change` / `--allow-dataset-change` explicitly.
