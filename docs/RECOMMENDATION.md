# Recommendation: ship hybrid retrieval with BGE-small, 256-word chunks, no reranker

**To:** Research assistant working group, Hale & Merrow LLP
**Re:** Which retrieval configuration the research assistant should run, and why
**Evidence:** 100-query golden set, fingerprint `efbf4650aa5a81b8`, 430 documents, 16 configurations ([full results](../reports/RESULTS.md))

## The decision

Replace today's retrieval (dense MiniLM, 256-word chunks) with **`configs/production.yaml`**:

- BM25 and BGE-small-en-v1.5, fused with reciprocal rank fusion (k=60)
- 256-word chunks with a one-sentence overlap
- document headers (title, court, docket, date) indexed in BM25 only
- no reranker

| | today (`baseline`) | recommended (`production`) | change |
|---|---|---|---|
| recall@10 | 0.695 | **0.960** | **+26.5 pts**, 95% CI [+18.5, +35.0] |
| MRR@10 | 0.534 | 0.737 | +20.3 pts, CI [+12.8, +28.3] |
| citation queries, recall@10 | 0.21 | 0.87 | the old system could not look up a statute or a docket number |
| words sent to the model (top 10) | 1,628 | 1,864 | +14% context cost |
| p95 retrieval latency (CPU) | 15 ms | 14 ms | no change |

Today's system misses a relevant passage on roughly 3 in 10 queries. The recommended one misses on 4 in 100, and the [error analysis](ERROR_ANALYSIS.md) names all five queries that still fail and why.

## The tradeoff, stated plainly

**The real alternative is plain keyword search with headers (`bm25_ctx`), not today's system.** It scores 0.945 recall@10 with the best MRR in the study (0.796). It needs no embedding model, no GPU, and no vector store, and it answers in under a millisecond. Against it, the recommended configuration:

- **gains +1.5 pts recall@10, which is not statistically distinguishable from zero** (CI [−2.5, +6.0]).
- **loses −5.9 pts MRR@10** (CI [−12.0, +0.0]). The first relevant passage sits lower in the list.
- costs an embedding model, an index to rebuild when documents change, and ~14 ms per query.

So why pay for it? Because of **which** queries each one misses. The hybrid wins on plain-English doctrine questions: recall@10 is 0.97 vs 0.88 on the 32 queries an attorney or paralegal types in their own words ("can a court rewrite an overly broad non-compete instead of throwing the whole thing out"). Keyword search loses those queries because the opinion never uses the user's words. BM25 wins on bare citation lookups, which a person can already do in Westlaw.

A missed precedent is a malpractice conversation, and the generator reads the whole top 10. So I weight **recall over rank position**, and **natural-language questions over citation lookups**. If either of those weightings is wrong for this firm, `bm25_ctx` is the right answer and costs less.

What would change this recommendation: a sample of real query logs showing that most traffic is citation lookups; or a larger golden set (300+ queries) on which the doctrine gap closes.

## What each experiment showed

**Chunk size (dense MiniLM, 128 / 256 / 512 words).**
- 128 words: +4.3 pts recall@10 with 38% less context, but the CI crosses zero ([−4.2, +13.0]).
- 512 words: **−19.0 pts**, significant. MiniLM reads only 256 tokens, so everything past roughly the first 200 words of each chunk is never embedded. Even at 256 words, 8.7% of today's production chunks are already truncated, and the harness now warns about this on every run.
- On the hybrid, 128 words was a significant **−7.5 pts**: multi-passage queries lose context. **Decision: stay at 256.**

**Hybrid vs dense.**
- Hybrid beat dense with both embedders: +15.0 pts over MiniLM-dense and +16.0 over BGE-dense, both significant. The two retrievers fail on different queries. Dense fails citations (0.21–0.32); BM25 fails paraphrase.
- The embedding model mattered about as much as fusion. Swapping MiniLM for BGE-small inside the hybrid raised recall@10 from 0.845 to 0.950.

**Reranker on/off** (MS MARCO MiniLM cross-encoder, top 50).
- On a weak first stage (MiniLM dense), it lifts MRR +11.4 pts.
- On the strong hybrid, it **lowers** recall@10 by 5.5 pts (significant) and adds **~950 ms** at p95. It's a web-search model, and it demotes citation-heavy legal passages: citation recall falls from 0.82 to 0.61.
- **Decision: off.** Revisit only with a reranker fine-tuned on legal text, measured with this harness.

**Contextual headers.** Error analysis showed docket-number queries finding the right opinion but the wrong chunk.
- Headers in **every** index cost 8.0 pts, a significant loss: dense vectors drift toward document-level similarity.
- Headers in **BM25 only** fixed both docket queries and lost one statute query: +1.0 pt, within noise.
- Adopted because it costs nothing at query time, and the mechanism is understood. I'm not claiming the +1.0.

**Fusion constant.** RRF k from 1 to 120 left recall@10 between 0.955 and 0.960. Not tuned: there is no held-out split, and tuning on the eval set would just fit the test.

## Caveats that belong next to the numbers

1. **The golden set isn't signed off yet.** The 100 queries are a seed set written against the corpus and have not been reviewed. `groundtruth review` records attorney sign-off per query, and the report prints the count (currently 0/100). Treat every number here as provisional until an attorney has reviewed the set.
2. **The corpus is a stand-in for the firm's archive.** It has 30 authoritative documents and 400 generated distractors (scheduling orders, intake notes, billing, correspondence). It's realistic in shape but small. On the real archive, the gap between hybrid and BM25 could widen in either direction.
3. **The winner was picked on the same 100 queries it is scored on.** Simulated honest selection (pick the best config on a random half, score it on the other half, 5,000 splits; `scripts/selection_bias.py`) puts the held-out recall@10 of the selected config at **0.948**, against 0.965 on the selection half: about **1.7 points of optimism**. That's a lower bound, because the production config was also shaped by error analysis on all 100 queries. Quote **~0.95** as the expected recall@10 on unseen queries, not 0.960.
4. **100 queries can't resolve differences under about 4 points.** Most CIs here are about ±4–5 pts wide. The CI gate's 1-point threshold is deliberately tighter than that. It's a tripwire that makes a human look at the result. It doesn't prove a regression. Growing the set to 300 queries would roughly halve the interval.
5. **Generation quality hasn't been measured.** A real Gemini run (2026-11-16) generated all 100 answers but judged none before the free-tier quota ran out. The judge-validity check scored 20/21 planted cases correctly (n=7 per case). Treat answer quality as unknown.

## Next steps, in order

1. Have an attorney review the 100 queries (`make review`). Fix or replace anything rejected, then re-run `make eval report` and re-issue this memo.
2. Route citation-shaped queries (statute section, rule number, docket) to BM25-dominant fusion. Four of the five remaining failures are one retriever finding the passage and RRF burying it.
3. Add a document-type prior that ranks authority (opinions, memos) above correspondence for bare citation queries. This addresses gt-067.
4. Grow the golden set to 300 queries mined from real research logs, and keep a held-out split for tuning.
5. Run the generation layer and report the retrieval-failure vs generation-failure split.
