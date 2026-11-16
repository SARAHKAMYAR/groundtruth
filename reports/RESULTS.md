# Groundtruth results

Dataset `data/golden/golden_v1.jsonl` (fingerprint `efbf4650aa5a81b8`): 100 queries over 430 documents. Human sign-off: 0/100.

Deltas are recall@10 points vs `baseline` with a 95% paired-bootstrap CI; `*` marks a CI that excludes zero.

| config | recall@5 | recall@10 | mrr@10 | ndcg@10 | words@10 | p95 ms | Δ recall@10 vs ref |
|---|---|---|---|---|---|---|---|
| `baseline` | 0.615 | 0.695 | 0.534 | 0.558 | 1628 | 7 | — |
| `chunk_128` | 0.685 | 0.738 | 0.577 | 0.592 | 1009 | 6 | +4.3 [-4.2, +13.0] |
| `chunk_512` | 0.435 | 0.505 | 0.375 | 0.397 | 1801 | 5 | -19.0 [-28.0, -10.0] * |
| `bm25` | 0.890 | 0.925 | **0.799** | 0.827 | 1867 | 0 | +23.0 [+14.5, +32.0] * |
| `hybrid` | 0.790 | 0.845 | 0.662 | 0.700 | 1759 | 5 | +15.0 [+8.5, +22.0] * |
| `dense_rerank` | 0.720 | 0.745 | 0.648 | 0.657 | 1755 | 698 | +5.0 [-0.5, +10.5] |
| `hybrid_rerank` | 0.860 | 0.900 | 0.760 | 0.787 | 1820 | 885 | +20.5 [+12.0, +29.0] * |
| `dense_bge` | 0.730 | 0.790 | 0.649 | 0.673 | 1771 | 12 | +9.5 [+1.5, +17.5] * |
| `hybrid_bge` | 0.895 | 0.950 | 0.740 | 0.795 | 1864 | 12 | +25.5 [+17.5, +33.5] * |
| `hybrid_bge_128` | 0.795 | 0.875 | 0.676 | 0.719 | 1069 | 16 | +18.0 [+9.5, +27.0] * |
| `hybrid_bge_rerank` | 0.870 | 0.895 | 0.754 | 0.782 | 1836 | 745 | +20.0 [+12.0, +28.5] * |
| `bm25_rerank` | 0.875 | 0.905 | 0.761 | 0.789 | 1830 | 732 | +21.0 [+12.5, +30.0] * |
| `bm25_ctx` | **0.920** | 0.945 | 0.796 | **0.834** | 2021 | 0 | +25.0 [+16.0, +34.0] * |
| `hybrid_bge_ctx` | 0.807 | 0.870 | 0.700 | 0.740 | 2009 | 12 | +17.5 [+9.5, +26.0] * |
| `dense_bge_ctx` | 0.687 | 0.760 | 0.598 | 0.630 | 1903 | 13 | +6.5 [-0.5, +14.0] |
| `production` | 0.885 | **0.960** | 0.737 | 0.794 | 1864 | 12 | +26.5 [+18.5, +35.0] * |
| `bad_change` | 0.875 | 0.905 | 0.769 | 0.800 | 2537 | 11 | +21.0 [+12.0, +30.0] * |

## recall@10 by query category

| config | citation (n=19) | doctrine (n=32) | fact_pattern (n=24) | multi_passage (n=7) | procedural (n=12) | temporal (n=6) |
|---|---|---|---|---|---|---|
| `baseline` | 0.21 | 0.83 | 0.90 | 0.86 | 0.67 | 0.58 |
| `chunk_128` | 0.42 | 0.83 | 0.79 | 0.76 | 0.83 | 0.83 |
| `chunk_512` | 0.13 | 0.56 | 0.79 | 0.50 | 0.33 | 0.58 |
| `bm25` | 0.84 | 0.88 | 1.00 | 0.93 | 1.00 | 1.00 |
| `hybrid` | 0.58 | 0.94 | 0.96 | 0.86 | 0.83 | 0.75 |
| `dense_rerank` | 0.29 | 0.81 | 0.96 | 0.93 | 0.75 | 0.75 |
| `hybrid_rerank` | 0.63 | 0.94 | 1.00 | 0.86 | 1.00 | 1.00 |
| `dense_bge` | 0.32 | 0.97 | 0.96 | 0.86 | 0.58 | 1.00 |
| `hybrid_bge` | 0.82 | 0.97 | 1.00 | 0.93 | 1.00 | 1.00 |
| `hybrid_bge_128` | 0.76 | 0.84 | 0.96 | 0.71 | 1.00 | 1.00 |
| `hybrid_bge_rerank` | 0.61 | 0.94 | 1.00 | 0.86 | 1.00 | 1.00 |
| `bm25_rerank` | 0.66 | 0.94 | 1.00 | 0.86 | 1.00 | 1.00 |
| `bm25_ctx` | 0.95 | 0.88 | 1.00 | 0.93 | 1.00 | 1.00 |
| `hybrid_bge_ctx` | 0.74 | 0.88 | 0.96 | 0.86 | 0.83 | 1.00 |
| `dense_bge_ctx` | 0.29 | 0.91 | 0.92 | 0.79 | 0.75 | 0.83 |
| `production` | 0.87 | 0.97 | 1.00 | 0.93 | 1.00 | 1.00 |
| `bad_change` | 0.74 | 0.97 | 0.96 | 0.93 | 0.83 | 1.00 |

## Configurations

- `baseline`: Production today. Dense MiniLM, 256-word chunks, 1-sentence overlap.
- `chunk_128`: Dense MiniLM, 128-word chunks.
- `chunk_512`: Dense MiniLM, 512-word chunks.
- `bm25`: BM25 only, 256-word chunks.
- `hybrid`: BM25 + dense MiniLM fused with RRF (k=60), 256-word chunks.
- `dense_rerank`: Dense first stage (top 50) reranked by an MS MARCO MiniLM cross-encoder.
- `hybrid_rerank`: Hybrid first stage (top 50) reranked by an MS MARCO MiniLM cross-encoder.
- `dense_bge`: Dense BGE-small-en-v1.5, 256-word chunks.
- `hybrid_bge`: BM25 + dense BGE-small fused with RRF (k=60), 256-word chunks.
- `hybrid_bge_128`: BM25 + dense BGE-small fused with RRF (k=60), 128-word chunks.
- `hybrid_bge_rerank`: Hybrid BM25 + BGE-small (top 50) reranked by an MS MARCO MiniLM cross-encoder.
- `bm25_rerank`: BM25 first stage (top 50) reranked by an MS MARCO MiniLM cross-encoder.
- `bm25_ctx`: BM25 only, 256-word chunks, contextual chunk headers.
- `hybrid_bge_ctx`: Hybrid BM25 + BGE-small, 256-word chunks, contextual chunk headers.
- `dense_bge_ctx`: Dense BGE-small, 256-word chunks, contextual chunk headers.
- `production`: Hybrid BM25 + BGE-small, 256-word chunks, contextual headers in the BM25 index only.
- `bad_change`: PR 'cheaper index' — production with 512-word chunks and no overlap.
