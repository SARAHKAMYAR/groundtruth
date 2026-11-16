# Error analysis: the five queries `production` still fails

Run: `runs/production.json` · dataset `efbf4650aa5a81b8` · reproduce with `groundtruth failures runs/production.json`

"Rank" is where the gold passage lands in each half of the hybrid before fusion, and in the fused list. A dash means it isn't in the top 100.

| query | category | missed | BM25 rank | dense rank | fused rank | root cause |
|---|---|---|---|---|---|---|
| gt-067 | citation | grade 2 + grade 1 | 20 | — | 50 | boilerplate saturation |
| gt-037 | citation | grade 2 | **2** | 52 | 13 | fusion buries a single-retriever hit |
| gt-003 | doctrine | grade 2 | — | **4** | 15 | fusion buries a single-retriever hit |
| gt-009 | citation | grade 1 only | **5** | — | 37 | fusion buries a single-retriever hit |
| gt-041 | multi_passage | grade 1 only | 21 | — | 43 | list-shaped document dilutes the chunk |

Two of the five lose only a supporting (grade 1) passage: the primary authority was retrieved at rank 9 and rank 8. So the failures that would actually leave an attorney without the controlling authority number **three**.

## 1. gt-067: "Wex. R. Civ. P. 26(b)(3)"

**What happened.** The rule's text lives in *Ferrante v. Bluestem Rail*. The same citation string also appears in dozens of cover letters and status reports that mention a discovery dispute in passing. Those documents are short, so BM25's length normalization rewards them. A bare citation also gives the dense model nothing to work with. The opinion lands at BM25 rank 20, behind 19 pieces of correspondence.

**Why it matters.** A bare citation query is how attorneys check "what does this rule say". Correspondence that merely names the rule is the worst possible answer.

**Fix to try.** Add a document-type prior that ranks opinions, statutes and research memos above correspondence and billing whenever the query is citation-shaped. The metadata already exists in front matter.

## 2. gt-037: "Wex. Rev. Stat. § 12-415 comparative negligence"

**What happened.** BM25 ranks the right *Castellano* chunk **2nd**. Dense ranks it 52nd, since embeddings are poor at section numbers. RRF adds the two reciprocal ranks, so a chunk that only one retriever likes (1/62) loses to boilerplate that both rank around 8th (2/68). It lands at 13.

**Note.** This query passed in `hybrid_bge` and regressed when headers went into the BM25 index: the headers lengthened every chunk and shifted BM25's length normalization. It was traded for two docket-number queries that headers fixed. The trade is recorded, not hidden.

**Fix to try.** Route citation-shaped queries (§, rule numbers, docket patterns) to BM25-weighted fusion. Tuning the RRF constant does **not** fix this: recall@10 held between 0.955 and 0.960 for k from 1 to 120.

## 3. gt-003: "who dissented in the fastener salesman noncompete appeal and what would they have done"

**What happened.** The mirror image of gt-037. Dense finds the dissent in *Ingram v. Coldwater* at rank **4**. BM25 never finds it, because the query's words ("fastener salesman", "dissented") barely appear in the dissent paragraph. Fusion drops it to 15, behind scheduling orders that share the generic word "appeal".

**Fix to try.** The same routing idea in reverse: weight dense more heavily for long natural-language questions. More generally, use a fusion rule that guarantees each retriever's top 3 a place in the final top 10 ("protected slots").

## 4. gt-009: "Wex. Rev. Stat. § 22-410(b) earnings threshold" (supporting passage only)

**What happened.** The controlling holding in *Dunmore* was retrieved at rank 9, so the attorney gets the answer. The firm's 2021 memo restating the threshold sits at BM25 rank 5, but dense doesn't find it, and fusion drops it to 37. Same mechanism as gt-037.

**Why it's worth fixing anyway.** That memo applies the rule to a real client, and that's often what the attorney actually wants.

## 5. gt-041: latent water leak, when does the clock start (supporting passage only)

**What happened.** The primary holding (*Whitcombe*, discovery rule) was retrieved at rank 8. The missed passage is one line in the firm's limitations-periods reference memo. That memo is a list: personal injury, wrongful death, medical negligence, real property, repose, contracts, defamation, and more, each a separate rule. A 256-word chunk mixes six unrelated limitations rules, so its embedding resembles none of them. BM25 sees the one relevant line diluted by every other entry.

**Fix to try.** Structure-aware chunking for list-shaped reference documents, with one entry per chunk. The memo's line structure makes this a parser rule, not a model change.

## What the five have in common

- **Retrieval, not generation.** Every failure here happens before the language model sees anything. No prompt change can fix them. That's why retrieval metrics are reported separately from generation metrics.
- **Three of five are a fusion problem.** In each, one retriever got it right and reciprocal rank fusion averaged the answer away. That makes query-aware fusion the most valuable next experiment. It can be measured on this golden set with a single new config file.
- **None is a data error.** Each of the five gold passages was re-read against its source document during this analysis, and every one is a correct answer to its query. That still needs an attorney's sign-off through `groundtruth review`.
