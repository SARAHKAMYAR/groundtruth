# The golden set: how it's built and how it's kept honest

File: `data/golden/golden_v1.jsonl` · review ledger: `data/golden/reviews_v1.jsonl`

## Record format

```json
{"qid": "gt-013", "category": "multi_passage",
 "query": "If an employer sues to enforce a noncompete that turns out to be void, who pays the lawyers?",
 "passages": [
   {"doc_id": "op-dunmore-2016", "quote": "Finally, § 22-410(f) provides that ...", "grade": 2},
   {"doc_id": "memo-noncompete-2021", "quote": "Worse, § 22-410(f) shifts attorney fees ...", "grade": 1}]}
```

- **Quotes, not chunk IDs.** A gold passage is an exact quote from the source document. At load time it resolves to a character span. A retrieved chunk counts as relevant when it contains at least 50% of that span. That's why one golden set can score 128-word and 512-word indexes fairly, and why a changed chunker can't silently invalidate the labels.
- **Validation is strict.** Every quote must appear verbatim. Every query needs at least one grade-2 passage. Categories come from a fixed list. `multi_passage` queries must cite two or more documents. Gold passages may never point at a generated distractor; a test enforces this. `groundtruth validate` checks all of it and fails loudly.

## Grades

| grade | meaning | example |
|---|---|---|
| 2 | Directly answers the query. An attorney would cite this passage. | the holding itself |
| 1 | Supporting authority: useful, not sufficient on its own. | the firm memo applying the holding |

Recall counts every gold passage. nDCG weights grade 2 twice as heavily as grade 1.

## Categories (and why they exist)

| category | n | what it tests | example |
|---|---|---|---|
| `doctrine` | 32 | plain-language legal questions with little word overlap | "can a court rewrite an overly broad non-compete…" |
| `fact_pattern` | 24 | a client's facts in a layperson's words | "A shopper saw the spilled grapes…" |
| `citation` | 19 | statute sections, rule numbers, docket numbers | "No. S-08-0341" |
| `procedural` | 12 | deadlines, standards, procedural rules | "deadline to file a whistleblower retaliation lawsuit" |
| `multi_passage` | 7 | answers that need two or more documents | "Why did our summary judgment motion in Okafor fail…" |
| `temporal` | 6 | law that changed: overruled, amended, superseded | "Is Ingram v. Coldwater still good law…" |

Per-category reporting is the point. Dense retrieval scored 0.21 on citations while scoring 0.90 on fact patterns, and an average of the two would have hidden both numbers.

Average word overlap between the query and its grade-2 passage, measured to keep the set from favoring keyword search: citation 0.74, doctrine 0.36, procedural 0.32, multi_passage 0.22, temporal 0.19, fact_pattern 0.17.

## Provenance, stated honestly

The corpus is a **stand-in** for the firm's 20-year archive:

- **30 authoritative documents** written for this project: opinions, research memos, a motion, a deposition summary, a client alert, a settlement memo. All cases, statutes, parties and courts are fictional; the jurisdiction is the fictional State of Wexford.
- **400 distractors**, generated deterministically by `scripts/generate_distractors.py` (seed 7): scheduling orders, notices, stipulations, intake notes, billing worksheets, correspondence, status reports. They reuse the same statutes, party names and topics but never contain an answer. A real document system is mostly this kind of material, and it's what makes recall@10 hard.

The 100 queries were written against that corpus as a **seed set**. Writing queries and passages together risks queries that copy the passage's wording. The overlap measurement above checks for that, and the `fact_pattern` and `temporal` categories were written deliberately in a client's vocabulary.

**The set is not human-reviewed yet: 0/100 signed off.** The spec requires attorney review, and this project provides the tooling for it rather than pretending it happened.

## The review loop

```bash
groundtruth mine --out data/golden/candidates.jsonl   # 1. propose passages from real filings
# 2. a person writes a query for each worthwhile candidate, sets category and grades,
#    and appends it to golden_v1.jsonl (bumping the file to golden_v2 for a release)
groundtruth review --reviewer "J. Marchetti"           # 3. an attorney accepts / rejects / flags each query
groundtruth validate                                   # 4. integrity + sign-off count
```

- `mine` pulls sentences that carry a rule of law ("we hold", "provides that", "may not"…) from authoritative documents only, skipping passages that are already gold. A person writes the query. A model never invents question-and-answer pairs in one shot.
- `review` shows each query with every gold passage highlighted in context. It records accepted, rejected or needs_edit, plus a note, the reviewer and a timestamp, in an **append-only ledger**.
- Each review stores the dataset fingerprint it applied to. Editing the golden file marks old sign-offs **stale** rather than silently carrying them forward.

## Versioning rules

1. Results are only comparable on the same fingerprint (sha256 of the golden file). The CI gate refuses to compare across fingerprints.
2. A change to the golden set ships with a regenerated `baselines/production.json` **in the same pull request** (`make baseline`).
3. Never edit a released version in place to "fix" a failing query. Change it only when review finds the label itself is wrong, and record why in the ledger note.
