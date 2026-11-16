# Golden-set label audit (v1): proposals for attorney review

**Status: proposals only.** None of these changes has been applied. `golden_v1.jsonl` is fingerprinted (`efbf4650aa5a81b8`), every reported number depends on it, and the project's own rule is that labels change only through attorney review. These items should feed `groundtruth review` and a `golden_v2`.

## What was checked, and how

| check | method | result |
|---|---|---|
| quotes resolve verbatim | `groundtruth validate` | 145/145 resolve |
| quote ambiguous within its document | occurrence count per quote | 0 quotes occur twice |
| quote duplicated in another document | verbatim search across all 430 documents | 0 duplicates |
| duplicate gold passage within a query | new validator rule (regression-tested) | 0 |
| gold pointing at a generated distractor | test `test_shipped_golden_set_is_valid` | 0 |
| **missing relevance labels** | authority chunks (not distractors) that ≥3 of 5 strong configs ranked in the top 3 without being gold; each read by hand | **4 clear, 2 possible** (below) |
| query whose correct answer the corpus can't fully give | manual reading of temporal queries | 1 (gt-010) |

## Missing labels: relevant passages not marked gold

Missing labels never change **recall** (its denominator is the gold passages). They do push **MRR and precision down**: when an unlabeled relevant chunk ranks first, the system gets no credit. Reported MRR is therefore a slight underestimate for these queries.

| qid | query (short) | unlabeled passage | proposal |
|---|---|---|---|
| gt-009 | § 22-410(b) earnings threshold | alert-noncompete-2024: the salary floor "rises from $62,000 to $75,000" | add as grade 1. Arguably grade 2, since it is the current threshold |
| gt-014 | alternatives to a noncompete for lower-paid staff | alert-noncompete-2024: non-solicitation and trade-secret protections remain enforceable; consider garden leave | add as grade 1 |
| gt-022 | what can an employee recover by suing over a void noncompete | op-dunmore-2016: § 22-410(f) fee shifting | add as grade 1 |
| gt-078 | why the Okafor summary-judgment motion failed | memo-settlement-okafor-2019: "The court relied heavily on Ms. Rook's deposition testimony…" | add as grade 1 |
| gt-012 | blue-penciling a low-wage noncompete | alert-noncompete-2024: the Pellham reasonable-modification rule "still applies" above the threshold | possible grade 1 (states the converse) |
| gt-079 | common-law claim alongside the whistleblower statute | memo-settlement-okafor-2019: the court "granted it on his common-law wrongful discharge claim" | possible grade 1 (states the outcome, not the rule) |

## Ambiguous query

- **gt-010**, "What is the current salary floor…?" The corpus says the floor is $75,000 from 1 January 2025 and is inflation-adjusted every January from 2026 onward, but no document gives the 2026 figure. The labeled passage is the best answer the corpus has, but "current" isn't fully answerable. **Proposal:** reword to "What salary floor did the 2024 amendments set?", or add a note that a correct answer must flag the inflation adjustment.

## Labels examined and kept

- **gt-018** (hygienist earning $90,000): `memo-noncompete-2021` often ranks first. It's deliberately **not** gold, because its earnings-based reasoning was superseded by the 2024 hygienist carve-out. It's a designed trap.
- **gt-036 / gt-038**: they share a grade-2 passage on purpose. One is a fact pattern; the other asks whether the old rule still applies.
- **gt-054 / gt-055 / gt-057**: they share the Hollis holding; each asks a different question.

## Effect if all four clear proposals were adopted

Recall@10 can't drop, because the existing gold is unchanged. It could rise only if a newly labeled passage were missed. MRR would rise for any query where the new passage ranks above the old gold. None of this is applied, because attorney review is the agreed gate for label changes.
