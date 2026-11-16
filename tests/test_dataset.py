import json

import pytest

from groundtruth.dataset import (DatasetError, append_review, fingerprint, load_golden, load_reviews,
                                 review_summary)

from .conftest import ROOT

GOLDEN = ROOT / "data" / "golden" / "golden_v1.jsonl"


def test_shipped_golden_set_is_valid(docs):
    qs = load_golden(GOLDEN, docs)
    assert len(qs) == 100
    assert len({q.qid for q in qs}) == 100
    for q in qs:
        for p in q.passages:
            assert docs[p.doc_id].text[p.start:p.end] == p.quote
            assert not docs[p.doc_id].meta.get("synthetic"), "gold must come from real authority, not distractors"


def _write(tmp_path, recs):
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    return p


def test_quote_not_verbatim_fails_loudly(tmp_path, docs):
    p = _write(tmp_path, [{"qid": "x", "category": "doctrine", "query": "q",
                           "passages": [{"doc_id": "op-ravel-2012", "quote": "this sentence is not there", "grade": 2}]}])
    with pytest.raises(DatasetError, match="quote not found"):
        load_golden(p, docs)


def test_multi_passage_needs_two_documents(tmp_path, docs):
    quote = "Force majeure is a creature of contract, not of common law."
    p = _write(tmp_path, [{"qid": "x", "category": "multi_passage", "query": "q",
                           "passages": [{"doc_id": "op-ravel-2012", "quote": quote, "grade": 2}]}])
    with pytest.raises(DatasetError, match="at least two documents"):
        load_golden(p, docs)


def test_needs_grade_two_and_known_category(tmp_path, docs):
    quote = "Force majeure is a creature of contract, not of common law."
    p = _write(tmp_path, [{"qid": "x", "category": "vibes", "query": "q",
                           "passages": [{"doc_id": "op-ravel-2012", "quote": quote, "grade": 1}]}])
    with pytest.raises(DatasetError) as e:
        load_golden(p, docs)
    assert "unknown category" in str(e.value) and "grade-2" in str(e.value)


def test_review_ledger_tracks_dataset_version(tmp_path, docs):
    qs = load_golden(GOLDEN, docs)[:3]
    ledger = tmp_path / "reviews.jsonl"
    fp = fingerprint(GOLDEN)
    append_review(ledger, qs[0].qid, "accepted", "A. Reviewer", fp)
    append_review(ledger, qs[1].qid, "accepted", "A. Reviewer", "old-version")
    append_review(ledger, qs[0].qid, "needs_edit", "B. Reviewer", fp, "grade looks wrong")  # last write wins
    s = review_summary(qs, load_reviews(ledger), fp)
    assert s == {"accepted": 0, "rejected": 0, "needs_edit": 1, "unreviewed": 1, "stale": 1, "total": 3}


def test_empty_golden_set_is_rejected(tmp_path, docs):
    p = tmp_path / "empty.jsonl"
    p.write_text("\n")
    with pytest.raises(DatasetError, match="empty"):
        load_golden(p, docs)


def test_duplicate_gold_passage_is_rejected(tmp_path, docs):
    quote = "Force majeure is a creature of contract, not of common law."
    p = _write(tmp_path, [{"qid": "x", "category": "doctrine", "query": "q",
                           "passages": [{"doc_id": "op-ravel-2012", "quote": quote, "grade": 2},
                                        {"doc_id": "op-ravel-2012", "quote": quote, "grade": 2}]}])
    with pytest.raises(DatasetError, match="duplicate gold passage"):
        load_golden(p, docs)


def test_corpus_fingerprint_changes_when_a_document_is_removed(tmp_path):
    import shutil

    from groundtruth.corpus import corpus_fingerprint

    src = ROOT / "data" / "corpus"
    dst = tmp_path / "corpus"
    shutil.copytree(src, dst)
    before = corpus_fingerprint(dst)
    next(dst.glob("generated/*.md")).unlink()
    assert corpus_fingerprint(dst) != before
    assert corpus_fingerprint(src) == corpus_fingerprint(src)
