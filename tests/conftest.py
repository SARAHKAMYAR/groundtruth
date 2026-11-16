from pathlib import Path

import pytest

from groundtruth.corpus import Document, load_corpus

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def docs():
    return load_corpus(ROOT / "data" / "corpus")


@pytest.fixture
def tiny_doc():
    text = ("Wex. Rev. Stat. § 12-415 governs fault. The court in No. A-11-0562 agreed. "
            "We hold that the rule applies.\n\nA second paragraph follows here. It has two sentences.\n")
    return Document("tiny", "Tiny v. Test", text, {"doc_id": "tiny", "court": "Wexford Court of Appeals",
                                                   "docket": "No. A-1", "date": "2020-01-01"})


def make_run(name, fp, per_query, by_cat=None):
    """Minimal run dict for gate/report tests: per_query = {qid: recall@10}."""
    qs = [{"qid": q, "category": "doctrine", "query": q, "metrics": {"recall@10": v, "mrr@10": v},
           "missed_passages": [], "retrieved": [], "first_hit_rank": 1} for q, v in per_query.items()]
    mean = sum(per_query.values()) / len(per_query)
    return {"schema": "groundtruth.run/v1", "config": {"name": name, "description": ""},
            "meta": {"dataset_fingerprint": fp, "corpus_fingerprint": "corpus-1"},
            "overall": {"recall@10": mean, "mrr@10": mean},
            "by_category": by_cat or {"doctrine": {"recall@10": mean, "n": len(qs)}},
            "latency_ms": {"p50": 1, "p95": 2}, "queries": qs}
