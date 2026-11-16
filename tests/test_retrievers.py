from groundtruth.corpus import Chunk
from groundtruth.retrievers import BM25, Hybrid, tokenize


def test_tokenizer_keeps_citations_intact():
    assert "22-410" in tokenize("Wex. Rev. Stat. § 22-410(b)")
    assert "3:15-cv-02218" in tokenize("No. 3:15-cv-02218")
    assert "the" not in tokenize("the rule")


def _chunks(texts):
    return [Chunk(f"c{i}", f"d{i}", 0, len(t), t) for i, t in enumerate(texts)]


def test_bm25_ranks_exact_docket_first():
    ch = _chunks(["scheduling order for discovery deadlines", "No. 3:15-cv-02218 sanctions order",
                  "sanctions and discovery generally discussed"])
    assert BM25(ch).search("3:15-cv-02218", 3)[0][0] == 1


def test_bm25_returns_nothing_for_unknown_terms():
    assert BM25(_chunks(["alpha beta", "gamma delta"])).search("zeta", 5) == []


class Stub:
    def __init__(self, order):
        self.order, self.name = order, "stub"

    def search(self, q, k):
        return [(i, 1.0) for i in self.order[:k]]


def test_rrf_rewards_agreement_between_retrievers():
    h = Hybrid(Stub([0, 1, 2]), Stub([1, 2, 0]), rrf_k=60, depth=3)
    ranked = [i for i, _ in h.search("q", 3)]
    assert ranked[0] == 1  # ranks 2 and 1 beat ranks 1 and 3
    s = dict(h.search("q", 3))
    assert abs(s[1] - (1 / 62 + 1 / 61)) < 1e-12
