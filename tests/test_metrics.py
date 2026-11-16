import math

import pytest

from groundtruth.corpus import Chunk
from groundtruth.dataset import GoldPassage
from groundtruth.metrics import coverage, paired_bootstrap, percentile, score_query


def C(doc, s, e, words=10):
    return Chunk(f"{doc}#{s}", doc, s, e, " ".join(["w"] * words))


G1 = GoldPassage("d1", "x", 2, 100, 200)
G2 = GoldPassage("d2", "y", 1, 0, 50)


def test_coverage_is_span_overlap_within_same_document():
    assert coverage(C("d1", 0, 150), G1) == 0.5
    assert coverage(C("d1", 0, 1000), G1) == 1.0
    assert coverage(C("d9", 0, 1000), G1) == 0.0
    assert coverage(C("d1", 300, 400), G1) == 0.0


def test_score_query_hand_computed():
    ranked = [C("d9", 0, 10), C("d1", 90, 210), C("d1", 95, 205), C("d2", 0, 50)]
    m = score_query(ranked, [G1, G2], ks=(1, 3, 10))
    assert m["first_hit_rank"] == 2
    assert m["recall@1"] == 0 and m["recall@3"] == 0.5 and m["recall@10"] == 1.0
    assert m["mrr@10"] == 0.5
    assert m["precision@3"] == pytest.approx(2 / 3)
    # novelty: the duplicate chunk at rank 3 earns nothing; G1 (grade 2) at rank 2, G2 (grade 1) at rank 4
    dcg = 2 / math.log2(3) + 1 / math.log2(5)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert m["ndcg@10"] == pytest.approx(dcg / idcg)
    assert m["words@3"] == 30
    assert m["missed"] == []


def test_min_coverage_threshold():
    ranked = [C("d1", 0, 140)]  # covers 40% of G1
    assert score_query(ranked, [G1], ks=(10,))["recall@10"] == 0
    assert score_query(ranked, [G1], ks=(10,), min_coverage=0.4)["recall@10"] == 1


def test_ndcg_clipped_when_one_chunk_covers_everything():
    ranked = [C("d1", 0, 1000)]
    g = [G1, GoldPassage("d1", "z", 2, 300, 400)]
    assert score_query(ranked, g, ks=(10,))["ndcg@10"] == 1.0


def test_paired_bootstrap_detects_clear_win_and_noise():
    a = [0.0] * 50 + [1.0] * 50
    assert paired_bootstrap(a, [1.0] * 100)["significant"]
    noisy = paired_bootstrap(a, a[1:] + a[:1])
    assert not noisy["significant"]
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)


def test_empty_ranking_scores_zero_and_reports_misses():
    m = score_query([], [G1, G2], ks=(10,))
    assert m["recall@10"] == m["mrr@10"] == m["ndcg@10"] == m["precision@10"] == 0.0
    assert m["first_hit_rank"] is None and m["missed"] == [0, 1]


def test_query_without_gold_is_an_error_not_a_division_by_zero():
    with pytest.raises(ValueError, match="at least one gold passage"):
        score_query([C("d1", 0, 10)], [], ks=(10,))


def test_short_ranking_counts_missing_slots_as_non_relevant():
    m = score_query([C("d1", 90, 210)], [G1], ks=(10,))
    assert m["precision@10"] == pytest.approx(0.1) and m["recall@10"] == 1.0
