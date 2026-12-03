import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rag_eval_lab.data.models import PageKey
from rag_eval_lab.metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k, score_question

A, B, C, D, E = (PageKey("bank", i) for i in range(5))


def test_recall_hand_computed():
    gold = {A: 2, B: 1, C: 1}
    assert recall_at_k([D, A, E, B], gold, k=2) == pytest.approx(1 / 3)
    assert recall_at_k([D, A, E, B], gold, k=4) == pytest.approx(2 / 3)


def test_full_answer_metrics_only_count_score_2():
    gold = {A: 2, B: 1}
    assert recall_at_k([B], gold, k=1, min_score=2) == 0.0
    assert hit_at_k([B, A], gold, k=2, min_score=2) == 1.0


def test_metrics_return_none_when_no_relevant_pages():
    gold = {A: 1}
    assert recall_at_k([A], gold, k=5, min_score=2) is None
    assert hit_at_k([A], gold, k=5, min_score=2) is None
    assert mrr([A], {}) is None
    assert ndcg_at_k([A], {}, k=5) is None


def test_mrr_uses_first_relevant_rank():
    assert mrr([D, E, B, A], {A: 2, B: 1}) == pytest.approx(1 / 3)
    assert mrr([D, E], {A: 1}) == 0.0


def test_ndcg_hand_computed():
    gold = {A: 2, B: 1}
    # ranked: B (gain 1) at rank 1, A (gain 3) at rank 2
    dcg = 1 / math.log2(2) + 3 / math.log2(3)
    ideal = 3 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k([B, A], gold, k=10) == pytest.approx(dcg / ideal)
    assert ndcg_at_k([A, B], gold, k=10) == pytest.approx(1.0)


def test_score_question_reports_every_metric():
    scores = score_question([A, D], {A: 2, B: 1})
    assert set(scores) == {
        "recall@5",
        "recall@10",
        "hit@5",
        "full_hit@5",
        "full_recall@5",
        "ndcg@10",
        "mrr",
    }
    assert scores["full_hit@5"] == 1.0


# ---- properties ------------------------------------------------------------

pages = st.integers(0, 30).map(lambda i: PageKey("bank", i))
rankings = st.lists(pages, unique=True, max_size=25)
golds = st.dictionaries(pages, st.integers(1, 2), min_size=1, max_size=10)


@given(rankings, golds, st.integers(1, 25))
def test_metrics_are_bounded(ranked, gold, k):
    for value in (recall_at_k(ranked, gold, k), hit_at_k(ranked, gold, k), mrr(ranked, gold)):
        assert 0.0 <= value <= 1.0
    assert 0.0 <= ndcg_at_k(ranked, gold, k) <= 1.0 + 1e-9


@given(rankings, golds, st.integers(1, 24))
def test_recall_and_hit_never_drop_as_k_grows(ranked, gold, k):
    assert recall_at_k(ranked, gold, k) <= recall_at_k(ranked, gold, k + 1)
    assert hit_at_k(ranked, gold, k) <= hit_at_k(ranked, gold, k + 1)


@given(golds)
def test_perfect_ranking_scores_one(gold):
    ideal = sorted(gold, key=lambda p: -gold[p])
    assert ndcg_at_k(ideal, gold, k=len(gold)) == pytest.approx(1.0)
    assert recall_at_k(ideal, gold, k=len(gold)) == 1.0
    assert mrr(ideal, gold) == 1.0


@given(rankings, golds)
def test_hit_agrees_with_recall(ranked, gold):
    assert hit_at_k(ranked, gold, 5) == float(recall_at_k(ranked, gold, 5) > 0)
