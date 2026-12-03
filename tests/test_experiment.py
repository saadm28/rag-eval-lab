import pytest

from rag_eval_lab.experiment import get_retriever, run


def test_get_retriever_builds_named_retrievers():
    assert get_retriever("bm25").name == "bm25"
    pytest.importorskip("sentence_transformers")
    assert get_retriever("dense:bge-small").name == "dense:bge-small"
    assert get_retriever("hybrid:bge-small").name == "hybrid:bm25+dense:bge-small"
    assert get_retriever("rerank:bm25").name == "bm25>rerank:bge-reranker-v2-m3"


def test_unknown_retriever_is_rejected():
    with pytest.raises(ValueError, match="unknown retriever"):
        get_retriever("telepathy")


@pytest.mark.data
def test_bm25_run_on_real_data_scores_every_question():
    res = run("vidore_md", "page", "bm25")
    assert len(res.per_question) == 309
    summary = res.summary()
    assert 0.3 < summary["recall@5"] < 0.7  # sanity band around the observed 0.45
    # full-answer metrics skip the 87 questions without a score-2 page
    assert sum(s["full_hit@5"] is None for s in res.per_question.values()) == 87
