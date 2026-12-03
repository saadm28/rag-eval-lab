"""Smoke tests for the real local models. Run with `uv run pytest -m models`.

They download open weights from Hugging Face on first run (~6 GB in total).
"""

import numpy as np
import pytest

from rag_eval_lab.retrieve.dense import EMBEDDERS, SentenceTransformerEmbedder

pytestmark = pytest.mark.models
pytest.importorskip("sentence_transformers")

DOCS = [
    "The Common Equity Tier 1 capital ratio was 15.7% at December 31, 2024.",
    "The company opened new branches and expanded its retail footprint.",
]
QUERY = "What was the CET1 ratio at year end?"


@pytest.mark.parametrize("name", sorted(EMBEDDERS))
def test_embedder_ranks_the_relevant_text_first(name):
    emb = SentenceTransformerEmbedder(name)
    docs = emb.embed_documents(DOCS)
    query = emb.embed_queries([QUERY])
    assert docs.shape[0] == 2
    assert docs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-3)
    scores = (query @ docs.T)[0]
    assert scores[0] > scores[1]


def test_reranker_ranks_the_relevant_text_first():
    from rag_eval_lab.retrieve.rerank import CrossEncoderReranker

    scores = CrossEncoderReranker().score(QUERY, DOCS)
    assert scores[0] > scores[1]
