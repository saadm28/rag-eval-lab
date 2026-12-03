import hashlib
import re

import numpy as np
import pytest

from rag_eval_lab.chunk.base import Chunk
from rag_eval_lab.data.models import PageKey
from rag_eval_lab.retrieve import HybridRetriever, rank_pages, rrf
from rag_eval_lab.retrieve.base import top_k
from rag_eval_lab.retrieve.bm25 import BM25Retriever
from rag_eval_lab.retrieve.dense import CachedEmbedder, DenseRetriever
from rag_eval_lab.retrieve.rerank import RerankRetriever

TEXTS = [
    "Common Equity Tier 1 capital ratio was 15.7 percent",
    "Net interest income increased due to higher rates",
    "The firm repurchased common stock under its buyback program",
    "Liquidity coverage ratio remained above regulatory minimums",
]
CHUNKS = [Chunk(f"bank:{i}", "bank", (i,), t) for i, t in enumerate(TEXTS)]


class FakeEmbedder:
    """Bag-of-words hashing embedder: deterministic, no model download."""

    name = "fake"

    def __init__(self):
        self.calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(64, dtype=np.float32)
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        return v / (np.linalg.norm(v) or 1)

    def embed_documents(self, texts):
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])

    embed_queries = embed_documents


class LengthReranker:
    """Prefers shorter texts, so its effect on order is easy to predict."""

    name = "length"

    def score(self, query, texts):
        return [-len(t) for t in texts]


def test_top_k_sorts_and_truncates():
    assert top_k(np.array([0.1, 0.9, 0.5]), 2) == [(1, pytest.approx(0.9)), (2, pytest.approx(0.5))]
    assert top_k(np.array([0.1]), 5) == [(0, pytest.approx(0.1))]
    assert top_k(np.array([]), 3) == []


def test_rank_pages_dedupes_and_keeps_order():
    chunks = [
        Chunk("a", "bank", (3,), ""),
        Chunk("b", "bank", (3, 4), ""),
        Chunk("c", "other", (3,), ""),
    ]
    assert rank_pages([(1, 1.0), (0, 0.9), (2, 0.8)], chunks) == [
        PageKey("bank", 3),
        PageKey("bank", 4),
        PageKey("other", 3),
    ]


def test_rrf_hand_computed():
    fused = rrf([[(0, 9.0), (1, 8.0)], [(1, 0.9), (2, 0.8)]], k=60)
    assert [idx for idx, _ in fused] == [1, 0, 2]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_bm25_finds_the_matching_chunk():
    r = BM25Retriever()
    r.index(CHUNKS)
    (ranking,) = r.search(["What was the CET1 capital ratio?"], k=2)
    assert ranking[0][0] == 0


def test_bm25_handles_stopword_only_queries():
    r = BM25Retriever()
    r.index(CHUNKS)
    (ranking,) = r.search(["what is the"], k=2)
    assert len(ranking) == 2


def test_dense_retriever_with_fake_embedder():
    r = DenseRetriever(FakeEmbedder())
    r.index(CHUNKS)
    (ranking,) = r.search(["stock buyback program"], k=1)
    assert ranking[0][0] == 2


def test_cached_embedder_reuses_document_vectors_and_their_timing(tmp_path):
    inner = FakeEmbedder()
    cached = CachedEmbedder(inner, tmp_path)
    first = cached.embed_documents(TEXTS)
    first_seconds = cached.doc_embed_seconds
    second = cached.embed_documents(TEXTS)
    assert inner.calls == 1
    np.testing.assert_array_equal(first, second)
    assert cached.doc_embed_seconds == pytest.approx(first_seconds, abs=1e-3)
    cached.embed_documents(TEXTS[:2])  # different batch -> new entry
    assert inner.calls == 2


def test_cached_embedder_never_caches_queries(tmp_path):
    inner = FakeEmbedder()
    cached = CachedEmbedder(inner, tmp_path)
    cached.embed_queries(["q"])
    cached.embed_queries(["q"])
    assert inner.calls == 2


def test_hybrid_combines_both_retrievers():
    r = HybridRetriever([BM25Retriever(), DenseRetriever(FakeEmbedder())])
    r.index(CHUNKS)
    (ranking,) = r.search(["liquidity coverage ratio"], k=3)
    assert ranking[0][0] == 3
    assert len(ranking) == 3


def test_reranker_reorders_candidates():
    r = RerankRetriever(BM25Retriever(), LengthReranker(), depth=4)
    r.index(CHUNKS)
    (ranking,) = r.search(["ratio income stock"], k=4)
    lengths = [len(TEXTS[i]) for i, _ in ranking]
    assert lengths == sorted(lengths)
