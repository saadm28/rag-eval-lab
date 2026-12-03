"""Retriever interface and conversion from ranked chunks to ranked pages."""

from typing import Protocol

from rag_eval_lab.chunk.base import Chunk
from rag_eval_lab.data.models import PageKey

# (chunk index, score), best first
Ranking = list[tuple[int, float]]


class Retriever(Protocol):
    name: str

    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, queries: list[str], k: int) -> list[Ranking]: ...


def rank_pages(ranking: Ranking, chunks: list[Chunk]) -> list[PageKey]:
    """Distinct pages in the order their chunks were retrieved.

    A chunk that spans two pages contributes both, at its rank. Metrics are
    computed on pages because that is what the gold labels mark.
    """
    seen: set[PageKey] = set()
    pages: list[PageKey] = []
    for idx, _ in ranking:
        chunk = chunks[idx]
        for p in chunk.pages:
            key = PageKey(chunk.doc_id, p)
            if key not in seen:
                seen.add(key)
                pages.append(key)
    return pages


def top_k(scores, k: int) -> Ranking:
    """Indices and scores of the k highest values in a 1-D numpy array."""
    import numpy as np

    k = min(k, len(scores))
    if k == 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]
