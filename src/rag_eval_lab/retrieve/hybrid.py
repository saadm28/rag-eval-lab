"""Hybrid retrieval: fuse keyword and dense rankings with Reciprocal Rank Fusion.

RRF scores each item by sum(1 / (k + rank)) across rankings. It needs no score
normalisation, which matters because BM25 and cosine scores live on different
scales. k=60 is the value from the original paper (Cormack et al., 2009).
"""

from collections import defaultdict

from rag_eval_lab.chunk.base import Chunk
from rag_eval_lab.retrieve.base import Ranking, Retriever

RRF_K = 60


def rrf(rankings: list[Ranking], k: int = RRF_K) -> Ranking:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking, start=1):
            scores[idx] += 1.0 / (k + rank)
    # Ties broken by index so results are deterministic.
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    def __init__(self, retrievers: list[Retriever], depth: int = 100):
        self.retrievers = retrievers
        self.depth = depth
        self.name = "hybrid:" + "+".join(r.name for r in retrievers)

    def index(self, chunks: list[Chunk]) -> None:
        for r in self.retrievers:
            r.index(chunks)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        per_retriever = [r.search(queries, max(k, self.depth)) for r in self.retrievers]
        return [rrf(list(rankings))[:k] for rankings in zip(*per_retriever, strict=True)]
