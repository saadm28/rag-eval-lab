"""Second-stage reranking with a local cross-encoder."""

from typing import Protocol

from rag_eval_lab.chunk.base import Chunk
from rag_eval_lab.retrieve.base import Ranking, Retriever

RERANKER_ID = "BAAI/bge-reranker-v2-m3"
RERANKER_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    name = "bge-reranker-v2-m3"

    def __init__(self, max_length: int = 512, batch_size: int = 16):
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            from rag_eval_lab.retrieve.dense import best_device

            self._model = CrossEncoder(
                RERANKER_ID,
                revision=RERANKER_REVISION,
                max_length=self.max_length,
                device=best_device(),
            )
        scores = self._model.predict(
            [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]


class RerankRetriever:
    """Retrieve `depth` candidates with `base`, then reorder them with `reranker`."""

    def __init__(self, base: Retriever, reranker: Reranker, depth: int = 50):
        self.base = base
        self.reranker = reranker
        self.depth = depth
        self.name = f"{base.name}>rerank:{reranker.name}"
        self._chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self.base.index(chunks)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        out = []
        for query, candidates in zip(queries, self.base.search(queries, self.depth), strict=True):
            ids = [idx for idx, _ in candidates]
            scores = self.reranker.score(query, [self._chunks[i].text for i in ids])
            reranked = sorted(zip(ids, scores, strict=True), key=lambda x: (-x[1], x[0]))
            out.append(reranked[:k])
        return out
