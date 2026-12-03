"""BM25 keyword search (bm25s, English stopwords + Snowball stemming)."""

import bm25s
import numpy as np
import Stemmer

from rag_eval_lab.chunk.base import Chunk
from rag_eval_lab.retrieve.base import Ranking, top_k


class BM25Retriever:
    name = "bm25"

    def __init__(self):
        self._stemmer = Stemmer.Stemmer("english")
        self._bm25: bm25s.BM25 | None = None
        self._n = 0

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(
            texts, stopwords="en", stemmer=self._stemmer, return_ids=False, show_progress=False
        )

    def index(self, chunks: list[Chunk]) -> None:
        self._bm25 = bm25s.BM25()
        self._bm25.index(self._tokenize([c.text for c in chunks]), show_progress=False)
        self._n = len(chunks)

    def search(self, queries: list[str], k: int) -> list[Ranking]:
        assert self._bm25 is not None, "call index() first"
        out = []
        for tokens in self._tokenize(queries):
            # A query of only stopwords has no terms: every chunk scores 0.
            scores = self._bm25.get_scores(tokens) if tokens else np.zeros(self._n)
            out.append(top_k(np.asarray(scores), k))
        return out
