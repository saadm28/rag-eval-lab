"""Run one retrieval configuration end to end and score it per question.

parse (cached) -> chunk -> index -> search -> rank pages -> metrics
"""

import time
from dataclasses import dataclass, field
from statistics import mean

from rag_eval_lab import config
from rag_eval_lab.chunk import chunk_corpus, get_chunker
from rag_eval_lab.data import load_docs, load_gold, load_pages, load_queries
from rag_eval_lab.metrics import score_question
from rag_eval_lab.parse import get_parser, parse_corpus
from rag_eval_lab.retrieve.base import Retriever, rank_pages

SEARCH_DEPTH = 100  # chunks retrieved per question; enough for >10 distinct pages
CACHE_DIR = config.DATA_DIR / "cache"


def get_retriever(name: str) -> Retriever:
    """bm25 | dense:<embedder> | hybrid:<embedder> | rerank:<any of the above>"""
    if name.startswith("rerank:"):
        from rag_eval_lab.retrieve.rerank import CrossEncoderReranker, RerankRetriever

        return RerankRetriever(get_retriever(name.removeprefix("rerank:")), CrossEncoderReranker())
    if name == "bm25":
        from rag_eval_lab.retrieve.bm25 import BM25Retriever

        return BM25Retriever()
    kind, _, embedder = name.partition(":")
    if kind in ("dense", "hybrid") and embedder:
        from rag_eval_lab.retrieve.dense import (
            CachedEmbedder,
            DenseRetriever,
            SentenceTransformerEmbedder,
        )

        inner = SentenceTransformerEmbedder(embedder)
        dense = DenseRetriever(
            CachedEmbedder(inner, CACHE_DIR / "embeddings", version=inner.spec.revision)
        )
        if kind == "dense":
            return dense
        from rag_eval_lab.retrieve.bm25 import BM25Retriever
        from rag_eval_lab.retrieve.hybrid import HybridRetriever

        return HybridRetriever([BM25Retriever(), dense])
    raise ValueError(f"unknown retriever {name!r}")


@dataclass
class RunResult:
    parser: str
    chunker: str
    retriever: str
    n_chunks: int
    parse_seconds_per_page: float
    index_seconds: float
    query_seconds: list[float]  # per question
    per_question: dict[int, dict[str, float | None]] = field(repr=False)

    def summary(self) -> dict[str, float]:
        metrics = next(iter(self.per_question.values())).keys()
        out = {}
        for m in metrics:
            values = [s[m] for s in self.per_question.values() if s[m] is not None]
            out[m] = mean(values)
        return out


def run(parser_name: str, chunker_name: str, retriever_name: str) -> RunResult:
    pages = load_pages()
    queries = load_queries()
    gold = load_gold({q.query_id for q in queries}, pages)
    doc_ids = sorted(load_docs())

    docs = parse_corpus(
        get_parser(parser_name), config.RAW_DIR / "pdfs", doc_ids, CACHE_DIR / "parsed"
    )
    n_pages = sum(len(d.pages) for d in docs.values())
    chunks = chunk_corpus(docs, get_chunker(chunker_name))

    retriever = get_retriever(retriever_name)
    start = time.perf_counter()
    retriever.index(chunks)
    index_seconds = time.perf_counter() - start

    per_question, query_seconds = {}, []
    for q in queries:  # one at a time, so latency is per question as a user would see it
        start = time.perf_counter()
        (ranking,) = retriever.search([q.text], k=SEARCH_DEPTH)
        query_seconds.append(time.perf_counter() - start)
        per_question[q.query_id] = score_question(rank_pages(ranking, chunks), gold[q.query_id])

    return RunResult(
        parser=parser_name,
        chunker=chunker_name,
        retriever=retriever_name,
        n_chunks=len(chunks),
        parse_seconds_per_page=sum(d.seconds for d in docs.values()) / n_pages,
        index_seconds=index_seconds,
        query_seconds=query_seconds,
        per_question=per_question,
    )
