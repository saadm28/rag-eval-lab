"""Run one retrieval configuration end to end and score it per question.

parse (cached) -> chunk -> index -> search -> rank pages -> metrics

Each run is saved as JSON under results/runs/ and committed, so every table and
chart can be rebuilt from the repo without re-running any model.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

from rag_eval_lab import config
from rag_eval_lab.attribution import attribute, page_readable
from rag_eval_lab.chunk import chunk_corpus, get_chunker
from rag_eval_lab.data import PageKey, load_docs, load_gold, load_pages, load_queries
from rag_eval_lab.metrics import score_question
from rag_eval_lab.parse import get_parser, parse_corpus
from rag_eval_lab.retrieve.base import Retriever, rank_pages

SEARCH_DEPTH = 100  # chunks retrieved per question; enough for >10 distinct pages
KEEP_PAGES = 50  # ranked pages stored per question, for failure attribution
CACHE_DIR = config.DATA_DIR / "cache"
RESULTS_DIR = config.REPO_ROOT / "results" / "runs"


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


def _doc_embed_seconds(retriever) -> float:
    """True document-embedding time for any dense component (0 if none)."""
    embedder = getattr(retriever, "embedder", None)
    total = getattr(embedder, "doc_embed_seconds", 0.0)
    for child in [*getattr(retriever, "retrievers", []), getattr(retriever, "base", None)]:
        if child is not None:
            total += _doc_embed_seconds(child)
    return total


def run_id(parser: str, chunker: str, retriever: str) -> str:
    safe = retriever.replace(":", "-").replace(">", "_")
    return f"{parser}__{chunker}__{safe}"


@dataclass
class RunResult:
    parser: str
    chunker: str
    retriever: str
    n_chunks: int
    n_pages: int
    parse_seconds: float  # whole corpus, from the parse cache
    embed_seconds: float  # whole corpus, document embeddings (0 for BM25)
    index_seconds: float  # wall time to build the index in this run
    query_seconds: list[float] = field(repr=False)  # per question, in query order
    per_question: dict[int, dict[str, float | None]] = field(repr=False)
    ranked: dict[int, list[tuple[str, int]]] = field(repr=False)  # top KEEP_PAGES pages
    failure: dict[int, str | None] = field(repr=False)  # see attribution.py

    @property
    def id(self) -> str:
        return run_id(self.parser, self.chunker, self.retriever)

    def summary(self) -> dict[str, float]:
        """Mean of each metric over the questions where it is defined (NaN if none)."""
        metrics = next(iter(self.per_question.values())).keys()
        out = {}
        for m in metrics:
            values = [v for s in self.per_question.values() if (v := s[m]) is not None]
            out[m] = mean(values) if values else float("nan")
        return out

    def save(self, results_dir: Path = RESULTS_DIR) -> Path:
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / f"{self.id}.json"
        path.write_text(json.dumps(asdict(self), separators=(",", ":")))
        return path

    @classmethod
    def load(cls, path: Path) -> "RunResult":
        d = json.loads(path.read_text())
        d["per_question"] = {int(k): v for k, v in d["per_question"].items()}
        d["ranked"] = {int(k): [tuple(p) for p in v] for k, v in d["ranked"].items()}
        d["failure"] = {int(k): v for k, v in d["failure"].items()}
        return cls(**d)


def load_results(results_dir: Path = RESULTS_DIR) -> dict[str, RunResult]:
    return {r.id: r for r in map(RunResult.load, sorted(results_dir.glob("*.json")))}


def run(parser_name: str, chunker_name: str, retriever_name: str) -> RunResult:
    pages = load_pages()
    queries = load_queries()
    gold = load_gold({q.query_id for q in queries}, pages)
    doc_ids = sorted(load_docs())

    docs = parse_corpus(
        get_parser(parser_name), config.RAW_DIR / "pdfs", doc_ids, CACHE_DIR / "parsed"
    )
    chunks = chunk_corpus(docs, get_chunker(chunker_name))

    retriever = get_retriever(retriever_name)
    start = time.perf_counter()
    retriever.index(chunks)
    index_seconds = time.perf_counter() - start

    # Warm-up query: the first call loads model weights, which isn't query latency.
    retriever.search([queries[0].text], k=SEARCH_DEPTH)

    parsed_text = {PageKey(p.doc_id, p.page): p.text for d in docs.values() for p in d.pages}
    reference = {p.key: p.markdown for p in pages.values()}

    def readable(key: PageKey) -> bool:
        return page_readable(parsed_text.get(key, ""), reference.get(key))

    per_question, ranked, failure, query_seconds = {}, {}, {}, []
    for q in queries:  # one at a time, so latency is per question as a user would see it
        start = time.perf_counter()
        (ranking,) = retriever.search([q.text], k=SEARCH_DEPTH)
        query_seconds.append(time.perf_counter() - start)
        top = rank_pages(ranking, chunks)[:KEEP_PAGES]
        per_question[q.query_id] = score_question(top, gold[q.query_id])
        ranked[q.query_id] = [tuple(p) for p in top]
        failure[q.query_id] = attribute(top, gold[q.query_id], readable)

    return RunResult(
        parser=parser_name,
        chunker=chunker_name,
        retriever=retriever_name,
        n_chunks=len(chunks),
        n_pages=sum(len(d.pages) for d in docs.values()),
        parse_seconds=sum(d.seconds for d in docs.values()),
        embed_seconds=_doc_embed_seconds(retriever),
        index_seconds=index_seconds,
        query_seconds=query_seconds,
        per_question=per_question,
        ranked=ranked,
        failure=failure,
    )
