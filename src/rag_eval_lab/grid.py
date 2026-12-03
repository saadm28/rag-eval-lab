"""The experiment plan, fixed before looking at results.

One factor changes at a time from the baseline. Each variant is compared with
the baseline on the primary metric, and the p-values for these planned
comparisons are Holm-corrected together. Anything decided after seeing results
(e.g. a "best stack" combining track winners) is reported as exploratory.
"""

from dataclasses import dataclass

PRIMARY_METRIC = "recall@5"


@dataclass(frozen=True)
class Config:
    track: str
    parser: str
    chunker: str
    retriever: str
    label: str


BASELINE = Config("baseline", "docling", "recursive_400", "dense:qwen3-0.6b", "Baseline")


def _vary(track: str, label: str, **changes: str) -> Config:
    fields = {
        "parser": BASELINE.parser,
        "chunker": BASELINE.chunker,
        "retriever": BASELINE.retriever,
    }
    return Config(track, label=label, **(fields | changes))


PLANNED = [
    # A. parsing
    _vary("A. Parser", "Dataset OCR text (reference)", parser="vidore_md"),
    _vary("A. Parser", "PyMuPDF4LLM (rule-based)", parser="pymupdf4llm"),
    # B. chunking
    _vary("B. Chunking", "Recursive, 200 tokens", chunker="recursive_200"),
    _vary("B. Chunking", "Recursive, 800 tokens", chunker="recursive_800"),
    _vary("B. Chunking", "Structure-aware, 400 tokens", chunker="structure_400"),
    _vary("B. Chunking", "Whole page", chunker="page"),
    # C. embedding model
    _vary("C. Embedder", "BGE-M3", retriever="dense:bge-m3"),
    _vary("C. Embedder", "bge-small-en-v1.5", retriever="dense:bge-small"),
    # D. retrieval method
    _vary("D. Retrieval", "BM25 (keyword)", retriever="bm25"),
    _vary("D. Retrieval", "Hybrid (BM25 + dense, RRF)", retriever="hybrid:qwen3-0.6b"),
    _vary(
        "D. Retrieval",
        "Hybrid + reranker",
        retriever="rerank:hybrid:qwen3-0.6b",
    ),
]

GRID = [BASELINE, *PLANNED]
