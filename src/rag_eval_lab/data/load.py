"""Load the downloaded dataset files into typed records.

Gold evidence is graded per page: 2 = the page fully answers the question,
1 = the page is relevant but not sufficient on its own.
"""

from pathlib import Path

import pyarrow.parquet as pq

from rag_eval_lab import config
from rag_eval_lab.data.models import Page, PageKey, Query


def _read(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make data` first.")
    return pq.read_table(path).to_pylist()


def load_queries(raw_dir: Path = config.RAW_DIR, language: str = config.LANGUAGE) -> list[Query]:
    rows = _read(raw_dir / config.QUERIES_FILE)
    return [
        Query(
            query_id=r["query_id"],
            text=r["query"],
            answer=r["answer"],
            query_types=r["query_types"],
            query_type_for_generation=r["query_type_for_generation"],
            query_format=r["query_format"],
            content_type=r["content_type"],
            source_type=r["source_type"],
            generator=r["query_generator"],
        )
        for r in rows
        if r["language"] == language
    ]


def load_pages(raw_dir: Path = config.RAW_DIR) -> dict[int, Page]:
    """Corpus pages keyed by corpus_id."""
    rows = _read(raw_dir / config.PAGES_FILE)
    return {
        r["corpus_id"]: Page(
            corpus_id=r["corpus_id"],
            doc_id=r["doc_id"],
            page=r["page_number_in_doc"],
            markdown=r["markdown"] or "",
        )
        for r in rows
    }


def load_docs(raw_dir: Path = config.RAW_DIR) -> dict[str, int]:
    """doc_id -> page count, as stated in the dataset's document metadata."""
    return {r["doc_id"]: int(r["page_number"]) for r in _read(raw_dir / config.DOCS_FILE)}


def load_gold(
    query_ids: set[int],
    pages: dict[int, Page],
    raw_dir: Path = config.RAW_DIR,
) -> dict[int, dict[PageKey, int]]:
    """query_id -> {page: relevance score} for the given queries.

    If a page appears twice for one query, the higher score wins.
    """
    gold: dict[int, dict[PageKey, int]] = {qid: {} for qid in query_ids}
    for r in _read(raw_dir / config.QRELS_FILE):
        qid = r["query_id"]
        if qid not in gold:
            continue
        key = pages[r["corpus_id"]].key
        gold[qid][key] = max(gold[qid].get(key, 0), r["score"])
    return gold
