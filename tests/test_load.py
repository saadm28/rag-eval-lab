from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rag_eval_lab import config
from rag_eval_lab.data import PageKey, load_docs, load_gold, load_pages, load_queries


def _write(raw: Path, name: str, rows: list[dict]) -> None:
    path = raw / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _query(qid: int, language: str = "english") -> dict:
    return {
        "query_id": qid,
        "query": f"question {qid}",
        "language": language,
        "query_types": ["extractive"],
        "query_format": "question",
        "content_type": ["Text"],
        "raw_answers": ["a"],
        "query_generator": "human",
        "query_generation_pipeline": "",
        "source_type": "summary",
        "query_type_for_generation": "extractive",
        "answer": f"answer {qid}",
    }


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    _write(tmp_path, config.QUERIES_FILE, [_query(0), _query(1), _query(2, "french")])
    _write(
        tmp_path,
        config.PAGES_FILE,
        [
            {"corpus_id": 10, "doc_id": "bank_a", "page_number_in_doc": 0, "markdown": "cover"},
            {"corpus_id": 11, "doc_id": "bank_a", "page_number_in_doc": 1, "markdown": None},
            {"corpus_id": 20, "doc_id": "bank_b", "page_number_in_doc": 0, "markdown": "x"},
        ],
    )
    _write(
        tmp_path,
        config.QRELS_FILE,
        [
            {"query_id": 0, "corpus_id": 11, "score": 2},
            {"query_id": 0, "corpus_id": 20, "score": 1},
            {"query_id": 0, "corpus_id": 11, "score": 1},  # duplicate, lower score
            {"query_id": 2, "corpus_id": 10, "score": 2},  # french query, excluded
        ],
    )
    _write(
        tmp_path,
        config.DOCS_FILE,
        [{"doc_id": "bank_a", "page_number": "2"}, {"doc_id": "bank_b", "page_number": "1"}],
    )
    return tmp_path


def test_load_queries_filters_language(raw):
    queries = load_queries(raw)
    assert [q.query_id for q in queries] == [0, 1]
    assert queries[0].generator == "human"


def test_load_pages_maps_ids_and_handles_missing_markdown(raw):
    pages = load_pages(raw)
    assert pages[11].key == PageKey("bank_a", 1)
    assert pages[11].markdown == ""


def test_load_gold_keeps_highest_score_and_requested_queries(raw):
    gold = load_gold({0, 1}, load_pages(raw), raw)
    assert gold[0] == {PageKey("bank_a", 1): 2, PageKey("bank_b", 0): 1}
    assert gold[1] == {}
    assert 2 not in gold


def test_load_docs_reads_page_counts(raw):
    assert load_docs(raw) == {"bank_a": 2, "bank_b": 1}


def test_missing_data_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data"):
        load_queries(tmp_path)
