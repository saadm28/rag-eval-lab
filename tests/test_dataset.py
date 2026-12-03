"""Checks against the real downloaded dataset. Run with `uv run pytest -m data`."""

import pytest

from rag_eval_lab.data import load_docs, load_gold, load_pages, load_queries

pytestmark = pytest.mark.data


def test_pinned_dataset_has_expected_shape():
    pages = load_pages()
    queries = load_queries()
    gold = load_gold({q.query_id for q in queries}, pages)

    assert len(queries) == 309
    assert len(pages) == 2942
    assert sum(load_docs().values()) == 2942
    assert all(gold[q.query_id] for q in queries), "every question has a gold page"
    assert all(s in (1, 2) for g in gold.values() for s in g.values())
