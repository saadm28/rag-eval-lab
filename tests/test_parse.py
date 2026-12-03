from pathlib import Path

import pytest

from rag_eval_lab.parse import get_parser, parse_corpus
from rag_eval_lab.parse.base import ParsedPage, fill_missing_pages


class FakeParser:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def parse(self, pdf_path: Path, doc_id: str) -> list[ParsedPage]:
        self.calls += 1
        return [ParsedPage(doc_id, 0, "page zero"), ParsedPage(doc_id, 1, "page one")]


def test_parse_corpus_caches_output_and_timing(tmp_path):
    parser = FakeParser()
    first = parse_corpus(parser, tmp_path, ["bank_a"], tmp_path / "cache")
    second = parse_corpus(parser, tmp_path, ["bank_a"], tmp_path / "cache")
    assert parser.calls == 1
    assert first == second
    assert [p.text for p in second["bank_a"].pages] == ["page zero", "page one"]
    assert second["bank_a"].seconds >= 0


def test_fill_missing_pages_keeps_page_order():
    pages = fill_missing_pages("bank", {2: "c", 0: "a"}, 3)
    assert [(p.page, p.text) for p in pages] == [(0, "a"), (1, ""), (2, "c")]


def test_unknown_parser_is_rejected():
    with pytest.raises(ValueError, match="unknown parser"):
        get_parser("nope")


def _fixture_pdf(path: Path, n_pages: int = 3) -> Path:
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for i in range(n_pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Section {i}", fontsize=16)
        page.insert_text((72, 110), f"Net revenue for segment {i} was {100 + i} million.")
    doc.save(path)
    return path


def test_pymupdf4llm_returns_one_zero_indexed_page_per_pdf_page(tmp_path):
    pytest.importorskip("pymupdf4llm")
    pdf = _fixture_pdf(tmp_path / "bank.pdf")
    pages = get_parser("pymupdf4llm").parse(pdf, "bank")
    assert [p.page for p in pages] == [0, 1, 2]
    assert all(f"segment {p.page} was {100 + p.page}" in p.text for p in pages)


@pytest.mark.models
def test_docling_returns_one_zero_indexed_page_per_pdf_page(tmp_path):
    pytest.importorskip("docling")
    from rag_eval_lab.parse.docling import DoclingParser

    pdf = _fixture_pdf(tmp_path / "bank.pdf", n_pages=5)
    pages = DoclingParser(batch_pages=2).parse(pdf, "bank")  # exercises batching
    assert [p.page for p in pages] == [0, 1, 2, 3, 4]
    assert all(f"segment {p.page} was {100 + p.page}" in p.text for p in pages)
