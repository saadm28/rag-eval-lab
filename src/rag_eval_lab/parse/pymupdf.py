"""Fast heuristic parser: PyMuPDF4LLM with its ML layout engine switched off.

PyMuPDF4LLM >= 1.0 defaults to a GNN layout + OCR pipeline. We use its classic
rule-based mode so this stays the "fast and simple" option in the comparison.
Note: PyMuPDF is AGPL-licensed, so it is an optional extra (`parsers`).
"""

from pathlib import Path

from rag_eval_lab.parse.base import ParsedPage, fill_missing_pages


class PyMuPDF4LLMParser:
    name = "pymupdf4llm"

    def parse(self, pdf_path: Path, doc_id: str) -> list[ParsedPage]:
        import pymupdf
        import pymupdf4llm

        pymupdf4llm.use_layout(False)
        n_pages = pymupdf.open(pdf_path).page_count
        chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True, show_progress=False)
        # The classic mode reports a 1-indexed metadata["page"]
        # (the layout mode uses "page_number" instead).
        texts = {c["metadata"]["page"] - 1: c["text"] for c in chunks}
        return fill_missing_pages(doc_id, texts, n_pages)
