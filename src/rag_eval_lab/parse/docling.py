"""ML layout parser: Docling (layout model + table structure model), run locally.

Long filings (up to 963 pages) are converted in page batches to bound memory.
"""

from pathlib import Path

from rag_eval_lab.parse.base import ParsedPage, fill_missing_pages

BATCH_PAGES = 50


class DoclingParser:
    name = "docling"

    def __init__(self, batch_pages: int = BATCH_PAGES):
        self.batch_pages = batch_pages
        self._converter = None

    def _get_converter(self):
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
        return self._converter

    def parse(self, pdf_path: Path, doc_id: str) -> list[ParsedPage]:
        from pypdf import PdfReader

        n_pages = len(PdfReader(pdf_path).pages)
        converter = self._get_converter()
        texts: dict[int, str] = {}
        for first in range(1, n_pages + 1, self.batch_pages):  # Docling pages are 1-indexed
            last = min(first + self.batch_pages - 1, n_pages)
            doc = converter.convert(pdf_path, page_range=(first, last)).document
            for page_no in range(first, last + 1):
                texts[page_no - 1] = doc.export_to_markdown(page_no=page_no)
        return fill_missing_pages(doc_id, texts, n_pages)
