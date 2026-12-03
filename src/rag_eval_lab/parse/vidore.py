"""Reference parser: the OCR markdown shipped with the ViDoRe dataset.

It isn't a parser we run; it shows how retrieval does on the dataset authors'
own page text, as a reference point for the parsers we do run.
"""

from pathlib import Path

from rag_eval_lab import config
from rag_eval_lab.data.load import load_pages
from rag_eval_lab.parse.base import ParsedPage


class VidoreMarkdownParser:
    name = "vidore_md"

    def __init__(self, raw_dir: Path = config.RAW_DIR):
        self._pages = load_pages(raw_dir)

    def parse(self, pdf_path: Path, doc_id: str) -> list[ParsedPage]:
        pages = sorted(
            (p for p in self._pages.values() if p.doc_id == doc_id), key=lambda p: p.page
        )
        return [ParsedPage(doc_id, p.page, p.markdown) for p in pages]
