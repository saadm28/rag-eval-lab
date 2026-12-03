"""Parser interface and an on-disk cache of parsed output.

Parsing is the slowest step (Docling takes ~1 s/page), so each parser's output
is written once per filing as JSONL, along with how long it took. That timing
is the "ingestion cost" reported for each parser.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class ParsedPage:
    doc_id: str
    page: int  # 0-indexed
    text: str


@dataclass(frozen=True)
class ParsedDoc:
    doc_id: str
    pages: list[ParsedPage]
    seconds: float  # wall-clock parse time for the whole filing


class Parser(Protocol):
    name: str

    def parse(self, pdf_path: Path, doc_id: str) -> list[ParsedPage]: ...


def fill_missing_pages(doc_id: str, texts: dict[int, str], n_pages: int) -> list[ParsedPage]:
    """One ParsedPage per page in order; pages the parser produced nothing for get ''."""
    return [ParsedPage(doc_id, i, texts.get(i, "")) for i in range(n_pages)]


def _write(path: Path, doc: ParsedDoc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        f.write(json.dumps({"doc_id": doc.doc_id, "seconds": doc.seconds}) + "\n")
        for p in doc.pages:
            f.write(json.dumps({"page": p.page, "text": p.text}) + "\n")
    tmp.replace(path)  # atomic: an interrupted run never leaves a half-written cache


def _read(path: Path) -> ParsedDoc:
    with path.open() as f:
        header = json.loads(f.readline())
        pages = [ParsedPage(header["doc_id"], r["page"], r["text"]) for r in map(json.loads, f)]
    return ParsedDoc(header["doc_id"], pages, header["seconds"])


def parse_corpus(
    parser: Parser, pdf_dir: Path, doc_ids: list[str], cache_dir: Path
) -> dict[str, ParsedDoc]:
    """Parse every filing with `parser`, reusing cached output where it exists."""
    out = {}
    for doc_id in doc_ids:
        path = cache_dir / parser.name / f"{doc_id}.jsonl"
        if not path.exists():
            start = time.perf_counter()
            pages = parser.parse(pdf_dir / f"{doc_id}.pdf", doc_id)
            _write(path, ParsedDoc(doc_id, pages, time.perf_counter() - start))
        out[doc_id] = _read(path)
    return out
