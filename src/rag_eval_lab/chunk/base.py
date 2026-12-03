"""Chunk type, token counting, and page provenance.

A filing's pages are joined into one string (a PageStream) so chunks may cross
page boundaries, as they would in a real pipeline. Every chunk records which
pages its text came from; retrieval is scored on those pages.
"""

from bisect import bisect_right
from dataclasses import dataclass
from functools import cache
from typing import Protocol

import tiktoken

from rag_eval_lab.parse.base import ParsedPage

PAGE_SEP = "\n\n"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    pages: tuple[int, ...]  # 0-indexed source pages, in order
    text: str


@cache
def _encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    """Token count used for all chunk sizes (tiktoken o200k_base)."""
    return len(_encoding().encode(text, disallowed_special=()))


class PageStream:
    """A filing's pages joined with blank lines, remembering where each page starts."""

    def __init__(self, pages: list[ParsedPage]):
        self.doc_id = pages[0].doc_id if pages else ""
        self.page_ids = [p.page for p in pages]
        self.starts: list[int] = []
        pos = 0
        for p in pages:
            self.starts.append(pos)
            pos += len(p.text) + len(PAGE_SEP)
        self.text = PAGE_SEP.join(p.text for p in pages)

    def pages_in(self, start: int, end: int) -> tuple[int, ...]:
        """Pages overlapping the character span [start, end)."""
        if end <= start or not self.starts:
            return ()
        first = bisect_right(self.starts, start) - 1
        last = bisect_right(self.starts, end - 1) - 1
        return tuple(self.page_ids[max(first, 0) : last + 1])

    def trim(self, start: int, end: int) -> tuple[int, int]:
        """Shrink a span so it starts and ends on non-whitespace."""
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        return start, end


class Chunker(Protocol):
    name: str

    def chunk(self, stream: PageStream) -> list[Chunk]: ...


def make_chunk(stream: PageStream, index: int, start: int, end: int, prefix: str = "") -> Chunk:
    start, end = stream.trim(start, end)
    return Chunk(
        chunk_id=f"{stream.doc_id}:{index:05d}",
        doc_id=stream.doc_id,
        pages=stream.pages_in(start, end),
        text=prefix + stream.text[start:end],
    )


def spans_to_chunks(stream: PageStream, spans: list[tuple[int, int]]) -> list[Chunk]:
    """Turn character spans into chunks, dropping spans that are only whitespace."""
    kept = [s for s in (stream.trim(*s) for s in spans) if s[1] > s[0]]
    return [make_chunk(stream, i, s, e) for i, (s, e) in enumerate(kept)]
