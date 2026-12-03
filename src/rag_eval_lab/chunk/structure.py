"""Structure-aware chunking for markdown.

- A new chunk starts at every heading.
- Tables are kept whole when they fit. Oversized tables are split by rows, and
  each part repeats the table's header row so it still makes sense alone.
- Chunks that continue a section start with that section's heading, so a
  chunk from the middle of "Capital Ratios" still says "Capital Ratios".
- Oversized paragraphs fall back to recursive splitting.
"""

import re
from dataclasses import dataclass

from rag_eval_lab.chunk.base import Chunk, PageStream, count_tokens, make_chunk
from rag_eval_lab.chunk.recursive import split_spans

_HEADING = re.compile(r"^#{1,6}\s+\S")
_TABLE_SEP = re.compile(r"^\|?\s*:?-{3,}")


@dataclass
class Block:
    kind: str  # "heading" | "table" | "text"
    start: int
    end: int


def blocks(text: str) -> list[Block]:
    """Split markdown into heading / table / text blocks with character spans."""
    out: list[Block] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        start, pos = pos, pos + len(line)
        if not stripped:
            out.append(Block("blank", start, pos))
            continue
        kind = (
            "heading"
            if _HEADING.match(stripped)
            else "table"
            if stripped.startswith("|")
            else "text"
        )
        prev = out[-1] if out else None
        if prev and prev.kind == kind and kind != "heading":
            prev.end = pos
        else:
            out.append(Block(kind, start, pos))
    return [b for b in out if b.kind != "blank"]


def _table_parts(text: str, block: Block, max_tokens: int) -> list[tuple[int, int, str]]:
    """Split an oversized table into row groups; returns (start, end, header_prefix)."""
    lines = text[block.start : block.end].splitlines(keepends=True)
    has_header = len(lines) > 1 and _TABLE_SEP.match(lines[1].strip())
    header = "".join(lines[:2]) if has_header else ""
    rows_start = block.start + len(header)
    budget = max(1, max_tokens - count_tokens(header))
    spans = split_spans(text, rows_start, block.end, budget, separators=("\n",))
    first = [(block.start, spans[0][1], "")] if spans else []
    return first + [(s, e, header) for s, e in spans[1:]]


class StructureChunker:
    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.name = f"structure_{max_tokens}"

    def chunk(self, stream: PageStream) -> list[Chunk]:
        text = stream.text
        chunks: list[Chunk] = []
        heading = ""  # current section heading, carried into continuation chunks
        cur: tuple[int, int, str] | None = None  # (start, end, prefix) being built
        heading_only = False  # `cur` holds just a heading so far

        def flush():
            nonlocal cur
            if cur is not None:
                chunk = make_chunk(stream, len(chunks), cur[0], cur[1], prefix=cur[2])
                if chunk.text.strip():
                    chunks.append(chunk)
            cur = None

        def prefix_for(kind: str) -> str:
            return "" if kind == "heading" or not heading else heading + "\n\n"

        for b in blocks(text):
            if b.kind == "heading":
                flush()
                heading = text[b.start : b.end].strip()
                cur, heading_only = (b.start, b.end, ""), True
                continue

            size = count_tokens(text[b.start : b.end])
            if cur is not None:
                combined = cur[2] + text[cur[0] : b.end]
                if count_tokens(combined) <= self.max_tokens:
                    cur, heading_only = (cur[0], b.end, cur[2]), False
                    continue
                if heading_only:
                    cur = None  # the heading becomes the next chunk's prefix instead
                flush()
            heading_only = False

            prefix = prefix_for(b.kind)
            budget = self.max_tokens - count_tokens(prefix)
            if size <= budget:
                cur = (b.start, b.end, prefix)
            elif b.kind == "table":
                for s, e, header in _table_parts(text, b, budget):
                    cur = (s, e, prefix + header)
                    flush()
            else:
                for s, e in split_spans(text, b.start, b.end, max(1, budget)):
                    cur = (s, e, prefix)
                    flush()
        flush()
        return chunks
