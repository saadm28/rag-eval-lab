"""Chunkers. Names: recursive_<N>, structure_<N> (N = max tokens), page."""

from rag_eval_lab.chunk.base import Chunk, Chunker, PageStream, count_tokens
from rag_eval_lab.chunk.page import PageChunker
from rag_eval_lab.chunk.recursive import RecursiveChunker
from rag_eval_lab.chunk.structure import StructureChunker
from rag_eval_lab.parse.base import ParsedDoc

CHUNKERS = ("recursive_200", "recursive_400", "recursive_800", "structure_400", "page")


def get_chunker(name: str) -> Chunker:
    kind, _, size = name.partition("_")
    if kind == "recursive" and size.isdigit():
        return RecursiveChunker(int(size))
    if kind == "structure" and size.isdigit():
        return StructureChunker(int(size))
    if name == "page":
        return PageChunker()
    raise ValueError(f"unknown chunker {name!r}; e.g. {CHUNKERS}")


def chunk_corpus(docs: dict[str, ParsedDoc], chunker: Chunker) -> list[Chunk]:
    return [c for doc_id in sorted(docs) for c in chunker.chunk(PageStream(docs[doc_id].pages))]


__all__ = [
    "CHUNKERS",
    "Chunk",
    "Chunker",
    "PageStream",
    "chunk_corpus",
    "count_tokens",
    "get_chunker",
]
