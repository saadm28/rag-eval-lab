"""One chunk per page: the simplest unit, and the one the gold labels use."""

from rag_eval_lab.chunk.base import Chunk, PageStream, spans_to_chunks


class PageChunker:
    name = "page"

    def chunk(self, stream: PageStream) -> list[Chunk]:
        ends = [*stream.starts[1:], len(stream.text)]
        return spans_to_chunks(stream, list(zip(stream.starts, ends, strict=True)))
