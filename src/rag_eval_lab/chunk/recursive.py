"""Recursive character splitting, the common default in RAG frameworks.

Split on the coarsest separator first (paragraphs, then lines, sentences,
words). Any piece still over the limit is split with the next separator. Then
adjacent pieces are merged greedily back up to the limit. No overlap: Chroma's
chunking study found overlap mostly hurts precision without helping recall.
"""

from rag_eval_lab.chunk.base import Chunk, PageStream, count_tokens, spans_to_chunks

SEPARATORS = ("\n\n", "\n", ". ", " ")


def split_spans(
    text: str, start: int, end: int, max_tokens: int, separators: tuple[str, ...] = SEPARATORS
) -> list[tuple[int, int]]:
    """Contiguous spans covering text[start:end], each at most `max_tokens` tokens."""
    pieces = _split(text, start, end, max_tokens, separators, 0)
    return _merge(text, pieces, max_tokens)


def _split(
    text: str, start: int, end: int, max_tokens: int, seps: tuple[str, ...], level: int
) -> list[tuple[int, int]]:
    if count_tokens(text[start:end]) <= max_tokens:
        return [(start, end)]
    if level == len(seps):
        return _hard_split(text, start, end, max_tokens)
    sep = seps[level]
    cuts = []
    i = text.find(sep, start, end)
    while i != -1:
        cuts.append(i + len(sep))  # keep the separator with the piece before it
        i = text.find(sep, i + len(sep), end)
    out: list[tuple[int, int]] = []
    cur = start
    for cut in [*cuts, end]:
        if cut > cur:
            out.extend(_split(text, cur, cut, max_tokens, seps, level + 1))
            cur = cut
    return out


def _hard_split(text: str, start: int, end: int, max_tokens: int) -> list[tuple[int, int]]:
    """Last resort for text with no separators: fixed character windows."""
    out = []
    cur = start
    while cur < end:
        width = max(1, max_tokens)  # a token is at least one character
        stop = min(end, cur + width * 4)
        while stop - cur > 1 and count_tokens(text[cur:stop]) > max_tokens:
            stop = cur + (stop - cur) * 3 // 4
        out.append((cur, stop))
        cur = stop
    return out


def _merge(text: str, pieces: list[tuple[int, int]], max_tokens: int) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in pieces:
        if merged and count_tokens(text[merged[-1][0] : end]) <= max_tokens:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


class RecursiveChunker:
    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.name = f"recursive_{max_tokens}"

    def chunk(self, stream: PageStream) -> list[Chunk]:
        spans = split_spans(stream.text, 0, len(stream.text), self.max_tokens)
        return spans_to_chunks(stream, spans)
