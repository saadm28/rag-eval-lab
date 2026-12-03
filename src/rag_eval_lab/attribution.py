"""Why did retrieval miss? Attribute each failed question to a pipeline stage.

A question "fails" when no relevant page is in the top 5. The first stage that
explains the miss wins:

1. parse         - every gold page came out of the parser empty or garbled
                   (too little text, or little overlap with the dataset's OCR)
2. not_retrieved - the gold pages are fine but none are in the top 50
3. ranked_low    - a gold page is in the top 50, just not the top 5

Chunk boundaries can't be blamed reliably without answer-span labels (the gold
is page-level), so chunking effects show up in the comparison, not here.
"""

from collections.abc import Callable, Sequence

from rag_eval_lab.data.alignment import MIN_TOKENS, jaccard, tokens
from rag_eval_lab.data.models import PageKey

TOP_K = 5
MIN_OVERLAP = 0.3  # same threshold used to check page alignment
CATEGORIES = ("parse", "not_retrieved", "ranked_low")


def page_readable(parsed: str, reference: str | None) -> bool:
    """Did the parser keep this page's text? `reference` is the dataset's OCR text."""
    got = tokens(parsed)
    if reference is None:
        return len(got) >= MIN_TOKENS
    ref = tokens(reference)
    if len(ref) < MIN_TOKENS:
        return True  # the page has little text anyway; nothing for a parser to lose
    return len(got) >= MIN_TOKENS and jaccard(got, ref) >= MIN_OVERLAP


def attribute(
    ranked: Sequence[PageKey],
    gold: dict[PageKey, int],
    readable: Callable[[PageKey], bool],
    k: int = TOP_K,
) -> str | None:
    """Failure category for one question, or None if retrieval succeeded."""
    relevant = set(gold)
    if any(p in relevant for p in ranked[:k]):
        return None
    if not any(readable(p) for p in relevant):
        return "parse"
    if not any(p in relevant for p in ranked):
        return "not_retrieved"
    return "ranked_low"
