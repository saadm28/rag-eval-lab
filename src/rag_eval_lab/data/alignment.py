"""Check that the dataset's page numbers line up with the pages in the PDFs.

Every retrieval metric compares retrieved PDF pages against the gold pages in
the relevance labels, so an off-by-one here would silently corrupt all results.
For a sample of pages we compare the dataset's OCR text with the text extracted
from the PDF at the same index and at its neighbours, and record which offset
matches best.
"""

import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

_TOKEN = re.compile(r"[a-z0-9]+")
OFFSETS = (-1, 0, 1)
MIN_TOKENS = 20  # pages with less text (covers, charts) can't be matched reliably
MIN_SIMILARITY = 0.3


def tokens(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if len(t) > 1}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def best_offset(
    reference: str,
    page: int,
    pdf_page_text: Callable[[int], str],
    n_pdf_pages: int,
    offsets: Sequence[int] = OFFSETS,
) -> tuple[int, float] | None:
    """Offset whose PDF page best matches `reference`, and its similarity.

    Returns None if the reference page has too little text to judge.
    """
    ref = tokens(reference)
    if len(ref) < MIN_TOKENS:
        return None
    scores = {
        off: jaccard(ref, tokens(pdf_page_text(page + off)))
        for off in offsets
        if 0 <= page + off < n_pdf_pages
    }
    off = max(scores, key=lambda o: (scores[o], o == 0))  # ties go to offset 0
    return off, scores[off]


@dataclass
class DocAlignment:
    doc_id: str
    pdf_pages: int
    dataset_pages: int
    metadata_pages: int
    offsets: Counter = field(default_factory=Counter)
    similarities: list[float] = field(default_factory=list)
    skipped: int = 0

    @property
    def page_counts_match(self) -> bool:
        return self.pdf_pages == self.dataset_pages == self.metadata_pages

    @property
    def checked(self) -> int:
        return sum(self.offsets.values())

    @property
    def aligned(self) -> bool:
        if not self.page_counts_match or self.checked == 0:
            return False
        zero_share = self.offsets[0] / self.checked
        median_sim = sorted(self.similarities)[len(self.similarities) // 2]
        return zero_share >= 0.95 and median_sim >= MIN_SIMILARITY


def check_doc(
    doc_id: str,
    reference_pages: dict[int, str],
    pdf_page_text: Callable[[int], str],
    n_pdf_pages: int,
    metadata_pages: int,
    sample: Sequence[int],
) -> DocAlignment:
    result = DocAlignment(doc_id, n_pdf_pages, len(reference_pages), metadata_pages)
    for page in sample:
        match = best_offset(reference_pages[page], page, pdf_page_text, n_pdf_pages)
        if match is None:
            result.skipped += 1
            continue
        result.offsets[match[0]] += 1
        result.similarities.append(match[1])
    return result


def sample_pages(pages: Sequence[int], must_include: set[int], n: int, seed: int) -> list[int]:
    """`must_include` (e.g. gold pages) plus a random top-up to `n` pages, sorted."""
    chosen = set(must_include)
    rest = sorted(set(pages) - chosen)
    random.Random(seed).shuffle(rest)
    chosen.update(rest[: max(0, n - len(chosen))])
    return sorted(chosen)
