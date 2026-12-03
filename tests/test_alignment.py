from rag_eval_lab.data.alignment import (
    MIN_TOKENS,
    DocAlignment,
    best_offset,
    check_doc,
    jaccard,
    sample_pages,
    tokens,
)


def _page_text(i: int) -> str:
    """Distinct, long-enough synthetic text for page i."""
    return " ".join(f"p{i}w{j}" for j in range(MIN_TOKENS + 10))


def test_tokens_lowercases_and_drops_single_chars():
    assert tokens("Net Revenue $1.5 a B") == {"net", "revenue"}
    assert tokens("CET1 ratio 13.2") == {"cet1", "ratio", "13"}


def test_jaccard_bounds():
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0
    assert jaccard(set(), set()) == 0.0


def test_best_offset_finds_aligned_page():
    assert best_offset(_page_text(5), 5, _page_text, 10) == (0, 1.0)


def test_best_offset_detects_off_by_one():
    # The PDF has an extra page at the front, so dataset page 5 is PDF page 6.
    shifted = lambda i: _page_text(i - 1)  # noqa: E731
    off, sim = best_offset(_page_text(5), 5, shifted, 10)
    assert (off, sim) == (1, 1.0)


def test_best_offset_skips_pages_with_little_text():
    assert best_offset("cover page", 0, _page_text, 10) is None


def test_best_offset_stays_inside_the_pdf():
    off, _ = best_offset(_page_text(0), 0, _page_text, 1)
    assert off == 0


def test_check_doc_counts_offsets_and_skips():
    ref = {i: _page_text(i) for i in range(5)}
    ref[2] = "too short"
    res = check_doc("doc", ref, _page_text, 5, 5, sample=[0, 1, 2, 3, 4])
    assert res.offsets[0] == 4
    assert res.skipped == 1
    assert res.aligned


def test_misaligned_doc_is_flagged():
    ref = {i: _page_text(i) for i in range(6)}
    res = check_doc("doc", ref, lambda i: _page_text(i - 1), 7, 6, sample=range(6))
    assert not res.page_counts_match
    assert not res.aligned


def test_page_count_mismatch_alone_fails_alignment():
    res = DocAlignment("doc", pdf_pages=10, dataset_pages=10, metadata_pages=11)
    res.offsets[0] = 5
    res.similarities = [0.9] * 5
    assert not res.aligned


def test_sample_pages_includes_required_and_is_deterministic():
    pages = list(range(100))
    a = sample_pages(pages, {3, 50}, n=10, seed=0)
    assert {3, 50} <= set(a)
    assert len(a) == 10
    assert a == sample_pages(pages, {3, 50}, n=10, seed=0)
    assert a == sorted(a)


def test_sample_pages_never_drops_required_pages():
    assert sample_pages(range(10), {1, 2, 3}, n=2, seed=0) == [1, 2, 3]
