import re

from hypothesis import given, settings
from hypothesis import strategies as st

from rag_eval_lab.chunk import PageStream, count_tokens, get_chunker
from rag_eval_lab.chunk.structure import blocks
from rag_eval_lab.parse.base import ParsedPage


def _stream(*texts: str) -> PageStream:
    return PageStream([ParsedPage("bank", i, t) for i, t in enumerate(texts)])


def _squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


# ---- PageStream ------------------------------------------------------------


def test_pages_in_maps_spans_to_pages():
    s = _stream("aaaa", "bbbb", "cccc")  # pages start at 0, 6, 12
    assert s.pages_in(0, 4) == (0,)
    assert s.pages_in(2, 8) == (0, 1)
    assert s.pages_in(6, 16) == (1, 2)
    assert s.pages_in(5, 5) == ()


# ---- recursive -------------------------------------------------------------

words = st.text(alphabet="abcdefgh", min_size=1, max_size=12)
paragraph = st.lists(words, min_size=1, max_size=60).map(" ".join)
page_text = st.lists(paragraph, max_size=6).map(lambda ps: "\n\n".join(p + "." for p in ps))


@settings(max_examples=60, deadline=None)
@given(st.lists(page_text, min_size=1, max_size=4), st.sampled_from([20, 50, 200]))
def test_recursive_chunks_respect_size_and_lose_no_text(pages, size):
    stream = _stream(*pages)
    chunks = get_chunker(f"recursive_{size}").chunk(stream)
    assert all(count_tokens(c.text) <= size for c in chunks)
    assert _squash("".join(c.text for c in chunks)) == _squash(stream.text)


@settings(max_examples=60, deadline=None)
@given(st.lists(page_text, min_size=1, max_size=4))
def test_every_chunk_comes_from_the_pages_it_claims(pages):
    stream = _stream(*pages)
    for c in get_chunker("recursive_30").chunk(stream):
        assert c.pages, "every chunk has at least one source page"
        source = "".join(pages[p] for p in c.pages)
        assert _squash(c.text) in _squash(source)


def test_recursive_prefers_paragraph_breaks():
    a, b = "alpha " * 30, "beta " * 30
    chunks = get_chunker("recursive_40").chunk(_stream(f"{a}\n\n{b}"))
    assert [c.text.split()[0] for c in chunks] == ["alpha", "beta"]


def test_recursive_hard_splits_text_without_separators():
    chunks = get_chunker("recursive_10").chunk(_stream("x" * 500))
    assert len(chunks) > 1
    assert all(count_tokens(c.text) <= 10 for c in chunks)
    assert "".join(c.text for c in chunks) == "x" * 500


def test_chunks_can_span_pages():
    chunks = get_chunker("recursive_200").chunk(_stream("end of page one", "start of page two"))
    assert len(chunks) == 1
    assert chunks[0].pages == (0, 1)


def test_chunk_ids_are_unique():
    chunks = get_chunker("recursive_20").chunk(_stream("word " * 200))
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# ---- structure-aware -------------------------------------------------------

TABLE = "| Ratio | 2024 |\n|---|---|\n| CET1 | 15.7% |\n| Tier 1 | 17.1% |\n"


def test_blocks_classifies_markdown():
    kinds = [b.kind for b in blocks(f"# Capital\n\nSome text\nmore text\n\n{TABLE}")]
    assert kinds == ["heading", "text", "table"]


def test_structure_starts_a_chunk_at_each_heading():
    text = "# Capital\n\nCapital text.\n\n# Liquidity\n\nLiquidity text."
    chunks = get_chunker("structure_400").chunk(_stream(text))
    assert [c.text.splitlines()[0] for c in chunks] == ["# Capital", "# Liquidity"]


def test_structure_keeps_a_small_table_whole():
    text = "# Capital\n\n" + "words " * 30 + "\n\n" + TABLE
    chunks = get_chunker("structure_60").chunk(_stream(text))
    table_chunks = [c for c in chunks if "CET1" in c.text]
    assert len(table_chunks) == 1
    assert "Tier 1" in table_chunks[0].text


def test_structure_carries_heading_into_continuation_chunks():
    text = "# Capital Ratios\n\n" + "\n\n".join(["filler " * 40] * 3)
    chunks = get_chunker("structure_60").chunk(_stream(text))
    assert len(chunks) > 1
    assert all(c.text.startswith("# Capital Ratios") for c in chunks)


def test_structure_splits_big_tables_and_repeats_header():
    rows = "".join(f"| Line item {i} | {i}.0 |\n" for i in range(60))
    table = "| Item | Value |\n|---|---|\n" + rows
    chunks = get_chunker("structure_80").chunk(_stream(table))
    assert len(chunks) > 1
    assert all(c.text.lstrip().startswith("| Item | Value |") for c in chunks)
    assert all(count_tokens(c.text) <= 80 for c in chunks)
    found = "".join(c.text for c in chunks)
    assert all(f"Line item {i} " in found for i in range(60))


# ---- page ------------------------------------------------------------------


def test_page_chunker_makes_one_chunk_per_non_empty_page():
    chunks = get_chunker("page").chunk(_stream("one", "", "three"))
    assert [(c.pages, c.text) for c in chunks] == [((0,), "one"), ((2,), "three")]
