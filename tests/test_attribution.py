from rag_eval_lab.attribution import attribute, page_readable
from rag_eval_lab.data.models import PageKey

GOLD_PAGE, OTHER = PageKey("bank", 7), PageKey("bank", 1)
TEXT = " ".join(f"word{i}" for i in range(40))


def _always(ok: bool):
    return lambda _key: ok


def test_success_has_no_failure_category():
    assert attribute([GOLD_PAGE], {GOLD_PAGE: 2}, _always(True)) is None


def test_unreadable_gold_pages_are_a_parse_failure():
    assert attribute([OTHER], {GOLD_PAGE: 2}, _always(False)) == "parse"


def test_gold_missing_from_the_ranking_is_not_retrieved():
    assert attribute([OTHER] * 3, {GOLD_PAGE: 2}, _always(True)) == "not_retrieved"


def test_gold_below_the_cutoff_is_ranked_low():
    ranked = [PageKey("bank", i) for i in range(20, 26)] + [GOLD_PAGE]
    assert attribute(ranked, {GOLD_PAGE: 1}, _always(True)) == "ranked_low"


def test_page_readable():
    assert page_readable(TEXT, TEXT)
    assert not page_readable("", TEXT)  # parser lost the text
    assert not page_readable(" ".join(f"other{i}" for i in range(40)), TEXT)  # garbled
    assert page_readable("", "chart")  # nothing to lose on a near-empty page
    assert page_readable(TEXT, None)
