import dataclasses

from rag_eval_lab.experiment import RunResult, load_results, run_id
from rag_eval_lab.grid import BASELINE, GRID, PLANNED
from rag_eval_lab.report import build_report


def _result(c, offset: float) -> RunResult:
    n = 50
    return RunResult(
        parser=c.parser,
        chunker=c.chunker,
        retriever=c.retriever,
        n_chunks=100,
        n_pages=10,
        parse_seconds=1.0,
        embed_seconds=60.0,
        index_seconds=0.1,
        query_seconds=[0.01] * n,
        per_question={
            q: {
                "recall@5": min(1.0, (q % 5) / 5 + offset),
                "recall@10": 0.5,
                "hit@5": 1.0,
                "full_hit@5": None if q % 4 == 0 else 1.0,
                "full_recall@5": None,
                "ndcg@10": 0.5,
                "mrr": 0.5,
            }
            for q in range(n)
        },
        ranked={q: [("bank", q)] for q in range(n)},
        failure={q: "ranked_low" if q % 5 == 0 else None for q in range(n)},
    )


def test_every_planned_variant_changes_exactly_one_thing():
    fields = ("parser", "chunker", "retriever")
    for c in PLANNED:
        changed = [f for f in fields if getattr(c, f) != getattr(BASELINE, f)]
        assert len(changed) == 1, c
    ids = [run_id(c.parser, c.chunker, c.retriever) for c in GRID]
    assert len(ids) == len(set(ids))


def test_results_round_trip_through_json(tmp_path):
    r = _result(BASELINE, 0.0)
    r.save(tmp_path)
    loaded = load_results(tmp_path)[r.id]
    assert dataclasses.asdict(loaded) == dataclasses.asdict(r) | {
        "ranked": {q: [tuple(p) for p in v] for q, v in r.ranked.items()}
    }


def test_report_includes_baseline_comparisons_and_failures():
    results = {r.id: r for r in [_result(BASELINE, 0.0), _result(PLANNED[0], 0.1)]}
    text = build_report(results)
    assert "Baseline" in text
    assert "+0.0" in text or "+0.1" in text  # a positive paired difference is shown
    assert "*not run*" in text  # variants without results are listed, not hidden
    assert "ranked_low" in text


def test_report_without_baseline_says_so():
    assert "not been run" in build_report({})


def test_report_breaks_differences_down_by_question_source_and_filing():
    results = {r.id: r for r in [_result(BASELINE, 0.0), _result(PLANNED[0], 0.1)]}
    questions = {
        q: {"source": "human" if q % 2 else "synthetic", "filings": [f"bank{q % 3}"]}
        for q in range(50)
    }
    text = build_report(results, questions)
    assert "Does it hold up?" in text
    assert "n=25" in text
    assert "| 0 / 3 |" in text  # higher than baseline in all three filings


def test_grid_rows_mark_only_holm_significant_differences():
    from rag_eval_lab.report import grid_rows

    rows = grid_rows({r.id: r for r in [_result(BASELINE, 0.0), _result(PLANNED[0], 0.3)]})
    assert rows[0].vs_baseline is None and not rows[0].significant
    assert rows[1].significant
