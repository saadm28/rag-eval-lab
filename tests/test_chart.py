import pytest
from test_report import _result

from rag_eval_lab.grid import BASELINE, PLANNED
from rag_eval_lab.report import grid_rows

pytest.importorskip("matplotlib")


def test_charts_are_drawn_for_both_themes(tmp_path):
    from rag_eval_lab.chart import draw_all

    results = {r.id: r for r in [_result(BASELINE, 0.0), _result(PLANNED[0], 0.1)]}
    paths = draw_all(grid_rows(results), tmp_path)
    assert sorted(p.name for p in paths) == [
        "delta_recall_dark.svg",
        "delta_recall_light.svg",
        "quality_vs_speed_dark.svg",
        "quality_vs_speed_light.svg",
    ]
    assert all(p.read_text().startswith("<?xml") for p in paths)
    assert "Dataset OCR text" in (tmp_path / "delta_recall_light.svg").read_text()
