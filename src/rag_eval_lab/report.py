"""Build the results tables (markdown) from the saved runs in results/runs/."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

import numpy as np

from rag_eval_lab.attribution import CATEGORIES
from rag_eval_lab.experiment import RunResult, run_id
from rag_eval_lab.grid import BASELINE, GRID, PLANNED, PRIMARY_METRIC, Config
from rag_eval_lab.stats import Comparison, Estimate, bootstrap_ci, holm, paired

ALPHA = 0.05


@dataclass(frozen=True)
class Row:
    """One grid configuration's headline numbers."""

    config: Config
    result: RunResult
    estimate: Estimate  # primary metric with a 95% CI
    vs_baseline: Comparison | None  # None for the baseline itself
    p_holm: float | None

    @property
    def significant(self) -> bool:
        return self.p_holm is not None and self.p_holm < ALPHA


def _values(r: RunResult, metric: str) -> list[float]:
    return [v for s in r.per_question.values() if (v := s[metric]) is not None]


def _metric(r: RunResult, metric: str) -> dict[int, float | None]:
    return {q: s[metric] for q, s in r.per_question.items()}


def _ms(r: RunResult, q: float) -> str:
    return f"{np.quantile(r.query_seconds, q) * 1000:.1f}"


def _id(c: Config) -> str:
    return run_id(c.parser, c.chunker, c.retriever)


def grid_rows(results: dict[str, RunResult]) -> list[Row]:
    """Rows for every grid config that has been run, in grid order (baseline first).

    Holm correction runs over the planned comparisons that have results.
    """
    base = results.get(_id(BASELINE))
    if base is None:
        return []
    planned = [c for c in PLANNED if _id(c) in results]
    comparisons = [
        paired(_metric(base, PRIMARY_METRIC), _metric(results[_id(c)], PRIMARY_METRIC))
        for c in planned
    ]
    adjusted = holm([c.p for c in comparisons])
    by_id = {_id(c): (cmp, p) for c, cmp, p in zip(planned, comparisons, adjusted, strict=True)}
    rows = []
    for c in GRID:
        r = results.get(_id(c))
        if r is None:
            continue
        cmp, p = by_id.get(_id(c), (None, None))
        rows.append(Row(c, r, bootstrap_ci(_values(r, PRIMARY_METRIC)), cmp, p))
    return rows


def _mean_diff(base: RunResult, r: RunResult, qids) -> float:
    diffs = [
        b - a
        for q in qids
        if (a := base.per_question[q][PRIMARY_METRIC]) is not None
        and (b := r.per_question[q][PRIMARY_METRIC]) is not None
    ]
    return mean(diffs) if diffs else float("nan")


def _robustness(rows: list[Row], questions: dict[int, dict]) -> list[str]:
    """Does each difference hold for human and synthetic questions, and in every filing?"""
    base = rows[0].result
    by_source: dict[str, list[int]] = defaultdict(list)
    by_filing: dict[str, list[int]] = defaultdict(list)
    for q, info in questions.items():
        by_source[info["source"]].append(q)
        if len(info["filings"]) == 1:
            by_filing[info["filings"][0]].append(q)
    n_single = sum(len(v) for v in by_filing.values())
    lines = [
        "",
        "**Does it hold up?** Δ recall@5 vs baseline by who wrote the question, and the "
        f"number of filings (of {len(by_filing)}) where the variant scores lower / higher "
        f"than the baseline ({n_single} questions whose answer pages sit in one filing):",
        "",
        f"| Variant | Δ human-written (n={len(by_source['human'])}) "
        f"| Δ synthetic (n={len(by_source['synthetic'])}) | Filings lower / higher |",
        "|---|---|---|---|",
    ]
    for row in rows[1:]:
        r = row.result
        per_filing = [_mean_diff(base, r, qs) for qs in by_filing.values()]
        lower = sum(d < 0 for d in per_filing)
        higher = sum(d > 0 for d in per_filing)
        lines.append(
            f"| {row.config.label} | {_mean_diff(base, r, by_source['human']):+.3f} "
            f"| {_mean_diff(base, r, by_source['synthetic']):+.3f} | {lower} / {higher} |"
        )
    return lines


def build_report(results: dict[str, RunResult], questions: dict[int, dict] | None = None) -> str:
    rows = grid_rows(results)
    if not rows or rows[0].config is not BASELINE:
        return "Baseline has not been run yet."
    base = rows[0].result
    n_planned = sum(r.vs_baseline is not None for r in rows)

    lines = [
        f"Primary metric: **{PRIMARY_METRIC}** (share of gold pages in the top 5), "
        f"{len(_values(base, PRIMARY_METRIC))} questions. "
        "95% CIs by bootstrap over questions; Δ is paired against the baseline; "
        f"p-values are paired sign-flip tests, Holm-corrected across the {n_planned} "
        "planned comparisons.",
        "",
        "| Track | Variant | Recall@5 [95% CI] | Δ vs baseline [95% CI] | p (Holm) "
        "| Hit@5 | Full-answer hit@5 | nDCG@10 | Query ms p50 / p95 | Parse s/page "
        "| Embed min |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    by_config = {row.config: row for row in rows}
    for c in GRID:
        row = by_config.get(c)
        if row is None:
            lines.append(f"| {c.track} | {c.label} | *not run* |||||||||")
            continue
        r, est, cmp = row.result, row.estimate, row.vs_baseline
        if cmp is None:
            delta, p = "—", "—"
        else:
            delta = f"{cmp.diff:+.3f} [{cmp.lo:+.3f}, {cmp.hi:+.3f}]"
            p = f"{row.p_holm:.3f}"
        summary = r.summary()
        lines.append(
            f"| {c.track} | {c.label} | {est.mean:.3f} [{est.lo:.3f}, {est.hi:.3f}] | {delta} "
            f"| {p} | {summary['hit@5']:.3f} | {summary['full_hit@5']:.3f} "
            f"| {summary['ndcg@10']:.3f} | {_ms(r, 0.5)} / {_ms(r, 0.95)} "
            f"| {r.parse_seconds / r.n_pages:.3f} | {r.embed_seconds / 60:.1f} |"
        )

    grid_ids = {_id(c) for c in GRID}
    extra = [r for rid, r in results.items() if rid not in grid_ids]
    if extra:
        lines += [
            "",
            "**Exploratory** (chosen after seeing results, so not part of the corrected "
            "family; uncorrected p-values):",
            "",
            "| Config | Recall@5 [95% CI] | Δ vs baseline [95% CI] | p (uncorrected) |",
            "|---|---|---|---|",
        ]
        for r in extra:
            est = bootstrap_ci(_values(r, PRIMARY_METRIC))
            cmp = paired(_metric(base, PRIMARY_METRIC), _metric(r, PRIMARY_METRIC))
            lines.append(
                f"| {r.parser} · {r.chunker} · {r.retriever} "
                f"| {est.mean:.3f} [{est.lo:.3f}, {est.hi:.3f}] "
                f"| {cmp.diff:+.3f} [{cmp.lo:+.3f}, {cmp.hi:+.3f}] | {cmp.p:.3f} |"
            )

    if questions:
        lines += _robustness(rows, questions)

    lines += [
        "",
        "**Why questions were missed** (no relevant page in the top 5):",
        "",
        "| Variant | Missed | " + " | ".join(CATEGORIES) + " |",
        "|---|---|" + "---|" * len(CATEGORIES),
    ]
    for row in rows:
        counts = Counter(f for f in row.result.failure.values() if f)
        cells = " | ".join(str(counts[k]) for k in CATEGORIES)
        lines.append(
            f"| {row.config.label} | {sum(counts.values())} / {len(row.result.failure)} | {cells} |"
        )
    return "\n".join(lines)
