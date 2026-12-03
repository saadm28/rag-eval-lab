"""Build the results tables (markdown) from the saved runs in results/runs/."""

from collections import Counter

import numpy as np

from rag_eval_lab.attribution import CATEGORIES
from rag_eval_lab.experiment import RunResult, run_id
from rag_eval_lab.grid import BASELINE, GRID, PLANNED, PRIMARY_METRIC, Config
from rag_eval_lab.stats import bootstrap_ci, holm, paired


def _values(r: RunResult, metric: str) -> list[float]:
    return [v for s in r.per_question.values() if (v := s[metric]) is not None]


def _metric(r: RunResult, metric: str) -> dict[int, float | None]:
    return {q: s[metric] for q, s in r.per_question.items()}


def _ms(r: RunResult, q: float) -> str:
    return f"{np.quantile(r.query_seconds, q) * 1000:.1f}"


def _id(c: Config) -> str:
    return run_id(c.parser, c.chunker, c.retriever)


def build_report(results: dict[str, RunResult]) -> str:
    base = results.get(_id(BASELINE))
    if base is None:
        return "Baseline has not been run yet."

    planned = [c for c in PLANNED if _id(c) in results]
    comparisons = {
        _id(c): paired(_metric(base, PRIMARY_METRIC), _metric(results[_id(c)], PRIMARY_METRIC))
        for c in planned
    }
    adjusted = dict(zip(comparisons, holm([c.p for c in comparisons.values()]), strict=True))

    lines = [
        f"Primary metric: **{PRIMARY_METRIC}** (share of gold pages in the top 5), "
        f"{len(_values(base, PRIMARY_METRIC))} questions. "
        "95% CIs by bootstrap over questions; Δ is paired against the baseline; "
        f"p-values are paired sign-flip tests, Holm-corrected across the {len(planned)} "
        "planned comparisons.",
        "",
        "| Track | Variant | Recall@5 [95% CI] | Δ vs baseline [95% CI] | p (Holm) "
        "| Hit@5 | Full-answer hit@5 | nDCG@10 | Query ms p50 / p95 | Parse s/page "
        "| Embed min |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in GRID:
        r = results.get(_id(c))
        if r is None:
            lines.append(f"| {c.track} | {c.label} | *not run* |||||||||")
            continue
        est = bootstrap_ci(_values(r, PRIMARY_METRIC))
        if c is BASELINE:
            delta, p = "—", "—"
        else:
            cmp = comparisons[_id(c)]
            delta = f"{cmp.diff:+.3f} [{cmp.lo:+.3f}, {cmp.hi:+.3f}]"
            p = f"{adjusted[_id(c)]:.3f}"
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

    lines += [
        "",
        "**Why questions were missed** (no relevant page in the top 5):",
        "",
        "| Variant | Missed | " + " | ".join(CATEGORIES) + " |",
        "|---|---|" + "---|" * len(CATEGORIES),
    ]
    for c in GRID:
        r = results.get(_id(c))
        if r is None:
            continue
        counts = Counter(f for f in r.failure.values() if f)
        missed = sum(counts.values())
        cells = " | ".join(str(counts[k]) for k in CATEGORIES)
        lines.append(f"| {c.label} | {missed} / {len(r.failure)} | {cells} |")
    return "\n".join(lines)
