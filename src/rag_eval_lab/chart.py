"""The README charts, drawn from the saved runs (no models or data needed).

Each chart is written twice, for GitHub's light and dark themes. Needs the `plot`
extra: `uv sync --extra plot`.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag_eval_lab.report import Row

SIGNIFICANT_LABEL = "Significant (Holm-corrected p < 0.05)"
NOT_SIGNIFICANT_LABEL = "Not significant after correction"


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    secondary: str
    muted: str
    grid: str
    axis: str
    accent: str  # significant differences
    quiet: str  # differences within noise


THEMES = [
    Theme("light", "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7",
          "#2a78d6", "#a9a8a1"),
    Theme("dark", "#1a1a19", "#f0efec", "#c3c2b7", "#898781", "#2c2c2a", "#383835",
          "#3987e5", "#6b6a64"),
]  # fmt: skip


def _setup(t: Theme):
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "svg.fonttype": "none",  # keep text as text: crisp, selectable, smaller files
            "svg.hashsalt": "rag-eval-lab",  # stable ids, so unchanged charts don't diff
            "figure.facecolor": t.surface,
            "axes.facecolor": t.surface,
            "axes.edgecolor": t.axis,
            "axes.labelcolor": t.secondary,
            "xtick.color": t.muted,
            "ytick.color": t.secondary,
            "text.color": t.ink,
        }
    )
    return plt


def _style_axes(ax, t: Theme) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t.axis)
    ax.tick_params(length=0, pad=6)
    ax.grid(axis="x", color=t.grid, linewidth=1)
    ax.set_axisbelow(True)


def _legend(ax, t: Theme, **kwargs) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker="o", ls="", ms=7, color=t.accent, label=SIGNIFICANT_LABEL),
        Line2D([], [], marker="o", ls="", ms=7, color=t.quiet, label=NOT_SIGNIFICANT_LABEL),
    ]
    leg = ax.legend(handles=handles, frameon=False, labelcolor=t.secondary, **kwargs)
    leg.set_in_layout(True)


def _color(r: Row, t: Theme) -> str:
    if r.vs_baseline is None:
        return t.ink
    return t.accent if r.significant else t.quiet


def _title(fig, t: Theme, title: str, subtitle: str) -> None:
    fig.text(0.012, 0.975, title, fontsize=13, weight="bold", color=t.ink, va="top")
    fig.text(0.012, 0.925, subtitle, fontsize=10, color=t.secondary, va="top")


def forest(rows: list[Row], t: Theme, path: Path) -> None:
    """Each variant's change in recall@5 against the baseline, with its 95% CI."""
    from matplotlib.ticker import MultipleLocator

    plt = _setup(t)
    variants = [r for r in rows if r.vs_baseline is not None]

    # One row per variant, with a bold header row above each track and a gap between tracks.
    labels, ys, headers, y = [], [], [], 0.0
    track = None
    for r in variants:
        if r.config.track != track:
            track = r.config.track
            y += 0.6 if headers else 0
            headers.append((y, track))
            y += 1
        labels.append(r.config.label)
        ys.append(y)
        y += 1

    fig, ax = plt.subplots(figsize=(8.6, 0.36 * y + 1.9))
    _style_axes(ax, t)
    ax.axvline(0, color=t.axis, linewidth=1.5, zorder=1)
    for r, yy in zip(variants, ys, strict=True):
        c = r.vs_baseline
        color = _color(r, t)
        ax.plot([c.lo * 100, c.hi * 100], [yy, yy], color=color, lw=2, solid_capstyle="round")
        ax.plot(c.diff * 100, yy, "o", ms=8, color=color, mec=t.surface, mew=2, zorder=3)

    ax.set_yticks(ys + [h for h, _ in headers])
    ax.set_yticklabels(labels + [name.split(". ", 1)[-1] for _, name in headers])
    for tick in ax.get_yticklabels()[len(labels) :]:
        tick.set_fontweight("bold")
        tick.set_color(t.ink)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlabel("Change in recall@5 vs the baseline (percentage points, 95% CI)")
    lo = min(r.vs_baseline.lo for r in variants) * 100
    hi = max(r.vs_baseline.hi for r in variants) * 100
    ax.set_xlim(np.floor(lo) - 1, np.ceil(hi) + 1)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
    _legend(ax, t, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.3)
    base = rows[0]
    _title(
        fig,
        t,
        "What moves retrieval quality on bank 10-Ks?",
        f"One change at a time from the baseline (Docling · 400-token chunks · Qwen3-Embedding"
        f"-0.6B, recall@5 = {base.estimate.mean:.2f}), {base.estimate.n} questions",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, path)


# Where each point's label sits, in points from the dot. Others go right of the dot.
_OFFSETS = {
    "BGE-M3": (0, -15, "center"),
    "Recursive, 800 tokens": (10, 0, "left"),
    "bge-small-en-v1.5": (-10, 0, "right"),
    "Hybrid + reranker": (-10, 0, "right"),
}
_LABELLED = {"Baseline", "BM25 (keyword)", "Hybrid + reranker", *_OFFSETS}


def quality_vs_speed(rows: list[Row], t: Theme, path: Path) -> None:
    """Recall@5 against median query latency (log scale)."""
    plt = _setup(t)
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    _style_axes(ax, t)
    ax.grid(axis="y", color=t.grid, linewidth=1)
    for r in rows:
        x = float(np.median(r.result.query_seconds)) * 1000
        yv = r.estimate.mean * 100
        ax.plot(x, yv, "o", ms=9, color=_color(r, t), mec=t.surface, mew=2, zorder=3)
        name = r.config.label
        if name in _LABELLED:
            dx, dy, ha = _OFFSETS.get(name, (10, 0, "left"))
            ax.annotate(
                name.removesuffix(" (keyword)") if name.startswith("BM25") else name,
                (x, yv),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                color=t.ink if name == "Baseline" else t.secondary,
                fontweight="bold" if name == "Baseline" else "normal",
            )
    ax.set_xscale("log")
    ax.set_xlim(0.05, 30_000)
    ticks = [0.1, 1, 10, 100, 1000, 10_000]
    ax.set_xticks(ticks, ["0.1 ms", "1 ms", "10 ms", "100 ms", "1 s", "10 s"])
    ax.minorticks_off()
    ax.set_xlabel("Median time per question on a laptop (log scale)")
    ax.set_ylabel("Recall@5 (%)")
    ys = [r.estimate.mean * 100 for r in rows]
    ax.set_ylim(np.floor(min(ys)) - 2, np.ceil(max(ys)) + 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    _legend(ax, t, loc="upper left")
    _title(
        fig,
        t,
        "Quality vs speed",
        "Each dot is one configuration; the unlabelled cluster is within noise of the baseline",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, path)


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None, "Creator": None})
    plt.close(fig)


def draw_all(rows: list[Row], out_dir: Path) -> list[Path]:
    paths = []
    for t in THEMES:
        for name, draw in [("delta_recall", forest), ("quality_vs_speed", quality_vs_speed)]:
            path = out_dir / f"{name}_{t.name}.svg"
            draw(rows, t, path)
            paths.append(path)
    return paths
