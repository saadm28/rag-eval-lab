"""Uncertainty for per-question metrics.

Every configuration answers the same 309 questions, so configurations are
compared *per question* (paired). Pairing removes the question-difficulty
variance that both configs share, which makes comparisons far more sensitive
than comparing two independent averages.

- Confidence intervals: percentile bootstrap over questions.
- p-values: paired sign-flip permutation test (exact under the null that the
  two configs are exchangeable on each question; no normality assumption).
- Multiple comparisons: Holm-Bonferroni across the planned comparisons.
"""

from dataclasses import dataclass

import numpy as np

N_RESAMPLES = 10_000
SEED = 0


@dataclass(frozen=True)
class Estimate:
    mean: float
    lo: float
    hi: float
    n: int


@dataclass(frozen=True)
class Comparison:
    diff: float  # mean(b - a)
    lo: float
    hi: float
    p: float
    n: int


def bootstrap_ci(
    values, n_resamples: int = N_RESAMPLES, alpha: float = 0.05, seed: int = SEED
) -> Estimate:
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(x.mean()), float(lo), float(hi), len(x))


def sign_flip_p(diffs, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> float:
    """Two-sided p-value for mean(diffs) == 0 by randomly flipping each diff's sign."""
    d = np.asarray(diffs, dtype=float)
    observed = abs(d.mean())
    if observed == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    # +1 so the p-value is never exactly 0 from a finite number of resamples
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + n_resamples))


def paired(a: dict[int, float | None], b: dict[int, float | None], seed: int = SEED) -> Comparison:
    """Compare b against a on the questions where both have a value."""
    keys = sorted(k for k in a.keys() & b.keys() if a[k] is not None and b[k] is not None)
    diffs = np.array([b[k] - a[k] for k in keys], dtype=float)
    ci = bootstrap_ci(diffs, seed=seed)
    return Comparison(ci.mean, ci.lo, ci.hi, sign_flip_p(diffs, seed=seed), len(keys))


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
