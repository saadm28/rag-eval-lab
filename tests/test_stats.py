import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rag_eval_lab.stats import bootstrap_ci, holm, paired, sign_flip_p


def test_bootstrap_ci_covers_the_true_mean_about_95_percent_of_the_time():
    rng = np.random.default_rng(1)
    covered = 0
    for seed in range(200):
        sample = rng.binomial(1, 0.4, size=300)  # true mean 0.4
        est = bootstrap_ci(sample, n_resamples=2000, seed=seed)
        covered += est.lo <= 0.4 <= est.hi
    assert 0.90 <= covered / 200 <= 0.99


def test_bootstrap_ci_is_reproducible():
    x = [0, 1, 1, 0, 1]
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)


def test_sign_flip_detects_a_real_difference_and_not_a_null_one():
    rng = np.random.default_rng(0)
    real = rng.normal(0.1, 0.2, size=300)
    null = rng.normal(0.0, 0.2, size=300)
    assert sign_flip_p(real) < 0.001
    assert sign_flip_p(null) > 0.05
    assert sign_flip_p(np.zeros(10)) == 1.0


def test_paired_uses_only_questions_both_configs_scored():
    a = {1: 0.0, 2: 0.5, 3: None, 4: 1.0}
    b = {1: 1.0, 2: 0.5, 3: 1.0}
    cmp = paired(a, b)
    assert cmp.n == 2
    assert cmp.diff == pytest.approx(0.5)


def test_paired_beats_unpaired_when_questions_vary_in_difficulty():
    rng = np.random.default_rng(0)
    difficulty = rng.uniform(0, 1, size=300)
    a = {i: float(d) for i, d in enumerate(difficulty)}
    b = {i: float(d) + 0.03 for i, d in enumerate(difficulty)}  # small, consistent gain
    cmp = paired(a, b)
    assert cmp.lo > 0  # paired test sees it clearly
    unpaired_a, unpaired_b = bootstrap_ci(list(a.values())), bootstrap_ci(list(b.values()))
    assert unpaired_b.lo < unpaired_a.hi  # the separate CIs overlap


def test_holm_hand_computed():
    # sorted p: 0.01 (x3), 0.02 (x2), 0.04 (x1) -> 0.03, 0.04, 0.04
    assert holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


@settings(max_examples=100)
@given(st.lists(st.floats(0, 1), min_size=1, max_size=15))
def test_holm_never_lowers_p_values_and_stays_at_most_one(ps):
    adj = holm(ps)
    assert all(a >= p - 1e-12 for a, p in zip(adj, ps, strict=True))
    assert all(a <= 1.0 for a in adj)
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    assert all(adj[order[i]] <= adj[order[i + 1]] + 1e-12 for i in range(len(ps) - 1))
