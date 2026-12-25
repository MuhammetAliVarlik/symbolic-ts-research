import numpy as np
import pandas as pd
import pytest

from symbolic_ts_research.domain.markov import BackoffMarkovModel
from symbolic_ts_research.domain.similarity import (
    FrobeniusNorm,
    PermutationTest,
    SymmetrisedKL,
    WithinSeriesShuffle,
    transition_counts,
)
from symbolic_ts_research.domain.tokens import ALL_TOKENS, N_TOKENS, FoldTokenizer


def projected(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"change": rng.normal(size=n), "volatility": rng.lognormal(size=n)})


def test_there_are_25_distinct_symbols():
    assert len(set(ALL_TOKENS)) == N_TOKENS == 25


def test_transitions_are_not_counted_across_series():
    counts = transition_counts([np.array([0, 1]), np.array([2, 2, 3])])
    assert counts.sum() == 3
    assert counts[0, 1] == counts[2, 2] == counts[2, 3] == 1
    assert counts[1, 2] == 0


def test_frobenius_norm_by_hand():
    a, b = transition_counts([np.array([0, 1])]), transition_counts([np.array([0, 2])])
    rows = np.arange(N_TOKENS) == 0
    assert FrobeniusNorm().compute(a, b, rows) == pytest.approx(np.sqrt(2))


def test_symmetrised_kl_is_zero_for_equal_and_symmetric_otherwise():
    rng = np.random.default_rng(1)
    a, b = (transition_counts([rng.integers(0, N_TOKENS, 500)]) for _ in range(2))
    rows = np.ones(N_TOKENS, dtype=bool)
    kl = SymmetrisedKL()
    assert kl.compute(a, a, rows) == 0
    assert kl.compute(a, b, rows) == pytest.approx(kl.compute(b, a, rows))
    assert kl.compute(a, b, rows) > 0


def test_within_series_shuffle_keeps_the_symbols_of_each_series():
    series = [np.arange(10), np.arange(10, 25)]
    shuffled = WithinSeriesShuffle().sample(series, np.random.default_rng(0))
    assert [sorted(s) for s in shuffled] == [list(s) for s in series]


def test_permutation_test_is_deterministic_and_finds_a_planted_difference():
    rng = np.random.default_rng(3)
    cycle, noise = np.tile(np.arange(5), 60), rng.integers(0, 5, 300)
    test = PermutationTest((FrobeniusNorm(),), WithinSeriesShuffle(), n_permutations=50)
    first, second = (test.run([cycle], [noise], np.random.default_rng(7)) for _ in range(2))
    assert first == second
    assert first[0].observed_percentile == 100


def test_markov_model_learns_a_cycle_and_backs_off():
    model = BackoffMarkovModel(max_order=2).fit([np.tile([0, 1, 2], 20)])
    assert model.predict_distribution(np.array([0, 1]), order=2).argmax() == 2
    np.testing.assert_array_equal(  # (9, 1) was never seen, so order 1 answers
        model.predict_distribution(np.array([9, 1]), order=2), model.predict_distribution(np.array([1]), order=1)
    )
    unseen = model.predict_distribution(np.array([9]), order=1)
    assert unseen.min() > 0 and unseen.sum() == pytest.approx(1)


def test_markov_model_rejects_an_order_without_counts():
    with pytest.raises(ValueError):
        BackoffMarkovModel(max_order=1).fit([np.array([0, 1])]).predict_distribution(np.array([0, 1]), order=2)


def test_validation_values_do_not_change_the_training_symbols():
    original = projected(600)
    folds = FoldTokenizer(n_folds=3, context_len=50).tokenize(original)
    changed = original.copy()
    changed.iloc[folds[0].validation_start :] *= 100
    refit = FoldTokenizer(n_folds=3, context_len=50).tokenize(changed)
    np.testing.assert_array_equal(folds[0].train, refit[0].train)
    assert folds[0].train_end <= folds[0].validation_start - 50
