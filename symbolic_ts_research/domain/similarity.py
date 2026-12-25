"""Similarity of two domains' transition matrices, with a permutation test.

Method of F0-07: Frobenius norm on unsmoothed matrices, symmetrised KL on
Jeffreys-smoothed ones. A new measure is a new `SimilarityStatistic`; the test
itself does not change.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from symbolic_ts_research.domain.tokens import N_TOKENS

JEFFREYS_ALPHA = 0.5


def transition_counts(series: Sequence[np.ndarray]) -> np.ndarray:
    """Count transitions within each series, never across two series."""
    counts = np.zeros(N_TOKENS * N_TOKENS, dtype=np.int64)
    for tokens in series:
        counts += np.bincount(tokens[:-1] * N_TOKENS + tokens[1:], minlength=N_TOKENS * N_TOKENS)
    return counts.reshape(N_TOKENS, N_TOKENS)


def rows_defined_in_both(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.sum(axis=1) > 0) & (b.sum(axis=1) > 0)


class SimilarityStatistic(Protocol):
    @property
    def name(self) -> str: ...

    def compute(self, a: np.ndarray, b: np.ndarray, rows: np.ndarray) -> float:
        """Distance of two count matrices over the selected `rows`."""
        ...


class FrobeniusNorm:
    name = "frobenius_norm"

    def compute(self, a: np.ndarray, b: np.ndarray, rows: np.ndarray) -> float:
        difference = self._probabilities(a[rows]) - self._probabilities(b[rows])
        return float(np.sqrt(np.sum(difference**2)))

    @staticmethod
    def _probabilities(counts: np.ndarray) -> np.ndarray:
        return counts / counts.sum(axis=1, keepdims=True)


class SymmetrisedKL:
    name = "symmetrised_kl_bits"

    def compute(self, a: np.ndarray, b: np.ndarray, rows: np.ndarray) -> float:
        p, q = self._smoothed(a[rows]), self._smoothed(b[rows])
        return (self._mean_row_kl(p, q) + self._mean_row_kl(q, p)) / 2

    @staticmethod
    def _smoothed(counts: np.ndarray) -> np.ndarray:
        smoothed = counts + JEFFREYS_ALPHA
        return smoothed / smoothed.sum(axis=1, keepdims=True)

    @staticmethod
    def _mean_row_kl(p: np.ndarray, q: np.ndarray) -> float:
        return float(np.sum(p * np.log2(p / q), axis=1).mean())


class NullModel(Protocol):
    def sample(self, series: Sequence[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
        """Draw one version of `series` as it would look without the tested structure."""
        ...


class WithinSeriesShuffle:
    """Full shuffle of the symbols of each series (F0-07)."""

    def sample(self, series: Sequence[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
        return [rng.permutation(tokens) for tokens in series]


@dataclass(frozen=True)
class PermutationResult:
    statistic: str
    observed: float
    null_mean: float
    null_std: float
    observed_percentile: float
    rows_compared: int

    @property
    def gap_null_sd(self) -> float:
        return (self.observed - self.null_mean) / self.null_std


@dataclass(frozen=True)
class PermutationTest:
    statistics: Sequence[SimilarityStatistic]
    null_model: NullModel
    n_permutations: int

    def run(
        self, a: Sequence[np.ndarray], b: Sequence[np.ndarray], rng: np.random.Generator
    ) -> list[PermutationResult]:
        a_counts, b_counts = transition_counts(a), transition_counts(b)
        rows = rows_defined_in_both(a_counts, b_counts)
        null = np.array([self._null_draw(a, b, rows, rng) for _ in range(self.n_permutations)])
        return [
            self._summarise(statistic, statistic.compute(a_counts, b_counts, rows), null[:, column], int(rows.sum()))
            for column, statistic in enumerate(self.statistics)
        ]

    def _null_draw(
        self, a: Sequence[np.ndarray], b: Sequence[np.ndarray], observed_rows: np.ndarray, rng: np.random.Generator
    ) -> list[float]:
        a_counts = transition_counts(self.null_model.sample(a, rng))
        b_counts = transition_counts(self.null_model.sample(b, rng))
        rows = rows_defined_in_both(a_counts, b_counts)
        if rows.sum() < observed_rows.sum():
            rows = rows & observed_rows
        return [statistic.compute(a_counts, b_counts, rows) for statistic in self.statistics]

    @staticmethod
    def _summarise(
        statistic: SimilarityStatistic, observed: float, null: np.ndarray, rows_compared: int
    ) -> PermutationResult:
        return PermutationResult(
            statistic=statistic.name,
            observed=observed,
            null_mean=float(null.mean()),
            null_std=float(null.std()),
            observed_percentile=float((null <= observed).mean() * 100),
            rows_compared=rows_compared,
        )
