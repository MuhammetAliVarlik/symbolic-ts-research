"""Markov-k model with backoff (method of F0-10)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from symbolic_ts_research.domain.tokens import N_TOKENS

LAPLACE_ALPHA = 0.5


class BackoffMarkovModel:
    """Holds the counts for orders 0 to `max_order`, so one fit serves every order.

    A context without training observations backs off to the next lower order.
    Every distribution is smoothed: without that, a context seen once would give
    one symbol probability 1 and make the perplexity infinite.
    """

    def __init__(self, max_order: int) -> None:
        self.max_order = max_order
        self._base = np.full(N_TOKENS, 1 / N_TOKENS)
        self._counts: dict[tuple[int, ...], np.ndarray] = {}

    def fit(self, series: Sequence[np.ndarray]) -> BackoffMarkovModel:
        self._base = self._smoothed(sum(np.bincount(tokens, minlength=N_TOKENS) for tokens in series))
        self._counts = {}
        for tokens in series:
            for order in range(1, self.max_order + 1):
                self._count_contexts(tokens.tolist(), order)
        return self

    def predict_distribution(self, context: np.ndarray, order: int) -> np.ndarray:
        if not 0 <= order <= self.max_order:
            raise ValueError(f"order must be between 0 and {self.max_order}, got {order}")
        for length in range(min(order, len(context)), 0, -1):
            counts = self._counts.get(tuple(context[-length:].tolist()))
            if counts is not None:
                return self._smoothed(counts)
        return self._base

    def _count_contexts(self, tokens: list[int], order: int) -> None:
        for start in range(len(tokens) - order):
            context = tuple(tokens[start : start + order])
            counts = self._counts.setdefault(context, np.zeros(N_TOKENS))
            counts[tokens[start + order]] += 1

    @staticmethod
    def _smoothed(counts: np.ndarray) -> np.ndarray:
        smoothed = counts + LAPLACE_ALPHA
        return smoothed / smoothed.sum()
