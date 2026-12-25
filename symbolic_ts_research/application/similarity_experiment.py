"""F1-11: do two domains have similar transition matrices, fold by fold?"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from symbolic_ts_research.application.development_data import DevelopmentData
from symbolic_ts_research.application.ports import ReferenceResults, SeriesSource
from symbolic_ts_research.domain.similarity import PermutationResult, PermutationTest
from symbolic_ts_research.domain.tokens import FoldTokenizer, FoldTokens


@dataclass(frozen=True)
class FoldSimilarity:
    fold: int
    result: PermutationResult
    first_tokens: int
    second_tokens: int
    reference_percentile: float
    reference_gap_null_sd: float


@dataclass(frozen=True)
class SimilarityExperiment:
    data: DevelopmentData
    tokenizer: FoldTokenizer
    test: PermutationTest
    reference: ReferenceResults

    def run(self, first: SeriesSource, second: SeriesSource, rng: np.random.Generator) -> list[FoldSimilarity]:
        first_folds, second_folds = self._tokens_by_fold(first), self._tokens_by_fold(second)
        return [
            result
            for fold, (a, b) in enumerate(zip(first_folds, second_folds, strict=True))
            for result in self._compare(fold, a, b, rng)
        ]

    def _tokens_by_fold(self, source: SeriesSource) -> list[list[np.ndarray]]:
        per_series: list[list[FoldTokens]] = [self.tokenizer.tokenize(s) for s in self.data.load(source)]
        return [[fold.tokens for fold in same_fold] for same_fold in zip(*per_series, strict=True)]

    def _compare(
        self, fold: int, a: list[np.ndarray], b: list[np.ndarray], rng: np.random.Generator
    ) -> list[FoldSimilarity]:
        comparisons = []
        for result in self.test.run(a, b, rng):
            reference = self.reference.get(result.statistic)
            comparisons.append(
                FoldSimilarity(
                    fold=fold,
                    result=result,
                    first_tokens=sum(map(len, a)),
                    second_tokens=sum(map(len, b)),
                    reference_percentile=reference.percentile,
                    reference_gap_null_sd=reference.gap_null_sd,
                )
            )
        return comparisons
