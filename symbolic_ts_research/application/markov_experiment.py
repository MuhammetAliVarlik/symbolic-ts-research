"""F1-11 / D2: does a Markov model trained on one domain predict the other?

The larger domain is also trained on a part as large as the smaller domain's
data (`<large>_equalized`), to separate the effect of the domain from the
effect of the amount of data.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from symbolic_ts.metrics import wilson_score_interval

from symbolic_ts_research.application.development_data import DevelopmentData
from symbolic_ts_research.application.ports import SeriesSource
from symbolic_ts_research.domain.markov import BackoffMarkovModel
from symbolic_ts_research.domain.tokens import FoldTokenizer, FoldTokens


@dataclass(frozen=True)
class MarkovScore:
    fold: int
    train: str
    eval_domain: str
    cell_type: str
    order: int
    n_train: int
    n_eval: int
    accuracy: float
    wilson_lo: float
    wilson_hi: float


@dataclass(frozen=True)
class MarkovComparison:
    fold: int
    comparison: str
    order: int
    in_domain_acc: float
    cross_domain_acc: float
    clearly_worse: bool


@dataclass(frozen=True)
class _TrainingSet:
    label: str
    domain: str
    series: list[np.ndarray]

    @property
    def size(self) -> int:
        return sum(map(len, self.series))


@dataclass(frozen=True)
class MarkovTransferExperiment:
    data: DevelopmentData
    tokenizer: FoldTokenizer
    max_order: int

    def run(self, large: SeriesSource, small: SeriesSource) -> list[MarkovScore]:
        per_series = {s.domain: [self.tokenizer.tokenize(d) for d in self.data.load(s)] for s in (large, small)}
        scores = []
        for fold in range(self.tokenizer.n_folds):
            streams = {domain: [folds[fold] for folds in series] for domain, series in per_series.items()}
            for training_set in self._training_sets(streams, large.domain, small.domain):
                scores += self._score(fold, training_set, streams)
        return scores

    @staticmethod
    def _training_sets(streams: dict[str, list[FoldTokens]], large: str, small: str) -> list[_TrainingSet]:
        full_large = _TrainingSet(large, large, [s.train for s in streams[large]])
        full_small = _TrainingSet(small, small, [s.train for s in streams[small]])
        fraction = full_small.size / full_large.size
        prefixes = [tokens[: max(1, int(len(tokens) * fraction))] for tokens in full_large.series]
        return [full_large, full_small, _TrainingSet(f"{large}_equalized", large, prefixes)]

    def _score(
        self, fold: int, training_set: _TrainingSet, streams: dict[str, list[FoldTokens]]
    ) -> list[MarkovScore]:
        model = BackoffMarkovModel(self.max_order).fit(training_set.series)
        scores = []
        for eval_domain, eval_streams in streams.items():
            for order in range(1, self.max_order + 1):
                hits, total = _hits_on_validation(model, order, eval_streams)
                low, high = wilson_score_interval(hits, total, confidence=0.95)
                scores.append(
                    MarkovScore(
                        fold=fold,
                        train=training_set.label,
                        eval_domain=eval_domain,
                        cell_type="in-domain" if eval_domain == training_set.domain else "cross-domain",
                        order=order,
                        n_train=training_set.size,
                        n_eval=total,
                        accuracy=hits / total,
                        wilson_lo=low,
                        wilson_hi=high,
                    )
                )
        return scores


def _hits_on_validation(model: BackoffMarkovModel, order: int, streams: Sequence[FoldTokens]) -> tuple[int, int]:
    hits = total = 0
    for stream in streams:
        for position in range(stream.validation_start, len(stream.tokens)):
            distribution = model.predict_distribution(stream.tokens[:position], order)
            hits += int(np.argmax(distribution) == stream.tokens[position])
            total += 1
    return hits, total


def compare_with_in_domain(scores: Sequence[MarkovScore], large: str, small: str) -> list[MarkovComparison]:
    """Cross-domain is "clearly worse" when its interval lies fully below the in-domain one (F0-10)."""
    by_cell = {(s.fold, s.train, s.eval_domain, s.order): s for s in scores}
    pairs = (
        (f"{small}->{large} vs {large} in-domain", small, large, large),
        (f"{large}->{small} vs {small} in-domain", large, small, small),
        (f"{small}->{large} vs {large}(equalized) in-domain", small, large, f"{large}_equalized"),
    )
    comparisons = []
    for fold in sorted({s.fold for s in scores}):
        for name, cross_train, eval_domain, in_train in pairs:
            for order in sorted({s.order for s in scores}):
                cross = by_cell[(fold, cross_train, eval_domain, order)]
                inside = by_cell[(fold, in_train, eval_domain, order)]
                comparisons.append(
                    MarkovComparison(
                        fold=fold,
                        comparison=name,
                        order=order,
                        in_domain_acc=inside.accuracy,
                        cross_domain_acc=cross.accuracy,
                        clearly_worse=bool(cross.wilson_hi < inside.wilson_lo),
                    )
                )
    return comparisons
