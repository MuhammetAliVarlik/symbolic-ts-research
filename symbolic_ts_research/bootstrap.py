"""Connects the layers with the settings decided for the thesis.

This is the only module that knows concrete adapters and the repository layout.
"""
from __future__ import annotations

from pathlib import Path

from symbolic_ts.projection import DEFAULT_DAILY_AGGREGATION, DailyAggregation

from symbolic_ts_research.adapters.result_files import JsonLockStore, PrototypeSimilarityResults, ResultDirectory
from symbolic_ts_research.adapters.series_sources import ETT_SERIES, DailyETTSnapshot, FinanceSnapshot
from symbolic_ts_research.application.development_data import DevelopmentData
from symbolic_ts_research.application.holdout_sizing import HoldoutSizing
from symbolic_ts_research.application.markov_experiment import MarkovTransferExperiment
from symbolic_ts_research.application.similarity_experiment import SimilarityExperiment
from symbolic_ts_research.domain.similarity import (
    FrobeniusNorm,
    PermutationTest,
    SymmetrisedKL,
    WithinSeriesShuffle,
)
from symbolic_ts_research.domain.tokens import FoldTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = ResultDirectory(REPO_ROOT / "results")
ETT_ONE_PER_STATION = ("ETTh1", "ETTh2")  # decision A1: ETTm1/ETTm2 are near-duplicates of these

_SNAPSHOTS = REPO_ROOT / "datasets" / "snapshots"
_TEST_FRACTION = 0.2  # decision D9
_TOKENIZER = FoldTokenizer(n_folds=3, context_len=50)
_N_PERMUTATIONS = 1000
_MAX_MARKOV_ORDER = 5
_PROTOTYPE_SUMMARIES: dict[DailyAggregation, str] = {
    "last": "transition_similarity_summary_daily.csv",
    "mean": "transition_similarity_summary_daily_mean.csv",
}


def finance_source() -> FinanceSnapshot:
    return FinanceSnapshot(_SNAPSHOTS / "finance")


def ett_source(
    series_ids: tuple[str, ...] = ETT_SERIES, aggregation: DailyAggregation = DEFAULT_DAILY_AGGREGATION
) -> DailyETTSnapshot:
    return DailyETTSnapshot(_SNAPSHOTS / "ett", series_ids, aggregation)


def similarity_experiment(aggregation: DailyAggregation) -> SimilarityExperiment:
    return SimilarityExperiment(
        data=_development_data(),
        tokenizer=_TOKENIZER,
        test=PermutationTest((FrobeniusNorm(), SymmetrisedKL()), WithinSeriesShuffle(), _N_PERMUTATIONS),
        reference=PrototypeSimilarityResults(RESULTS.path / _PROTOTYPE_SUMMARIES[aggregation]),
    )


def markov_experiment() -> MarkovTransferExperiment:
    return MarkovTransferExperiment(_development_data(), _TOKENIZER, _MAX_MARKOV_ORDER)


def holdout_sizing() -> HoldoutSizing:
    return HoldoutSizing(_TOKENIZER.n_folds, _TOKENIZER.context_len)


def _development_data() -> DevelopmentData:
    return DevelopmentData(_TEST_FRACTION, JsonLockStore(RESULTS.path / "test_locks"))
