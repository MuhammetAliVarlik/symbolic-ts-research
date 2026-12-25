"""Experiments and adapters on synthetic data, so that no finance price is needed."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest
from symbolic_ts.projection import ProjectionConfig
from symbolic_ts.splits import TestSetLock

from symbolic_ts_research import bootstrap
from symbolic_ts_research.adapters.result_files import JsonLockStore, TestLockMismatchError
from symbolic_ts_research.adapters.series_sources import ETT_SERIES, FINANCE_TICKERS, FinanceSnapshot
from symbolic_ts_research.application.development_data import DevelopmentData
from symbolic_ts_research.application.markov_experiment import MarkovTransferExperiment, compare_with_in_domain
from symbolic_ts_research.application.ports import ReferenceResult
from symbolic_ts_research.application.similarity_experiment import SimilarityExperiment
from symbolic_ts_research.domain.similarity import FrobeniusNorm, PermutationTest, WithinSeriesShuffle
from symbolic_ts_research.domain.tokens import FoldTokenizer

TOKENIZER = FoldTokenizer(n_folds=3, context_len=10)


@dataclass
class RandomWalks:
    domain: str
    length: int
    projection: ProjectionConfig = ProjectionConfig("value")

    @property
    def label(self) -> str:
        return self.domain

    def load(self) -> dict[str, pd.DataFrame]:
        rng = np.random.default_rng(self.length)
        return {name: pd.DataFrame({"value": rng.normal(size=self.length).cumsum()}) for name in ("a", "b")}


@dataclass
class LocksInMemory:
    recorded: dict[str, TestSetLock] = field(default_factory=dict)

    def record(self, name: str, lock: TestSetLock) -> None:
        self.recorded[name] = lock


class NoReference:
    def get(self, statistic: str) -> ReferenceResult:
        return ReferenceResult(percentile=50.0, gap_null_sd=0.0)


def test_development_data_leaves_out_the_locked_part():
    locks = LocksInMemory()
    series = DevelopmentData(0.2, locks).load(RandomWalks("small", 420))
    assert [len(s) for s in series] == [320, 320]  # 20 warm-up steps, then 20% locked
    assert set(locks.recorded) == {"small_a", "small_b"}
    assert locks.recorded["small_a"].indices[0] == 320


def test_similarity_experiment_reports_every_fold():
    test = PermutationTest((FrobeniusNorm(),), WithinSeriesShuffle(), n_permutations=5)
    experiment = SimilarityExperiment(DevelopmentData(0.2, LocksInMemory()), TOKENIZER, test, NoReference())
    outcomes = experiment.run(RandomWalks("small", 420), RandomWalks("large", 900), np.random.default_rng(0))
    assert [o.fold for o in outcomes] == [0, 1, 2]
    assert all(o.first_tokens < o.second_tokens for o in outcomes)


def test_markov_experiment_equalizes_the_training_size():
    experiment = MarkovTransferExperiment(DevelopmentData(0.2, LocksInMemory()), TOKENIZER, max_order=2)
    scores = experiment.run(large=RandomWalks("large", 900), small=RandomWalks("small", 420))
    sizes = {s.train: s.n_train for s in scores if s.fold == 0}
    assert sizes["large"] > sizes["small"]
    assert sizes["large_equalized"] == pytest.approx(sizes["small"], abs=2)
    assert len(scores) == 3 * 3 * 2 * 2  # folds, training sets, evaluation domains, orders
    assert len(compare_with_in_domain(scores, "large", "small")) == 3 * 3 * 2


def test_lock_store_keeps_the_first_lock_and_detects_changed_data(tmp_path):
    store, data = JsonLockStore(tmp_path), np.arange(10.0)
    lock = TestSetLock.create(data, 0.2)
    lock.test_peek_count = 1
    store.record("series", lock)
    store.record("series", TestSetLock.create(data, 0.2))
    assert TestSetLock.load(tmp_path / "series.json").test_peek_count == 1
    with pytest.raises(TestLockMismatchError):
        store.record("series", TestSetLock.create(data + 1, 0.2))


def test_missing_snapshot_names_the_fetch_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_"):
        FinanceSnapshot(tmp_path).load()


def test_sources_cover_the_same_series_as_the_phase_0_loaders():
    from datasets.ett import VALID_VARIANTS
    from datasets.finance import VALID_TICKERS

    assert (ETT_SERIES, FINANCE_TICKERS) == (VALID_VARIANTS, VALID_TICKERS)


def test_recorded_ett_locks_match_the_snapshot():
    store = JsonLockStore(bootstrap.RESULTS.path / "test_locks")
    for aggregation in ("last", "mean"):
        DevelopmentData(0.2, store).load(bootstrap.ett_source(aggregation=aggregation))
