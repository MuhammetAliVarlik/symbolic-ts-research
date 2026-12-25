"""Projection and test lock: the only way the experiments get their data."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from symbolic_ts.projection import project
from symbolic_ts.splits import TestSetLock

from symbolic_ts_research.application.ports import LockStore, SeriesSource


@dataclass(frozen=True)
class DevelopmentData:
    """Returns each projected series without its locked last part (decision D9)."""

    test_fraction: float
    locks: LockStore

    def load(self, source: SeriesSource) -> list[pd.DataFrame]:
        return [
            self._without_test_part(f"{source.label}_{series_id}", project(readings, source.projection))
            for series_id, readings in source.load().items()
        ]

    def _without_test_part(self, name: str, projected: pd.DataFrame) -> pd.DataFrame:
        lock = TestSetLock.create(projected[["change", "volatility"]].to_numpy(), test_fraction=self.test_fraction)
        self.locks.record(name, lock)
        return projected.iloc[: len(projected) - len(lock.indices)]
