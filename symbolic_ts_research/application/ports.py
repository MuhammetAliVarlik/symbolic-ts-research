"""What the experiments need from the outside, without saying how it is done."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import pandas as pd
from symbolic_ts.projection import ProjectionConfig
from symbolic_ts.splits import TestSetLock


class SeriesSource(Protocol):
    """One domain's readings. A new data provider is a new implementation."""

    @property
    def domain(self) -> str: ...

    @property
    def label(self) -> str:
        """Domain plus preparation (for example the daily aggregation); names the test locks."""
        ...

    @property
    def projection(self) -> ProjectionConfig: ...

    def load(self) -> Mapping[str, pd.DataFrame]:
        """Readings per series ID, indexed by date."""
        ...


class LockStore(Protocol):
    def record(self, name: str, lock: TestSetLock) -> None:
        """Keep `lock`; fail if a different lock exists under `name`."""
        ...


@dataclass(frozen=True)
class ReferenceResult:
    percentile: float
    gap_null_sd: float


class ReferenceResults(Protocol):
    def get(self, statistic: str) -> ReferenceResult:
        """The earlier result that a new one is reported next to."""
        ...
