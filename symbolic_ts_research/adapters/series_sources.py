"""Series sources that read the frozen Parquet snapshots. No network access.

To use another provider, write a new class with the `SeriesSource` interface.
The experiments do not change.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from symbolic_ts.projection import (
    DEFAULT_DAILY_AGGREGATION,
    ETT_ADAPTER,
    FINANCE_ADAPTER,
    DailyAggregation,
    ProjectionConfig,
    to_daily,
)

ETT_SERIES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2")
FINANCE_TICKERS = ("AAPL", "MSFT", "JPM", "XOM", "JNJ", "WMT", "SPY")


def _read_column(path: Path, column: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No frozen snapshot at {path}. Run the matching scripts/fetch_*.py to create it.")
    return pd.read_parquet(path, engine="pyarrow").set_index("date")[[column]]


@dataclass(frozen=True)
class FinanceSnapshot:
    directory: Path
    series_ids: tuple[str, ...] = FINANCE_TICKERS
    domain: str = "finance"
    label: str = "finance"
    projection: ProjectionConfig = FINANCE_ADAPTER

    def load(self) -> dict[str, pd.DataFrame]:
        return {i: _read_column(self.directory / f"{i}.parquet", self.projection.base_reading) for i in self.series_ids}


@dataclass(frozen=True)
class DailyETTSnapshot:
    """ETT, resampled to one row per day so that a lag covers the same time as in finance."""

    directory: Path
    series_ids: tuple[str, ...] = ETT_SERIES
    aggregation: DailyAggregation = DEFAULT_DAILY_AGGREGATION
    domain: str = "ett_daily"
    projection: ProjectionConfig = ETT_ADAPTER

    @property
    def label(self) -> str:
        return f"{self.domain}_{self.aggregation}"

    def load(self) -> dict[str, pd.DataFrame]:
        return {i: self._load_daily(i) for i in self.series_ids}

    def _load_daily(self, series_id: str) -> pd.DataFrame:
        readings = _read_column(self.directory / f"{series_id}.parquet", self.projection.base_reading)
        return to_daily(readings, how=self.aggregation)
