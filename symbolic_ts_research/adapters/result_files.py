"""Result files: test locks, earlier results, tables and run environments."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from symbolic_ts.splits import TestSetLock

from symbolic_ts_research.application.ports import ReferenceResult


class TestLockMismatchError(RuntimeError):
    """The data under a recorded test lock changed."""

    __test__ = False  # the name starts with "Test", but it is not a pytest class


@dataclass(frozen=True)
class JsonLockStore:
    """Writes a lock once and then only checks it.

    Writing it again on every run would set `test_peek_count` back to 0 and
    hide a change of the locked data.
    """

    directory: Path

    def record(self, name: str, lock: TestSetLock) -> None:
        path = self.directory / f"{name}.json"
        if not path.exists():
            self.directory.mkdir(parents=True, exist_ok=True)
            lock.save(path)
            return
        recorded = TestSetLock.load(path)
        if recorded.data_hash != lock.data_hash or not np.array_equal(recorded.indices, lock.indices):
            raise TestLockMismatchError(f"{path} does not match the present test data of {name}")


class PrototypeSimilarityResults:
    """Phase 0 results, read from the summary file of the prototype run."""

    def __init__(self, path: Path) -> None:
        self._table = pd.read_csv(path).set_index("statistic")

    def get(self, statistic: str) -> ReferenceResult:
        row = self._table.loc[statistic]
        return ReferenceResult(
            percentile=float(row["observed_percentile"]),
            gap_null_sd=float((row["observed"] - row["null_mean"]) / row["null_std"]),
        )


@dataclass(frozen=True)
class ResultDirectory:
    path: Path

    def write_table(self, name: str, rows: Sequence[Mapping[str, Any]]) -> Path:
        target = self.path / f"{name}.csv"
        pd.DataFrame(rows).to_csv(target, index=False)
        return target

    def write_json(self, name: str, content: Mapping[str, Any]) -> Path:
        target = self.path / f"{name}.json"
        target.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
        return target
