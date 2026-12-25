"""How large must the locked test part be? (input to decision D9)

Uses series LENGTHS only. A fraction chosen from results on the later test data
would be a look at the test set by another route.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from symbolic_ts.metrics import wilson_score_interval
from symbolic_ts.projection import project

from symbolic_ts_research.application.ports import SeriesSource


def projected_lengths(source: SeriesSource) -> list[int]:
    return [len(project(readings, source.projection)) for readings in source.load().values()]


@dataclass(frozen=True)
class HoldoutSizing:
    n_folds: int
    context_len: int

    def row(self, fraction: float, lengths: Mapping[str, Sequence[int]], shortest_domain: str) -> dict[str, float]:
        """Test size and widest interval (p = 0.5) per domain, and what is left for the first fold."""
        row: dict[str, float] = {"test_fraction": fraction}
        for domain, series_lengths in lengths.items():
            n_test = sum(self._test_size(n, fraction) for n in series_lengths)
            low, high = wilson_score_interval(n_test // 2, n_test, confidence=0.95)
            row[f"{domain}_test_tokens"] = n_test
            row[f"{domain}_wilson_halfwidth_p50"] = round((high - low) / 2, 4)
        development = min(n - self._test_size(n, fraction) for n in lengths[shortest_domain])
        row[f"{shortest_domain}_min_dev_tokens_per_series"] = development
        row[f"{shortest_domain}_fold0_train_tokens_per_series"] = development // (self.n_folds + 1) - self.context_len
        return row

    @staticmethod
    def _test_size(n: int, fraction: float) -> int:
        """Same rounding as `TestSetLock.create`."""
        return int(round(n * fraction))
