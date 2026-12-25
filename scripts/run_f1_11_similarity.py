"""F1-11: F0-07's cross-domain similarity test, re-run on the real library.

ETT is resampled to daily twice, `.last()` and `.mean()`, and both are
reported (F0-11). The four daily ETT series are two near-duplicate pairs (see
experiments/notes/F1-11.md); `--ett` runs the test on a subset and names the
output files after it.

Run:
    python scripts/run_f1_11_similarity.py                      # all four ETT series
    python scripts/run_f1_11_similarity.py --ett ETTh1 ETTh2    # one series per station
"""
from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from symbolic_ts.reproducibility import reproducible_run

from symbolic_ts_research import bootstrap
from symbolic_ts_research.adapters.series_sources import ETT_SERIES
from symbolic_ts_research.application.similarity_experiment import FoldSimilarity

SEED = 42  # F0-07's seed
AGGREGATIONS = ("last", "mean")


def as_row(aggregation: str, ett_series: tuple[str, ...], outcome: FoldSimilarity) -> dict[str, Any]:
    result = outcome.result
    return {
        "aggregation": aggregation,
        "ett_series": "+".join(ett_series),
        "fold": outcome.fold,
        "statistic": result.statistic,
        "observed": result.observed,
        "null_mean": result.null_mean,
        "null_std": result.null_std,
        "observed_percentile": result.observed_percentile,
        "gap_null_sd": result.gap_null_sd,
        "rows_compared": result.rows_compared,
        "ett_tokens": outcome.first_tokens,
        "finance_tokens": outcome.second_tokens,
        "prototype_percentile": outcome.reference_percentile,
        "prototype_gap_null_sd": outcome.reference_gap_null_sd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-domain similarity test (F1-11)")
    parser.add_argument("--ett", nargs="+", default=list(ETT_SERIES), choices=ETT_SERIES)
    ett_series = tuple(parser.parse_args().ett)
    suffix = "" if set(ett_series) == set(ETT_SERIES) else "_" + "_".join(ett_series)

    rows = []
    with reproducible_run(SEED, run_name="F1-11", repo_path=bootstrap.REPO_ROOT) as run:
        bootstrap.RESULTS.write_json(f"f1_11_environment{suffix}", run.fingerprint)
        for aggregation in AGGREGATIONS:
            outcomes = bootstrap.similarity_experiment(aggregation).run(
                bootstrap.ett_source(ett_series, aggregation),
                bootstrap.finance_source(),
                np.random.default_rng(SEED),
            )
            rows += [as_row(aggregation, ett_series, outcome) for outcome in outcomes]
    for row in rows:
        print("{aggregation} fold {fold} {statistic}: observed={observed:.4f} "
              "percentile={observed_percentile:.1f} gap={gap_null_sd:.2f} sd".format(**row))
    print(f"wrote {bootstrap.RESULTS.write_table(f'f1_11_similarity_by_fold{suffix}', rows)}")


if __name__ == "__main__":
    main()
