"""Outcome-free sizing of the locked test fraction (input to F1-11 and D9).

Choosing the test fraction by looking at results computed on the would-be
test data would be a test-set peek by another route. This script therefore
uses only series LENGTHS -- no token values, no statistics, no metric:

- test tokens per domain for each candidate fraction;
- the 95% Wilson interval half-width those test sizes allow at p = 0.5, the
  widest case, so no assumed accuracy enters;
- for daily ETT (the shortest domain), the development length per series and
  the training length of the FIRST walk-forward fold after the purge gap,
  with 3 folds and context_len = 50, i.e. the setup F1-11 uses.

Run:
    python scripts/run_test_fraction_sizing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import pandas as pd

from symbolic_ts.metrics import wilson_score_interval
from symbolic_ts.projection import ETT_ADAPTER, FINANCE_ADAPTER, project

from datasets.ett import VALID_VARIANTS as ETT_VARIANTS
from datasets.ett import load_ett
from datasets.finance import VALID_TICKERS as FINANCE_TICKERS
from datasets.finance import load_finance

CANDIDATE_FRACTIONS = (0.10, 0.15, 0.20, 0.25, 0.30)
N_FOLDS = 3
CONTEXT_LEN = 50
RESULTS_PATH = REPO_ROOT / "results" / "test_fraction_sizing.csv"


def _test_size(n: int, fraction: float) -> int:
    # identical rounding to symbolic_ts.splits.TestSetLock.create
    return int(round(n * fraction))


def series_token_counts() -> dict[str, list[int]]:
    ett_daily = []
    for variant in ETT_VARIANTS:
        reading = load_ett(variant).set_index("date")["OT"].resample("D").last().dropna()
        ett_daily.append(len(project(reading.to_frame("OT"), ETT_ADAPTER)))
    finance = []
    for ticker in FINANCE_TICKERS:
        df = load_finance([ticker]).set_index("date")
        finance.append(len(project(df[["Adj Close"]], FINANCE_ADAPTER)))
    return {"ett_daily": ett_daily, "finance": finance}


def main() -> None:
    counts = series_token_counts()
    print({k: v for k, v in counts.items()})
    rows = []
    for fraction in CANDIDATE_FRACTIONS:
        row = {"test_fraction": fraction}
        for domain, lengths in counts.items():
            n_test = sum(_test_size(n, fraction) for n in lengths)
            lo, hi = wilson_score_interval(n_test // 2, n_test, confidence=0.95)
            row[f"{domain}_test_tokens"] = n_test
            row[f"{domain}_wilson_halfwidth_p50"] = round((hi - lo) / 2, 4)
        dev = [n - _test_size(n, fraction) for n in counts["ett_daily"]]
        block = min(dev) // (N_FOLDS + 1)
        row["ett_daily_min_dev_tokens_per_series"] = min(dev)
        row["ett_daily_fold0_train_tokens_per_series"] = block - CONTEXT_LEN
        rows.append(row)
    df = pd.DataFrame(rows)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)
    print(df.to_string(index=False))
    print(f"wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
