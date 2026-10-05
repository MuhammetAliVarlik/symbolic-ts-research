"""F1-11: F0-07's cross-domain similarity test, re-run on the real library.

Same statistics and permutation null as F0-07 (`run_transition_similarity`:
Frobenius norm on unsmoothed matrices, Jeffreys-smoothed symmetrised KL,
1000 within-series shuffles, seed 42). What changes is everything upstream
of the token stream, which now comes from `symbolic-ts` instead of the
Phase 0 prototype:

- projection: `symbolic_ts.projection.project` (finance log return, ETT diff,
  20-step rolling volatility);
- test lock (D9): the chronologically last 20% of each projected series is
  hashed with `TestSetLock` and never tokenised here;
- splits: `walk_forward_split` on the remaining development data, 3 folds,
  `context_len=50` (F0-09);
- binning: `SigmaBinner` fit on the fold's TRAINING indices only (change;
  volatility with `log_scale=True`). The prototype fit on the first 70% of the
  FULL series with pandas' std (ddof=1); the library uses ddof=0.

For each fold, tokens cover the development data up to the end of that
fold's validation block (train + purge gap + validation). ETT is resampled to
daily twice -- `.last()` and `.mean()` -- and both are reported (F0-11).

Run:
    python scripts/run_f1_11_similarity.py                      # all four ETT series
    python scripts/run_f1_11_similarity.py --ett ETTh1 ETTh2    # one series per station

The four daily ETT series are two near-duplicate pairs (see notes/F1-11.md);
`--ett` runs the test on a subset, written to a file named after it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd

from symbolic_ts.binning import SigmaBinner
from symbolic_ts.projection import ETT_ADAPTER, FINANCE_ADAPTER, project
from symbolic_ts.reproducibility import reproducible_run
from symbolic_ts.splits import TestSetLock, walk_forward_split
from symbolic_ts.vocabulary import NEUTRAL_CHANGE_LABELS, NEUTRAL_VOLATILITY_LABELS

from run_transition_matrices import ALL_TOKENS
from run_transition_similarity import (
    N_PERMUTATIONS,
    RNG_SEED,
    common_defined_rows,
    counts_from_index_arrays,
    frobenius_norm,
    jeffreys_smoothed,
    row_normalise,
    row_wise_kl,
)
from datasets.ett import VALID_VARIANTS as ETT_VARIANTS
from datasets.ett import load_ett
from datasets.finance import VALID_TICKERS as FINANCE_TICKERS
from datasets.finance import load_finance

RESULTS_DIR = REPO_ROOT / "results"
LOCK_DIR = RESULTS_DIR / "test_locks"
TEST_FRACTION = 0.2  # D9, decided 2026-10-05
N_FOLDS = 3
CONTEXT_LEN = 50
TOKEN_TO_IDX = {token: i for i, token in enumerate(ALL_TOKENS)}

# Prototype results this task is compared against, read from their own files.
PROTOTYPE_SUMMARIES = {
    "last": RESULTS_DIR / "transition_similarity_summary_daily.csv",
    "mean": RESULTS_DIR / "transition_similarity_summary_daily_mean.csv",
}


def projected_series(aggregation: str, ett_variants: tuple[str, ...]) -> dict[str, dict[str, pd.DataFrame]]:
    ett = {}
    for variant in ett_variants:
        reading = load_ett(variant).set_index("date")["OT"].resample("D")
        daily = (reading.last() if aggregation == "last" else reading.mean()).dropna()
        ett[variant] = project(daily.to_frame("OT"), ETT_ADAPTER)
    finance = {t: project(load_finance([t]).set_index("date")[["Adj Close"]], FINANCE_ADAPTER) for t in FINANCE_TICKERS}
    return {"ett_daily": ett, "finance": finance}


def lock_and_split(domain: str, series_id: str, aggregation: str, projected: pd.DataFrame) -> pd.DataFrame:
    """Hash the test split (never read here) and return the development part."""
    lock = TestSetLock.create(projected[["change", "volatility"]].to_numpy(), test_fraction=TEST_FRACTION)
    suffix = f"_{aggregation}" if domain == "ett_daily" else ""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    lock.save(LOCK_DIR / f"{domain}{suffix}_{series_id}.json")
    return projected.iloc[: len(projected) - len(lock.indices)]


def fold_token_arrays(dev: pd.DataFrame) -> list[np.ndarray]:
    """One token index array per fold: sigma from that fold's train indices,
    tokens up to the end of its validation block."""
    arrays = []
    for fold in walk_forward_split(dev, n_folds=N_FOLDS, context_len=CONTEXT_LEN):
        train = dev.iloc[fold.train_indices]
        change = SigmaBinner(labels=NEUTRAL_CHANGE_LABELS).fit(train["change"])
        volatility = SigmaBinner(labels=NEUTRAL_VOLATILITY_LABELS, log_scale=True).fit(train["volatility"])
        span = dev.iloc[: fold.validation_indices.max() + 1]
        tokens = [f"{c}_{v}" for c, v in zip(change.transform(span["change"]), volatility.transform(span["volatility"]))]
        arrays.append(np.array([TOKEN_TO_IDX[t] for t in tokens], dtype=np.int64))
    return arrays


def similarity(ett_arrays: list[np.ndarray], finance_arrays: list[np.ndarray], rng: np.random.Generator) -> list[dict]:
    """F0-07's two statistics with their permutation null, unchanged."""
    ett_counts, fin_counts = counts_from_index_arrays(ett_arrays), counts_from_index_arrays(finance_arrays)
    ett_probs, ett_totals = row_normalise(ett_counts)
    fin_probs, fin_totals = row_normalise(fin_counts)
    common = common_defined_rows(ett_totals, fin_totals)

    def kl(a, b, rows):
        sa, sb = jeffreys_smoothed(a), jeffreys_smoothed(b)
        return (row_wise_kl(sa, sb, rows) + row_wise_kl(sb, sa, rows)) / 2

    observed = {"frobenius_norm": frobenius_norm(ett_probs, fin_probs, common),
                "symmetrised_kl_bits": kl(ett_counts, fin_counts, common)}
    null = {k: np.empty(N_PERMUTATIONS) for k in observed}
    for i in range(N_PERMUTATIONS):
        se = counts_from_index_arrays([rng.permutation(a) for a in ett_arrays])
        sf = counts_from_index_arrays([rng.permutation(a) for a in finance_arrays])
        sep, set_ = row_normalise(se)
        sfp, sft = row_normalise(sf)
        rows = common_defined_rows(set_, sft)
        if rows.sum() < common.sum():
            rows = rows & common
        null["frobenius_norm"][i] = frobenius_norm(sep, sfp, rows)
        null["symmetrised_kl_bits"][i] = kl(se, sf, rows)

    return [
        {
            "statistic": k,
            "observed": observed[k],
            "null_mean": null[k].mean(),
            "null_std": null[k].std(),
            "observed_percentile": float((null[k] <= observed[k]).mean() * 100),
            "gap_null_sd": (observed[k] - null[k].mean()) / null[k].std(),
            "rows_compared": int(common.sum()),
            "ett_tokens": int(sum(len(a) for a in ett_arrays)),
            "finance_tokens": int(sum(len(a) for a in finance_arrays)),
        }
        for k in observed
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ett", nargs="+", default=list(ETT_VARIANTS), choices=ETT_VARIANTS)
    ett_variants = tuple(parser.parse_args().ett)
    subset = "" if set(ett_variants) == set(ETT_VARIANTS) else "_" + "_".join(ett_variants)
    rows = []
    with reproducible_run(RNG_SEED, run_name="F1-11", repo_path=REPO_ROOT) as run:
        (RESULTS_DIR / f"f1_11_environment{subset}.json").write_text(json.dumps(run.fingerprint, indent=2, sort_keys=True) + "\n")
        for aggregation in ("last", "mean"):
            rng = np.random.default_rng(RNG_SEED)
            series = projected_series(aggregation, ett_variants)
            per_fold = {}
            for domain, by_id in series.items():
                for series_id, projected in by_id.items():
                    dev = lock_and_split(domain, series_id, aggregation, projected)
                    for k, arr in enumerate(fold_token_arrays(dev)):
                        per_fold.setdefault((domain, k), []).append(arr)
            for k in range(N_FOLDS):
                for result in similarity(per_fold[("ett_daily", k)], per_fold[("finance", k)], rng):
                    rows.append({"aggregation": aggregation, "ett_series": "+".join(ett_variants), "fold": k, **result})
                    print(f"{aggregation} fold {k} {result['statistic']}: observed={result['observed']:.4f} "
                          f"percentile={result['observed_percentile']:.1f} gap={result['gap_null_sd']:.2f} sd")

    df = pd.DataFrame(rows)
    for aggregation, path in PROTOTYPE_SUMMARIES.items():
        proto = pd.read_csv(path).set_index("statistic")
        mask = df["aggregation"] == aggregation
        df.loc[mask, "prototype_percentile"] = df.loc[mask, "statistic"].map(proto["observed_percentile"])
        gap = (proto["observed"] - proto["null_mean"]) / proto["null_std"]
        df.loc[mask, "prototype_gap_null_sd"] = df.loc[mask, "statistic"].map(gap)
    out = RESULTS_DIR / f"f1_11_similarity_by_fold{subset}.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
