"""F1-11 / D2: F0-10's Markov-k baseline re-run on the real library.

The Markov model is F0-10's, imported unchanged (`run_markov_baseline`:
orders 1-5, backoff to a Laplace-smoothed order-0 base). What changes is the
token stream and the split, decided 2026-10-05:

- ETT: one daily series per station (ETTh1, ETTh2), `.last()` aggregation
  (decisions A1, B1); finance: the same 7 tickers;
- test lock: the last 20% of each projected series is never used (D9);
- splits: `walk_forward_split`, 3 folds, `context_len=50`; per fold, sigma
  and the Markov counts come from that fold's TRAINING positions only, and
  accuracy is scored on that fold's VALIDATION positions (context may reach
  back into the same series, as in F0-10);
- the equalized-N control is repeated per fold: finance's training data is
  cut to ETT's training size with a contiguous prefix per ticker (F0-10's
  method).

"Clearly worse" keeps F0-10's definition: the cross-domain accuracy Wilson
interval lies entirely below the in-domain one. Per decision C2, each result
is reported for all three folds.

Run:
    python scripts/run_f1_11_markov.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import numpy as np
import pandas as pd

from symbolic_ts.binning import SigmaBinner
from symbolic_ts.metrics import wilson_score_interval
from symbolic_ts.projection import ETT_ADAPTER, FINANCE_ADAPTER, project
from symbolic_ts.reproducibility import reproducible_run
from symbolic_ts.splits import TestSetLock, walk_forward_split
from symbolic_ts.vocabulary import NEUTRAL_CHANGE_LABELS, NEUTRAL_VOLATILITY_LABELS

from run_markov_baseline import MAX_ORDER, build_backoff_models, predict_distribution
from run_transition_matrices import ALL_TOKENS
from datasets.ett import load_ett
from datasets.finance import VALID_TICKERS as FINANCE_TICKERS
from datasets.finance import load_finance

RESULTS_DIR = REPO_ROOT / "results"
ETT_SERIES = ("ETTh1", "ETTh2")  # decision A1
TEST_FRACTION = 0.2
N_FOLDS = 3
CONTEXT_LEN = 50
SEED = 20260810  # F0-10's seed
TOKEN_TO_IDX = {token: i for i, token in enumerate(ALL_TOKENS)}


def development_data() -> dict[str, list[pd.DataFrame]]:
    """Projected series with the locked test split removed."""
    ett = [project(load_ett(v).set_index("date")["OT"].resample("D").last().dropna().to_frame("OT"), ETT_ADAPTER)
           for v in ETT_SERIES]
    finance = [project(load_finance([t]).set_index("date")[["Adj Close"]], FINANCE_ADAPTER) for t in FINANCE_TICKERS]
    out = {}
    for domain, series in (("ett_daily", ett), ("finance", finance)):
        dev = []
        for projected in series:
            lock = TestSetLock.create(projected[["change", "volatility"]].to_numpy(), test_fraction=TEST_FRACTION)
            dev.append(projected.iloc[: len(projected) - len(lock.indices)])
        out[domain] = dev
    return out


def fold_streams(dev_series: list[pd.DataFrame], k: int) -> list[dict]:
    """Per series: the token index array up to the end of fold k's validation
    block, with the train end and validation start/end positions."""
    streams = []
    for dev in dev_series:
        fold = walk_forward_split(dev, n_folds=N_FOLDS, context_len=CONTEXT_LEN)[k]
        train = dev.iloc[fold.train_indices]
        change = SigmaBinner(labels=NEUTRAL_CHANGE_LABELS).fit(train["change"])
        volatility = SigmaBinner(labels=NEUTRAL_VOLATILITY_LABELS, log_scale=True).fit(train["volatility"])
        val_end = int(fold.validation_indices.max()) + 1
        span = dev.iloc[:val_end]
        tokens = [f"{c}_{v}" for c, v in zip(change.transform(span["change"]), volatility.transform(span["volatility"]))]
        streams.append({
            "tokens": np.array([TOKEN_TO_IDX[t] for t in tokens], dtype=np.int64),
            "train_end": int(fold.train_indices.max()) + 1,
            "val_start": int(fold.validation_indices.min()),
            "val_end": val_end,
        })
    return streams


def accuracy_on_validation(models: dict, order: int, streams: list[dict]) -> tuple[int, int]:
    hits = total = 0
    for s in streams:
        arr = s["tokens"]
        for i in range(s["val_start"], s["val_end"]):
            dist = predict_distribution(arr[:i], order, models)
            hits += int(np.argmax(dist) == arr[i])
            total += 1
    return hits, total


def row(fold, train_label, eval_domain, cell, order, n_train, hits, total) -> dict:
    lo, hi = wilson_score_interval(hits, total, confidence=0.95)
    return {"fold": fold, "train": train_label, "eval_domain": eval_domain, "cell_type": cell, "order": order,
            "n_train": n_train, "n_eval": total, "accuracy": hits / total, "wilson_lo": lo, "wilson_hi": hi}


def main() -> None:
    rows = []
    with reproducible_run(SEED, run_name="F1-11-markov", repo_path=REPO_ROOT):
        dev = development_data()
        for k in range(N_FOLDS):
            streams = {d: fold_streams(series, k) for d, series in dev.items()}
            train_arrays = {d: [s["tokens"][: s["train_end"]] for s in ss] for d, ss in streams.items()}
            ett_train_total = sum(len(a) for a in train_arrays["ett_daily"])
            fin_train_total = sum(len(a) for a in train_arrays["finance"])
            fraction = ett_train_total / fin_train_total
            finance_eq = [a[: max(1, int(len(a) * fraction))] for a in train_arrays["finance"]]
            models = {
                "finance": build_backoff_models(train_arrays["finance"], MAX_ORDER),
                "ett_daily": build_backoff_models(train_arrays["ett_daily"], MAX_ORDER),
                "finance_equalized": build_backoff_models(finance_eq, MAX_ORDER),
            }
            n_train = {"finance": fin_train_total, "ett_daily": ett_train_total,
                       "finance_equalized": sum(len(a) for a in finance_eq)}
            for train_label, model in models.items():
                train_domain = "finance" if train_label.startswith("finance") else "ett_daily"
                for eval_domain in ("finance", "ett_daily"):
                    cell = "in-domain" if eval_domain == train_domain else "cross-domain"
                    for order in range(1, MAX_ORDER + 1):
                        hits, total = accuracy_on_validation(model, order, streams[eval_domain])
                        rows.append(row(k, train_label, eval_domain, cell, order, n_train[train_label], hits, total))
            print(f"fold {k}: train tokens ett={ett_train_total}, finance={fin_train_total}, "
                  f"finance_equalized={n_train['finance_equalized']}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "f1_11_markov_by_fold.csv", index=False)

    # F0-10's comparisons, per fold: is cross-domain clearly worse (CI entirely below)?
    comparisons = []
    get = lambda f, tr, ev, o: df[(df.fold == f) & (df.train == tr) & (df.eval_domain == ev) & (df.order == o)].iloc[0]
    pairs = [
        ("ett_daily->finance vs finance in-domain", "ett_daily", "finance", "finance"),
        ("finance->ett_daily vs ett_daily in-domain", "finance", "ett_daily", "ett_daily"),
        ("ett_daily->finance vs finance(equalized) in-domain", "ett_daily", "finance", "finance_equalized"),
    ]
    for k in range(N_FOLDS):
        for name, cross_train, eval_domain, in_train in pairs:
            for order in range(1, MAX_ORDER + 1):
                c, i = get(k, cross_train, eval_domain, order), get(k, in_train, eval_domain, order)
                comparisons.append({"fold": k, "comparison": name, "order": order,
                                    "in_domain_acc": i.accuracy, "cross_domain_acc": c.accuracy,
                                    "clearly_worse": bool(c.wilson_hi < i.wilson_lo)})
    cmp = pd.DataFrame(comparisons)
    cmp.to_csv(RESULTS_DIR / "f1_11_markov_comparisons.csv", index=False)
    print(cmp.pivot_table(index=["comparison", "order"], columns="fold", values="clearly_worse", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
