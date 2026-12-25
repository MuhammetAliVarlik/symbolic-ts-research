"""F1-11 / D2: F0-10's Markov-k baseline, re-run on the real library.

One daily ETT series per station, `.last()` aggregation (decisions A1, B1).
Per decision C2, each result is reported for all three folds.

Run:
    python scripts/run_f1_11_markov.py
"""
from __future__ import annotations

from dataclasses import asdict

from symbolic_ts.reproducibility import reproducible_run

from symbolic_ts_research import bootstrap
from symbolic_ts_research.application.markov_experiment import compare_with_in_domain

SEED = 20260810  # F0-10's seed


def main() -> None:
    finance, ett = bootstrap.finance_source(), bootstrap.ett_source(bootstrap.ETT_ONE_PER_STATION)
    with reproducible_run(SEED, run_name="F1-11-markov", repo_path=bootstrap.REPO_ROOT):
        scores = bootstrap.markov_experiment().run(large=finance, small=ett)
    comparisons = compare_with_in_domain(scores, large=finance.domain, small=ett.domain)

    bootstrap.RESULTS.write_table("f1_11_markov_by_fold", [asdict(score) for score in scores])
    bootstrap.RESULTS.write_table("f1_11_markov_comparisons", [asdict(comparison) for comparison in comparisons])
    for c in comparisons:
        print(f"fold {c.fold} order {c.order} {c.comparison}: clearly worse = {c.clearly_worse}")


if __name__ == "__main__":
    main()
