"""Size of the locked test part for candidate fractions (input to decision D9).

Run:
    python scripts/run_test_fraction_sizing.py
"""
from __future__ import annotations

from symbolic_ts_research import bootstrap
from symbolic_ts_research.application.holdout_sizing import projected_lengths

CANDIDATE_FRACTIONS = (0.10, 0.15, 0.20, 0.25, 0.30)


def main() -> None:
    ett, finance = bootstrap.ett_source(), bootstrap.finance_source()
    lengths = {source.domain: projected_lengths(source) for source in (ett, finance)}
    sizing = bootstrap.holdout_sizing()
    rows = [sizing.row(fraction, lengths, shortest_domain=ett.domain) for fraction in CANDIDATE_FRACTIONS]
    for row in rows:
        print(row)
    print(f"wrote {bootstrap.RESULTS.write_table('test_fraction_sizing', rows)}")


if __name__ == "__main__":
    main()
