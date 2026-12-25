# Data licences

The MIT License of this repository applies to the code. It does not apply to the data.

## ETT (`snapshots/ett/`)

- Source: Electricity Transformer Dataset, <https://github.com/zhouhaoyi/ETDataset>
- Paper: H. Zhou et al., "Informer: Beyond Efficient Transformer for Long Sequence
  Time-Series Forecasting", AAAI 2021, <https://arxiv.org/abs/2012.07436>
- License: Creative Commons Attribution-NoDerivatives 4.0 International (CC BY-ND 4.0),
  <https://creativecommons.org/licenses/by-nd/4.0/>
- Change: the file format only (CSV to Parquet).

Do not commit modified versions of this data, for example daily series or token sequences.

## Finance (`snapshots/finance/`, not in the repository)

The prices come from Yahoo Finance through `yfinance`. No permission to redistribute them
was found, so the repository does not contain them. `MANIFEST.json` records the SHA-256,
the row count and the date range of each file that the experiments used.

`scripts/fetch_finance.py` downloads the data again. The provider can correct old prices,
so a new download can have a different SHA-256. The script also overwrites the finance
entries of `MANIFEST.json`. Compare the new entries with the committed entries.
