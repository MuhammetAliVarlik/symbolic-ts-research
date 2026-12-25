# symbolic-ts-research

This is the research repository for the thesis *"Modelling Time Series as a Symbolic
Language: Small Language Models for Cross-Domain Transfer on Edge Hardware."*

It uses [`symbolic-ts`](../symbolic-ts) (the core library). Its results go into the
application demonstration in [`FinwiseBackend`](../FinwiseBackend).

The text follows ASD-STE100 Simplified Technical English. Code names, file names and
quoted output keep their original form.

## Status

**Phase 0 (feasibility) is complete. Phase 1 (core library) is complete except for one
library item of `F1-11`.**

Phase 0 asked one question before any model training. Does a symbolic representation
hold real shared structure between two unrelated domains: financial returns and an
industrial sensor dataset (ETT)? If not, model training would look for a similarity that
does not exist.

```mermaid
flowchart LR
    P0["Phase 0\nfeasibility\n(prototype code)"] --> G0{"Phase 0 gate"}
    G0 -->|"proceed with caveats"| P1["Phase 1\nsymbolic-ts library"]
    P1 --> R["F1-11: Phase 0 tests\nagain, on the library"]
    R --> G1{"Gate revisited\n2026-10-05"}
    G1 -->|"proceed with\nupdated caveats"| P2["Phase 2\nbaseline pipeline"]
```

## Phase 0 verdict, revisited after F1-11

**Decision: Muhammet (2026-10-05): proceed to Phase 2, with five caveats.** It is not an unconditional pass. Each result had a check for specific artifacts. F1-11 then ran the
two gate tests again on the real library and found two method problems.

Full reasons: `experiments/notes/phase0_gate.md` and `experiments/notes/F1-11.md`.

### What Phase 0 tested, in sequence

| Task | Question | Phase 0 finding |
|---|---|---|
| F0-01/02 | Are the datasets frozen and reproducible? | Yes. Each has a snapshot, a hash and a manifest entry. |
| F0-03 | Are the series stationary? | Not at the raw level (expected). The first difference makes both domains stationary. |
| F0-04 | Does a simple symbolic binning work on real data? | No. Finance needs log returns. Volatility needs log-scale bins. The non-stationary `level` channel was removed (D2: 2 channels, not 3). |
| F0-05 | Do the two domains use a similar token vocabulary? | Yes. The effect size is small (Cramér's V = 0.108), and the top tokens are shared. |
| F0-06 | Does each domain have real sequential structure? | Yes. Conditional structure explains approximately 41–47% of the marginal entropy in each domain. |
| F0-07 | Are the transition matrices more similar than chance? | No at the native sampling rate. Daily matching makes the gap much smaller. The size of the remaining gap depends on the daily aggregation (F0-11). |
| F0-08 | Is a sequence close to random? | No. The entropy rate is 40–52% of the theoretical maximum in all domains. |
| F0-09 | How far back must the model look? | The PACF gives a context window of **50** steps. The first placeholder was 30. The ACF-only estimate of 150 included a rolling-window artifact. |
| F0-10 | Is a cross-domain model clearly worse than an in-domain model? | Partly. In Phase 0, a penalty stayed at orders 4–5 after training sizes were made equal, in one direction only (ETT→finance). F1-11 does not confirm the equal-size result (see below). |

### What F1-11 changed

F1-11 ran the F0-07 similarity test and the F0-10 Markov baseline again. The tokens now
come from `symbolic-ts`, not from the Phase 0 prototype:

```mermaid
flowchart LR
    S["Each series\n(finance: 7 tickers,\nETT: ETTh1 + ETTh2, daily)"] --> L["Last 20% locked\n(TestSetLock, D9)\nnever used"]
    S --> D["First 80%\n(development data)"]
    D --> W["walk_forward_split\n3 folds, context_len=50"]
    W --> B["SigmaBinner fit on\nthe fold's train part only"]
    B --> T["Tokens"]
    T --> SIM["F0-07 similarity\n(unchanged statistics)"]
    T --> MK["F0-10 Markov\n(unchanged model)"]
    SIM & MK --> C2{"Same direction\nin all 3 folds?"}
```

F1-11 found two method problems in Phase 0:

1. **The four daily ETT series are two pairs of near-duplicates.** On development data,
   the daily `change` correlation is 0.947–0.999 within each pair (ETTh1–ETTm1,
   ETTh2–ETTm2). The permutation null treated the four series as independent. F1-11 thus
   uses one series per station: ETTh1 and ETTh2.
2. **Phase 0 used the region that is now the locked test split.** F0-03 to F0-11 used
   full series. No model was evaluated on that region, but the thesis discloses it.

The results on the library, for all three folds:

| Gate criterion | Result on the library |
|---|---|
| 1. Transition matrices more similar than chance | No consistent result. With one ETT series per station, Frobenius is mostly on the "more similar" side, and symmetrised KL is on the "more different" side. The ETT side has approximately 24 observations per row in fold 0. |
| 2. Cross-domain Markov clearly worse | ETT→finance is clearly worse at orders 2–4 in all three folds. Finance→ETT is never worse. After equal training sizes, the penalty occurs in fold 2 only, so it does not hold under the all-folds rule. |

```mermaid
flowchart TB
    Q1{"Criterion 1:\nall folds agree?"} -->|no| O1["Open question\nuntil Phase 4 (T1)"]
    Q2{"Criterion 2:\nETT→finance worse\nin all folds?"} -->|"yes, orders 2–4"| O2["Penalty is real"]
    O2 --> Q3{"Still worse after\nequal training size,\nin all folds?"}
    Q3 -->|"no (fold 2 only)"| O3["Cause not settled"]
```

### The five caveats carried into Phase 2

1. Gate criterion 1 is open. It stays an open question until Phase 4, where T1 measures
   transfer directly.
2. The ETT→finance Markov penalty is real, but its cause is not settled. The equal-size
   control does not show, in all folds, more than a training-size effect.
3. The daily ETT results of Phase 0 used four series that are two near-duplicate pairs.
   The numbers stay on record and are cited with this limit.
4. Phase 0 saw the now-locked test region. The thesis discloses this.
5. The similarity test was calculated with many variants (statistics, aggregations,
   series sets, folds). No variant is cited alone.

### Design decisions from Phase 0 and F1-11

- **D2:** two channels (change, volatility), not three. A non-stationary level does not
  fit fixed thresholds from the training data.
- Finance `change` uses **log returns**. Raw dollar differences fail over many years for
  an asset whose price grows.
- **Context window: 50**, from the PACF.
- Volatility bins use a **log scale**. The sigma fit excludes near-zero windows.
- **D9 test split: the last 20% of each series** (decided 2026-10-05). This agrees with
  the ETT split of Informer and Autoformer (12/4/4 months). The choice used only series
  lengths (`results/test_fraction_sizing.csv`), not results.
- **ETT: one daily series per station** (ETTh1, ETTh2), and **`.last()`** as the default
  daily aggregation, because it agrees with the end-of-day finance close. `.mean()` is
  still reported (decided 2026-10-05).
- **A result counts only if all three folds agree** (decided 2026-10-05, before the
  Markov baseline ran again).

## Reproducing the results

A script and a result file produce each claim above. Nobody types a number by hand:

```
scripts/           Phase 0: run_stationarity.py, run_token_frequency.py,
                    run_transition_matrices.py, run_transition_similarity.py,
                    run_information_theory.py, run_acf_pacf.py,
                    run_markov_baseline.py, run_markov_equalized_n.py,
                    run_white_noise_sanity_check.py, run_white_noise_change_only.py
                   F1-11: run_test_fraction_sizing.py, run_f1_11_similarity.py,
                    run_f1_11_markov.py
results/            *.csv outputs for each report below; test_locks/ holds the D9 locks
figures/output/     the A1–A9 figure set, made from results/*.csv
experiments/notes/  one report per task (F0-03.md … F1-11.md) and phase0_gate.md
```

```mermaid
flowchart LR
    DS["datasets/\n(frozen snapshots)"] --> SC["scripts/"]
    LIB["symbolic-ts\n(editable install)"] --> SC
    SC --> RES["results/*.csv"]
    RES --> FIG["figures/output/"]
    RES --> NOTES["experiments/notes/"]
    NOTES --> README["this README"]
```

### Shared code with the library

The research scripts install `symbolic-ts` in editable mode. Thus a Phase 0 result and a
later thesis result come from the same function, not from two copies:

```bash
.venv/bin/pip install -e ../symbolic-ts
.venv/bin/pip install -e .
```

Since `F1-08`, the stationarity tests (`F0-03`) and the ACF/PACF analysis (`F0-09`) use
`symbolic_ts.stationarity`. They do not call `statsmodels` directly. Both scripts ran
again after the change. All three result files were byte-identical to the committed
Phase 0 versions, so the figures and notes stay valid.

```mermaid
flowchart LR
    S1["scripts/run_stationarity.py\n(F0-03)"] --> L["symbolic_ts.stationarity\nadf_test · kpss_test\nacf_with_bounds · pacf_with_bounds"]
    S2["scripts/run_acf_pacf.py\n(F0-09)"] --> L
    L --> SM["statsmodels"]
    S1 --> R1["results/stationarity.csv"]
    S2 --> R2["results/acf_pacf.csv\nresults/acf_pacf_decorrelation_lags.csv"]
    R1 --> F1["Figure A2"]
    R2 --> F2["Figure A8"]
```

## Code architecture

Since `F1-18`, new experiments use Clean Architecture. The code has four layers. An import
can point only to the same layer or to an inner layer:

```mermaid
flowchart LR
    SC["scripts/\nstart a run, print"] --> B["bootstrap\nconnects the parts"]
    B --> AD["adapters\nParquet, locks, CSV"]
    B --> AP["application\none class per experiment"]
    AD -->|"implements the ports"| AP
    AP --> D["domain\nsymbols, statistics,\nMarkov model"]
    D --> LIB["symbolic-ts"]
```

- **domain** does the calculations. It does not read or write files.
- **application** controls the sequence of an experiment. It gets each external part
  through an interface in `ports.py`.
- **adapters** read the data and write the results.
- **bootstrap** is the only module that selects the adapters and holds the decided settings.

| Change | What you write | What stays the same |
|---|---|---|
| New data provider | A class with the `SeriesSource` interface | The experiments |
| New similarity measure | A class with the `SimilarityStatistic` interface | The permutation test |
| New null model on the symbols | A class with the `NullModel` interface | The permutation test |

`tests/test_architecture.py` fails if an inner layer imports an outer layer, or if a new
script imports a different script. GitHub Actions runs the tests on each push. The finance
prices are not there, so GitHub Actions skips the tests that read them.

The Phase 0 scripts did not change. They are the record of how the Phase 0 results were
made, and new code does not import them. After the change to the new structure, all F1-11
result tables and test locks were byte-identical.

A test lock is written one time. After that, each run compares the data with the lock and
stops if the data changed.

## Repository layout

```
datasets/       finance and ETT loaders, ETT snapshots, MANIFEST.json, DATA_LICENSES.md
experiments/    baselines, configs, per-task notes
figures/        style module + generation scripts
results/        CSV outputs, one source of truth per figure/table
scripts/        entry points for each task
symbolic_ts_research/  domain, application, adapters, bootstrap
tests/          data, domain, experiment and architecture tests
```

## Data

- **ETT** is in the repository. Source: Zhou et al., [ETDataset](https://github.com/zhouhaoyi/ETDataset),
  licence CC BY-ND 4.0. Only the file format changed.
- **Finance prices** are not in the repository. `MANIFEST.json` records the SHA-256 of each
  file. Run `python scripts/fetch_finance.py` to download the prices again.

```mermaid
flowchart LR
    M["MANIFEST.json\n(SHA-256 of each file)"] --> C{"Same SHA-256?"}
    F["scripts/fetch_finance.py"] --> L["snapshots/finance/\n(local only)"] --> C
    C -->|yes| R["Same input as the experiments"]
    C -->|no| N["The provider changed old prices"]
```

The MIT License applies to the code only. See [`datasets/DATA_LICENSES.md`](datasets/DATA_LICENSES.md).

## Related repositories

- [`symbolic-ts`](../symbolic-ts): the core library for this research
- [`FinwiseBackend`](../FinwiseBackend): the application demonstration for this research
