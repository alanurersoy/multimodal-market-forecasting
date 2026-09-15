# Multi-Modal Market Forecasting

My solution to the research assignment: forecasting short-horizon price moves
of AMZN, TSLA and BRK.B from limit order book (LOB) data, 16–20 March 2026.

## Layout

```
data/                 raw parquet files, not in git (see below)
config.yaml           my choices: split, sampling, horizons, targets, features
src/lob/
  data.py             loading the files and checking the data contract
  config.py           reading and checking config.yaml
  transforms.py       top of book, fills, the rebuilt book, clock grid, targets
  stats.py            statistics for autocorrelated series
  features.py         features at every grid row and their scaling
  dataset.py          walk-forward folds: features, targets and scaling per fold
  models.py           baselines, linear models and XGBoost
  sequence.py         a shallow DeepLOB (PyTorch)
  metrics.py          metrics with block-bootstrap intervals
  strategy.py         the trading rule
notebooks/            01–12, one step of the project each (table below)
pyproject.toml        makes src/lob importable as `lob`
```

The notebooks show the analysis and the decisions; reusable code is in `lob`.

## Data

The dataset (864 MB) is not in git. Put it in `data/` at the project root:

```
data/
├── AMZN/2026-03-16/{message,orderbook}_2026-03-16.parquet
├── TSLA/...
└── BRK.B/...
```

`lob.data.data_root()` finds it from the project root or from `notebooks/`.
Set `LOB_DATA_ROOT` if it is somewhere else.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install numpy pandas pyarrow matplotlib jupyterlab nbconvert scikit-learn xgboost torch
.venv/bin/pip install -e .
.venv/bin/jupyter lab
```

On macOS XGBoost needs OpenMP: `brew install libomp`. Without Homebrew you can
use scikit-learn's copy by starting Jupyter like this:

```bash
DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.9/site-packages/sklearn/.dylibs" .venv/bin/jupyter lab
```

## Notebooks

| Notebook | What it does |
|---|---|
| `01_data_understanding` | File structure, event types, data quality, the three stocks compared |
| `02_time_representation` | Clock time vs event time; why a one-second grid from 09:35 |
| `03_horizons` | Choosing 10, 60 and 300 seconds |
| `04_targets` | Regression and three-class targets, and their distributions |
| `05_predictability` | Is there anything to predict? Size vs direction |
| `06_features_and_protocol` | The features, a leakage (truncation) test and the walk-forward protocol |
| `07_baselines_and_classical_models` | Baselines, linear models and XGBoost on the folds |
| `08_sequence_model` | A shallow DeepLOB on the raw book |
| `09_test_day` | The chosen models evaluated once on 20 March |
| `10_trading_strategy` | A cost-aware trading rule and a perfect-foresight oracle |
| `11_stress_test` | Latency, market regime and feature ablation |
| `12_summary` | All models and metrics in one place, and the key decisions |

## Running the code

Run the notebooks in order. Later notebooks read what earlier ones save in
`artifacts/`: 06 builds the feature rows (07 and 08 also build them if they are
missing), and 07, 08 and 09 save the forecasts that 10, 11 and 12 read.
Notebook 09 is the test day and is meant to be run once.

To run a notebook from the project root without opening Jupyter:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/07_baselines_and_classical_models.ipynb
```

On macOS without Homebrew, put the `DYLD_FALLBACK_LIBRARY_PATH=...` part from
above in front of the command. Rough run times: 01–06 a few minutes each (they
read all the files), 07 about a minute, 08 under ten minutes, 09 five to ten
minutes, 10–12 under a minute each.

Some results are cached under `artifacts/` (not in git): feature rows
(`rows/`), the ten-level book (`book/`) and the forecasts (`forecasts/`). The
first run of notebook 06 builds the feature rows (about 15 s per AMZN or TSLA
day). Notebook 08 uses Apple's GPU (MPS) if available.

The notebooks are committed with their outputs, so the results can be read on
GitHub without running anything. Notebooks 08 and 09 train on the GPU, which is
not bit-for-bit deterministic, so a rerun there can give slightly different
numbers; the other notebooks reproduce exactly.
