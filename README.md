# Multi-Modal Market Forecasting

Research assignment: forecasting short-horizon price movement from
high-frequency limit order book (LOB) data.

## Layout

```
data/                 raw parquet, NOT in version control (see below)
config.yaml           research settings: the chronological split, sampling, horizons, targets
src/lob/
  data.py             loading, time handling, the data contract and its checks
  config.py           reads and checks config.yaml
  stats.py            statistics for autocorrelated series (Bartlett bands)
  features.py         model inputs at every grid row, and their scaling
  dataset.py          walk-forward folds: features, targets and scaling per fold
  models.py           baselines, linear models and XGBoost, fitted fold by fold
  sequence.py         a shallow DeepLOB on the raw ten-level book (PyTorch)
  metrics.py          metrics with moving-block bootstrap intervals
  transforms.py       top of book, fills (auction prints flagged), market moments,
                      the book rebuilt from messages
notebooks/
  01_data_understanding.ipynb
  02_time_representation.ipynb
  03_horizons.ipynb
  04_targets.ipynb
  05_predictability.ipynb
  06_features_and_protocol.ipynb
  07_baselines_and_classical_models.ipynb
  08_sequence_model.ipynb
report/
  report.tex          the report (draft; compile with pdfLaTeX, e.g. on Overleaf)
pyproject.toml        makes src/lob importable as `lob`
```

Code is split by *why it changes*: `lob.data` changes only if the data format
changes; `lob.transforms` grows as the research moves on. Notebooks hold the
evidence and reasoning; reusable code lives in the package.

## Data

The dataset (864 MB of parquet) is not in version control. Place it at `data/`
in the project root:

```
data/
├── AMZN/2026-03-16/{message,orderbook}_2026-03-16.parquet
├── TSLA/...
└── BRK.B/...
```

`lob.data.data_root()` finds it by walking up from the working directory, so
notebooks run from the project root or from `notebooks/`. Set `LOB_DATA_ROOT`
if the data lives elsewhere.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install numpy pandas pyarrow matplotlib jupyterlab scikit-learn xgboost
.venv/bin/pip install -e .
.venv/bin/jupyter lab
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`. Without
Homebrew, scikit-learn's own copy can be used by starting Jupyter as

```bash
DYLD_FALLBACK_LIBRARY_PATH="$PWD/.venv/lib/python3.9/site-packages/sklearn/.dylibs" .venv/bin/jupyter lab
```

## The data contract

`lob.data` defines the facts established about the dataset (price scale, tick
size, session hours, how executions are recorded) together with
`check_contract()`, which re-tests them on any file. These are facts derived
from the data in notebook 01, not settings; see that notebook for the evidence.

## Notebooks

| Notebook | Stage |
|---|---|
| `notebooks/01_data_understanding.ipynb` | Data structure, semantics, quality, cross-symbol comparison |
| `notebooks/02_time_representation.ipynb` | Choosing a time representation: activity profile, clock-grid cost, event clocks, volatility homogeneity, the open |
| `notebooks/03_horizons.ipynb` | Choosing the forecast horizons: move size against spread, zero targets, independent observations, message intensity, autocorrelation, signal decay |
| `notebooks/04_targets.ipynb` | Defining the targets: regression and volatility-scaled classification (recent level with a seasonal correction), their distributions across stocks and horizons, the evaluation rows |
| `notebooks/05_predictability.ipynb` | Exploring predictability: direction and size of the move against spread, depth, imbalance, order flow, activity, volatility and the recent move |
| `notebooks/06_features_and_protocol.ipynb` | Features (the book rebuilt to ten levels, evidence, failed candidates, overlap, truncation test) and the evaluation protocol (walk-forward folds, leakage audit, scaling) |
| `notebooks/07_baselines_and_classical_models.ipynb` | Baselines (zero, ZeroR, persistence) and classical models (ridge / logistic, XGBoost; per stock and pooled; core and full features) on the walk-forward folds, with paired block-bootstrap comparisons |
| `notebooks/08_sequence_model.ipynb` | A shallow DeepLOB on the raw ten-level book (multi-resolution history, multi-task heads, one pooled network per seed), against the baselines and the classical models |

Feature rows are cached under `artifacts/rows/` (not in version control); the
first run of notebook 06 builds them, about 15 seconds per AMZN or TSLA day.
Notebooks 07 and 08 write the forecasts of each fold to `artifacts/forecasts/`;
notebook 08 caches the ten-level book at every second under `artifacts/book/`
and trains on Apple's GPU (MPS) when present (`pip install torch`).

## Notes on committing

Notebook outputs are large. Strip them before committing:

```bash
.venv/bin/jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```
