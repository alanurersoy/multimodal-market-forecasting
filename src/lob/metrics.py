"""Metrics of forecasts on one evaluation day, with moving-block bootstrap intervals.

Every metric is a function of sums over rows. A bootstrap sample is then a sum
of block sums (``lob.stats.block_sums``), and all forecasts of a day are scored
on the same resampled blocks, which gives the interval of a paired difference
(model minus baseline) and not only of each metric alone.

Regression (y and the forecast in bps):
    r2_zero    1 - sum (y - yhat)^2 / sum y^2: the share of the squared move
               explained, against the zero forecast ("no change"; Campbell and
               Thompson, 2008). Above 0 only if the model beats it.
    ic         information coefficient: the Spearman correlation of forecast and
               move. Undefined for a constant forecast.
Classification (y in {-1, 0, 1}; the forecast as probabilities of down, flat, up):
    accuracy   share of rows whose most probable class is the true one
    macro_f1   F1 of each class, averaged: always answering one class scores
               low, however common that class is
    log_loss   mean -log p(true class): the quality of the probabilities, which
               a trading rule reads. Undefined for a hard (0/1) forecast.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .stats import block_sums

METRICS = {"regression": ("r2_zero", "ic"), "classification": ("accuracy", "macro_f1", "log_loss")}
LOWER_IS_BETTER = {"log_loss"}


def block_length(h: float, dt: float) -> int:
    """Bootstrap block in rows: at least 2h, and at least a minute (notebook 06)."""
    return int(round(max(2 * h, 60) / dt))


def _ranks(x) -> np.ndarray:
    return pd.Series(np.asarray(x, dtype=float)).rank(pct=True).values - 0.5


def _parts(y, forecast, kind: str) -> np.ndarray:
    # The per-row terms whose sums give every metric of `kind`.
    y = np.asarray(y, dtype=float)
    ones = np.ones(len(y))
    if kind == "regression":
        f = np.asarray(forecast, dtype=float)
        ry, rf = _ranks(y), _ranks(f)                   # ranks of the whole day
        return np.column_stack([(y - f) ** 2, y ** 2, rf, ry, rf * rf, ry * ry, rf * ry, ones])
    p = np.asarray(forecast, dtype=float)
    true = (y + 1).astype(int)
    confusion = np.zeros((len(y), 9))
    confusion[np.arange(len(y)), true * 3 + p.argmax(1)] = 1
    hard = np.all((p == 0) | (p == 1))
    loss = np.full(len(y), np.nan) if hard else -np.log(np.clip(p[np.arange(len(y)), true], 1e-15, 1))
    return np.column_stack([confusion, loss, ones])


def _metrics(s: np.ndarray, kind: str) -> dict:
    # Metrics from summed parts; `s` is (..., parts), one row per bootstrap sample.
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "regression":
            n = s[..., 7]
            mf, my = s[..., 2] / n, s[..., 3] / n
            cov = s[..., 6] / n - mf * my
            vf, vy = s[..., 4] / n - mf ** 2, s[..., 5] / n - my ** 2
            ic = np.where(vf > 1e-12, cov / np.sqrt(vf * vy), np.nan)
            return {"r2_zero": 1 - s[..., 0] / s[..., 1], "ic": ic}
        confusion = s[..., :9].reshape(s.shape[:-1] + (3, 3))   # true x predicted
        tp = np.diagonal(confusion, axis1=-2, axis2=-1)
        both = confusion.sum(-1) + confusion.sum(-2)            # 2 TP + FP + FN
        f1 = np.where(both > 0, 2 * tp / np.where(both > 0, both, 1), 0.0)
        n = s[..., 10]
        return {"accuracy": tp.sum(-1) / n, "macro_f1": f1.mean(-1), "log_loss": s[..., 9] / n}


def point_metrics(y, forecast, kind: str) -> dict:
    """The metrics of one forecast, without intervals."""
    return {k: float(v) for k, v in _metrics(_parts(y, forecast, kind).sum(0), kind).items()}


def evaluate(y, forecasts: dict, kind: str, block: int, reference: str = None,
             n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """Metrics of each forecast in ``forecasts`` (name -> array) on the rows of
    ONE evaluation day, in time order, with ``level`` moving-block bootstrap
    intervals. With ``reference`` (one of the names), also the paired difference
    forecast - reference and its interval.

    Returns one row per forecast and metric: value, lo, hi, and diff, diff_lo,
    diff_hi."""
    names = list(forecasts)
    parts = [_parts(y, forecasts[m], kind) for m in names]
    width = parts[0].shape[1]
    stacked = np.hstack(parts)
    boot = block_sums(stacked, block, n_boot, np.random.default_rng(seed))
    total = stacked.sum(0)
    point = {m: _metrics(total[i * width:(i + 1) * width], kind) for i, m in enumerate(names)}
    sample = {m: _metrics(boot[:, i * width:(i + 1) * width], kind) for i, m in enumerate(names)}
    q = [(1 - level) / 2, (1 + level) / 2]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN: undefined metric
        for m in names:
            for metric in METRICS[kind]:
                b = sample[m][metric]
                row = {"forecast": m, "metric": metric, "value": float(point[m][metric]),
                       "lo": np.nanquantile(b, q[0]), "hi": np.nanquantile(b, q[1])}
                if reference is not None and m != reference:
                    d = b - sample[reference][metric]
                    row.update(diff=float(point[m][metric] - point[reference][metric]),
                               diff_lo=np.nanquantile(d, q[0]), diff_hi=np.nanquantile(d, q[1]))
                rows.append(row)
    return pd.DataFrame(rows)
