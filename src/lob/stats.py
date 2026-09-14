"""Statistics for autocorrelated series.

Neighbouring rows of a one-second grid are far from independent (targets
overlap, signals move slowly), so the usual 1 / sqrt(n) standard errors are too
optimistic. These are the corrections I use in the notebooks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def acf(x, max_lag: int) -> np.ndarray:
    """Autocorrelations of ``x`` at lags 0 .. ``max_lag`` (FFT); no NaN allowed."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))  # zero-padded so it does not wrap around
    a = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return a / a[0]


def corr_band(x: pd.Series, y: pd.Series, day: pd.Series, max_lag: int) -> tuple:
    """Correlation of ``x`` and ``y`` over all days, with a Bartlett +-2 SE band.

    For two unrelated but autocorrelated series, Var(r) ~ S / n with
    S = 1 + 2 * sum_k rho_x(k) * rho_y(k) (Bartlett, 1935). S is computed within
    each day (``day`` labels the rows) and averaged. ``max_lag`` is in rows.

    Returns (r, 2 * sqrt(S / n), S)."""
    ok = (x.notna() & y.notna()).values
    xv, yv, dv = x.values[ok], y.values[ok], np.asarray(day)[ok]
    s_sum = 0.0
    for d in pd.unique(dv):
        sel = dv == d
        lags = min(max_lag, int(sel.sum()) - 1)
        s_sum += sel.sum() * (1 + 2 * np.sum(acf(xv[sel], lags)[1:] * acf(yv[sel], lags)[1:]))
    n = len(xv)
    s = s_sum / n
    return float(np.corrcoef(xv, yv)[0, 1]), float(2 * np.sqrt(s / n)), float(s)


def correlation_ratio(y, groups) -> float:
    """eta^2: share of the variance of ``y`` explained by group means (e.g.
    deciles 0-9). Also catches relations that are not monotonic."""
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    n, s = np.bincount(g), np.bincount(g, weights=y)
    used = n > 0
    m = y.mean()
    return float((n[used] * (s[used] / n[used] - m) ** 2).sum() / ((y - m) ** 2).sum())


def mutual_information(a, b) -> float:
    """Mutual information in bits between two integer-coded series."""
    a, b = np.asarray(a), np.asarray(b)
    nb = b.max() + 1
    joint = np.bincount(a * nb + b, minlength=(a.max() + 1) * nb).reshape(-1, nb) / len(a)
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pb)[nz])).sum())


def day_shift(day, min_shift: int, rng) -> np.ndarray:
    """Indices that rotate a series in time within each day by a random offset
    (at least ``min_shift`` rows). Used as a null: the rotated series keeps its
    autocorrelation but loses its link with everything else. Shuffling rows
    would destroy the autocorrelation and make chance look significant."""
    day = np.asarray(day)
    out = np.empty(len(day), dtype=int)
    for d in pd.unique(day):
        sel = np.flatnonzero(day == d)
        out[sel] = np.roll(sel, rng.integers(min_shift, len(sel) - min_shift))
    return out


def block_sums(parts, block: int, n_boot: int, rng, chunk: int = 50) -> np.ndarray:
    """Moving-block bootstrap of the column sums of ``parts`` (rows of one day,
    in time order). Each sample joins random runs of ``block`` rows, which
    keeps the dependence between neighbouring rows. All columns use the same
    blocks, so metrics computed from one sample are paired.

    Returns an array (n_boot, columns)."""
    parts = np.asarray(parts, dtype=float)
    n = len(parts)
    block = min(block, n)
    cum = np.vstack([np.zeros(parts.shape[1]), np.cumsum(parts, axis=0)])
    starts = rng.integers(0, n - block + 1, size=(n_boot, -(-n // block)))
    out = np.empty((n_boot, parts.shape[1]))
    for i in range(0, n_boot, chunk):  # in chunks to save memory
        s = starts[i:i + chunk]
        out[i:i + chunk] = (cum[s + block] - cum[s]).sum(axis=1)
    return out
