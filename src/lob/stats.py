"""Statistics for dependent (autocorrelated) series.

Neighbouring rows of a one-second grid are far from independent: targets
overlap, and most signals move slowly. The textbook 1 / sqrt(n) standard error
then misstates how sure a correlation is. This module holds the corrections used
across the notebooks.

    acf                  sample autocorrelations, via FFT
    corr_band            a correlation pooled over days, with a Bartlett ±2 SE band
    correlation_ratio    eta^2: variance explained by group means (e.g. deciles)
    mutual_information   dependence between two integer-coded series, in bits
    day_shift            a within-day rotation in time: the null for a statistic
                         between two autocorrelated series
    block_sums           moving-block bootstrap of column sums: intervals for
                         metrics of overlapping rows
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def acf(x, max_lag: int) -> np.ndarray:
    """Sample autocorrelations of ``x`` at lags 0 .. ``max_lag``; ``x`` holds no NaN."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))                 # zero-padded: no wrap-around
    a = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    return a / a[0]


def corr_band(x: pd.Series, y: pd.Series, day: pd.Series, max_lag: int) -> tuple:
    """Correlation of ``x`` and ``y`` pooled over days, with a Bartlett ±2 SE band.

    If x and y are unrelated but each is autocorrelated, the sample correlation
    has approximately (Bartlett, 1935)

        Var(r) = S / n,   S = 1 + 2 * sum_{k=1..max_lag} rho_x(k) * rho_y(k).

    The textbook band assumes S = 1. An overlapping target alone does not make S
    large: it takes a signal that is persistent too. A fast-changing signal
    (small rho_x) keeps the band narrow even against a heavily overlapping
    target; a slow one widens it.

    S is computed within each day (``day`` labels the rows), so no lag spans the
    overnight gap, and averaged with the days' row counts as weights. Rows where
    x or y is NaN are dropped first. ``max_lag`` is in rows.

    Returns (r, 2 * sqrt(S / n), S).
    """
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
    """eta^2: the share of the variance of ``y`` explained by its means within
    ``groups`` (non-negative integer codes, e.g. deciles 0-9). Unlike a
    correlation it also catches relations that are not monotonic."""
    y = np.asarray(y, dtype=float)
    g = np.asarray(groups)
    n, s = np.bincount(g), np.bincount(g, weights=y)
    used = n > 0
    m = y.mean()
    return float((n[used] * (s[used] / n[used] - m) ** 2).sum() / ((y - m) ** 2).sum())


def mutual_information(a, b) -> float:
    """Mutual information in bits between two non-negative integer-coded
    series of equal length, e.g. a variable's decile and a class."""
    a, b = np.asarray(a), np.asarray(b)
    nb = b.max() + 1
    joint = np.bincount(a * nb + b, minlength=(a.max() + 1) * nb).reshape(-1, nb) / len(a)
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pb)[nz])).sum())


def day_shift(day, min_shift: int, rng) -> np.ndarray:
    """Positions that rotate a series in time within each day, by a random
    offset of at least ``min_shift`` rows: use as ``values[day_shift(...)]``.

    Rows of a day must be contiguous and in time order. The rotated series keeps
    its own autocorrelation but loses its alignment with every other series;
    recomputing a statistic on many rotations gives its distribution when the
    two series are unrelated. Shuffling rows instead would destroy the
    autocorrelation and make chance results look significant."""
    day = np.asarray(day)
    out = np.empty(len(day), dtype=int)
    for d in pd.unique(day):
        sel = np.flatnonzero(day == d)
        out[sel] = np.roll(sel, rng.integers(min_shift, len(sel) - min_shift))
    return out


def block_sums(parts, block: int, n_boot: int, rng, chunk: int = 50) -> np.ndarray:
    """Moving-block bootstrap of the column sums of ``parts`` (rows in time
    order, one day): returns an (n_boot, columns) array.

    Each sample joins ceil(n / block) runs of ``block`` consecutive rows, each
    starting anywhere in the day, so it keeps the dependence between
    neighbouring rows up to the block length. Its length is slightly above n,
    which does not matter for metrics that are ratios of sums. All columns share
    the same blocks: metrics of two forecasts computed from one sample are
    paired."""
    parts = np.asarray(parts, dtype=float)
    n = len(parts)
    block = min(block, n)
    cum = np.vstack([np.zeros(parts.shape[1]), np.cumsum(parts, axis=0)])
    starts = rng.integers(0, n - block + 1, size=(n_boot, -(-n // block)))
    out = np.empty((n_boot, parts.shape[1]))
    for i in range(0, n_boot, chunk):                  # chunks keep memory small
        s = starts[i:i + chunk]
        out[i:i + chunk] = (cum[s + block] - cum[s]).sum(axis=1)
    return out
