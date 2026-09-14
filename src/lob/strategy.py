"""A simple cost-aware trading rule on the forecasts (notebook 10).

Trade when the expected move is larger than the round-trip cost, one position
at a time, and close after h seconds. The cost is what a $10,000 order pays
against the mid when it walks the book (``cost_bps``), on entry and on exit.
There are no commissions in the data, so this is a best case for a taker.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import day_rows, fold_rows


def trade_inputs(sym: str, fold: dict, config: dict) -> pd.DataFrame:
    """Rows of one stock for a fold, with the entry cost ``cost_bps``, and per
    horizon the exit cost ``exit_cost_<h>s``, the move, ``sigma_<h>s`` and
    ``eval_<h>s``. The fit rows are included for ``class_means``."""
    dt_s, k = config["sampling"]["dt_s"], config["targets"]["k"]
    rows, _ = fold_rows(sym, fold["fit"], fold["evaluate"], config, config["features"]["full"])
    costs = []
    for d in fold["evaluate"]:
        day = day_rows(sym, d, config)[["time", "cost_bps"]].copy()
        for h in config["horizons_s"]:
            day[f"exit_cost_{h}s"] = day.cost_bps.shift(-int(round(h / dt_s)))
        costs.append(day.assign(date=d))
    out = rows.merge(pd.concat(costs), on=["date", "time"], how="left")
    for h in config["horizons_s"]:
        out[f"sigma_{h}s"] = out[f"tau_{h}s_bps"] / k
    return out


def class_means(fit: pd.DataFrame, h: int) -> np.ndarray:
    """Average z = y / sigma of each class (down, flat, up) on the fit rows,
    used to turn class probabilities into an expected move."""
    use = fit[fit[f"eval_{h}s"]]
    z = (use[f"ret_{h}s_bps"] / use[f"sigma_{h}s"]).values
    c = use[f"cls_{h}s"].astype(int).values
    return np.array([z[c == v].mean() for v in (-1, 0, 1)])


def simulate(times, signal, y, entry, exit_, threshold, h: float) -> pd.DataFrame:
    """Runs the rule: open a position in the direction of ``signal`` when
    ``|signal| > threshold`` and nothing is open, close it h seconds later.
    Each trade earns side * y and pays entry + exit cost (bps).

    Returns one row per trade: row, side, gross, cost, net."""
    t = pd.to_datetime(times).values.astype("datetime64[ns]").astype(np.int64)
    candidates = np.flatnonzero(np.abs(signal) > threshold)
    free, out = -np.inf, []
    for i in candidates:
        if t[i] >= free:
            side = np.sign(signal[i])
            out.append((i, side, side * y[i], entry[i] + exit_[i]))
            free = t[i] + h * 1e9
    trades = pd.DataFrame(out, columns=["row", "side", "gross", "cost"])
    trades["net"] = trades.gross - trades.cost
    return trades
