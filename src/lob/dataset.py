"""Model-ready rows: features, targets and scaling, fold by fold (notebook 06).

Everything that is estimated (the seasonal profile behind the class threshold,
the intraday profiles, the quantile scaling) comes from the fit days of a fold
only. Evaluation days only get their own features and targets.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import config_path, sigma_windows
from .data import load_book, load_messages
from .features import apply_scaling, day_features, fit_scaling
from .transforms import class_targets, clock_grid, horizon_targets, seasonal_profile


def folds(config: dict) -> list:
    """Walk-forward folds: fit on the first i days, evaluate on day i + 1, and
    finally fit on all four days for the test day. Folds split at day
    boundaries, so no embargo is needed."""
    split = config["split"]
    days = list(split["train"]) + list(split["validation"])
    out = [{"name": f"fold {i}", "fit": days[:i], "evaluate": [days[i]]} for i in range(1, len(days))]
    out.append({"name": "test", "fit": days, "evaluate": list(split["test"])})
    return out


def day_rows(sym: str, date: str, config: dict) -> pd.DataFrame:
    """Raw features and h-second returns for every grid row of one stock and
    day, cached as parquet under artifacts/rows."""
    sc, fc = config["sampling"], config["features"]
    horizons = config["horizons_s"]
    notionals = (fc["small_notional_usd"], fc["large_notional_usd"])
    name = (f"{sym}_{date}_dt{sc['dt_s']}_usd{notionals[0]}-{notionals[1]}"
            f"_h{'-'.join(map(str, horizons))}.parquet")
    path = config_path().parent / "artifacts" / "rows" / name
    if path.exists():
        return pd.read_parquet(path)
    msg, book = load_messages(sym, date), load_book(sym, date, levels=10)
    grid = clock_grid(msg, sc["dt_s"])
    rows = day_features(msg, book, grid, notionals, config["targets"]["seasonal_bucket_min"])
    rows = rows.join(horizon_targets(msg, book, grid, horizons))
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path)
    return rows


def fold_rows(sym: str, fit_days, evaluate_days, config: dict, columns) -> tuple:
    """One stock's rows for one fold, from 09:35.

    For every horizon: the move ``ret_<h>s_bps``, the class ``cls_<h>s``, the
    threshold ``tau_<h>s_bps``, the last h-second move ``past_<h>s_bps`` (for
    persistence) and ``eval_<h>s`` (both targets exist). Plus the scaled
    ``columns`` and ``role`` ("fit" or "evaluate").

    A fit day's class threshold uses the profile of the other fit days (in
    fold 1, the day itself). Returns (rows, scaling parameters)."""
    targets, horizons = config["targets"], config["horizons_s"]
    dt_s = config["sampling"]["dt_s"]
    start = dt.time.fromisoformat(config["sampling"]["start"])
    fit_days, evaluate_days = list(fit_days), list(evaluate_days)
    raw = {d: day_rows(sym, d, config) for d in fit_days + evaluate_days}

    frames = []
    for d, df in raw.items():
        df = df.copy()
        profile_days = [x for x in fit_days if x != d] or fit_days
        for h in horizons:
            window, known = sigma_windows(targets, h)
            profile = seasonal_profile(pd.concat([raw[p][f"ret_{h}s_bps"] for p in profile_days]),
                                       np.concatenate([raw[p].bucket.values for p in profile_days]))
            scale = pd.Series(profile.reindex(df.bucket).values, index=df.index)
            df = df.join(class_targets(df[f"ret_{h}s_bps"], h, dt_s, targets["k"], window, known, scale=scale))
            df[f"past_{h}s_bps"] = df[f"ret_{h}s_bps"].shift(int(round(h / dt_s)))  # move from t - h to t
            df[f"eval_{h}s"] = df[f"ret_{h}s_bps"].notna() & df[f"cls_{h}s"].notna()
        keep = (df.time.dt.time > start).values
        frames.append(df[keep].assign(symbol=sym, date=d, role="fit" if d in fit_days else "evaluate"))
    rows = pd.concat(frames, ignore_index=True)

    params = fit_scaling(rows[rows.role == "fit"], columns)
    target_cols = [f"{k}_{h}s{'_bps' if k in ('ret', 'past', 'tau') else ''}" for h in horizons
                   for k in ("ret", "past", "tau", "cls", "eval")]
    out = pd.concat([rows[["symbol", "date", "role", "time"] + target_cols],
                     apply_scaling(rows, params, columns)], axis=1)
    return out, params
