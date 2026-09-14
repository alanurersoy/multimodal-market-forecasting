"""Baselines and classical models, fitted fold by fold (notebook 07).

Regression models learn z = y / sigma (the move in units of its recent
volatility, sigma = tau / k from notebook 04) and forecast sigma * z. This way
calm and busy minutes count the same, and one pooled model can serve all three
stocks. Only the penalty of the linear models and the number of trees are
tuned, on the inner check of the fit days; everything else is fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import fold_rows

CLASSES = np.array([-1, 0, 1])
RIDGE_ALPHAS = tuple(10.0 ** np.arange(0, 7))  # 1 .. 1e6
LOGISTIC_CS = tuple(10.0 ** np.arange(-6, 1))  # 1e-6 .. 1
XGB_PARAMS = {
    "max_depth": 3,  # shallow trees
    "learning_rate": 0.05,
    "min_child_weight": 200,  # large leaves
    "subsample": 0.7,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
    "tree_method": "hist",
    "nthread": 8,
    "seed": 0,
}
MAX_TREES, PATIENCE = 2000, 100


def _xgboost():
    try:
        import xgboost
    except Exception as err:  # libomp missing on macOS
        raise ImportError("XGBoost needs the OpenMP runtime (libomp): `brew install libomp`, or see the "
                          "README for starting Jupyter with scikit-learn's copy") from err
    return xgboost


def targets(rows: pd.DataFrame, h: int, k: float) -> tuple:
    """The move in bps, its class and sigma = tau / k, for horizon h."""
    return (rows[f"ret_{h}s_bps"].to_numpy(float), rows[f"cls_{h}s"].to_numpy(float),
            rows[f"tau_{h}s_bps"].to_numpy(float) / k)


def baselines(fit: pd.DataFrame, evaluate: pd.DataFrame, h: int) -> tuple:
    """Forecasts that use no feature, for the ``evaluate`` rows.

    Regression (bps): zero (no change), ZeroR (mean move of the fit rows) and
    persistence (the last h seconds repeat). Classification (probabilities of
    down / flat / up): ZeroR (class shares of the fit rows) and persistence (the
    class of the last h-second move)."""
    n = len(evaluate)
    past = evaluate[f"past_{h}s_bps"].fillna(0).to_numpy(float)
    tau = evaluate[f"tau_{h}s_bps"].to_numpy(float)
    regression = {"zero": np.zeros(n), "ZeroR": np.full(n, fit[f"ret_{h}s_bps"].mean()), "persistence": past}
    shares = np.array([(fit[f"cls_{h}s"] == c).mean() for c in CLASSES])
    past_class = np.sign(past) * (np.abs(past) > tau)
    classification = {"ZeroR": np.tile(shares, (n, 1)),
                      "persistence": (past_class[:, None] == CLASSES).astype(float)}
    return regression, classification


def inner_split(fit: pd.DataFrame, h: int, share: float = 0.2, blocks: int = 5) -> tuple:
    """Masks for the inner fit and the inner check of the fit rows.

    The check is the last part of each of five equal stretches of every fit day,
    so settings are not chosen on one time of day only. Rows within h seconds
    of a check block are dropped from both, because their targets overlap it."""
    train, check = np.zeros(len(fit), bool), np.zeros(len(fit), bool)
    ns = 1_000_000_000
    times = fit.time.values.astype("datetime64[ns]").astype(np.int64)
    for idx in fit.groupby(["symbol", "date"]).indices.values():
        t = times[idx]
        t0, t1 = t.min(), t.max() + ns
        width = (t1 - t0) * share / blocks
        in_check, near = np.zeros(len(idx), bool), np.zeros(len(idx), bool)
        for end in t0 + (t1 - t0) * np.arange(1, blocks + 1) / blocks:
            in_check |= (t >= end - width) & (t < end)
            near |= (t >= end - width - h * ns) & (t < end + h * ns)
        check[idx], train[idx] = in_check, ~near
    return train, check


def _design(rows: pd.DataFrame, columns, symbols=None) -> pd.DataFrame:
    # features + one column per stock for the pooled model
    X = rows[list(columns)].astype(float)
    for s in symbols or []:
        X[f"is_{s}"] = (rows.symbol == s).astype(float).values
    return X


def fit_linear(fit, evaluate, columns, h, k, kind) -> tuple:
    """Ridge on z (regression) or multinomial logistic regression
    (classification) for one stock. The penalty is picked on the inner check,
    then the model is refitted on all fit rows. Missing features are set to 0.

    Returns (forecast, chosen penalty, calibration slope on the inner check;
    the slope is NaN for classification)."""
    from sklearn.linear_model import LogisticRegression, Ridge

    X, Xe = np.nan_to_num(_design(fit, columns).values), np.nan_to_num(_design(evaluate, columns).values)
    y, c, sigma = targets(fit, h, k)
    tr, ck = inner_split(fit, h)
    if kind == "regression":
        make = lambda a: Ridge(alpha=a)
        score = lambda m: -np.sum((y[ck] - sigma[ck] * m.predict(X[ck])) ** 2)
        grid, label = RIDGE_ALPHAS, y / sigma
    else:
        make = lambda C: LogisticRegression(C=C, max_iter=2000)
        score = lambda m: np.mean(np.log(np.clip(m.predict_proba(X[ck])[np.arange(ck.sum()), (c[ck] + 1).astype(int)],
                                                 1e-15, 1)))
        grid, label = LOGISTIC_CS, (c + 1).astype(int)
    with np.errstate(all="ignore"):  # false numpy warnings on macOS
        inner = {g: make(g).fit(X[tr], label[tr]) for g in grid}
        best = max(grid, key=lambda g: score(inner[g]))
        model = make(best).fit(X, label)
        if kind == "regression":
            checked = sigma[ck] * inner[best].predict(X[ck])
            slope = float(np.sum(checked * y[ck]) / np.sum(checked ** 2))
            forecast = model.predict(Xe) * targets(evaluate, h, k)[2]
        else:
            slope, forecast = np.nan, model.predict_proba(Xe)
    if not np.isfinite(forecast).all():
        raise FloatingPointError("linear model: forecast not finite")
    return forecast, best, slope


def fit_xgboost(fit, evaluate, columns, h, k, kind, symbols=None) -> tuple:
    """XGBoost trees. Regression uses the pseudo-Huber loss on z, so a few very
    large moves do not dominate; classification uses a three-class softmax. The
    number of trees comes from early stopping on the inner check, then the model
    is refitted on all fit rows. Passing ``symbols`` makes a pooled model.

    Returns (forecast, number of trees, booster, calibration slope on the inner
    check; the slope is NaN for classification)."""
    xgb = _xgboost()
    X, Xe = _design(fit, columns, symbols), _design(evaluate, columns, symbols)
    y, c, sigma = targets(fit, h, k)
    tr, ck = inner_split(fit, h)
    if kind == "regression":
        params = {**XGB_PARAMS, "objective": "reg:pseudohubererror", "huber_slope": 1.0, "base_score": 0.0}
        label = y / sigma
    else:
        params = {**XGB_PARAMS, "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss"}
        label = c + 1

    def matrix(X_, label_, prior):
        # classification starts from the class shares (ZeroR), not 1/3 each
        if kind == "regression":
            return xgb.DMatrix(X_, label=label_)
        shares = np.bincount(prior.astype(int), minlength=3) / len(prior)
        return xgb.DMatrix(X_, label=label_, base_margin=np.tile(np.log(shares), (len(X_), 1)))

    inner = xgb.train(params, matrix(X[tr], label[tr], label[tr]), MAX_TREES,
                      evals=[(matrix(X[ck], label[ck], label[tr]), "check")],
                      early_stopping_rounds=PATIENCE, verbose_eval=False)
    trees = inner.best_iteration + 1
    slope = np.nan
    if kind == "regression":
        checked = inner.predict(matrix(X[ck], None, label[tr]), iteration_range=(0, trees)) * sigma[ck]
        slope = float(np.sum(checked * y[ck]) / np.sum(checked ** 2))
    booster = xgb.train(params, matrix(X, label, label), trees)
    forecast = booster.predict(matrix(Xe, None, label))
    if kind == "regression":
        forecast = forecast * targets(evaluate, h, k)[2]
    return forecast, trees, booster, slope


def forecast_fold(fold: dict, config: dict, symbols) -> tuple:
    """Runs every baseline and model of one fold, for every stock and horizon.

    Models: linear and XGBoost per stock, each with the core and the full
    feature set, and XGBoost pooled over the stocks.

    Returns (forecasts, choices, boosters). ``forecasts`` maps (kind, h) to a
    table with symbol, date, time, y and one column per forecast (for
    classification ``<name>|down``, ``|flat``, ``|up``). ``choices`` lists the
    penalty or number of trees picked for each fit."""
    k = config["targets"]["k"]
    sets = {"core": config["features"]["core"], "full": config["features"]["full"]}
    rows = {s: fold_rows(s, fold["fit"], fold["evaluate"], config, sets["full"])[0] for s in symbols}
    forecasts, choices, boosters = {}, [], {}
    for h in config["horizons_s"]:
        use = {s: r[r[f"eval_{h}s"]].reset_index(drop=True) for s, r in rows.items()}
        fit = {s: r[r.role == "fit"].reset_index(drop=True) for s, r in use.items()}
        ev = {s: r[r.role == "evaluate"].reset_index(drop=True) for s, r in use.items()}
        out = {kind: {s: {} for s in symbols} for kind in ("regression", "classification")}
        for s in symbols:
            reg, cls = baselines(fit[s], ev[s], h)
            out["regression"][s].update(reg)
            out["classification"][s].update(cls)
            for kind in out:
                for name, cols in sets.items():
                    f, pen, slope = fit_linear(fit[s], ev[s], cols, h, k, kind)
                    out[kind][s][f"linear {name}"] = f
                    choices.append({"h": h, "kind": kind, "model": f"linear {name}", "symbol": s, "choice": pen,
                                    "inner slope": slope})
                    f, trees, b, slope = fit_xgboost(fit[s], ev[s], cols, h, k, kind)
                    out[kind][s][f"xgb {name}"] = f
                    boosters[(kind, h, f"xgb {name}", s)] = b
                    choices.append({"h": h, "kind": kind, "model": f"xgb {name}", "symbol": s, "choice": trees,
                                    "inner slope": slope})
        pooled_fit = pd.concat([fit[s] for s in symbols], ignore_index=True)
        pooled_ev = pd.concat([ev[s] for s in symbols], ignore_index=True)
        for kind in out:
            for name, cols in sets.items():
                f, trees, b, slope = fit_xgboost(pooled_fit, pooled_ev, cols, h, k, kind, symbols=list(symbols))
                boosters[(kind, h, f"xgb {name} pooled", "pooled")] = b
                choices.append({"h": h, "kind": kind, "model": f"xgb {name} pooled", "symbol": "pooled",
                                "choice": trees, "inner slope": slope})
                start = 0
                for s in symbols:
                    out[kind][s][f"xgb {name} pooled"] = f[start:start + len(ev[s])]
                    start += len(ev[s])
        for kind in out:
            frames = []
            for s in symbols:
                y = ev[s][f"ret_{h}s_bps"] if kind == "regression" else ev[s][f"cls_{h}s"].astype(int)
                frame = ev[s][["symbol", "date", "time"]].assign(y=y.values)
                for name, f in out[kind][s].items():
                    if kind == "regression":
                        frame[name] = f
                    else:
                        for j, cl in enumerate(("down", "flat", "up")):
                            frame[f"{name}|{cl}"] = f[:, j]
                frames.append(frame)
            forecasts[(kind, h)] = pd.concat(frames, ignore_index=True)
    return forecasts, pd.DataFrame(choices), boosters
