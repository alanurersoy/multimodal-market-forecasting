"""Model inputs: features at every row of a clock grid, and their scaling.

Two stages, kept apart on purpose:

    day_features     raw features of one day, each computed only from data up to
                     the row's time t. No statistic from another day enters.
    fit_scaling      everything estimated from training rows: the intraday
    apply_scaling    profile of level features, the expected volatility at each
                     time of day, and the quantile grid that maps every feature
                     to [-1, 1]. Fit on the training days of a fold, applied to
                     its validation or test day.

Evidence for each feature: notebooks 03, 05 and 06. Which features form the
core and the full set is recorded in config.yaml (``features``).

Sources (notebook 01): prices from the orderbook file; sizes from the book
rebuilt from the messages (``book_depth``, ``rebuild_top_of_book``); fills from
``OrderExecuted`` rows, the aggressor being the opposite side.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FILL_EVENT, PRICE_SCALE, RTH_START, to_ny
from .transforms import book_depth, rebuild_top_of_book, session_bucket, state_rows

NS = 1_000_000_000
RETURN_WINDOWS = (1, 10, 60, 300)      # seconds
OFI_WINDOWS = (1, 10, 60)
FLOW_WINDOWS = (10, 60)
VOL_WINDOWS = (10, 60, 300)
ACTIVITY_WINDOWS = (10, 60)
IMBALANCE_LEVELS = (1, 5, 10)
DEPTH_WINDOW = 60                      # seconds of level-1 depth that scale OFI

# Level features with a strong intraday pattern: divided by their training
# profile, so that time of day enters through `minutes` and `tod_vol` only.
SEASONAL = tuple([f"rv_{w}s" for w in VOL_WINDOWS]
                 + [f"{k}_{w}s" for k in ("moments", "trades") for w in ACTIVITY_WINDOWS]
                 + ["spread_bps", "impact_bps"])


def day_features(msg: pd.DataFrame, book: pd.DataFrame, grid: pd.DataFrame,
                 notionals: tuple, bucket_min: float) -> pd.DataFrame:
    """Raw features at every row of one day's clock grid.

    ``book`` must hold 10 levels (``load_book(..., levels=10)``); ``grid`` is
    ``clock_grid(msg, dt)``. A window of w seconds covers (t - w, t]. Returns one
    row per grid row (same index) with the columns below, plus ``time`` (New
    York) and ``bucket`` (slot of the session, for the intraday profiles).

    Direction:
        past_ret_<w>s   mid-price change over the last w s, divided by the
                        volatility expected over w s from the last 300 s
        ofi_<w>s        order flow imbalance at level 1 over the last w s
                        (Cont, Kukanov and Stoikov, 2014), divided by the mean
                        level-1 depth of the last 60 s
        tflow_<w>s      (aggressive buy - aggressive sell volume) / total over
                        the last w s; 0 when nothing traded
        imb_L<k>        (bid - ask) / (bid + ask) shares over the first k levels
        cost_asym_bps   cost of buying minus cost of selling the LARGE notional
                        now, walking the ten levels, bps: pressure in the book
                        read in price terms, gaps between levels included
    Size:
        rv_<w>s         realised volatility: sqrt(sum of squared grid-step
                        mid-price returns) over the last w s, bps
        moments_<w>s    market moments (distinct timestamps) in the last w s
        trades_<w>s     moments with at least one fill in the last w s
        spread_bps      best ask - best bid, bps of the mid
        impact_bps      average cost of buying and selling the LARGE notional
                        minus that of the SMALL one, bps: market impact with the
                        spread taken out
    Calendar:
        minutes         minutes since the open
    Not a model input:
        cost_bps        average cost, against the mid, of buying and of selling
                        the SMALL notional now, bps: the trading strategy's cost

    ``notionals`` = (small, large) in dollars (config.yaml). At the small one,
    a typical aggressive order, the walk rarely leaves level 1 and the cost is
    about half the spread; the large one reads the book beyond it.
    """
    s = grid.state_row.values
    gt = grid.time.values
    dt_s = float(np.median(np.diff(gt))) / NS
    step = lambda w: int(round(w / dt_s))
    out = pd.DataFrame(index=grid.index)

    # Prices from the file: mid, spread, past returns, realised volatility.
    fbid, fask = book.buy1.values.astype(float), book.sell1.values.astype(float)
    fmid = (fbid + fask) / 2
    mid = np.where(s >= 0, fmid[np.maximum(s, 0)], np.nan)
    spread = np.where(s >= 0, (fask - fbid)[np.maximum(s, 0)], np.nan)
    out["spread_bps"] = spread / mid * 1e4
    r1 = np.r_[np.nan, np.diff(mid) / mid[:-1] * 1e4]               # grid-step returns, bps
    sq = pd.Series(r1 ** 2, index=grid.index)
    for w in VOL_WINDOWS:
        out[f"rv_{w}s"] = np.sqrt(sq.rolling(step(w), min_periods=step(w)).sum())
    var_per_s = out[f"rv_{max(VOL_WINDOWS)}s"] ** 2 / max(VOL_WINDOWS)
    for w in RETURN_WINDOWS:
        before = state_rows(msg, gt - w * NS)
        m0 = np.where(before >= 0, fmid[np.maximum(before, 0)], np.nan)
        ret = (mid - m0) / m0 * 1e4
        with np.errstate(invalid="ignore", divide="ignore"):
            z = ret / np.sqrt(var_per_s.values * w)
        out[f"past_ret_{w}s"] = np.where(ret == 0, 0.0, z)            # no move: 0, even if no volatility

    # Depth from the rebuilt book: imbalance over k levels, cost of a notional.
    dep = book_depth(msg, book, s)
    lv = range(1, 11)
    bpx, apx = dep[[f"bid_px_{k}" for k in lv]].values, dep[[f"ask_px_{k}" for k in lv]].values
    bsz, asz = dep[[f"bid_sz_{k}" for k in lv]].values, dep[[f"ask_sz_{k}" for k in lv]].values
    for k in IMBALANCE_LEVELS:
        b_, a_ = np.nansum(bsz[:, :k], 1), np.nansum(asz[:, :k], 1)
        with np.errstate(invalid="ignore"):
            out[f"imb_L{k}"] = (b_ - a_) / (b_ + a_)
    def costs(notional):
        # Walk the levels until `notional` dollars are filled on each side; the
        # cost of buying and of selling against the mid, bps.
        shares = notional / (mid / PRICE_SCALE)

        def average_price(px, sz):
            px0, sz0 = np.nan_to_num(px), np.nan_to_num(sz)
            take = np.clip(shares[:, None] - (np.cumsum(sz0, 1) - sz0), 0, sz0)
            with np.errstate(invalid="ignore", divide="ignore"):
                return (take * px0).sum(1) / take.sum(1)
        return (average_price(apx, asz) - mid) / mid * 1e4, (mid - average_price(bpx, bsz)) / mid * 1e4
    small, large = notionals
    buy_s, sell_s = costs(small)
    buy_l, sell_l = costs(large)
    out["cost_bps"] = (buy_s + sell_s) / 2
    out["impact_bps"] = (buy_l + sell_l) / 2 - out["cost_bps"]
    out["cost_asym_bps"] = buy_l - sell_l

    # Order flow imbalance from the rebuilt level 1, at moment ends.
    t = msg.time.values
    ends = np.flatnonzero(np.r_[t[1:] != t[:-1], True])
    mt = t[ends]
    rb = rebuild_top_of_book(msg)
    pb, qb = rb.bid.values[ends], rb.bid_sz.values[ends].astype(float)
    pa, qa = rb.ask.values[ends], rb.ask_sz.values[ends].astype(float)
    e = np.zeros(len(ends))
    e[1:] = ((pb[1:] >= pb[:-1]) * qb[1:] - (pb[1:] <= pb[:-1]) * qb[:-1]
             - (pa[1:] <= pa[:-1]) * qa[1:] + (pa[1:] >= pa[:-1]) * qa[:-1])
    cum = lambda x: np.r_[0, np.cumsum(x)]
    c_e = cum(e)
    now = np.searchsorted(mt, gt, side="right")
    depth1 = pd.Series(np.nansum(bsz[:, :1], 1) + np.nansum(asz[:, :1], 1), index=grid.index)
    depth_recent = depth1.rolling(step(DEPTH_WINDOW), min_periods=1).mean().values / 2
    for w in OFI_WINDOWS:
        before = np.searchsorted(mt, gt - w * NS, side="right")
        with np.errstate(invalid="ignore", divide="ignore"):         # no depth before the book fills
            out[f"ofi_{w}s"] = (c_e[now] - c_e[before]) / depth_recent

    # Fills: trade flow and activity.
    et, di, size = msg.event_type.values, msg.direction.values, msg["size"].values
    fill = et == FILL_EVENT
    c_buy = cum(np.where(fill & (di == "Sell"), size, 0))           # passive sell = aggressive buy
    c_sell = cum(np.where(fill & (di == "Buy"), size, 0))
    fills_at_end = np.cumsum(fill)[ends]
    c_trade = cum(np.r_[fills_at_end[0] > 0, np.diff(fills_at_end) > 0])
    row_now = np.where(s >= 0, s + 1, 0)                             # cum index: rows up to s
    for w in FLOW_WINDOWS:
        before = state_rows(msg, gt - w * NS)
        row_before = np.where(before >= 0, before + 1, 0)
        buy, sell = c_buy[row_now] - c_buy[row_before], c_sell[row_now] - c_sell[row_before]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"tflow_{w}s"] = np.where(buy + sell > 0, (buy - sell) / (buy + sell), 0.0)
    for w in ACTIVITY_WINDOWS:
        before = np.searchsorted(mt, gt - w * NS, side="right")
        out[f"moments_{w}s"] = now - before
        out[f"trades_{w}s"] = c_trade[now] - c_trade[before]

    ny = to_ny(grid.time)
    out["minutes"] = ((ny - ny.dt.normalize()).dt.total_seconds().values
                      - (RTH_START.hour * 3600 + RTH_START.minute * 60)) / 60
    out["time"] = ny
    out["bucket"] = session_bucket(gt, bucket_min)
    return out


def fit_scaling(train: pd.DataFrame, columns, n_quantiles: int = 201) -> dict:
    """Scaling estimated from the training rows of ONE stock (any number of
    days): the intraday profile (mean per ``bucket``) of every seasonal level
    feature, the expected realised volatility per bucket (``tod_vol``), and a
    quantile grid per feature in ``columns``. Nothing else is ever estimated."""
    profiles = {c: train[c].groupby(train.bucket).mean() for c in SEASONAL if c in train}
    params = {"profiles": profiles, "tod_vol": profiles["rv_60s"], "quantiles": {}}
    deseasoned = _deseason(train, params)
    grid = np.linspace(0, 1, n_quantiles)
    for c in columns:
        q = np.quantile(deseasoned[c].dropna().values, grid)
        values, first = np.unique(q, return_index=True)
        last = np.r_[first[1:] - 1, len(q) - 1]
        params["quantiles"][c] = (values, (grid[first] + grid[last]) / 2)   # ties share their mid rank
    return params


def apply_scaling(frame: pd.DataFrame, params: dict, columns) -> pd.DataFrame:
    """Map ``columns`` of ``frame`` to [-1, 1] with ``fit_scaling`` parameters:
    seasonal level features are first divided by their training profile, then
    every feature goes through its training quantile grid (values beyond the
    training range are clipped). Heavy tails, day-to-day level shifts and
    different units across stocks all end up on one scale."""
    deseasoned = _deseason(frame, params)
    out = pd.DataFrame(index=frame.index)
    for c in columns:
        values, ranks = params["quantiles"][c]
        x = deseasoned[c].values
        out[c] = np.where(np.isnan(x), np.nan, 2 * np.interp(x, values, ranks) - 1)
    return out


def _deseason(frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = frame.copy()
    for c, prof in params["profiles"].items():
        out[c] = frame[c].values / prof.reindex(frame.bucket).values
    out["tod_vol"] = params["tod_vol"].reindex(frame.bucket).values
    return out
