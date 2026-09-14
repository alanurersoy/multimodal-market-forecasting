"""From raw event rows to the things I analyse: top of book, fills, market
moments, the rebuilt book, the clock grid and the targets."""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np
import pandas as pd

from .data import (AUCTION_MIN_SIZE, AUCTION_WINDOWS, FILL_EVENT, HIDDEN_DIR, N_LEVELS, PRICE_SCALE,
                   RTH_END, RTH_START, TZ, to_ny)


def build_l1(msg: pd.DataFrame, book: pd.DataFrame) -> pd.DataFrame:
    """Top of the book after every event, in dollars.

    Columns: ts, event, bid, ask, bid_sz, ask_sz, mid, spread, micro
    (size-weighted mid) and imbalance ((bid_sz - ask_sz) / (bid_sz + ask_sz)).
    Rows before the book is built have zero prices, so filter on bid > 0 and
    ask > 0 first."""
    l1 = pd.DataFrame({
        "ts": to_ny(msg.time),
        "event": msg.event_type.values,
        "bid": book.buy1.values / PRICE_SCALE,
        "ask": book.sell1.values / PRICE_SCALE,
        "bid_sz": book.vbuy1.values,
        "ask_sz": book.vsell1.values,
    }, index=msg.index)
    l1["mid"] = (l1.bid + l1.ask) / 2
    l1["spread"] = l1.ask - l1.bid
    depth = l1.bid_sz + l1.ask_sz
    l1["micro"] = (l1.bid * l1.ask_sz + l1.ask * l1.bid_sz) / depth
    l1["imbalance"] = (l1.bid_sz - l1.ask_sz) / depth
    return l1


def build_fills(msg: pd.DataFrame) -> pd.DataFrame:
    """Every execution of the day, one row per fill.

    Visible fills come from OrderExecuted rows (aggressor = opposite of the
    passive side). Hidden fills come from Trade rows with a blank direction
    (aggressor unknown = 0) and exist only on 2026-03-16 for AMZN and TSLA, so
    they are not used as a feature. Visible Trade rows are skipped because they
    would double count. The opening and closing auction prints are flagged in
    ``auction``. Identical rows are real separate fills and are kept.

    Columns: time, price ($), size, aggressor (+1 buy, -1 sell, 0 unknown),
    visible, resting_order_id, auction. The index is the row in ``msg``."""
    vis = msg[msg.event_type == FILL_EVENT]
    hid = msg[(msg.event_type == "Trade") & (msg.direction == HIDDEN_DIR)]

    visible = pd.DataFrame({
        "time": vis.time,
        "price": vis.price / PRICE_SCALE,
        "size": vis["size"],
        "aggressor": np.where(vis.direction.values == "Sell", 1, -1),  # a resting sell was hit: buyer initiated
        "visible": True,
        "resting_order_id": vis.order_id,
    })
    hidden = pd.DataFrame({
        "time": hid.time,
        "price": hid.price / PRICE_SCALE,
        "size": hid["size"],
        "aggressor": 0,
        "visible": False,
        "resting_order_id": 0,
    })
    fills = pd.concat([visible, hidden]).sort_index()
    fills = fills.astype({"time": "int64", "price": "float64", "size": "int64",
                          "aggressor": "int8", "visible": bool, "resting_order_id": "int64"})

    # auction print = large hidden print inside an auction window
    clock = to_ny(fills.time).dt.time
    in_window = np.zeros(len(fills), dtype=bool)
    for start, end in AUCTION_WINDOWS:
        in_window |= ((clock >= start) & (clock < end)).values
    fills["auction"] = ~fills.visible.values & in_window & (fills["size"].values >= AUCTION_MIN_SIZE)
    return fills


MOMENT_KINDS = ("trade", "add", "cancel", "move", "quote", "other")


def classify_moments(msg: pd.DataFrame, signature: bool = False) -> pd.DataFrame:
    """Groups rows with the same timestamp into one market "moment" (one incoming
    order and its consequences, e.g. a visible trade is three rows).

    One row per timestamp with: first_row, last_row, n_events, n_add,
    n_delete, n_fill, n_cancel (deletes that are not fills), n_hidden,
    signed_volume, hidden_volume and kind (trade, add, cancel, move = one cancel
    + one add, quote = other add/cancel mixes, other). With ``signature=True``
    also the event sequence as letters (A, D, E, T, H)."""
    et = msg.event_type.values
    direction = msg.direction.values
    size = msg["size"].values

    is_fill = et == FILL_EVENT
    is_hidden = (et == "Trade") & (direction == HIDDEN_DIR)
    frame = pd.DataFrame({
        "time": msg.time.values,
        "row": np.arange(len(msg)),
        "n_add": et == "AddOrder",
        "n_delete": et == "OrderDelete",
        "n_fill": is_fill,
        "n_hidden": is_hidden,
        "signed_volume": np.where(is_fill, np.where(direction == "Sell", 1, -1), 0) * size,
        "hidden_volume": np.where(is_hidden, size, 0),
    })

    g = frame.groupby("time", sort=False)  # timestamps are sorted, so groups are contiguous
    out = g.agg(
        first_row=("row", "first"), last_row=("row", "last"), n_events=("row", "size"),
        n_add=("n_add", "sum"), n_delete=("n_delete", "sum"), n_fill=("n_fill", "sum"),
        n_hidden=("n_hidden", "sum"), signed_volume=("signed_volume", "sum"),
        hidden_volume=("hidden_volume", "sum"),
    )
    out["n_cancel"] = out.n_delete - out.n_fill

    traded = (out.n_fill > 0) | (out.n_hidden > 0)
    quote_only = (out.n_add + out.n_delete == out.n_events) & ~traded
    out["kind"] = np.select(
        [traded,
         quote_only & (out.n_events == 1) & (out.n_add == 1),
         quote_only & (out.n_events == 1) & (out.n_delete == 1),
         quote_only & (out.n_events == 2) & (out.n_add == 1) & (out.n_delete == 1),
         quote_only],
        ["trade", "add", "cancel", "move", "quote"],
        default="other",
    )
    out["kind"] = pd.Categorical(out["kind"], categories=MOMENT_KINDS)

    if signature:
        letters = np.select(
            [et == "AddOrder", et == "OrderDelete", is_fill, is_hidden, et == "Trade"],
            ["A", "D", "E", "H", "T"], default="?")
        out["signature"] = pd.Series(letters).groupby(frame.time.values, sort=False).agg("".join).values

    return out


def rebuild_top_of_book(msg: pd.DataFrame) -> pd.DataFrame:
    """Best bid and ask after every row, rebuilt from the messages only.

    AddOrder adds its size, OrderDelete removes it, OrderBookFlush empties the
    book. I need this because the orderbook file often subtracts a fill twice
    (notebook 01). On the 13 files that start with a pre-built book, orders
    resting at 09:30 were never added, so the first few minutes are incomplete;
    rows touching such orders are flagged in ``unknown_order``.

    Returns bid, bid_sz, ask, ask_sz (raw units) and unknown_order, aligned with
    ``msg``. Prices are kept in heaps with lazy deletion."""
    et, oid, size = msg.event_type.values, msg.order_id.values, msg["size"].values
    price, side = msg.price.values, msg.direction.values

    orders = {}  # order_id -> [side, price, remaining]
    bids, asks = defaultdict(int), defaultdict(int)
    bid_heap, ask_heap = [], []  # bid prices are stored negated

    n = len(msg)
    bid = np.zeros(n, np.int64); bid_sz = np.zeros(n, np.int64)
    ask = np.zeros(n, np.int64); ask_sz = np.zeros(n, np.int64)
    unknown = np.zeros(n, dtype=bool)

    for i in range(n):
        e = et[i]
        if e == "AddOrder":
            orders[oid[i]] = [side[i], price[i], size[i]]
            if side[i] == "Buy":
                bids[price[i]] += size[i]; heapq.heappush(bid_heap, -price[i])
            else:
                asks[price[i]] += size[i]; heapq.heappush(ask_heap, price[i])
        elif e == "OrderDelete":
            o = orders.get(oid[i])
            if o is None:
                unknown[i] = True
            else:
                o[2] -= size[i]
                (bids if o[0] == "Buy" else asks)[o[1]] -= size[i]
                if o[2] <= 0:
                    del orders[oid[i]]
        elif e == FILL_EVENT:
            unknown[i] = oid[i] not in orders
        elif e == "OrderBookFlush":
            orders.clear(); bids.clear(); asks.clear(); bid_heap.clear(); ask_heap.clear()

        while bid_heap and bids[-bid_heap[0]] <= 0:
            heapq.heappop(bid_heap)
        while ask_heap and asks[ask_heap[0]] <= 0:
            heapq.heappop(ask_heap)
        if bid_heap:
            bid[i] = -bid_heap[0]; bid_sz[i] = bids[bid[i]]
        if ask_heap:
            ask[i] = ask_heap[0]; ask_sz[i] = asks[ask[i]]

    return pd.DataFrame({"bid": bid, "bid_sz": bid_sz, "ask": ask, "ask_sz": ask_sz,
                         "unknown_order": unknown}, index=msg.index)


def book_depth(msg: pd.DataFrame, book: pd.DataFrame, rows, levels: int = N_LEVELS) -> pd.DataFrame:
    """Ten book levels at the chosen ``rows``: prices from the orderbook file,
    sizes rebuilt from the messages (the file's prices are right, its sizes are
    not always).

    ``rows`` must be sorted, usually ``clock_grid(...).state_row``; -1 or an
    empty level gives NaN. Returns bid_px_i, bid_sz_i, ask_px_i, ask_sz_i and
    the file's own sizes file_bid_sz_i, file_ask_sz_i, in raw units."""
    rows = np.asarray(rows, dtype=np.int64)
    if np.any(np.diff(rows) < 0):
        raise ValueError("rows must be in non-decreasing order")
    et, oid, size = msg.event_type.values, msg.order_id.values, msg["size"].values
    price, side = msg.price.values, msg.direction.values
    cols = lambda kind: [f"{kind}{i}" for i in range(1, levels + 1)]
    fbp, fap = book[cols("buy")].values, book[cols("sell")].values
    fbs, fas = book[cols("vbuy")].values, book[cols("vsell")].values

    n = len(rows)
    out = {name: np.full((n, levels), np.nan) for name in
           ("bid_px", "bid_sz", "ask_px", "ask_sz", "file_bid_sz", "file_ask_sz")}
    orders = {}  # order_id -> [side, price, remaining]
    bids, asks = defaultdict(int), defaultdict(int)
    j = int(np.searchsorted(rows, 0))  # rows of -1 stay NaN
    last = rows[-1] if n else -1
    for i in range(last + 1):
        e = et[i]
        if e == "AddOrder":
            orders[oid[i]] = [side[i], price[i], size[i]]
            (bids if side[i] == "Buy" else asks)[price[i]] += size[i]
        elif e == "OrderDelete":
            o = orders.get(oid[i])
            if o is not None:
                o[2] -= size[i]
                (bids if o[0] == "Buy" else asks)[o[1]] -= size[i]
                if o[2] <= 0:
                    del orders[oid[i]]
        elif e == "OrderBookFlush":
            orders.clear(); bids.clear(); asks.clear()
        while j < n and rows[j] == i:
            bp, ap = fbp[i], fap[i]
            out["bid_px"][j], out["ask_px"][j] = bp, ap
            out["bid_sz"][j] = [bids.get(p, 0) for p in bp]
            out["ask_sz"][j] = [asks.get(p, 0) for p in ap]
            out["file_bid_sz"][j], out["file_ask_sz"][j] = fbs[i], fas[i]
            for s_, p_ in (("bid", bp), ("ask", ap)):
                empty = p_ == 0
                for name in (f"{s_}_px", f"{s_}_sz", f"file_{s_}_sz"):
                    out[name][j][empty] = np.nan
            j += 1

    frame = {}
    for name, values in out.items():
        for k in range(levels):
            frame[f"{name}_{k + 1}"] = values[:, k]
    return pd.DataFrame(frame)


def state_rows(msg: pd.DataFrame, times) -> np.ndarray:
    """For each clock time, the message row whose book describes the market at
    that time: the last row of the last moment at or before it (-1 if nothing
    happened yet). ``times`` are raw nanoseconds."""
    t = msg.time.values
    moment_end = np.flatnonzero(np.r_[t[1:] != t[:-1], True])
    k = np.searchsorted(t[moment_end], np.asarray(times, dtype=np.int64), side="right") - 1
    return np.where(k >= 0, moment_end[np.maximum(k, 0)], -1)


def clock_grid(msg: pd.DataFrame, dt: float, start=RTH_START, end=RTH_END) -> pd.DataFrame:
    """The clock grid of one day: times 09:30 + dt, ..., 16:00.

    For each grid time t: ``state_row`` (the book at t) and ``first_row`` /
    ``stop_row`` (the events in (t - dt, t]). State variables come from the
    book, flow variables from the events in the interval. An empty interval has
    zero flow and keeps the previous state; nothing is filled backwards."""
    t = msg.time.values
    day = to_ny(msg.time.iloc[:1]).dt.date.iloc[0]
    open_ns = pd.Timestamp.combine(day, start).tz_localize(TZ).value
    close_ns = pd.Timestamp.combine(day, end).tz_localize(TZ).value
    step = int(round(dt * 1e9))
    grid = np.arange(open_ns + step, close_ns + 1, step, dtype=np.int64)
    return pd.DataFrame({
        "time": grid,
        "state_row": state_rows(msg, grid),
        "first_row": np.searchsorted(t, grid - step, side="right"),
        "stop_row": np.searchsorted(t, grid, side="right"),
    })


def horizon_targets(msg: pd.DataFrame, book: pd.DataFrame, grid: pd.DataFrame, horizons, end=RTH_END) -> pd.DataFrame:
    """Regression targets on the grid: the mid-price change over h seconds in
    bps, ret_<h>s_bps = (mid(t + h) - mid(t)) / mid(t) * 10,000.

    I use bps so the three stocks are comparable. Rows whose horizon ends after
    the close get NaN (end-of-day rule), because the files either stop at 16:00
    or continue into after-hours trading."""
    horizons = list(horizons)
    if len(set(horizons)) != len(horizons):
        raise ValueError(f"duplicate horizons {horizons}: each horizon becomes one column")
    mid = (book.buy1.values + book.sell1.values) / 2
    t = grid.time.values
    day = to_ny(msg.time.iloc[:1]).dt.date.iloc[0]
    close_ns = pd.Timestamp.combine(day, end).tz_localize(TZ).value
    now_row = grid.state_row.values
    now = np.where(now_row >= 0, mid[np.maximum(now_row, 0)], np.nan)
    out = {}
    for h in horizons:
        later_t = t + int(round(h * 1e9))
        later_row = state_rows(msg, later_t)
        ret = (mid[np.maximum(later_row, 0)] - now) / now * 1e4
        ret[(later_t > close_ns) | (later_row < 0)] = np.nan
        out[f"ret_{h:g}s_bps"] = ret
    return pd.DataFrame(out, index=grid.index)


def class_targets(ret: pd.Series, h: float, dt: float, k: float, window_s: float, known_s: float,
                  scale: pd.Series = None) -> pd.DataFrame:
    """Down / flat / up classes from one day's h-second returns.

    up if ret > tau, down if ret < -tau, flat otherwise, with tau = k * sigma.
    sigma is the std of the h-second returns already known at t (the ones that
    ended by t) over the last ``window_s`` seconds, needing at least
    ``known_s`` seconds of them. If ``scale`` (the seasonal profile from other
    days) is given, sigma is corrected for the time of day:

        sigma(t) = std_window(known returns) / sqrt(mean_window(s^2)) * s(t)

    Returns tau_<h>s_bps and cls_<h>s (nullable Int8)."""
    lag, window, known = (int(round(x / dt)) for x in (h, window_s, known_s))
    past = ret.shift(lag)  # row t: the return from t - h to t
    sigma = past.rolling(window, min_periods=known).std()
    if scale is not None:
        level = (scale ** 2).shift(lag).rolling(window, min_periods=known).mean()
        sigma = sigma / np.sqrt(level) * scale
    tau = k * sigma
    cls = pd.Series(np.sign(ret.values) * (ret.abs().values > tau.values), index=ret.index)
    cls = cls.where(ret.notna() & tau.notna()).astype("Int8")
    return pd.DataFrame({f"tau_{h:g}s_bps": tau, f"cls_{h:g}s": cls})


def session_bucket(times, bucket_min: float, start=RTH_START) -> np.ndarray:
    """Slot of the session for each time: 0 for the first ``bucket_min``
    minutes after the open, 1 for the next, and so on."""
    ny = to_ny(pd.Series(np.asarray(times, dtype=np.int64)))
    since = (ny - ny.dt.normalize()).dt.total_seconds() - (start.hour * 3600 + start.minute * 60)
    return np.floor(since.values / (bucket_min * 60)).astype(int)


def seasonal_profile(ret: pd.Series, bucket) -> pd.Series:
    """Typical size (RMS) of an h-second move in each session slot. Estimate it
    on train days only, leaving out the day being labelled."""
    return (ret ** 2).groupby(np.asarray(bucket)).mean() ** 0.5
