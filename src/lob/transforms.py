"""Turning raw event rows into the objects we analyse.

``lob.data`` guarantees a trustworthy raw DataFrame. This module interprets it:

    build_l1              the top of the book at every event, in dollars
    build_fills           every execution, with who initiated it
    classify_moments      events grouped by timestamp into market "moments"
    rebuild_top_of_book   the best bid/ask rebuilt from the messages alone
    book_depth            ten levels at chosen rows: file prices, sizes rebuilt from messages
    state_rows            the book row that describes the market at given clock times
    clock_grid            snapshot positions for a fixed clock grid (calendar time)
    horizon_targets       clock-time targets: mid-price change over h seconds, in bps
    class_targets         down / flat / up classes, threshold scaled by past volatility
    session_bucket        which slot of the session (e.g. 5 minutes) a clock time falls in
    seasonal_profile      the typical size of an h-second move per slot of the session

This is the module that grows as the research moves on (resampling, features).
"""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np
import pandas as pd

from .data import (AUCTION_MIN_SIZE, AUCTION_WINDOWS, FILL_EVENT, HIDDEN_DIR, N_LEVELS, PRICE_SCALE,
                   RTH_END, RTH_START, TZ, to_ny)


def build_l1(msg: pd.DataFrame, book: pd.DataFrame) -> pd.DataFrame:
    """Top of the book after every event, in dollars. One row per event.

    Columns:
        ts          New York timestamp
        event       event type that produced this state
        bid, ask    best prices in dollars
        bid_sz      shares queued at the best bid
        ask_sz      shares queued at the best ask
        mid         (bid + ask) / 2, the conventional "current price"
        spread      ask - bid, the cost of trading immediately
        micro       size-weighted mid ("microprice"). The bid is weighted by
                    the ASK size and vice versa, so it leans toward the side
                    with LESS depth, which is where price tends to move next
        imbalance   (bid_sz - ask_sz) / (bid_sz + ask_sz), from -1 (all
                    sellers) to +1 (all buyers)

    Only level 1 of ``book`` is used, so it can be loaded with ``levels=1``.
    Rows before the book is built have zero prices; filter on ``bid > 0 and
    ask > 0`` before computing statistics.
    """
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
    """Every execution in the day, one row per fill, in time order.

    Follows the canonical rule from the data contract:
      * visible fills come from OrderExecuted rows. Their direction is the
        PASSIVE side, so the aggressor is the opposite;
      * hidden fills come from Trade rows with direction HIDDEN_DIR. The side
        is not disclosed, so the aggressor is 0 (unknown);
      * visible Trade rows are NOT used: they mirror the OrderExecuted rows,
        and counting both would double every trade.

    Hidden fills only exist in the 2026-03-16 files for AMZN and TSLA, the only
    files with Trade rows. Hidden volume is therefore not comparable across
    days and must not be used as a model feature; filter on ``visible`` when
    building anything that is compared between files.

    Two of those hidden prints per file are not hidden orders at all but the
    opening and closing AUCTIONS, each a single print of hundreds of thousands
    to millions of shares. They are flagged in the ``auction`` column and must
    be excluded from any hidden-liquidity statistic (see AUCTION_WINDOWS).

    This is deliberately NOT deduplication. Byte-identical rows in the message
    file are genuine separate fills (see notebook 01) and all of them are kept.

    Columns:
        time               raw int64 nanoseconds
        price              execution price in dollars
        size               shares
        aggressor          +1 buyer-initiated, -1 seller-initiated, 0 unknown
        visible            False for hidden fills
        resting_order_id   the order that was filled (0 for hidden fills)
        auction            True for the opening/closing auction prints

    The index is the row position in ``msg`` of the source row, so a fill can
    be matched to the book state right after it.

    Price caveat: in about 1.5% of AMZN fills the mirrored Trade row prints a
    price one tick away from the OrderExecuted price, clustered around the open
    and close; the cause is not established. The OrderExecuted price is used
    because it is the only one available for all three symbols.
    """
    vis = msg[msg.event_type == FILL_EVENT]
    hid = msg[(msg.event_type == "Trade") & (msg.direction == HIDDEN_DIR)]

    visible = pd.DataFrame({
        "time": vis.time,
        "price": vis.price / PRICE_SCALE,
        "size": vis["size"],
        # A resting SELL order was filled, so a buyer initiated: +1.
        "aggressor": np.where(vis.direction.values == "Sell", 1, -1),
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

    # An auction print is a hidden print inside an auction window and at least
    # AUCTION_MIN_SIZE shares.
    clock = to_ny(fills.time).dt.time
    in_window = np.zeros(len(fills), dtype=bool)
    for start, end in AUCTION_WINDOWS:
        in_window |= ((clock >= start) & (clock < end)).values
    fills["auction"] = ~fills.visible.values & in_window & (fills["size"].values >= AUCTION_MIN_SIZE)
    return fills


MOMENT_KINDS = ("trade", "add", "cancel", "move", "quote", "other")


def classify_moments(msg: pd.DataFrame, signature: bool = False) -> pd.DataFrame:
    """Group events that share a timestamp into market "moments".

    Rows written at the same nanosecond are usually one incoming instruction
    and its consequences: a visible trade alone is three rows, and an order
    sweeping five resting orders is fifteen. Counting rows would treat that as
    fifteen steps; counting moments treats it as one.

    Returns one row per distinct timestamp, indexed by raw ``time``:

        first_row, last_row    positions in ``msg``. The book row at
                               ``last_row`` is the state AFTER the moment
        n_events               rows in the moment
        n_add, n_delete        AddOrder / OrderDelete rows
        n_fill                 visible fills (OrderExecuted rows)
        n_cancel               n_delete - n_fill. Every fill's volume is
                               removed by its own OrderDelete, so the
                               remaining deletes are genuine cancellations
        n_hidden               hidden fills
        signed_volume          sum of aggressor * size over visible fills
        hidden_volume          shares traded against hidden orders (includes
                               the auction prints; see build_fills)
        kind                   one of MOMENT_KINDS:
            trade    at least one fill, visible or hidden
            add      a single new quote
            cancel   a single cancellation
            move     one cancel plus one add: a quote moved to a new price
            quote    any other combination of adds and cancels, typically an
                     algorithm repricing several orders at once
            other    none of the above (the opening OrderBookFlush)
        signature  (only if ``signature=True``) the event sequence as letters,
                   A add, D delete, E execution, T visible trade, H hidden
                   trade. Slower: builds one string per moment.
    """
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

    # Timestamps are non-decreasing, so each group is a contiguous block.
    g = frame.groupby("time", sort=False)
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
    """Best bid and ask after every row, rebuilt from the MESSAGE file alone.

    Rules, i.e. the message semantics established in notebook 01:
        AddOrder        adds its size at its price
        OrderDelete     removes its size from the order it names
        OrderBookFlush  empties the book
        anything else   changes nothing (a fill is removed by its OrderDelete)

    Why it exists: the orderbook file does not always agree with the messages
    on DEPTH. It usually applies a fill on the OrderExecuted row rather than the
    OrderDelete row, and for a fill that is alone in its nanosecond it subtracts
    it a second time in about two cases out of three. See notebook 01, section 8.

    Limitation: 13 of the 15 files start at 09:30 with a book already built.
    Orders resting at that moment were never announced by an AddOrder, so they
    are invisible here. Every OrderDelete or OrderExecuted that refers to such an
    order is flagged in ``unknown_order``. On these files the rebuilt book needs
    a few minutes after the open to catch up (notebook 01, section 8).

    Returns a DataFrame aligned with ``msg`` (same index), prices in RAW integer
    units like the orderbook file:
        bid, bid_sz, ask, ask_sz   best prices and the shares queued there
        unknown_order              True on rows about an order never added

    Implementation: levels are dictionaries {price: shares}. Every price that
    ever receives an order goes into a heap (max-heap for bids, min-heap for
    asks) and emptied prices are discarded only when they reach the top ("lazy
    deletion"). A plain Python loop: roughly ten seconds for a busy day.
    """
    et, oid, size = msg.event_type.values, msg.order_id.values, msg["size"].values
    price, side = msg.price.values, msg.direction.values

    orders = {}                                   # order_id -> [side, price, remaining]
    bids, asks = defaultdict(int), defaultdict(int)
    bid_heap, ask_heap = [], []                   # bid prices stored negated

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
    """The first ``levels`` levels of the book at chosen rows: prices from the
    orderbook file, sizes from the book rebuilt from the messages.

    Why the mix (notebook 01, section 8): the file's prices agree with the
    messages, its sizes do not. It often subtracts a fill twice, so it shows less
    depth than the messages imply. Here every message is replayed with the rules
    of ``rebuild_top_of_book`` (AddOrder adds, OrderDelete removes,
    OrderBookFlush empties) and, at each chosen row, the rebuilt size is read at
    each of the file's level prices.

    ``rows`` are message rows in non-decreasing order, typically
    ``clock_grid(...).state_row``: the last row of a moment, so the book is
    complete for that nanosecond. A row of -1 (before the first message) gives
    NaN, and so does a level the file shows as empty (price 0).

    Returns one row per entry of ``rows``, prices in raw units like the file:
        bid_px_<i>, bid_sz_<i>, ask_px_<i>, ask_sz_<i>   i = 1 .. levels
        file_bid_sz_<i>, file_ask_sz_<i>                 the file's own sizes

    Limitation: on the 13 files that start at 09:30 with a book already built,
    orders resting at that moment were never announced by an AddOrder. They are
    missing from the rebuilt sizes until they are cancelled or filled, which near
    the touch takes minutes but far from it can take hours.
    """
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
    orders = {}                                   # order_id -> [side, price, remaining]
    bids, asks = defaultdict(int), defaultdict(int)
    j = int(np.searchsorted(rows, 0))             # rows of -1 stay NaN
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
    """For each clock time, the msg row whose book state describes the market AT it.

    That is the LAST row of the last MOMENT whose timestamp is at or before the
    time. Rows sharing a timestamp are one incoming instruction and its
    consequences, and the orderbook file can lag by one row inside a moment
    (notebook 01, section 8); the moment's last row is the book once the whole
    moment has been applied. Nothing after the time is ever used.

    ``times`` are raw int64 nanoseconds (UTC), like ``msg.time``. Returns an array
    of row positions, -1 where no event has happened yet.
    """
    t = msg.time.values
    moment_end = np.flatnonzero(np.r_[t[1:] != t[:-1], True])
    k = np.searchsorted(t[moment_end], np.asarray(times, dtype=np.int64), side="right") - 1
    return np.where(k >= 0, moment_end[np.maximum(k, 0)], -1)


def clock_grid(msg: pd.DataFrame, dt: float, start=RTH_START, end=RTH_END) -> pd.DataFrame:
    """Snapshot positions for a fixed clock grid over one trading day.

    Grid times are start + k * dt (k = 1, 2, ...) up to and including ``end``,
    in New York time: by default 09:30 + dt, ..., 16:00. For every grid time t:

        time                  t, raw int64 nanoseconds (UTC)
        state_row             msg row describing the market AT t (see state_rows)
        first_row, stop_row   the events of the half-open interval (t - dt, t] are
                              msg rows first_row .. stop_row - 1

    Features are then built per grid row from these positions: STATE variables
    (prices, spread, depth) from the book at ``state_row``, FLOW variables
    (fills, volume, message counts) from the rows in the interval.

    Why (t - dt, t]: every event falls in exactly one interval, and nothing after
    t is used. Because all rows of a moment share a timestamp, a moment is never
    split across two intervals.

    Gap handling follows by construction. In an interval without events,
    ``first_row == stop_row`` (flow variables are zero) and ``state_row`` is the
    same as in the previous interval: a forward fill, which is exact, because the
    book did not change. Nothing is ever filled backwards.
    """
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
    """Clock-time targets for every row of a clock grid, in basis points.

        ret_<h>s_bps(t) = (mid(t + h) - mid(t)) / mid(t) * 10,000

    with both mid-prices read through ``state_rows`` (the book at the last moment
    end at or before the time). Basis points, not ticks, so that the three stocks
    are comparable: one tick is about 0.47 bp on AMZN but 0.20 bp on BRK.B.

    End-of-day rule: rows whose horizon ends after the session close
    (t + h > ``end``) get NaN and must be dropped, horizon by horizon. What goes
    wrong otherwise depends on the file: in the 13 files cut at 15:59:59 the book
    simply stops, so an "h-second" change would silently be measured over a
    shorter span; in the two 2026-03-16 files it would reach into after-hours
    trading. Rows before the first event of the file also get NaN.

    ``grid`` is the output of ``clock_grid``. Returns one column per horizon,
    aligned with ``grid``.
    """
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
    """Three-class target from one h-second return column of ONE day's clock grid.

        cls(t) = +1 (up)    if ret(t) >  tau(t)
                  0 (flat)  if |ret(t)| <= tau(t)
                 -1 (down)  if ret(t) < -tau(t)
        tau(t) = k * sigma(t)

    sigma(t) is the standard deviation of the h-second returns already known at
    t, i.e. those that END at or before t (a return starting at s is only known
    at s + h), over the last ``window_s`` seconds. It needs at least ``known_s``
    seconds of known returns; before that, and wherever ``ret`` is NaN, the class
    is missing. Scaling by past volatility keeps "a move" relative to the stock,
    the horizon and the time of day, and uses nothing from the future.

    A backward window alone lags the intraday pattern of volatility: after the
    open it still remembers the busiest minutes, and it trails the rise into the
    close. ``scale``, the seasonal profile s at each row (``seasonal_profile``,
    estimated on other days), corrects the predictable part of that:

        sigma(t) = std_window(known returns) / sqrt(mean_window(s^2)) * s(t)

    i.e. the backward estimate is divided by the average seasonal level of the
    returns it was computed from, and multiplied by the level at t.

    ``ret`` is one column of ``horizon_targets`` on a grid of spacing ``dt``
    seconds that covers a single day, so the rolling window never reaches into
    another day. Returns ``tau_<h>s_bps`` and ``cls_<h>s`` (nullable Int8),
    aligned with ``ret``.
    """
    lag, window, known = (int(round(x / dt)) for x in (h, window_s, known_s))
    past = ret.shift(lag)                       # row t: the return from t - h to t
    sigma = past.rolling(window, min_periods=known).std()
    if scale is not None:
        level = (scale ** 2).shift(lag).rolling(window, min_periods=known).mean()
        sigma = sigma / np.sqrt(level) * scale
    tau = k * sigma
    cls = pd.Series(np.sign(ret.values) * (ret.abs().values > tau.values), index=ret.index)
    cls = cls.where(ret.notna() & tau.notna()).astype("Int8")
    return pd.DataFrame({f"tau_{h:g}s_bps": tau, f"cls_{h:g}s": cls})


def session_bucket(times, bucket_min: float, start=RTH_START) -> np.ndarray:
    """Slot of the session each clock time falls in: 0 for the first
    ``bucket_min`` minutes after ``start``, 1 for the next, and so on.
    ``times`` are raw int64 nanoseconds, like ``clock_grid(...).time``."""
    ny = to_ny(pd.Series(np.asarray(times, dtype=np.int64)))
    since = (ny - ny.dt.normalize()).dt.total_seconds() - (start.hour * 3600 + start.minute * 60)
    return np.floor(since.values / (bucket_min * 60)).astype(int)


def seasonal_profile(ret: pd.Series, bucket) -> pd.Series:
    """Typical size of an h-second move by slot of the session: the root mean
    square of ``ret`` per ``bucket`` (from ``session_bucket``), indexed by slot.

    Estimate it on train days only. For the labels of a train day itself, leave
    that day out, so that no day's threshold uses its own later volatility."""
    return (ret ** 2).groupby(np.asarray(bucket)).mean() ** 0.5
