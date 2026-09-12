"""Turning raw event rows into the objects we analyse.

``lob.data`` guarantees a trustworthy raw DataFrame. This module interprets it:

    build_l1              the top of the book at every event, in dollars
    build_fills           every execution, with who initiated it
    classify_moments      events grouped by timestamp into market "moments"
    rebuild_top_of_book   the best bid/ask rebuilt from the messages alone

This is the module that grows as the research moves on (resampling, features).
"""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np
import pandas as pd

from .data import AUCTION_MIN_SIZE, AUCTION_WINDOWS, FILL_EVENT, HIDDEN_DIR, PRICE_SCALE, to_ny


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
