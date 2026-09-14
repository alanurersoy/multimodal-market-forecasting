"""Loading the raw LOB files and checking that they can be trusted.

Each (symbol, day) has two parquet files with the same number of rows:
the message file (one row per event) and the orderbook file (the book after
each event). The constants below were found in notebook 01, and
``check_contract`` re-tests them on every file.
"""
from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# --- data contract (see notebook 01) ---

SYMBOLS = ("AMZN", "TSLA", "BRK.B")

N_LEVELS = 10  # levels per side in the orderbook file

# Smallest gap between quoted prices, in raw units. Trades are left out because
# hidden fills print at half a tick.
TICK_UNITS = 10

# Raw units -> dollars. This comes from the 10-unit tick and the one-cent US
# tick, not from the files. It cancels out in bps.
PRICE_SCALE = 1_000
TICK_USD = TICK_UNITS / PRICE_SCALE

TZ = "America/New_York"
RTH_START = dt.time(9, 30)
RTH_END = dt.time(16, 0)

# Opening and closing auctions: one very large hidden Trade row right at 09:30
# or 16:00 (only in the 2026-03-16 AMZN/TSLA files).
AUCTION_WINDOWS = ((dt.time(9, 30), dt.time(9, 30, 1)), (dt.time(16, 0), dt.time(16, 0, 1)))
AUCTION_MIN_SIZE = 100_000

EVENT_TYPES = ("AddOrder", "OrderDelete", "OrderExecuted", "Trade", "OrderBookFlush")
DIRECTIONS = ("Buy", "Sell", " ")

# A fill is an OrderExecuted row; its direction is the passive side, so the
# aggressor is the opposite. Visible Trade rows only mirror these fills. Trade
# rows with a blank direction are hidden fills. Trade rows exist only in the
# 2026-03-16 AMZN and TSLA files.
FILL_EVENT = "OrderExecuted"
HIDDEN_DIR = " "

QUOTE_EVENTS = ("AddOrder", "OrderDelete", "OrderExecuted")  # prices that must be on the tick grid

# Not 100%: there is about one off-grid order pair per day in AMZN and TSLA.
GRID_TOLERANCE = 0.999


# --- finding and loading files ---

@lru_cache(maxsize=None)
def data_root() -> Path:
    """The ``data/`` folder, found by walking up from the working directory
    (so notebooks work from the project root or from ``notebooks/``).
    ``LOB_DATA_ROOT`` overrides it."""
    env = os.environ.get("LOB_DATA_ROOT")
    if env:
        return Path(env)
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / "data").is_dir():
            return candidate / "data"
    raise FileNotFoundError("could not locate a data/ directory; set LOB_DATA_ROOT")


def paths(symbol: str, date: str) -> tuple[Path, Path]:
    """``(message_file, orderbook_file)`` for one day, from ``data/<symbol>/<date>/``."""
    folder = data_root() / symbol / date
    return folder / f"message_{date}.parquet", folder / f"orderbook_{date}.parquet"


def dates_for(symbol: str) -> list[str]:
    """Trading days available for one symbol, oldest first."""
    return sorted(p.name for p in (data_root() / symbol).iterdir() if p.is_dir())


def load_messages(symbol: str, date: str, columns: list[str] | None = None) -> pd.DataFrame:
    """The message file of one day: ``time, event_type, order_id, size, price,
    direction``. Pass ``columns`` to read only some of them (much faster)."""
    return pq.read_table(paths(symbol, date)[0], columns=columns).to_pandas()


def load_book(symbol: str, date: str, levels: int = N_LEVELS) -> pd.DataFrame:
    """The orderbook file of one day, same rows as the messages (row i is the
    book after message i). Columns per level: ``sell{i}, vsell{i}, buy{i},
    vbuy{i}`` (price and size of the i-th ask and bid)."""
    cols = [f"{s}{i}" for i in range(1, levels + 1) for s in ("sell", "vsell", "buy", "vbuy")]
    return pq.read_table(paths(symbol, date)[1], columns=cols).to_pandas()


# --- time ---

def to_ny(ns: pd.Series) -> pd.Series:
    """Raw nanoseconds (UTC) -> New York timestamps."""
    return pd.to_datetime(ns, unit="ns", utc=True).dt.tz_convert(TZ)


def rth_mask(ts: pd.Series) -> pd.Series:
    """True inside regular trading hours, 09:30 <= t < 16:00 (16:00 is the auction)."""
    t = ts.dt.time
    return (t >= RTH_START) & (t < RTH_END)


# --- checks ---

class ContractViolation(ValueError):
    """Raised when a file breaks the data contract."""


def check_contract(msg: pd.DataFrame, book: pd.DataFrame) -> pd.Series:
    """Quick checks of the data contract on one day, one True/False per check.
    Only level 1 of ``book`` is used."""
    time = msg.time.values
    et, dirn, size, price = msg.event_type, msg.direction, msg["size"], msg.price

    b1, s1 = book.buy1.values, book.sell1.values
    two_sided = (b1 > 0) & (s1 > 0)

    quoted = price[et.isin(QUOTE_EVENTS) & (price > 0)]

    # a visible Trade is followed by OrderExecuted and OrderDelete of the same
    # order, same time and size (no Trade rows in 13 of 15 files)
    nx, nx2 = msg.shift(-1), msg.shift(-2)
    visible_trade = (et == "Trade") & (dirn != HIDDEN_DIR)
    triplet_ok = (
        (nx.event_type == FILL_EVENT) & (nx2.event_type == "OrderDelete")
        & (nx.time == msg.time) & (nx2.time == msg.time)
        & (nx["size"] == size) & (nx2["size"] == size)
        & (nx.order_id == nx2.order_id) & (nx.direction != dirn)
    )
    # every fill is followed by its own OrderDelete
    fill = et == FILL_EVENT
    delete_ok = (nx.event_type == "OrderDelete") & (nx.order_id == msg.order_id) & (nx["size"] == size)

    return pd.Series({
        "row counts match": len(msg) == len(book),
        "no NaN": not (msg.isna().any().any() or book.isna().any().any()),
        "timestamps non-decreasing": bool(np.all(np.diff(time) >= 0)),
        "known event types": bool(et.isin(EVENT_TYPES).all()),
        "known directions": bool(dirn.isin(DIRECTIONS).all()),
        "no negative size or price": bool((size >= 0).all() and (price >= 0).all()),
        "no crossed or locked book": bool((s1[two_sided] > b1[two_sided]).all()),
        "quotes on tick grid": bool((quoted % TICK_UNITS == 0).mean() >= GRID_TOLERANCE),
        "visible trades form triplets": bool(triplet_ok[visible_trade].all()),
        "fills followed by their delete": bool(delete_ok[fill].all()),
    })


def verify_contract(msg: pd.DataFrame, book: pd.DataFrame, label: str = "") -> None:
    """Raise ``ContractViolation`` listing the failed checks, if any."""
    result = check_contract(msg, book)
    failed = list(result.index[~result.values])
    if failed:
        raise ContractViolation(f"{label} failed: {', '.join(failed)}")


def quality_report(msg: pd.DataFrame, book: pd.DataFrame) -> pd.Series:
    """Counts of rows behind each possible data problem (0 = clean). Nothing is
    dropped here; some of these turn out to be real market behaviour."""
    b1, s1 = book.buy1.values, book.sell1.values
    two_sided = (b1 > 0) & (s1 > 0)
    spread = s1 - b1
    size_cols = [c for c in book.columns if c.startswith("v")]
    price_cols = [c for c in book.columns if not c.startswith("v")]
    quoted = msg.price[msg.event_type.isin(QUOTE_EVENTS) & (msg.price > 0)]

    return pd.Series({
        "message rows": len(msg),
        "book rows": len(book),
        "message NaN": int(msg.isna().sum().sum()),
        "book NaN": int(book.isna().sum().sum()),
        "exact duplicate rows": int(msg.duplicated().sum()),
        "size == 0": int((msg["size"] == 0).sum()),
        "price == 0": int((msg.price == 0).sum()),
        "quoted price off tick grid": int((quoted % TICK_UNITS != 0).sum()),
        "no best bid": int((b1 <= 0).sum()),
        "no best ask": int((s1 <= 0).sum()),
        "crossed or locked book": int((spread[two_sided] <= 0).sum()),
        "spread not a tick multiple": int((spread[two_sided] % TICK_UNITS != 0).sum()),
        "negative book size": int((book[size_cols].values < 0).sum()),
        "negative book price": int((book[price_cols].values < 0).sum()),
    })


# --- helpers for looking at the data in notebooks ---

def window(msg: pd.DataFrame, book: pd.DataFrame, i: int, k: int = 6, levels: int = 3) -> pd.DataFrame:
    """Events ``i-k .. i+k`` next to the book after each of them (asks on the
    left, bids on the right, best prices in the middle)."""
    lo, hi = max(i - k, 0), i + k
    ask_cols = [c for j in range(levels, 0, -1) for c in (f"sell{j}", f"vsell{j}")]
    bid_cols = [c for j in range(1, levels + 1) for c in (f"buy{j}", f"vbuy{j}")]
    return pd.concat([msg.loc[lo:hi], book.loc[lo:hi, ask_cols + bid_cols]], axis=1)


def book_ladder(book: pd.DataFrame, i: int, levels: int = N_LEVELS) -> pd.DataFrame:
    """One book row as a ladder: one row per level, bids and asks side by side."""
    r = range(1, levels + 1)
    return pd.DataFrame({
        "level": list(r),
        "bid_px": [book.at[i, f"buy{j}"] for j in r],
        "bid_sz": [book.at[i, f"vbuy{j}"] for j in r],
        "ask_px": [book.at[i, f"sell{j}"] for j in r],
        "ask_sz": [book.at[i, f"vsell{j}"] for j in r],
    }).set_index("level")


def column_inventory(df: pd.DataFrame, sample_row: int = 100, nunique: bool = True) -> pd.DataFrame:
    """One summary row per column: type, unique values, nulls, zeros, range and
    an example. Zeros are counted apart because here a zero usually means
    something (an empty level), not missing data."""
    numeric = df.select_dtypes("number")
    inv = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_null": df.isna().sum(),
        "n_zero": (df == 0).sum(),
        "min": numeric.min(),
        "max": numeric.max(),
        "example": df.iloc[sample_row],
    })
    if nunique:
        inv.insert(1, "nunique", df.nunique())
    return inv.reset_index().rename(columns={"index": "column"})
