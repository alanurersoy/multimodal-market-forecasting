"""Reading the raw LOB files and making sure they can be trusted.

Everything in this module is about getting from parquet files on disk to a
DataFrame whose meaning is known and verified. Nothing here interprets the
market; that belongs in ``lob.transforms``.

The dataset
-----------
For each (symbol, trading day) there are two parquet files with the SAME
number of rows, joined by row position:

    message_<date>.parquet    the event stream, one row per market event
    orderbook_<date>.parquet  the state of the book AFTER each of those events

The data contract
-----------------
The constants below are not assumptions. Each was derived from the data in
notebooks/01_data_understanding.ipynb, and ``check_contract`` re-tests the ones
that can be tested on every file, so a file that breaks them is caught at load
time rather than producing wrong features downstream.
"""
from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# =============================================================================
# Data contract
# =============================================================================

SYMBOLS = ("AMZN", "TSLA", "BRK.B")

# Book depth: read straight off the orderbook schema, 40 columns / 4 fields.
N_LEVELS = 10

# Minimum price increment in raw integer units. Derived as the smallest gap
# between distinct QUOTED prices, identical for all three symbols. Trades are
# excluded from that derivation on purpose: hidden fills print at half a tick.
TICK_UNITS = 10

# Raw integer units -> US dollars. NOT inferable from the files alone. Pinned by
# combining the 10-unit tick with the one-cent US quoting increment, and
# cross-checked by all three symbols landing in a plausible price range at
# once. For returns, imbalance and spreads in bps this value cancels out; it
# matters for ticks, cents and dollar P&L.
PRICE_SCALE = 1_000
TICK_USD = TICK_UNITS / PRICE_SCALE

# Exchange clock and regular trading hours. Inferred from the activity profile,
# which steps sharply at exactly 09:30 and 16:00 New York time.
TZ = "America/New_York"
RTH_START = dt.time(9, 30)
RTH_END = dt.time(16, 0)

# Opening and closing auctions ("crosses"). Each prints as ONE hidden Trade row
# right at a session boundary, orders of magnitude larger than any print in
# continuous trading (AMZN 2026-03-16: 474,438 and 6,208,057 shares, against a
# largest non-auction hidden print of 9,055). Identified by time AND size. Only
# the 2026-03-16 AMZN/TSLA files contain them; the other files have no Trade
# rows and end before the close.
AUCTION_WINDOWS = ((dt.time(9, 30), dt.time(9, 30, 1)), (dt.time(16, 0), dt.time(16, 0, 1)))
AUCTION_MIN_SIZE = 100_000

# Vocabulary of the message file.
EVENT_TYPES = ("AddOrder", "OrderDelete", "OrderExecuted", "Trade", "OrderBookFlush")
DIRECTIONS = ("Buy", "Sell", " ")

# Canonical, symbol-agnostic handling of executions:
#   * A fill is an OrderExecuted row. It exists for all three symbols, and its
#     `direction` is the PASSIVE side, so the aggressor is the opposite.
#   * Visible `Trade` rows mirror those fills and must never be added to volume.
#   * `Trade` rows whose direction is HIDDEN_DIR are fills against hidden orders,
#     with no OrderExecuted counterpart.
#   * `Trade` rows (and the OrderBookFlush row) exist ONLY in the 2026-03-16
#     files for AMZN and TSLA; the other 13 symbol-days have none. Hidden
#     liquidity is therefore invisible on those days, and anything built from
#     Trade rows is not comparable across files.
FILL_EVENT = "OrderExecuted"
HIDDEN_DIR = " "

# Events whose price is a quote, and therefore must sit on the tick grid.
QUOTE_EVENTS = ("AddOrder", "OrderDelete", "OrderExecuted")

# Share of quoted prices that must sit on the tick grid. Not 100%: isolated
# off-grid orders do occur (one AddOrder/OrderDelete pair per day in AMZN and
# TSLA) and are an anomaly worth reporting, not a reason to reject a file.
GRID_TOLERANCE = 0.999


# =============================================================================
# Locating and loading files
# =============================================================================

@lru_cache(maxsize=None)
def data_root() -> Path:
    """Return the directory that holds the dataset.

    The dataset (864 MB of parquet) is not in version control; it has to be
    placed at ``data/`` in the project root. Rather than hard-code an absolute
    path, walk UP from the working directory until a folder named ``data``
    appears, so notebooks run the same from the project root or from
    ``notebooks/``. The ``LOB_DATA_ROOT`` environment variable overrides this.
    """
    env = os.environ.get("LOB_DATA_ROOT")
    if env:
        return Path(env)
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / "data").is_dir():
            return candidate / "data"
    raise FileNotFoundError("could not locate a data/ directory; set LOB_DATA_ROOT")


def paths(symbol: str, date: str) -> tuple[Path, Path]:
    """Return ``(message_file, orderbook_file)`` for one trading day.

    Layout on disk is ``data/<symbol>/<date>/``, with the date repeated in both
    file names. Nothing is read here.
    """
    folder = data_root() / symbol / date
    return folder / f"message_{date}.parquet", folder / f"orderbook_{date}.parquet"


def dates_for(symbol: str) -> list[str]:
    """List the trading days available for one symbol, oldest first."""
    return sorted(p.name for p in (data_root() / symbol).iterdir() if p.is_dir())


def load_messages(symbol: str, date: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Read the EVENT STREAM for one trading day.

    Returns one row per market event, in time order, with columns
    ``time, event_type, order_id, size, price, direction``.

    Parquet is columnar: each column is stored separately on disk, so passing
    ``columns`` reads only those bytes. On a 7.7-million-row file, asking for
    two columns out of six is several times faster.
    """
    return pq.read_table(paths(symbol, date)[0], columns=columns).to_pandas()


def load_book(symbol: str, date: str, levels: int = N_LEVELS) -> pd.DataFrame:
    """Read the BOOK STATE for one trading day.

    Returns the SAME rows as ``load_messages``, in the same order; row i is the
    state of the book after message i was applied. Four columns per level:

        sell{i}   price of the i-th best ask
        vsell{i}  shares queued at that ask      (v = volume)
        buy{i}    price of the i-th best bid
        vbuy{i}   shares queued at that bid

    ``levels`` limits how many levels are read. Most work needs only level 1
    (the touch): ``levels=1`` reads 4 columns instead of 40.
    """
    cols = [f"{s}{i}" for i in range(1, levels + 1) for s in ("sell", "vsell", "buy", "vbuy")]
    return pq.read_table(paths(symbol, date)[1], columns=cols).to_pandas()


# =============================================================================
# Time
# =============================================================================

def to_ny(ns: pd.Series) -> pd.Series:
    """Convert raw ``time`` values to New York timestamps.

    Raw values are int64 nanoseconds since 1970-01-01 UTC. Session boundaries,
    auctions and daylight-saving shifts only make sense in exchange local time,
    so convert once, here, and nothing downstream has to think about it.
    """
    return pd.to_datetime(ns, unit="ns", utc=True).dt.tz_convert(TZ)


def rth_mask(ts: pd.Series) -> pd.Series:
    """True for timestamps inside regular trading hours, 09:30 to 16:00 NY.

    Half-open on purpose: 16:00:00 itself belongs to the closing auction, a
    batch mechanism that is not continuous trading.
    """
    t = ts.dt.time
    return (t >= RTH_START) & (t < RTH_END)


# =============================================================================
# Validation
# =============================================================================

class ContractViolation(ValueError):
    """Raised when a file breaks the data contract."""


def check_contract(msg: pd.DataFrame, book: pd.DataFrame) -> pd.Series:
    """Test the data contract on one trading day; return one bool per check.

    These are the cheap checks, meant to run on EVERY file. The expensive,
    one-off research evidence (duplicate analysis, alignment test, event
    taxonomy) lives in notebook 01.

    ``book`` may be loaded with any number of levels; only level 1 is used.
    """
    time = msg.time.values
    et, dirn, size, price = msg.event_type, msg.direction, msg["size"], msg.price

    # Level 1, on rows where both sides of the book exist.
    b1, s1 = book.buy1.values, book.sell1.values
    two_sided = (b1 > 0) & (s1 > 0)

    quoted = price[et.isin(QUOTE_EVENTS) & (price > 0)]

    # Triplet: every visible Trade at i is followed by OrderExecuted at i+1 and
    # OrderDelete at i+2, all at the same instant, same size; the executed and
    # deleted order is the same one, and its side is opposite to the Trade's.
    # Passes trivially in files with no Trade rows (13 of the 15).
    nx, nx2 = msg.shift(-1), msg.shift(-2)
    visible_trade = (et == "Trade") & (dirn != HIDDEN_DIR)
    triplet_ok = (
        (nx.event_type == FILL_EVENT) & (nx2.event_type == "OrderDelete")
        & (nx.time == msg.time) & (nx2.time == msg.time)
        & (nx["size"] == size) & (nx2["size"] == size)
        & (nx.order_id == nx2.order_id) & (nx.direction != dirn)
    )
    # Every fill is immediately removed from the book by its own OrderDelete.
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
    """Raise ``ContractViolation`` naming every failed check, or return quietly."""
    result = check_contract(msg, book)
    failed = list(result.index[~result.values])
    if failed:
        raise ContractViolation(f"{label} failed: {', '.join(failed)}")


def quality_report(msg: pd.DataFrame, book: pd.DataFrame) -> pd.Series:
    """Count the rows behind every data-quality concern. Zero means clean.

    Nothing is fixed or dropped here; this only measures. Some of these
    "problems" turn out to be real market behaviour (the exact duplicate rows
    are genuine fills, see notebook 01), so deciding what to do is a separate,
    deliberate step.
    """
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


# =============================================================================
# Inspection helpers (for reading data by eye in notebooks)
# =============================================================================

def window(msg: pd.DataFrame, book: pd.DataFrame, i: int, k: int = 6, levels: int = 3) -> pd.DataFrame:
    """Rows ``i-k .. i+k`` of the event stream, side by side with the book state.

    Each output row shows one event and the book as it stood right after it.
    Asks are ordered outside-in and bids inside-out, so the two best prices sit
    next to each other with the spread between them.
    """
    lo, hi = max(i - k, 0), i + k
    ask_cols = [c for j in range(levels, 0, -1) for c in (f"sell{j}", f"vsell{j}")]
    bid_cols = [c for j in range(1, levels + 1) for c in (f"buy{j}", f"vbuy{j}")]
    return pd.concat([msg.loc[lo:hi], book.loc[lo:hi, ask_cols + bid_cols]], axis=1)


def book_ladder(book: pd.DataFrame, i: int, levels: int = N_LEVELS) -> pd.DataFrame:
    """One row of the book file reshaped into a depth ladder, one row per level.

    The file interleaves the two sides (sell1, vsell1, buy1, vbuy1, sell2, ...).
    This puts bids and asks in their own columns. A level is a RANK, not a
    fixed price: which price is "level 2" changes constantly.
    """
    r = range(1, levels + 1)
    return pd.DataFrame({
        "level": list(r),
        "bid_px": [book.at[i, f"buy{j}"] for j in r],
        "bid_sz": [book.at[i, f"vbuy{j}"] for j in r],
        "ask_px": [book.at[i, f"sell{j}"] for j in r],
        "ask_sz": [book.at[i, f"vsell{j}"] for j in r],
    }).set_index("level")


def column_inventory(df: pd.DataFrame, sample_row: int = 100, nunique: bool = True) -> pd.DataFrame:
    """Summarise every column of ``df`` as one row: type, cardinality, nulls,
    zeros, range and an example value.

    Transposed so that a 40-column file stays readable. Zeros are counted
    separately from nulls because in this dataset a zero is a deliberate signal
    (an empty book level, an unpriced order), not missing data.
    """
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
