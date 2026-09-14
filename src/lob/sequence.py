"""A shallow DeepLOB: a sequence model on the raw ten-level book (notebook 08).

    day_book                the ten book levels at every grid row of one day, in
                            model units, cached under artifacts/book
    fold_inputs             what one fold needs: per stock and day the scaled book
                            and flow channels, and the fit and evaluation rows with
                            their targets
    ShallowDeepLOB          the network
    forecast_fold_sequence  one pooled model per seed, trained on the fit rows of
                            all stocks, early-stopped on the inner check; forecasts
                            in the format of ``lob.models.forecast_fold``

Input of a row at time t, two stretches of history ending at t:
    fine    the last 60 s, one step per second (t - 59 .. t): the book at each
            second and the flow of that second (OFI and mid-price change over 1 s)
    coarse  the 25 ten-second steps before (t - 300 .. t - 60): the book at each
            step and the flow of its ten seconds (OFI and change over 10 s)
Together the flows cover (t - 310, t] without a gap. Each step carries 40 book
numbers (for each level: distance of the bid and of the ask from the mid in
bps, and log(1 + shares) at each) and three flow numbers (OFI, price change,
and a flag for the fine steps). The stock and the expected volatility at t
(``tod_vol``) enter at the head.

The network follows DeepLOB (Zhang, Zohren and Roberts, 2019) in shape, not in
size: convolutions first combine the four numbers of a level, then neighbouring
levels, then all ten levels into one vector per step; a recurrent layer (GRU,
where DeepLOB has an LSTM) reads the steps; there is no inception module. It has
about 14,000 parameters, against about 140,000 for DeepLOB, because five days
hold far fewer independent observations than DeepLOB's training sets.

Heads: one regression output per horizon (z = y / sigma, as in ``lob.models``)
and three class logits per horizon. The class logits start at the log class
shares of the fit rows (ZeroR), as the trees do. Loss: Huber on z (delta 1)
plus cross-entropy, over the horizons whose targets exist at the row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import config_path
from .data import load_book, load_messages
from .dataset import day_rows, fold_rows
from .features import apply_scaling
from .models import CLASSES, inner_split
from .transforms import book_depth, clock_grid

LEVELS = 10
FINE = np.arange(-59, 1)                 # offsets in rows (seconds at dt = 1)
COARSE = np.arange(-300, -59, 10)        # -300, -290, ..., -60
FLOWS = ["ofi_1s", "past_ret_1s", "ofi_10s", "past_ret_10s"]
# Training settings. The learning rate and the check interval were chosen among
# three settings fixed in advance, on the inner check of the fit days of folds 2
# and 3 only (notebook 08): with 1e-3 and a check every third of a pass, the
# check loss was lowest after the first check and rose after it.
TRAIN = {"width": 16, "hidden": 32, "batch": 256, "lr": 3e-4, "weight_decay": 1e-4,
         "max_epochs": 60, "patience": 5, "epoch_share": 0.1, "dropout": 0.0}


def day_book(sym: str, date: str, config: dict) -> np.ndarray:
    """The ten levels at every grid row of one day: array (rows, 10, 4) with,
    per level, [bid distance from the mid (bps), log(1 + bid shares), ask
    distance (bps), log(1 + ask shares)]. Prices from the file, sizes rebuilt
    from the messages (``book_depth``); an empty level is NaN. Cached."""
    dt_s = config["sampling"]["dt_s"]
    path = config_path().parent / "artifacts" / "book" / f"{sym}_{date}_dt{dt_s}.npy"
    if path.exists():
        return np.load(path)
    msg, book = load_messages(sym, date), load_book(sym, date, levels=LEVELS)
    grid = clock_grid(msg, dt_s)
    dep = book_depth(msg, book, grid.state_row.values)
    lv = range(1, LEVELS + 1)
    bid_px, ask_px = dep[[f"bid_px_{i}" for i in lv]].values, dep[[f"ask_px_{i}" for i in lv]].values
    bid_sz, ask_sz = dep[[f"bid_sz_{i}" for i in lv]].values, dep[[f"ask_sz_{i}" for i in lv]].values
    mid = (bid_px[:, :1] + ask_px[:, :1]) / 2
    with np.errstate(invalid="ignore"):
        out = np.stack([(mid - bid_px) / mid * 1e4, np.log1p(bid_sz), (ask_px - mid) / mid * 1e4, np.log1p(ask_sz)],
                       axis=-1).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def fold_inputs(fold: dict, config: dict, symbols) -> dict:
    """Everything one fold needs, all scaled with statistics of its fit days.

    Returns a dict with
        book, flow   arrays over all grid rows of all stocks and days of the fold,
                     stacked: (N, 10, 4) and (N, 4)
        rows         the fit and evaluation rows (from 09:35, at least one
                     target), with ``pos``, their position in the stacked
                     arrays, ``sym_id``, the scaled ``tod_vol``, and the targets
    The book is scaled per stock, channel and level by the median and the
    interquartile range of the fit days, clipped to +-5; an empty level is 0.
    The flow channels get the scaling of notebook 06 (``fit_scaling``)."""
    horizons = config["horizons_s"]
    full = config["features"]["full"]
    days = list(fold["fit"]) + list(fold["evaluate"])
    books, flows, frames, start = [], [], [], 0
    for sid, sym in enumerate(symbols):
        rows, params = fold_rows(sym, fold["fit"], fold["evaluate"], config, full)
        raw = {d: day_book(sym, d, config) for d in days}
        fit_rows = np.concatenate([raw[d][300:] for d in fold["fit"]])
        centre = np.nanmedian(fit_rows, axis=0)
        spread = np.nanpercentile(fit_rows, 75, axis=0) - np.nanpercentile(fit_rows, 25, axis=0)
        spread = np.where(spread > 0, spread, 1.0)
        for d in days:
            b = np.clip((raw[d] - centre) / spread, -5, 5)
            books.append(np.nan_to_num(b, nan=0.0).astype(np.float32))
            day = day_rows(sym, d, config)
            flows.append(np.nan_to_num(apply_scaling(day, params, FLOWS).values, nan=0.0).astype(np.float32))
            assert len(day) == len(raw[d])
            r = rows[rows.date == d]
            pos = start + np.searchsorted(day.time.values, r.time.values)
            frames.append(r.assign(pos=pos, sym_id=sid))
            start += len(day)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[rows[[f"eval_{h}s" for h in horizons]].any(axis=1)].reset_index(drop=True)
    return {"book": np.concatenate(books), "flow": np.concatenate(flows), "rows": rows}


def _torch():
    import torch
    return torch


def default_device() -> str:
    """Apple's GPU (MPS) when present, about twenty times faster here than the
    CPU; its kernels are not bit-for-bit deterministic, so runs with the same
    seed can differ slightly."""
    torch = _torch()
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_network(n_symbols: int, horizons: int, width: int, hidden: int, dropout: float = 0.0):
    """The shallow DeepLOB (see the module docstring)."""
    torch = _torch()
    nn = torch.nn

    class ShallowDeepLOB(nn.Module):
        def __init__(self):
            super().__init__()
            act = lambda: nn.LeakyReLU(0.01)
            self.level = nn.Sequential(nn.Conv1d(4, width, 1), act(),                 # the four numbers of a level
                                       nn.Conv1d(width, width, 3, padding=1), act())  # neighbouring levels
            self.across = nn.Sequential(nn.Conv1d(width, hidden, LEVELS), act())      # all ten levels
            self.gru = nn.GRU(hidden + 3, hidden, batch_first=True)
            self.symbol = nn.Embedding(n_symbols, 4)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + 5, hidden), act())
            self.reg = nn.Linear(hidden, horizons)
            self.cls = nn.Linear(hidden, horizons * 3)

        def forward(self, book, flow, sym, tod):
            # book (B, T, 10, 4), flow (B, T, 3), sym (B,), tod (B, 1)
            n, steps = book.shape[:2]
            x = book.reshape(n * steps, LEVELS, 4).transpose(1, 2)
            x = self.across(self.level(x)).squeeze(-1).reshape(n, steps, -1)
            out, _ = self.gru(torch.cat([x, flow], dim=-1))
            z = self.head(torch.cat([out[:, -1], self.symbol(sym), tod], dim=-1))
            return self.reg(z), self.cls(z).reshape(n, -1, 3)

    return ShallowDeepLOB()


def _batch(inputs: dict, idx: np.ndarray, horizons, k: float, device: str = "cpu"):
    # Inputs and targets of rows `idx` of inputs["rows"], as tensors on `device`.
    torch = _torch()
    rows = inputs["rows"]
    pos = rows.pos.values[idx]
    fine, coarse = pos[:, None] + FINE, pos[:, None] + COARSE
    steps = np.concatenate([coarse, fine], axis=1)
    book = inputs["book"][steps]
    flow = np.concatenate([inputs["flow"][coarse][..., 2:], inputs["flow"][fine][..., :2]], axis=1)
    flag = np.concatenate([np.zeros(coarse.shape), np.ones(fine.shape)], axis=1)[..., None]
    flow = np.concatenate([flow, flag.astype(np.float32)], axis=-1)
    z = np.stack([rows[f"ret_{h}s_bps"].values[idx] / (rows[f"tau_{h}s_bps"].values[idx] / k) for h in horizons], 1)
    c = np.stack([rows[f"cls_{h}s"].astype(float).values[idx] + 1 for h in horizons], 1)
    mask = np.stack([rows[f"eval_{h}s"].values[idx] for h in horizons], 1)
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype).to(device)
    return (t(book), t(flow), t(rows.sym_id.values[idx], torch.long), t(rows.tod_vol.values[idx, None]),
            t(np.nan_to_num(z)), t(np.nan_to_num(c), torch.long), t(mask, torch.bool))


def _loss(reg, logits, z, c, mask):
    torch = _torch()
    f = torch.nn.functional
    huber = f.huber_loss(reg, z, reduction="none", delta=1.0)
    ce = f.cross_entropy(logits.reshape(-1, 3), c.reshape(-1), reduction="none").reshape(c.shape)
    return ((huber + ce) * mask).sum() / mask.sum()


def train_network(inputs: dict, fit_idx, check_idx, horizons, k: float, n_symbols: int, seed: int,
                  settings: dict = TRAIN, device: str = "cpu", log=None):
    """Train on the rows ``fit_idx``, stop early on the loss over ``check_idx``.
    Each epoch sees a random ``epoch_share`` of the fit rows (neighbouring rows
    are nearly the same, so a full pass adds little). Returns the network at its
    best epoch, the check loss after each epoch, and the check loss before any
    training (the network then forecasts z = 0 and ZeroR's class shares)."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_network(n_symbols, len(horizons), settings["width"], settings["hidden"], settings["dropout"])
    rows = inputs["rows"]
    with torch.no_grad():                                      # classes start at ZeroR
        shares = [np.bincount((rows[f"cls_{h}s"].values[fit_idx][rows[f"eval_{h}s"].values[fit_idx]] + 1)
                              .astype(int), minlength=3) for h in horizons]
        net.cls.bias.copy_(torch.as_tensor(np.log(np.concatenate(shares) / np.repeat([s.sum() for s in shares], 3)),
                                           dtype=torch.float32))
        net.reg.bias.zero_()
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    size = settings["batch"]

    def check_loss():
        net.eval()
        total, weight = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(check_idx), 2048):
                b = _batch(inputs, check_idx[i:i + 2048], horizons, k, device)
                reg, logits = net(*b[:4])
                m = int(b[6].sum())
                total += float(_loss(reg, logits, *b[4:])) * m
                weight += m
        return total / weight

    start = check_loss()
    best, best_state, losses, waited = np.inf, None, [], 0
    for epoch in range(settings["max_epochs"]):
        net.train()
        chosen = rng.permutation(fit_idx)[: int(len(fit_idx) * settings["epoch_share"])]
        for i in range(0, len(chosen), size):
            b = _batch(inputs, chosen[i:i + size], horizons, k, device)
            reg, logits = net(*b[:4])
            loss = _loss(reg, logits, *b[4:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses.append(check_loss())
        if log:
            log(f"seed {seed} epoch {epoch + 1}: check loss {losses[-1]:.4f}")
        if losses[-1] < best - 1e-5:
            best, waited = losses[-1], 0
            best_state = {n: v.detach().cpu().clone() for n, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= settings["patience"]:
                break
    net.load_state_dict(best_state)
    return net, losses, start


def predict(net, inputs: dict, idx, horizons, k: float, device: str = "cpu") -> tuple:
    """Regression forecasts (bps) and class probabilities for rows ``idx``:
    arrays (n, horizons) and (n, horizons, 3)."""
    torch = _torch()
    rows = inputs["rows"]
    net.eval()
    regs, probs = [], []
    with torch.no_grad():
        for i in range(0, len(idx), 2048):
            b = _batch(inputs, idx[i:i + 2048], horizons, k, device)
            reg, logits = net(*b[:4])
            regs.append(reg.cpu().numpy())
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    sigma = np.stack([rows[f"tau_{h}s_bps"].values[idx] / k for h in horizons], 1)
    return np.concatenate(regs) * sigma, np.concatenate(probs)


def forecast_fold_sequence(fold: dict, config: dict, symbols, seeds=(0, 1, 2), device: str = None,
                           settings: dict = TRAIN, log=None) -> tuple:
    """Train one pooled network per seed on the fold's fit rows and forecast its
    evaluation rows. The inner check is ``lob.models.inner_split`` with the
    longest horizon's purge. Forecasts: the average over seeds ("deeplob"), and
    each seed alone ("deeplob s<seed>"), in the format of
    ``lob.models.forecast_fold``. Returns (forecasts, training log)."""
    horizons, k = config["horizons_s"], config["targets"]["k"]
    device = device or default_device()
    inputs = fold_inputs(fold, config, symbols)
    rows = inputs["rows"]
    fit_mask = (rows.role == "fit").values
    train, check = inner_split(rows[fit_mask].reset_index(drop=True), max(horizons))
    fit_pos = np.flatnonzero(fit_mask)
    ev_idx = np.flatnonzero(~fit_mask)
    history, regs, probs = [], [], []
    for seed in seeds:
        net, losses, start = train_network(inputs, fit_pos[train], fit_pos[check], horizons, k, len(symbols), seed,
                                           settings=settings, device=device, log=log)
        history.append({"seed": seed, "passes to best": (int(np.argmin(losses)) + 1) * settings["epoch_share"],
                        "check loss at start": start, "best check loss": float(np.min(losses))})
        r, p = predict(net, inputs, ev_idx, horizons, k, device)
        regs.append(r)
        probs.append(p)
    ev = rows.iloc[ev_idx].reset_index(drop=True)
    ev["symbol"] = [symbols[i] for i in ev.sym_id]
    forecasts = {}
    for j, h in enumerate(horizons):
        use = ev[f"eval_{h}s"].values
        base = ev.loc[use, ["symbol", "date", "time"]].reset_index(drop=True)
        reg = base.assign(y=ev.loc[use, f"ret_{h}s_bps"].values, deeplob=np.mean([r[use, j] for r in regs], axis=0))
        cls = base.assign(y=ev.loc[use, f"cls_{h}s"].astype(int).values)
        mean_p = np.mean([p[use, j] for p in probs], axis=0)
        for i, name in enumerate(("down", "flat", "up")):
            cls[f"deeplob|{name}"] = mean_p[:, i]
        for s, r, p in zip(seeds, regs, probs):
            reg[f"deeplob s{s}"] = r[use, j]
            for i, name in enumerate(("down", "flat", "up")):
                cls[f"deeplob s{s}|{name}"] = p[use, j, i]
        forecasts[("regression", h)], forecasts[("classification", h)] = reg, cls
    return forecasts, pd.DataFrame(history)
