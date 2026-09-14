"""A shallow DeepLOB on the raw ten-level book (notebook 08).

Input of a row at time t is 85 steps of history: the last 60 s at one-second
steps and the 25 ten-second steps before that (t - 300 .. t - 60). Each step
has the ten levels (distance of bid and ask from the mid in bps, and
log(1 + shares)) and the order flow (OFI and price change of that step). The
stock and the expected volatility at t go into the head.

The network has DeepLOB's shape (Zhang, Zohren and Roberts, 2019) but is much
smaller (about 14,000 parameters): convolutions over the levels, a GRU over the
steps, and one head for all horizons and both tasks. Loss: Huber on z plus
cross-entropy. The class outputs start at ZeroR's class shares.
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
FINE = np.arange(-59, 1)  # offsets in rows (= seconds)
COARSE = np.arange(-300, -59, 10)  # -300, -290, ..., -60
FLOWS = ["ofi_1s", "past_ret_1s", "ofi_10s", "past_ret_10s"]
# setting B of notebook 08, picked on the inner check of folds 2 and 3
TRAIN = {"width": 16, "hidden": 32, "batch": 256, "lr": 3e-4, "weight_decay": 1e-4,
         "max_epochs": 60, "patience": 5, "epoch_share": 0.1, "dropout": 0.0}


def day_book(sym: str, date: str, config: dict) -> np.ndarray:
    """The ten levels at every grid row of one day, shape (rows, 10, 4): bid
    distance (bps), log(1 + bid shares), ask distance (bps), log(1 + ask
    shares). Empty levels are NaN. Cached under artifacts/book."""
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
    """Everything one fold needs, scaled with the fit days only.

    Returns ``book`` (N, 10, 4) and ``flow`` (N, 4) for all grid rows of all
    stocks and days stacked together, and ``rows`` (the fit and evaluation rows
    with their position ``pos`` in those arrays, ``sym_id``, ``tod_vol`` and
    targets). The book is scaled by the median and IQR of the fit days and
    clipped to +-5; the flows use the scaling of notebook 06."""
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
    """Apple's GPU (MPS) if available, else CPU. MPS is not fully deterministic,
    so the same seed can give slightly different results."""
    torch = _torch()
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_network(n_symbols: int, horizons: int, width: int, hidden: int, dropout: float = 0.0):
    """The shallow DeepLOB network."""
    torch = _torch()
    nn = torch.nn

    class ShallowDeepLOB(nn.Module):
        def __init__(self):
            super().__init__()
            act = lambda: nn.LeakyReLU(0.01)
            self.level = nn.Sequential(nn.Conv1d(4, width, 1), act(),  # the four numbers of each level
                                       nn.Conv1d(width, width, 3, padding=1), act())  # neighbouring levels
            self.across = nn.Sequential(nn.Conv1d(width, hidden, LEVELS), act())  # all ten levels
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
    # inputs and targets of the rows `idx` as tensors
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
    """Train on ``fit_idx`` with early stopping on the loss over ``check_idx``.
    Each epoch uses a random ``epoch_share`` of the fit rows, since neighbouring
    rows are almost the same.

    Returns (network at its best epoch, check loss per epoch, check loss before
    training, i.e. of the baselines)."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_network(n_symbols, len(horizons), settings["width"], settings["hidden"], settings["dropout"])
    rows = inputs["rows"]
    with torch.no_grad():  # start the classes at ZeroR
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
    """Regression forecasts (bps) and class probabilities for the rows ``idx``."""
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
    """Trains one pooled network per seed on a fold and forecasts its evaluation
    rows. The forecast "deeplob" is the average of the seeds; each seed is also
    kept ("deeplob s<seed>"). Same output format as ``lob.models.forecast_fold``.

    Returns (forecasts, training log)."""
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
