"""Research settings, read from config.yaml at the project root.

``lob.data`` holds FACTS about the dataset, derived and checked in notebook 01.
config.yaml holds CHOICES made during the research - the chronological split
first of all - which is why the two live in different places: a fact is
re-tested against every file, a choice is simply recorded.
"""
from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=None)
def config_path() -> Path:
    """Locate config.yaml by walking up from the working directory, like
    ``lob.data.data_root``. The ``LOB_CONFIG`` environment variable overrides."""
    env = os.environ.get("LOB_CONFIG")
    if env:
        return Path(env)
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / "config.yaml").is_file():
            return candidate / "config.yaml"
    raise FileNotFoundError("could not locate config.yaml; set LOB_CONFIG")


def load_config() -> dict:
    """Read config.yaml and check it; raise ValueError if a setting is invalid."""
    config = yaml.safe_load(config_path().read_text())
    _check_split(config["split"])
    _check_sampling(config["sampling"], config["horizons_s"])
    _check_targets(config["targets"])
    _check_features(config["features"])
    return config


def sigma_windows(targets: dict, h: float) -> tuple:
    """The volatility window W and the minimum of known returns, in seconds, for
    horizon ``h`` (see the targets block of config.yaml)."""
    window = max(targets["sigma_window_min_s"], targets["sigma_window_per_h"] * h)
    known = max(targets["sigma_known_min_s"], targets["sigma_known_per_h"] * h)
    return window, known


def _check_split(split: dict) -> None:
    # A split must be disjoint and chronological: every train day before every
    # validation day, and every validation day before every test day.
    days = [d for part in ("train", "validation", "test") for d in split[part]]
    if len(set(days)) != len(days):
        raise ValueError("a day appears in more than one part of the split")
    if days != sorted(days):
        raise ValueError("the split must be chronological: train < validation < test")


def _check_sampling(sampling: dict, horizons: list) -> None:
    # Each horizon becomes one target column on the grid, so horizons must be
    # distinct, increasing, and no shorter than the grid spacing.
    dt.time.fromisoformat(sampling["start"])            # raises if not HH:MM
    if sampling["dt_s"] <= 0:
        raise ValueError("dt_s must be positive")
    if len(set(horizons)) != len(horizons) or list(horizons) != sorted(horizons):
        raise ValueError(f"horizons must be distinct and increasing: {horizons}")
    if horizons[0] < sampling["dt_s"]:
        raise ValueError(f"the shortest horizon ({horizons[0]} s) is below dt_s")


def _check_features(features: dict) -> None:
    # Both sets are fixed lists without repeats, and the core is part of the full set.
    for name in ("core", "full"):
        if not features[name] or len(set(features[name])) != len(features[name]):
            raise ValueError(f"features.{name} must be a non-empty list without repeats")
    if not set(features["core"]) <= set(features["full"]):
        raise ValueError("every core feature must also be in the full set")
    if not 0 < features["small_notional_usd"] < features["large_notional_usd"]:
        raise ValueError("features: need 0 < small_notional_usd < large_notional_usd")


def _check_targets(targets: dict) -> None:
    # The threshold multiple and every window length must be positive, and a
    # window can never demand more known returns than it holds.
    for key in ("k", "sigma_window_min_s", "sigma_window_per_h", "sigma_known_min_s", "sigma_known_per_h",
                "seasonal_bucket_min"):
        if targets[key] <= 0:
            raise ValueError(f"targets.{key} must be positive")
    if (targets["sigma_known_min_s"] > targets["sigma_window_min_s"]
            or targets["sigma_known_per_h"] > targets["sigma_window_per_h"]):
        raise ValueError("the minimum of known returns exceeds the volatility window")
