"""Reading and checking config.yaml.

``lob.data`` holds facts about the dataset; config.yaml holds the choices I
made during the project (split, sampling, horizons, targets, features).
"""
from __future__ import annotations

import datetime as dt
import os
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=None)
def config_path() -> Path:
    """Find config.yaml by walking up from the working directory
    (``LOB_CONFIG`` overrides it)."""
    env = os.environ.get("LOB_CONFIG")
    if env:
        return Path(env)
    here = Path.cwd().resolve()
    for candidate in (here, *here.parents):
        if (candidate / "config.yaml").is_file():
            return candidate / "config.yaml"
    raise FileNotFoundError("could not locate config.yaml; set LOB_CONFIG")


def load_config() -> dict:
    """Read config.yaml and check it (raises ValueError if something is wrong)."""
    config = yaml.safe_load(config_path().read_text())
    _check_split(config["split"])
    _check_sampling(config["sampling"], config["horizons_s"])
    _check_targets(config["targets"])
    _check_features(config["features"])
    return config


def sigma_windows(targets: dict, h: float) -> tuple:
    """Volatility window W and minimum of known returns, in seconds, for horizon h."""
    window = max(targets["sigma_window_min_s"], targets["sigma_window_per_h"] * h)
    known = max(targets["sigma_known_min_s"], targets["sigma_known_per_h"] * h)
    return window, known


def _check_split(split: dict) -> None:
    # no day in two parts, and train < validation < test
    days = [d for part in ("train", "validation", "test") for d in split[part]]
    if len(set(days)) != len(days):
        raise ValueError("a day appears in more than one part of the split")
    if days != sorted(days):
        raise ValueError("the split must be chronological: train < validation < test")


def _check_sampling(sampling: dict, horizons: list) -> None:
    # horizons distinct, increasing and not shorter than the grid step
    dt.time.fromisoformat(sampling["start"])  # raises if not HH:MM
    if sampling["dt_s"] <= 0:
        raise ValueError("dt_s must be positive")
    if len(set(horizons)) != len(horizons) or list(horizons) != sorted(horizons):
        raise ValueError(f"horizons must be distinct and increasing: {horizons}")
    if horizons[0] < sampling["dt_s"]:
        raise ValueError(f"the shortest horizon ({horizons[0]} s) is below dt_s")


def _check_features(features: dict) -> None:
    # both sets non-empty without repeats, core inside full, small < large notional
    for name in ("core", "full"):
        if not features[name] or len(set(features[name])) != len(features[name]):
            raise ValueError(f"features.{name} must be a non-empty list without repeats")
    if not set(features["core"]) <= set(features["full"]):
        raise ValueError("every core feature must also be in the full set")
    if not 0 < features["small_notional_usd"] < features["large_notional_usd"]:
        raise ValueError("features: need 0 < small_notional_usd < large_notional_usd")


def _check_targets(targets: dict) -> None:
    # everything positive, and the minimum of known returns fits in the window
    for key in ("k", "sigma_window_min_s", "sigma_window_per_h", "sigma_known_min_s", "sigma_known_per_h",
                "seasonal_bucket_min"):
        if targets[key] <= 0:
            raise ValueError(f"targets.{key} must be positive")
    if (targets["sigma_known_min_s"] > targets["sigma_window_min_s"]
            or targets["sigma_known_per_h"] > targets["sigma_window_per_h"]):
        raise ValueError("the minimum of known returns exceeds the volatility window")
