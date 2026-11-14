"""Numeric helpers, scoring metrics, de-vigging, logging."""

from __future__ import annotations

import logging
import sys
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config import CLASS_HOME, CLASS_DRAW, CLASS_AWAY

LOGGER = logging.getLogger("ov2")


def configure_logging(level: int = logging.INFO) -> None:
    if LOGGER.handlers:
        return
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
    LOGGER.addHandler(h)
    LOGGER.setLevel(level)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def multiclass_logloss(y: np.ndarray, proba: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(proba, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def multiclass_brier(y: np.ndarray, proba: np.ndarray) -> float:
    oh = np.zeros_like(proba)
    oh[np.arange(len(y)), y] = 1.0
    return float(((proba - oh) ** 2).sum(axis=1).mean())


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# De-vigging
# --------------------------------------------------------------------------- #

def devig_proportional(odds: np.ndarray) -> np.ndarray:
    """Normalise 1/odds to one. Overstates the favourite."""
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = 1.0 / odds
    return raw / raw.sum(axis=1, keepdims=True)


def devig_shin(odds: np.ndarray, iters: int = 40) -> np.ndarray:
    """
    Shin (1992). Solves for the insider-trading proportion z such that the
    recovered probabilities sum to one. Vectorised bisection.

    Better behaved than proportional on longshots, which is where the draw and
    the away dog live -- exactly the prices you would bet.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        pi = 1.0 / odds
    booksum = pi.sum(axis=1, keepdims=True)
    lo = np.zeros((odds.shape[0], 1))
    hi = np.full((odds.shape[0], 1), 0.4)

    def _p(z: np.ndarray) -> np.ndarray:
        inner = z ** 2 + 4.0 * (1.0 - z) * (pi ** 2) / booksum
        return (np.sqrt(np.maximum(inner, 0.0)) - z) / (2.0 * (1.0 - z))

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = _p(mid).sum(axis=1, keepdims=True)
        hi = np.where(s > 1.0, mid, hi)
        lo = np.where(s > 1.0, lo, mid)

    out = _p(0.5 * (lo + hi))
    tot = out.sum(axis=1, keepdims=True)
    return np.divide(out, tot, out=np.full_like(out, np.nan), where=tot > 0)


# --------------------------------------------------------------------------- #
# Bankroll growth -- the objective that actually corresponds to money
# --------------------------------------------------------------------------- #

def expected_log_growth(
    y: np.ndarray,
    proba: np.ndarray,
    odds: np.ndarray,
    min_edge: float = 0.04,
    kelly_fraction: float = 0.20,
    max_stake: float = 0.02,
) -> Tuple[float, int]:
    """
    Realised mean log bankroll growth from flat-sequence fractional Kelly.

    This is the number that maps to money. Logloss does not: you can cut
    logloss by sharpening probabilities on 1.15 favourites you would never
    back, and lose on every price you actually take.

    Returns (mean log growth per fixture, number of qualifying bets).
    """
    ok = np.isfinite(odds).all(axis=1) & (odds > 1.0).all(axis=1)
    if not ok.any():
        return 0.0, 0

    ev = proba * odds - 1.0
    ev = np.where(np.isfinite(ev), ev, -np.inf)
    pick = ev.argmax(axis=1)
    rows = np.arange(len(y))

    edge = ev[rows, pick]
    o = odds[rows, pick]
    p = proba[rows, pick]

    b = o - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        kelly = (p * b - (1.0 - p)) / b
    stake = np.clip(kelly, 0.0, None) * kelly_fraction
    stake = np.minimum(stake, max_stake)
    stake = np.where(ok & (edge >= min_edge), stake, 0.0)

    won = (y == pick)
    ret = np.where(won, stake * b, -stake)
    growth = np.log1p(np.clip(ret, -0.999999, None))
    return float(growth.mean()), int((stake > 0).sum())


def sample_weights(
    mode: str,
    market_prob: Optional[np.ndarray],
    odds: Optional[np.ndarray],
    bettable: Tuple[float, float] = (1.5, 8.0),
) -> Optional[np.ndarray]:
    """
    Training weights that push gradient toward fixtures where money is made.

    'longshot' : w = 1 / max(market prob). A 1.10 chalk game gets w~1.1; a
                 wide-open three-way gets w~2.7. Uncertain games dominate.
    'bettable' : hard band on the best available price.
    """
    if mode == "none" or market_prob is None:
        return None
    if mode == "longshot":
        m = np.nanmax(market_prob, axis=1)
        w = 1.0 / np.clip(m, 0.15, 1.0)
        return np.nan_to_num(w, nan=1.0).astype(np.float64)
    if mode == "bettable":
        if odds is None:
            return None
        lo, hi = bettable
        best = np.nanmax(np.where(np.isfinite(odds), odds, np.nan), axis=1)
        inside = (best >= lo) & (best <= hi)
        return np.where(np.nan_to_num(inside, nan=False), 1.0, 0.1).astype(np.float64)
    raise ValueError(f"unknown sample_weight_mode: {mode}")


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #

def result_from_goals(gh: np.ndarray, ga: np.ndarray) -> np.ndarray:
    y = np.full(len(gh), CLASS_DRAW, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        y[gh > ga] = CLASS_HOME
        y[gh < ga] = CLASS_AWAY
    return y


def bootstrap_ci(values: np.ndarray, iters: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap CI on the mean. Use it on ROI before believing ROI."""
    if len(values) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(iters, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_float_dtype(s):
            out[c] = s.astype(np.float32)
        elif pd.api.types.is_integer_dtype(s):
            out[c] = pd.to_numeric(s, downcast="integer")
    return out
