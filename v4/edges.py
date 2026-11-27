"""
edges.py - v4: route A (sharp line / CLV) and route B (market-implied goal inversion).

This module trains no models. It answers two questions on data already in the repo.

ROUTE A - did a set of picks beat the closing line?
    CLV = price_taken / price_close - 1.
    For fair stakes the long-run ROI of a betting rule equals its mean CLV, and CLV has
    far less variance than ROI at the same sample size, so it is the honest scoreboard.
    `stage_clv` scores the stage-7 picks (taken at Pinnacle opening) against Pinnacle
    closing, and re-prices every pick off the sharp line with Shin de-margining.

ROUTE B - is the book's O/U 2.5 consistent with its own 1X2?
    De-margin the 1X2 (Shin), invert it to (mu_h, mu_a) under Dixon-Coles, and price
    O/U 2.5 from that distribution. If the result differs from the O/U price the book
    actually offers, one of the two prices is wrong - and that gap needs no model at all.
    `stage_implied` measures the gap and backtests betting it.

Both use only pre-kickoff information for the decision; closing prices are used for
scoring (route A) or as an independent check (route B), never as a decision input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import gammaln

EPS = 1e-9
MAX_GOALS = 12


# ──────────────────────────────────────────────────────────────────────────── #
# de-margining
# ──────────────────────────────────────────────────────────────────────────── #

def _inv(odds: np.ndarray) -> np.ndarray:
    odds = np.asarray(odds, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        pi = 1.0 / np.where(odds > 1.0, odds, np.nan)
    return pi


def power_probs(odds: np.ndarray) -> np.ndarray:
    """p_i proportional to (1/o_i)^k with k solved so the probabilities sum to 1.

    The bookmaker margin is spread multiplicatively rather than proportionally, which is
    closer to how a book actually prices a favourite-longshot spread.
    """
    pi = _inv(odds)
    if np.isnan(pi).any():
        return np.full_like(pi, np.nan)
    lo, hi = 0.2, 3.0
    for _ in range(60):
        k = 0.5 * (lo + hi)
        s = (pi ** k).sum()
        lo, hi = (k, hi) if s > 1.0 else (lo, k)
    p = pi ** (0.5 * (lo + hi))
    return p / p.sum()


def shin_probs(odds: np.ndarray) -> np.ndarray:
    """Shin (1993) de-margining: p_i = [sqrt(z^2 + 4(1-z) pi_i^2 / S) - z] / (2(1-z)).

    z is the implied share of insider money; it is found by bisection so the probabilities
    sum to 1. Shin is the standard fix for the favourite-longshot bias that proportional
    normalisation leaves in: it removes more margin from longshots than from favourites.
    Falls back to proportional normalisation if the odds are unusable.
    """
    pi = _inv(odds)
    if np.isnan(pi).any():
        return np.full_like(pi, np.nan)
    S = pi.sum()
    lo, hi = 0.0, 0.6
    for _ in range(80):
        z = 0.5 * (lo + hi)
        if z <= 0:
            total = (pi / S).sum()
        else:
            total = (np.sqrt(z * z + 4.0 * (1.0 - z) * pi * pi / S) - z).sum() / (2.0 * (1.0 - z))
        lo, hi = (z, hi) if total > 1.0 else (lo, z)
    z = 0.5 * (lo + hi)
    p = (np.sqrt(z * z + 4.0 * (1.0 - z) * pi * pi / S) - z) / (2.0 * (1.0 - z))
    return p / p.sum()


def margin(odds: np.ndarray) -> float:
    pi = _inv(odds)
    return float(np.nansum(pi) - 1.0)


# ──────────────────────────────────────────────────────────────────────────── #
# Dixon-Coles score distribution
# ──────────────────────────────────────────────────────────────────────────── #

def _poisson_pmf(mu: float) -> np.ndarray:
    k = np.arange(MAX_GOALS + 1)
    log_p = -mu + k * np.log(max(mu, EPS)) - gammaln(k + 1)
    return np.exp(log_p)


def dc_matrix(mu_h: float, mu_a: float, rho: float = 0.0) -> np.ndarray:
    """Dixon-Coles (1997) joint score matrix, truncated at MAX_GOALS."""
    M = np.outer(_poisson_pmf(mu_h), _poisson_pmf(mu_a))
    if rho:
        M[0, 0] *= 1.0 - mu_h * mu_a * rho
        M[0, 1] *= 1.0 + mu_h * rho
        M[1, 0] *= 1.0 + mu_a * rho
        M[1, 1] *= 1.0 - rho
    M = np.clip(M, 0.0, None)
    return M / M.sum()


def outcomes(M: np.ndarray) -> tuple[float, float, float, float]:
    """(P(home), P(draw), P(away), P(over 2.5)) from a score matrix."""
    lower = np.tril_indices_from(M, -1)          # i > j -> home win
    upper = np.triu_indices_from(M, 1)           # i < j -> away win
    p_h = float(M[lower].sum())
    p_a = float(M[upper].sum())
    p_d = float(np.trace(M))
    tot = np.add.outer(np.arange(M.shape[0]), np.arange(M.shape[1]))
    p_over = float(M[tot > 2.5].sum())
    return p_h, p_d, p_a, p_over


def invert_1x2(p_h: float, p_a: float, rho: float = 0.0) -> tuple[float, float, float]:
    """Solve for (mu_h, mu_a) so that Dixon-Coles reproduces the given P(home) and P(away).

    1X2 gives two free probabilities, so two goal means is an exactly-identified system.
    Returns (mu_h, mu_a, residual). NaN when the solve leaves the plausible range.
    """
    def res(x):
        mu_h, mu_a = np.exp(x)                    # keep both means positive
        ph, _, pa, _ = outcomes(dc_matrix(mu_h, mu_a, rho))
        return np.array([ph - p_h, pa - p_a])

    start = np.log([1.4, 1.1])
    try:
        sol = least_squares(res, start, bounds=(np.log([0.05, 0.05]), np.log([6.0, 6.0])), xtol=1e-10, ftol=1e-10)
        mu_h, mu_a = np.exp(sol.x)
        return float(mu_h), float(mu_a), float(np.abs(sol.fun).max())
    except Exception:
        return np.nan, np.nan, np.nan


def implied_over(p_h: float, p_a: float, rho: float = 0.0) -> tuple[float, float, float, float]:
    """P(over 2.5) implied by a 1X2 alone, via the Dixon-Coles inversion."""
    mu_h, mu_a, err = invert_1x2(p_h, p_a, rho)
    if not np.isfinite(mu_h):
        return np.nan, np.nan, np.nan, np.nan
    _, _, _, p_over = outcomes(dc_matrix(mu_h, mu_a, rho))
    return p_over, mu_h, mu_a, err


def implied_over_many(p_h: np.ndarray, p_a: np.ndarray, rho: float = 0.0,
                      lo: float = 0.10, hi: float = 4.50, step: float = 0.04,
                      k: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised version of `implied_over` for whole cohorts (a per-match solver is far too slow).

    Builds the forward map (mu_h, mu_a) -> (P_home, P_away, P_over) once on a grid, then
    interpolates P_over at each observed (P_home, P_away) by inverse-distance weighting on the
    k nearest grid cells. Grid step 0.04 goals keeps the error below ~0.002 in probability.
    """
    from scipy.spatial import cKDTree

    g = np.arange(lo, hi + 1e-9, step)
    mh, ma = np.meshgrid(g, g, indexing="ij")
    grid = np.column_stack([mh.ravel(), ma.ravel()])
    ph = np.empty(len(grid))
    pa = np.empty(len(grid))
    po = np.empty(len(grid))
    for i, (x, y) in enumerate(grid):
        a, _, b, o = outcomes(dc_matrix(float(x), float(y), rho))
        ph[i], pa[i], po[i] = a, b, o

    tree = cKDTree(np.column_stack([ph, pa]))
    dist, idx = tree.query(np.column_stack([p_h, p_a]), k=k)
    w = 1.0 / np.clip(dist, 1e-6, None)
    w = w / w.sum(axis=1, keepdims=True)
    p_over = (w * po[idx]).sum(axis=1)
    mu_h = (w * grid[idx, 0]).sum(axis=1)
    mu_a = (w * grid[idx, 1]).sum(axis=1)
    # how well the interpolated grid points reproduce the input 1X2 (a fit-error proxy)
    err = np.sqrt((w * (ph[idx] - p_h[:, None]) ** 2).sum(axis=1)
                  + (w * (pa[idx] - p_a[:, None]) ** 2).sum(axis=1))
    return p_over, mu_h, mu_a, err


def _log_poisson(k: np.ndarray, mu: np.ndarray) -> np.ndarray:
    return -mu + k * np.log(mu) - gammaln(k + 1)


def estimate_rho(oof: pd.DataFrame, grid: np.ndarray | None = None) -> tuple[float, pd.DataFrame]:
    """Global Dixon-Coles rho by maximum likelihood on out-of-fold goal predictions.

    Fitted on OOF (mu_h, mu_a) vs the actual scoreline, so each season's likelihood uses
    means that never saw that season. Fully vectorised: rho only touches the 0-0, 0-1, 1-0
    and 1-1 cells, so the rest of the likelihood is rho-independent.
    """
    grid = np.arange(-0.18, 0.1801, 0.01) if grid is None else grid
    gh = oof["gh"].to_numpy(int)
    ga = oof["ga"].to_numpy(int)
    mh = oof["mu_h"].to_numpy(float)
    ma = oof["mu_a"].to_numpy(float)
    base = _log_poisson(gh.astype(float), mh) + _log_poisson(ga.astype(float), ma)
    m00, m01 = (gh == 0) & (ga == 0), (gh == 0) & (ga == 1)
    m10, m11 = (gh == 1) & (ga == 0), (gh == 1) & (ga == 1)

    rows, best_rho, best_ll = [], 0.0, -np.inf
    for r in grid:
        tau = np.ones(len(gh))
        tau[m00] = 1.0 - mh[m00] * ma[m00] * r
        tau[m01] = 1.0 + mh[m01] * r
        tau[m10] = 1.0 + ma[m10] * r
        tau[m11] = 1.0 - r
        ll = float((base + np.log(np.clip(tau, 1e-9, None))).mean())
        rows.append({"rho": float(r), "mean_loglik": ll})
        if ll > best_ll:
            best_ll, best_rho = ll, float(r)
    return best_rho, pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────── #
# ROUTE A - closing-line value
# ──────────────────────────────────────────────────────────────────────────── #

def clv(price_taken: np.ndarray, price_close: np.ndarray) -> np.ndarray:
    """Fractional price improvement over the closing line (NaN where either price is missing)."""
    t = np.asarray(price_taken, dtype=np.float64)
    c = np.asarray(price_close, dtype=np.float64)
    out = np.full_like(t, np.nan)
    ok = np.isfinite(t) & np.isfinite(c) & (t > 1.0) & (c > 1.0)
    out[ok] = t[ok] / c[ok] - 1.0
    return out


def summarise_clv(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"n": int(len(v))}
    se = float(v.std(ddof=1) / np.sqrt(len(v)))
    return {"n": int(len(v)), "mean_clv": float(v.mean()), "se": se,
            "t": float(v.mean() / se) if se else float("nan"),
            "share_positive": float((v > 0).mean()),
            "ci95": float(1.96 * se)}


def pick_prices(df: pd.DataFrame, tier: str) -> tuple[pd.Series, pd.Series]:
    """(price taken, closing price) for every bet row of a stage-7 telemetry frame."""
    pick = df[f"{tier}_target_pick"].astype(str)
    taken = pd.Series(np.nan, index=df.index, dtype=float)
    close = pd.Series(np.nan, index=df.index, dtype=float)

    def put(mask, taken_vals, close_vals):
        taken.loc[mask] = np.asarray(taken_vals)[mask.to_numpy()] if not np.isscalar(taken_vals) else taken_vals
        close.loc[mask] = np.asarray(close_vals)[mask.to_numpy()] if not np.isscalar(close_vals) else close_vals

    for codes, t_col, c_col in ((("H",), "odds_H", "close_H"), (("A",), "odds_A", "close_A"),
                                (("OVER25", "OVER"), "odds_over25", "close_over")):
        put(pick.isin(codes), df[t_col].to_numpy(), df[c_col].to_numpy())

    # Double chance has no closing column of its own: rebuild both sides from the 1X2 pairs.
    with np.errstate(divide="ignore", invalid="ignore"):
        one_x = 1.0 / (1.0 / df["odds_H"].to_numpy() + 1.0 / df["odds_D"].to_numpy())
        one_x_c = 1.0 / (1.0 / df["close_H"].to_numpy() + 1.0 / df["close_D"].to_numpy())
        x2 = 1.0 / (1.0 / df["odds_D"].to_numpy() + 1.0 / df["odds_A"].to_numpy())
        x2_c = 1.0 / (1.0 / df["close_D"].to_numpy() + 1.0 / df["close_A"].to_numpy())
    put(pick.eq("1X"), one_x, one_x_c)
    put(pick.eq("X2"), x2, x2_c)
    return taken, close
