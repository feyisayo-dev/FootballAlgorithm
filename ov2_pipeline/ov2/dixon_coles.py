"""
Dixon-Coles score model.

Why this exists
---------------
A 3-class classifier throws away the ordinal and count structure of football.
"Home win" collapses 1-0 and 5-0; the draw is treated as an unstructured middle
category rather than what it is -- the mass on the diagonal of a score matrix.
Modelling goals and integrating to 1X2 keeps that structure, and it is where
draw mispricing becomes visible.

Model
-----
For a match between home i and away j:

    log(lambda) = alpha_i - beta_j + gamma      (home goals)
    log(mu)     = alpha_j - beta_i              (away goals)

with sum(alpha) = 0 for identifiability. Low-score dependence is corrected by
the Dixon-Coles tau:

    tau(0,0) = 1 - lambda*mu*rho
    tau(0,1) = 1 + lambda*rho
    tau(1,0) = 1 + mu*rho
    tau(1,1) = 1 - rho
    otherwise 1

Observations are weighted by exponential time decay with a configurable
half-life, so recent form dominates without a hard window cutoff.

Leakage contract
----------------
`DixonColesModel.fit` is only ever called on matches strictly before the
prediction date. `WalkForwardValidator` refits it per fold. Nothing here sees
the match it is predicting.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from .config import CLASS_HOME, CLASS_DRAW, CLASS_AWAY
from .utils import LOGGER


def _tau(gh: np.ndarray, ga: np.ndarray, lam: np.ndarray, mu: np.ndarray,
         rho: float) -> np.ndarray:
    """Dixon-Coles low-score correction factor."""
    out = np.ones_like(lam, dtype=np.float64)
    m00 = (gh == 0) & (ga == 0)
    m01 = (gh == 0) & (ga == 1)
    m10 = (gh == 1) & (ga == 0)
    m11 = (gh == 1) & (ga == 1)
    out[m00] = 1.0 - lam[m00] * mu[m00] * rho
    out[m01] = 1.0 + lam[m01] * rho
    out[m10] = 1.0 + mu[m10] * rho
    out[m11] = 1.0 - rho
    return np.clip(out, 1e-10, None)


class DixonColesModel:
    """
    Per-league Dixon-Coles fit.

    Fit one instance per league. Cross-league attack ratings are meaningless
    without a promotion/relegation ladder, and pooling them is a common and
    expensive mistake.
    """

    def __init__(self, half_life_days: float = 180.0, max_goals: int = 10,
                 maxiter: int = 200) -> None:
        self.half_life = half_life_days
        self.max_goals = max_goals
        self.maxiter = maxiter
        self.teams_: np.ndarray = np.array([])
        self.index_: Dict[int, int] = {}
        self.attack_: np.ndarray = np.array([])
        self.defence_: np.ndarray = np.array([])
        self.home_adv_: float = 0.25
        self.rho_: float = 0.0
        self.fitted_: bool = False

    # -- fitting ------------------------------------------------------------ #

    def _weights(self, dates: pd.Series, ref: pd.Timestamp) -> np.ndarray:
        age_days = (ref - dates).dt.total_seconds().to_numpy() / 86400.0
        age_days = np.clip(age_days, 0.0, None)
        return np.exp(-np.log(2.0) * age_days / self.half_life)

    def fit(self, matches: pd.DataFrame, ref_date: Optional[pd.Timestamp] = None) -> "DixonColesModel":
        """
        matches: home_team_id, away_team_id, goals_home, goals_away, date_utc.
        All rows must predate the fixtures you intend to score.
        """
        df = matches.dropna(subset=["goals_home", "goals_away"]).copy()
        if len(df) < 50:
            return self

        teams = np.unique(np.concatenate([df["home_team_id"].to_numpy(),
                                          df["away_team_id"].to_numpy()]))
        self.teams_ = teams
        self.index_ = {int(t): i for i, t in enumerate(teams)}
        n = len(teams)

        hi = df["home_team_id"].map(self.index_).to_numpy()
        ai = df["away_team_id"].map(self.index_).to_numpy()
        gh = df["goals_home"].to_numpy(dtype=np.int64)
        ga = df["goals_away"].to_numpy(dtype=np.int64)

        ref = ref_date if ref_date is not None else df["date_utc"].max()
        w = self._weights(df["date_utc"], ref)

        # params: attack[0..n-2] (last is -sum), defence[0..n-1], home_adv, rho
        x0 = np.concatenate([np.zeros(n - 1), np.zeros(n), [0.25], [0.0]])

        def unpack(x: np.ndarray):
            a_free = x[: n - 1]
            attack = np.concatenate([a_free, [-a_free.sum()]])
            defence = x[n - 1: 2 * n - 1]
            return attack, defence, x[-2], x[-1]

        def nll(x: np.ndarray) -> float:
            attack, defence, hadv, rho = unpack(x)
            lam = np.exp(np.clip(attack[hi] - defence[ai] + hadv, -6, 4))
            mu = np.exp(np.clip(attack[ai] - defence[hi], -6, 4))
            ll = (poisson.logpmf(gh, lam) + poisson.logpmf(ga, mu)
                  + np.log(_tau(gh, ga, lam, mu, rho)))
            return float(-(w * ll).sum())

        bounds = ([(-3, 3)] * (n - 1) + [(-3, 3)] * n + [(-1, 1.5)] + [(-0.25, 0.25)])
        res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": self.maxiter, "maxfun": self.maxiter * 20})

        self.attack_, self.defence_, self.home_adv_, self.rho_ = unpack(res.x)
        self.fitted_ = bool(res.success or res.nit > 5)
        return self

    # -- prediction --------------------------------------------------------- #

    def rates(self, home_ids: np.ndarray, away_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Expected goals for each side. NaN where a team is unseen in training."""
        n = len(home_ids)
        lam = np.full(n, np.nan)
        mu = np.full(n, np.nan)
        if not self.fitted_:
            return lam, mu
        hi = np.array([self.index_.get(int(t), -1) for t in home_ids])
        ai = np.array([self.index_.get(int(t), -1) for t in away_ids])
        ok = (hi >= 0) & (ai >= 0)
        if not ok.any():
            return lam, mu
        lam[ok] = np.exp(self.attack_[hi[ok]] - self.defence_[ai[ok]] + self.home_adv_)
        mu[ok] = np.exp(self.attack_[ai[ok]] - self.defence_[hi[ok]])
        return lam, mu

    def predict_proba(self, home_ids: np.ndarray, away_ids: np.ndarray) -> np.ndarray:
        """Integrate the corrected score matrix into 1X2 probabilities."""
        lam, mu = self.rates(home_ids, away_ids)
        n = len(home_ids)
        out = np.full((n, 3), np.nan)
        ok = np.isfinite(lam) & np.isfinite(mu)
        if not ok.any():
            return out

        k = np.arange(self.max_goals + 1)
        lam_ok, mu_ok = lam[ok], mu[ok]
        # (rows, goals) Poisson pmfs -> outer product per row = score matrix
        ph = poisson.pmf(k[None, :], lam_ok[:, None])
        pa = poisson.pmf(k[None, :], mu_ok[:, None])
        mat = ph[:, :, None] * pa[:, None, :]

        # Dixon-Coles correction on the four low-score cells.
        if abs(self.rho_) > 1e-9:
            mat[:, 0, 0] *= 1.0 - lam_ok * mu_ok * self.rho_
            mat[:, 0, 1] *= 1.0 + lam_ok * self.rho_
            mat[:, 1, 0] *= 1.0 + mu_ok * self.rho_
            mat[:, 1, 1] *= 1.0 - self.rho_
            mat = np.clip(mat, 0.0, None)

        mat /= mat.sum(axis=(1, 2), keepdims=True)
        iu = np.triu_indices(self.max_goals + 1, k=1)   # home < away -> away win
        il = np.tril_indices(self.max_goals + 1, k=-1)  # home > away -> home win
        res = np.empty((ok.sum(), 3))
        res[:, CLASS_HOME] = mat[:, il[0], il[1]].sum(axis=1)
        res[:, CLASS_DRAW] = np.trace(mat, axis1=1, axis2=2)
        res[:, CLASS_AWAY] = mat[:, iu[0], iu[1]].sum(axis=1)
        out[ok] = res / res.sum(axis=1, keepdims=True)
        return out


class DixonColesFeatureBuilder:
    """
    Fits one DixonColesModel per league on the training slice and emits
    score-model features for the scoring slice.

    Output columns:
        dc_lambda, dc_mu       expected goals home / away
        dc_supremacy           lambda - mu
        dc_total               lambda + mu
        dc_prob_H/D/A          integrated 1X2 from the score matrix
        dc_available           1 where the league model produced a prediction
    """

    FEATURES = ["dc_lambda", "dc_mu", "dc_supremacy", "dc_total",
                "dc_prob_H", "dc_prob_D", "dc_prob_A", "dc_available"]

    def __init__(self, half_life_days: float = 180.0, min_matches: int = 300,
                 max_goals: int = 10, maxiter: int = 200) -> None:
        self.half_life = half_life_days
        self.min_matches = min_matches
        self.max_goals = max_goals
        self.maxiter = maxiter
        self.models_: Dict[int, DixonColesModel] = {}

    def fit(self, train: pd.DataFrame) -> "DixonColesFeatureBuilder":
        self.models_ = {}
        played = train[train["y"] >= 0]
        for league_id, grp in played.groupby("league_id", observed=True):
            if len(grp) < self.min_matches:
                continue
            m = DixonColesModel(self.half_life, self.max_goals, self.maxiter)
            cols = grp[["home_team_id", "away_team_id", "pm_goals_home",
                        "pm_goals_away", "date_utc"]].rename(
                columns={"pm_goals_home": "goals_home", "pm_goals_away": "goals_away"})
            m.fit(cols, ref_date=grp["date_utc"].max())
            if m.fitted_:
                self.models_[int(league_id)] = m
        LOGGER.info("dixon-coles: fitted %d league models", len(self.models_))
        return self

    def transform(self, score: pd.DataFrame) -> pd.DataFrame:
        n = len(score)
        out = pd.DataFrame(
            {c: np.full(n, np.nan, dtype=np.float32) for c in self.FEATURES},
            index=score.index,
        )
        out["dc_available"] = np.float32(0.0)

        for league_id, grp in score.groupby("league_id", observed=True):
            model = self.models_.get(int(league_id))
            if model is None:
                continue
            h = grp["home_team_id"].to_numpy()
            a = grp["away_team_id"].to_numpy()
            lam, mu = model.rates(h, a)
            proba = model.predict_proba(h, a)
            out.loc[grp.index, "dc_lambda"] = lam.astype(np.float32)
            out.loc[grp.index, "dc_mu"] = mu.astype(np.float32)
            out.loc[grp.index, "dc_supremacy"] = (lam - mu).astype(np.float32)
            out.loc[grp.index, "dc_total"] = (lam + mu).astype(np.float32)
            out.loc[grp.index, "dc_prob_H"] = proba[:, CLASS_HOME].astype(np.float32)
            out.loc[grp.index, "dc_prob_D"] = proba[:, CLASS_DRAW].astype(np.float32)
            out.loc[grp.index, "dc_prob_A"] = proba[:, CLASS_AWAY].astype(np.float32)
            out.loc[grp.index, "dc_available"] = np.isfinite(lam).astype(np.float32)
        return out
