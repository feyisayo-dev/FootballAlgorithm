"""
goalmodel.py - v5 probability maths. One place for everything that turns goal means into prices.

What changed from v4 and why (each item is a change to the probabilities, not to plumbing):

1. SCORE GRID: negative binomial marginals + Dixon-Coles low-score correction.
   Independent Poisson underprices 0-0 / 1-1 and is too confident. NB adds overdispersion
   (variance mu + mu^2/r), Dixon-Coles re-weights the four low-score cells with one rho.

2. UNCERTAINTY IN xG. A goal mean from a team with 6 matches of history is not as reliable as one
   from a team with 200. We treat the mean as Gamma distributed with squared coefficient of
   variation  cv2 = c * u,  u = 1/(n_home+1) + 1/(n_away+1)  (n = time-decayed match count).
   Mixing a Poisson over a Gamma mean gives a negative binomial, so the effective size is
       r_eff = 1 / (1/r0 + cv2)
   Thin-data matches get wider, less extreme probabilities. c is fitted by maximum likelihood on
   out-of-fold scorelines; c = 0 means the data found no extra spread for thin-history teams.

3. MARKET BLEND + EDGE STANDARD ERROR. Model and market are combined in log space,
       p_blend  proportional to  p_model^w * p_market^(1-w),
   with w fitted on out-of-fold log loss. A pick must have an edge larger than z standard errors
   of that edge (delta method on the goal-mean uncertainty, plus a floor). Ranking by edge/SE
   instead of raw edge stops the selector from picking the model's biggest mistakes.

4. MARGIN REMOVAL: Shin's method (vectorised) instead of proportional normalisation. It takes more
   margin off longshots than favourites, which is how books actually load their margin.

5. RATINGS WITH SHRINKAGE. An online gamma-Poisson attack/defence model: each team's rating is
   (goals + k) / (expected goals + k), so a team with little data sits near its league average.
   Everything is time-decayed and computed strictly from earlier matches. Its goal means are
   averaged with the LightGBM means in log space (weights fitted out of fold).

6. ACCA MATHS. Each leg carries its own SE; the joint probability is discounted by the spread of
   the summed log-probabilities, where legs in the same league share a correlated model error.
   Kelly is scaled by t^2/(1+t^2) (t = edge / SE), which shrinks stakes on uncertain edges.

7. SCORING: ranked probability score next to log loss, against the opening AND closing lines.

Nothing in here reads files or trains LightGBM. Callers pass arrays in and get arrays back.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

K = 16                         # goals 0..15 per side on the grid (NB tail beyond that is < 1e-7)
_k = np.arange(K, dtype=np.float64)
_I, _J = np.indices((K, K))
_TOT = _I + _J
MASKS = {
    "H": _I > _J, "D": _I == _J, "A": _I < _J,
    "over15": _TOT > 1.5, "over25": _TOT > 2.5, "over35": _TOT > 3.5,
    "btts": (_I > 0) & (_J > 0), "home_cs": _J == 0, "away_cs": _I == 0,
}
EPS = 1e-12
R_MAX = 1e6                    # r above this is Poisson for every practical purpose

DEFAULT_PARAMS = {
    "version": 5,
    "r0_h": 60.0, "r0_a": 60.0,          # NB size (large = close to Poisson)
    "rho": -0.05,                        # Dixon-Coles
    "c_unc": 0.5,                        # thin-data uncertainty coefficient
    "ens": {"h": {"a": 0.0, "w": 1.0}, "a": {"a": 0.0, "w": 1.0}},   # log mu = a + w log mu_lgb + (1-w) log mu_rt
    "blend": {"1x2": 0.35, "ou": 0.35},  # weight on the MODEL in the log-space blend
    "se_floor": 0.015,                   # minimum SE of any probability (model error the delta method can't see)
    "ratings": {"half_life_days": 365.0, "prior_goals": 12.0, "league_prior_matches": 30.0},
    "fitted": False,
}


# ──────────────────────────────────────────────────────────────────────────── #
# params file
# ──────────────────────────────────────────────────────────────────────────── #

def load_params(path) -> dict:
    p = Path(path)
    if not p.exists():
        return json.loads(json.dumps(DEFAULT_PARAMS))
    d = json.loads(p.read_text())
    out = json.loads(json.dumps(DEFAULT_PARAMS))
    out.update(d)
    return out


def save_params(params: dict, path) -> None:
    Path(path).write_text(json.dumps(params, indent=2, default=float))


# ──────────────────────────────────────────────────────────────────────────── #
# 4. margin removal (vectorised)
# ──────────────────────────────────────────────────────────────────────────── #

def shin(odds) -> np.ndarray:
    """Shin (1993) probabilities for an (n, m) array of decimal odds; works for 1X2 (m=3) and O/U (m=2).
    Rows with any missing / <= 1.0 price come back as NaN."""
    o = np.atleast_2d(np.asarray(odds, dtype=np.float64))
    out = np.full(o.shape, np.nan)
    ok = np.isfinite(o).all(axis=1) & (o > 1.0).all(axis=1)
    if not ok.any():
        return out
    pi = 1.0 / o[ok]
    S = pi.sum(axis=1, keepdims=True)
    lo = np.zeros_like(S)
    hi = np.full_like(S, 0.6)

    def total(z):
        return (np.sqrt(z * z + 4.0 * (1.0 - z) * pi * pi / S) - z).sum(axis=1, keepdims=True) / (2.0 * (1.0 - z))

    for _ in range(60):
        z = 0.5 * (lo + hi)
        big = total(z) > 1.0
        lo, hi = np.where(big, z, lo), np.where(big, hi, z)
    z = 0.5 * (lo + hi)
    p = (np.sqrt(z * z + 4.0 * (1.0 - z) * pi * pi / S) - z) / (2.0 * (1.0 - z))
    out[ok] = p / p.sum(axis=1, keepdims=True)
    return out


def market_probs(df: pd.DataFrame, prefix: str = "odds") -> dict:
    """Shin probabilities from a frame. prefix='odds' -> opening (odds_H.., ou_over/ou_under),
    prefix='close' -> closing (close_H.., close_over/close_under)."""
    if prefix == "odds":
        x12, ou = ["odds_H", "odds_D", "odds_A"], ["ou_over", "ou_under"]
    else:
        x12, ou = ["close_H", "close_D", "close_A"], ["close_over", "close_under"]
    p = shin(df[x12].apply(pd.to_numeric, errors="coerce").to_numpy(float))
    q = shin(df[ou].apply(pd.to_numeric, errors="coerce").to_numpy(float))
    return {"H": p[:, 0], "D": p[:, 1], "A": p[:, 2], "over25": q[:, 0]}


# ──────────────────────────────────────────────────────────────────────────── #
# 1 + 2. score grid
# ──────────────────────────────────────────────────────────────────────────── #

def _nb_logpmf(mu: np.ndarray, r: np.ndarray, k: np.ndarray) -> np.ndarray:
    """log NB2 pmf, broadcasting mu/r (n,1) against k. r >= R_MAX is treated as Poisson."""
    mu = np.maximum(mu, 1e-6)
    r = np.minimum(np.maximum(r, 1e-3), R_MAX)
    return (gammaln(k + r) - gammaln(r) - gammaln(k + 1.0)
            + r * np.log1p(-mu / (r + mu)) + k * (np.log(mu) - np.log(r + mu)))


def u_thin(n_h, n_a) -> np.ndarray:
    """Data-thinness of a fixture: 1/(n_home+1) + 1/(n_away+1), n = time-decayed match counts."""
    return 1.0 / (np.asarray(n_h, float) + 1.0) + 1.0 / (np.asarray(n_a, float) + 1.0)


def effective_r(r0: float, c: float, u) -> np.ndarray:
    return 1.0 / (1.0 / max(r0, 1e-6) + max(c, 0.0) * np.asarray(u, float))


def _dc_tau(mu_h, mu_a, rho):
    return (np.maximum(1.0 - mu_h * mu_a * rho, 0.0), np.maximum(1.0 + mu_h * rho, 0.0),
            np.maximum(1.0 + mu_a * rho, 0.0), np.maximum(1.0 - rho, 0.0))


def grids(mu_h, mu_a, r_h, r_a, rho: float) -> np.ndarray:
    """(n, K, K) normalised joint score grids; rows = home goals."""
    mu_h, mu_a = np.atleast_1d(np.asarray(mu_h, float)), np.atleast_1d(np.asarray(mu_a, float))
    r_h = np.broadcast_to(np.asarray(r_h, float), mu_h.shape)
    r_a = np.broadcast_to(np.asarray(r_a, float), mu_a.shape)
    ph = np.exp(_nb_logpmf(mu_h[:, None], r_h[:, None], _k[None, :]))
    pa = np.exp(_nb_logpmf(mu_a[:, None], r_a[:, None], _k[None, :]))
    G = ph[:, :, None] * pa[:, None, :]
    if rho:
        t00, t01, t10, t11 = _dc_tau(mu_h, mu_a, rho)
        G[:, 0, 0] *= t00
        G[:, 0, 1] *= t01
        G[:, 1, 0] *= t10
        G[:, 1, 1] *= t11
    G /= G.sum(axis=(1, 2), keepdims=True)
    return G


def markets_from_grids(G: np.ndarray) -> dict:
    return {k: (G * m).sum(axis=(1, 2)) for k, m in MASKS.items()}


def market_probs_model(mu_h, mu_a, r_h, r_a, rho, chunk: int = 20000) -> dict:
    n = len(np.atleast_1d(mu_h))
    out = {k: np.empty(n) for k in MASKS}
    r_h = np.broadcast_to(np.asarray(r_h, float), (n,))
    r_a = np.broadcast_to(np.asarray(r_a, float), (n,))
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        m = markets_from_grids(grids(np.asarray(mu_h)[sl], np.asarray(mu_a)[sl], r_h[sl], r_a[sl], rho))
        for k in MASKS:
            out[k][sl] = m[k]
    return out


def scoreline_loglik(gh, ga, mu_h, mu_a, r_h, r_a, rho) -> np.ndarray:
    """Per-match log P(gh, ga) without building grids: NB marginals x DC tau / Z, where Z only
    involves the four low-score cells. Exact up to the (negligible) K-truncation of the grid."""
    gh, ga = np.asarray(gh, float), np.asarray(ga, float)
    mu_h, mu_a = np.maximum(np.asarray(mu_h, float), 1e-6), np.maximum(np.asarray(mu_a, float), 1e-6)
    r_h, r_a = np.asarray(r_h, float), np.asarray(r_a, float)
    ll = _nb_logpmf(mu_h, r_h, gh) + _nb_logpmf(mu_a, r_a, ga)
    if rho:
        t00, t01, t10, t11 = _dc_tau(mu_h, mu_a, rho)
        ph0, ph1 = np.exp(_nb_logpmf(mu_h, r_h, 0.0)), np.exp(_nb_logpmf(mu_h, r_h, 1.0))
        pa0, pa1 = np.exp(_nb_logpmf(mu_a, r_a, 0.0)), np.exp(_nb_logpmf(mu_a, r_a, 1.0))
        Z = 1.0 + (t00 - 1) * ph0 * pa0 + (t01 - 1) * ph0 * pa1 + (t10 - 1) * ph1 * pa0 + (t11 - 1) * ph1 * pa1
        tau = np.ones_like(gh)
        tau = np.where((gh == 0) & (ga == 0), t00, tau)
        tau = np.where((gh == 0) & (ga == 1), t01, tau)
        tau = np.where((gh == 1) & (ga == 0), t10, tau)
        tau = np.where((gh == 1) & (ga == 1), t11, tau)
        ll = ll + np.log(np.maximum(tau, EPS)) - np.log(Z)
    return ll


# ──────────────────────────────────────────────────────────────────────────── #
# 5. online shrinkage ratings (+ time-decayed match counts for item 2)
# ──────────────────────────────────────────────────────────────────────────── #

def online_ratings(df: pd.DataFrame, half_life_days: float = 365.0, prior_goals: float = 6.0,
                   league_prior_matches: float = 30.0) -> pd.DataFrame:
    """Leak-free gamma-Poisson attack/defence ratings.

    For each match (in date order) the PRE-match state gives
        mu_h = base_home[league] * att_home * def_away,   mu_a = base_away[league] * att_away * def_home
        att  = (goals scored   + k) / (expected scored   + k)
        def_ = (goals conceded + k) / (expected conceded + k)
    with every sum exponentially decayed (half-life `half_life_days`), and k = prior_goals pulling a
    team with little data toward 1.0 (its league average). League base rates are decayed means with
    a prior of `league_prior_matches` matches at 1.45 / 1.15 goals. Played matches update the state
    AFTER their row is recorded; unplayed (live) rows only read it.

    Returns match_id, rt_mu_h, rt_mu_a, n_eff_h, n_eff_a, lg_base_h, lg_base_a.
    A team that changes division keeps half its evidence (a promoted team's old rating is less relevant).
    """
    need = ["match_id", "date", "div", "home_id", "away_id", "gh", "ga", "played"]
    d = df[need].sort_values(["date", "match_id"], kind="mergesort")
    mid = d["match_id"].to_numpy()
    t = (pd.to_datetime(d["date"]).astype("int64") // 86_400_000_000_000).to_numpy().astype(np.float64)  # days
    div = d["div"].astype(str).to_numpy()
    hid, aid = d["home_id"].to_numpy(), d["away_id"].to_numpy()
    gh, ga = d["gh"].to_numpy(float), d["ga"].to_numpy(float)
    played = d["played"].astype(bool).to_numpy() & np.isfinite(gh) & np.isfinite(ga)

    lam = np.log(2.0) / max(half_life_days, 1.0)
    k = float(prior_goals)
    m0 = float(league_prior_matches)
    team: dict = {}   # id -> [gf, xgf, gc, xgc, n, last_t, div]
    league: dict = {} # div -> [sum_h, sum_a, n, last_t]

    n = len(d)
    out = np.empty((n, 6))
    for i in range(n):
        ti, dv = t[i], div[i]
        if not played[i]:
            # a fixture (live / prediction) only READS state: use the home team's own league if the
            # row's division is unknown to us, and never trigger the division-change discount
            own = team.get(hid[i])
            if dv not in league and own is not None:
                dv = own[6]
        L = league.get(dv)
        if L is None:
            L = league[dv] = [1.45 * 0.0, 1.15 * 0.0, 0.0, ti]
        f = np.exp(-lam * (ti - L[3]))
        L[0] *= f; L[1] *= f; L[2] *= f; L[3] = ti
        base_h = (L[0] + 1.45 * m0) / (L[2] + m0)
        base_a = (L[1] + 1.15 * m0) / (L[2] + m0)

        st = []
        for tid in (hid[i], aid[i]):
            s = team.get(tid)
            if s is None:
                s = team[tid] = [0.0, 0.0, 0.0, 0.0, 0.0, ti, dv]
            f = np.exp(-lam * (ti - s[5]))
            s[0] *= f; s[1] *= f; s[2] *= f; s[3] *= f; s[4] *= f; s[5] = ti
            if played[i] and s[6] != dv:         # changed division: keep half the evidence
                for j in range(5):
                    s[j] *= 0.5
                s[6] = dv
            st.append(s)
        sh, sa = st
        att_h, def_h = (sh[0] + k) / (sh[1] + k), (sh[2] + k) / (sh[3] + k)
        att_a, def_a = (sa[0] + k) / (sa[1] + k), (sa[2] + k) / (sa[3] + k)
        mu_h, mu_a = base_h * att_h * def_a, base_a * att_a * def_h
        out[i] = (mu_h, mu_a, sh[4], sa[4], base_h, base_a)

        if played[i]:
            sh[0] += gh[i]; sh[1] += base_h * def_a; sh[2] += ga[i]; sh[3] += base_a * att_a; sh[4] += 1.0
            sa[0] += ga[i]; sa[1] += base_a * def_h; sa[2] += gh[i]; sa[3] += base_h * att_h; sa[4] += 1.0
            L[0] += gh[i]; L[1] += ga[i]; L[2] += 1.0

    res = pd.DataFrame(out, columns=["rt_mu_h", "rt_mu_a", "n_eff_h", "n_eff_a", "lg_base_h", "lg_base_a"])
    res.insert(0, "match_id", mid)
    return res


# ──────────────────────────────────────────────────────────────────────────── #
# fitting (ONLY ever called with out-of-fold rows)
# ──────────────────────────────────────────────────────────────────────────── #

def _pois_nll(y, mu):
    mu = np.maximum(mu, 1e-6)
    return float(np.mean(mu - y * np.log(mu) + gammaln(y + 1.0)))


def fit_ensemble(y, mu_lgb, mu_rt) -> dict:
    """log mu = a + w log mu_lgb + (1-w) log mu_rt, w in [0, 1], by Poisson likelihood."""
    y = np.asarray(y, float)
    l1, l2 = np.log(np.maximum(mu_lgb, 1e-6)), np.log(np.maximum(mu_rt, 1e-6))

    def nll(x):
        return _pois_nll(y, np.exp(x[0] + x[1] * l1 + (1 - x[1]) * l2))

    r = minimize(nll, x0=[0.0, 0.7], method="L-BFGS-B", bounds=[(-0.5, 0.5), (0.0, 1.0)])
    return {"a": float(r.x[0]), "w": float(r.x[1]),
            "nll": float(r.fun), "nll_lgb": _pois_nll(y, mu_lgb), "nll_rt": _pois_nll(y, mu_rt)}


def ensemble_mu(mu_lgb, mu_rt, e: dict) -> np.ndarray:
    l1, l2 = np.log(np.maximum(mu_lgb, 1e-6)), np.log(np.maximum(mu_rt, 1e-6))
    return np.exp(e["a"] + e["w"] * l1 + (1 - e["w"]) * l2)


def fit_score_distribution(gh, ga, mu_h, mu_a, u) -> dict:
    """ML fit of (r0_h, r0_a, rho, c_unc) on scorelines. Also returns the scoreline log-likelihood of
    the nested models so the gain from each piece is visible."""
    gh, ga = np.asarray(gh, float), np.asarray(ga, float)
    mu_h, mu_a, u = np.asarray(mu_h, float), np.asarray(mu_a, float), np.asarray(u, float)

    def ll(r0h, r0a, rho, c):
        return float(np.mean(scoreline_loglik(gh, ga, mu_h, mu_a, effective_r(r0h, c, u),
                                              effective_r(r0a, c, u), rho)))

    def nll(x):
        return -ll(np.exp(x[0]), np.exp(x[1]), x[2], x[3])

    x0 = [np.log(50.0), np.log(50.0), -0.05, 0.1]
    bounds = [(np.log(1.0), np.log(R_MAX)), (np.log(1.0), np.log(R_MAX)), (-0.25, 0.25), (0.0, 20.0)]
    r = minimize(nll, x0=x0, method="L-BFGS-B", bounds=bounds)
    r0h, r0a, rho, c = float(np.exp(r.x[0])), float(np.exp(r.x[1])), float(r.x[2]), float(r.x[3])

    # nested comparisons (mean scoreline log-likelihood, higher = better)
    poisson = ll(R_MAX, R_MAX, 0.0, 0.0)
    rd = minimize(lambda x: -ll(R_MAX, R_MAX, x[0], 0.0), x0=[-0.05], bounds=[(-0.25, 0.25)], method="L-BFGS-B")
    return {"r0_h": r0h, "r0_a": r0a, "rho": rho, "c_unc": c,
            "ll_poisson": poisson, "ll_dixon_coles": float(-rd.fun),
            "ll_nb_dc": ll(r0h, r0a, rho, 0.0), "ll_nb_dc_unc": float(-r.fun)}


def blend(p_model: np.ndarray, p_mkt: np.ndarray, w: float) -> np.ndarray:
    """Row-wise log-space blend, renormalised. (n, m) in, (n, m) out. NaN market -> model only."""
    pm = np.clip(np.asarray(p_model, float), 1e-9, 1.0)
    pk = np.asarray(p_mkt, float)
    miss = ~np.isfinite(pk).all(axis=1)
    pk = np.clip(np.where(np.isfinite(pk), pk, pm), 1e-9, 1.0)
    z = w * np.log(pm) + (1.0 - w) * np.log(pk)
    z[miss] = np.log(pm[miss])
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_blend_weight(p_model: np.ndarray, p_mkt: np.ndarray, y: np.ndarray) -> dict:
    """w minimising out-of-fold log loss of the blend. w=1 -> model only, w=0 -> market only."""
    ok = np.isfinite(p_mkt).all(axis=1) & np.isfinite(p_model).all(axis=1)
    pm, pk, yy = p_model[ok], p_mkt[ok], np.asarray(y, int)[ok]
    idx = np.arange(len(yy))

    def ll(w):
        return float(-np.mean(np.log(np.maximum(blend(pm, pk, w)[idx, yy], 1e-12))))

    grid = np.linspace(0.0, 1.0, 41)
    vals = [ll(w) for w in grid]
    w = float(grid[int(np.argmin(vals))])
    return {"w": w, "ll_blend": min(vals), "ll_model": ll(1.0), "ll_market": ll(0.0), "n": int(ok.sum())}


# ──────────────────────────────────────────────────────────────────────────── #
# 3. prediction + standard errors
# ──────────────────────────────────────────────────────────────────────────── #

def model_frame(mu_lgb_h, mu_lgb_a, rt_mu_h, rt_mu_a, n_eff_h, n_eff_a, params: dict,
                se_step: float = 0.05) -> dict:
    """Everything the xG tier needs for a batch of fixtures, BEFORE looking at odds.

    Returns arrays: mu_h, mu_a, r_h, r_a, u, the market probabilities (keys of MASKS), and
    se_<key> = SE of each probability from the uncertainty in log(mu) (variance c*u per side),
    via central finite differences, with params['se_floor'] added in quadrature."""
    P = params
    mu_h = ensemble_mu(np.asarray(mu_lgb_h, float), np.asarray(rt_mu_h, float), P["ens"]["h"])
    mu_a = ensemble_mu(np.asarray(mu_lgb_a, float), np.asarray(rt_mu_a, float), P["ens"]["a"])
    u = u_thin(n_eff_h, n_eff_a)
    c = float(P["c_unc"])
    r_h, r_a = effective_r(P["r0_h"], c, u), effective_r(P["r0_a"], c, u)
    rho = float(P["rho"])

    base = market_probs_model(mu_h, mu_a, r_h, r_a, rho)
    e = np.exp(se_step)
    hp = market_probs_model(mu_h * e, mu_a, r_h, r_a, rho)
    hm = market_probs_model(mu_h / e, mu_a, r_h, r_a, rho)
    ap = market_probs_model(mu_h, mu_a * e, r_h, r_a, rho)
    am = market_probs_model(mu_h, mu_a / e, r_h, r_a, rho)
    var_log_mu = c * u
    floor = float(P.get("se_floor", 0.0))
    out = {"mu_h": mu_h, "mu_a": mu_a, "r_h": r_h, "r_a": r_a, "u": u}
    for key in MASKS:
        dh = (hp[key] - hm[key]) / (2 * se_step)
        da = (ap[key] - am[key]) / (2 * se_step)
        out[key] = base[key]
        out["se_" + key] = np.sqrt((dh * dh + da * da) * var_log_mu + floor * floor)
    return out


def blended_markets(mf: dict, mkt: dict, params: dict) -> dict:
    """Blend the model with the (Shin) market for 1X2 and O/U 2.5 and carry SEs through.
    mkt: dict with H, D, A, over25 arrays (NaN where no price). Returns p_* and se_* for
    H, D, A, 1X, X2, over25, under25. Model-only where the market is missing."""
    w1, wo = float(params["blend"]["1x2"]), float(params["blend"]["ou"])
    P1 = np.column_stack([mf["H"], mf["D"], mf["A"]])
    M1 = np.column_stack([mkt["H"], mkt["D"], mkt["A"]])
    B1 = blend(P1, M1, w1)
    Po = np.column_stack([mf["over25"], 1 - mf["over25"]])
    Mo = np.column_stack([mkt["over25"], 1 - np.asarray(mkt["over25"], float)])
    Bo = blend(Po, Mo, wo)
    has1 = np.isfinite(M1).all(axis=1)
    haso = np.isfinite(Mo).all(axis=1)
    k1 = np.where(has1, w1, 1.0)
    ko = np.where(haso, wo, 1.0)
    floor = float(params.get("se_floor", 0.0))

    def se_scaled(se_model, p_model, p_blend, kw):
        # d p_blend ~= kw * (p_blend / p_model) * d p_model, then the floor in quadrature
        s = kw * np.asarray(se_model) * p_blend / np.maximum(p_model, 1e-9)
        return np.sqrt(s * s + floor * floor)

    out = {
        "H": B1[:, 0], "D": B1[:, 1], "A": B1[:, 2], "1X": B1[:, 0] + B1[:, 1], "X2": B1[:, 2] + B1[:, 1],
        "over25": Bo[:, 0], "under25": Bo[:, 1],
    }
    out["se_H"] = se_scaled(mf["se_H"], mf["H"], out["H"], k1)
    out["se_D"] = se_scaled(mf["se_D"], mf["D"], out["D"], k1)
    out["se_A"] = se_scaled(mf["se_A"], mf["A"], out["A"], k1)
    out["se_1X"] = se_scaled(mf["se_A"], mf["A"], out["A"], k1)        # P(1X) = 1 - P(A)
    out["se_X2"] = se_scaled(mf["se_H"], mf["H"], out["H"], k1)        # P(X2) = 1 - P(H)
    out["se_over25"] = se_scaled(mf["se_over25"], mf["over25"], out["over25"], ko)
    out["se_under25"] = out["se_over25"]
    return out


def edge_stats(prob, se, odds) -> tuple:
    """(edge, se_edge, t) for a bet at decimal `odds` with probability prob +- se."""
    prob, se, odds = np.asarray(prob, float), np.asarray(se, float), np.asarray(odds, float)
    edge = prob * odds - 1.0
    se_e = np.maximum(se * odds, 1e-9)
    return edge, se_e, edge / se_e


def kelly_shrink(t) -> np.ndarray:
    """Scale factor for Kelly when the edge is only known to t standard errors: t^2 / (1 + t^2)."""
    t = np.asarray(t, float)
    return np.where(t > 0, t * t / (1.0 + t * t), 0.0)


# ──────────────────────────────────────────────────────────────────────────── #
# 6. accumulators
# ──────────────────────────────────────────────────────────────────────────── #

ACCA_SAME_LEAGUE_CORR = 0.30      # correlation of model error between legs in the same league
ACCA_Z = 1.0                      # discount the joint probability by this many SDs


def acca_price(probs, ses, odds, leagues, corr_same_league: float = ACCA_SAME_LEAGUE_CORR,
               z: float = ACCA_Z) -> dict:
    """Joint price of an accumulator whose legs are in DIFFERENT matches.

    sd of the summed log-probabilities:
        var = sum s_i^2 + 2 sum_{i<j, same league} corr * s_i * s_j,   s_i = se_i / p_i
    The point probability is prod p_i; the conservative one is exp(log prod p - z * sd).
    Calibration error that is 3% per leg compounds to ~12% on four legs, which is what this charges for."""
    p = np.asarray(probs, float)
    s = np.asarray(ses, float) / np.maximum(p, 1e-9)
    lg = list(leagues)
    var = float((s * s).sum())
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if lg[i] == lg[j]:
                var += 2.0 * corr_same_league * s[i] * s[j]
    sd = float(np.sqrt(var))
    logp = float(np.log(np.maximum(p, 1e-12)).sum())
    O = float(np.prod(odds))
    p_point = float(np.exp(logp))
    p_cons = float(np.exp(logp - z * sd))
    edge = p_point * O - 1.0
    se_edge = p_point * O * sd
    return {"odds": O, "prob": p_point, "prob_conservative": p_cons, "sd_log": sd,
            "edge": edge, "edge_conservative": p_cons * O - 1.0,
            "se_edge": se_edge, "t": edge / max(se_edge, 1e-9)}


# ──────────────────────────────────────────────────────────────────────────── #
# 7. scoring
# ──────────────────────────────────────────────────────────────────────────── #

def rps(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked probability score per match for ordered outcomes H < D < A (lower = better)."""
    P = np.asarray(P, float)
    P = P / P.sum(axis=1, keepdims=True)
    O = np.eye(3)[np.asarray(y, int)]
    cP, cO = np.cumsum(P, axis=1)[:, :2], np.cumsum(O, axis=1)[:, :2]
    return ((cP - cO) ** 2).sum(axis=1) / 2.0


def log_loss_rows(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, float), 1e-12, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return -np.log(P[np.arange(len(y)), np.asarray(y, int)])


def binary_log_loss_rows(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ──────────────────────────────────────────────────────────────────────────── #
# one call that fits every v5 parameter from an out-of-fold table
# ──────────────────────────────────────────────────────────────────────────── #

def fit_all(oof: pd.DataFrame, base_params: dict | None = None, quiet: bool = False) -> dict:
    """oof needs: gh, ga, y, mu_h, mu_a (LightGBM, out of fold), rt_mu_h, rt_mu_a, n_eff_h, n_eff_a,
    and the opening prices odds_H/D/A, ou_over/ou_under. Returns a full params dict."""
    P = json.loads(json.dumps(base_params or DEFAULT_PARAMS))
    o = oof.dropna(subset=["gh", "ga", "mu_h", "mu_a", "rt_mu_h", "rt_mu_a"]).copy()
    gh, ga = o["gh"].to_numpy(float), o["ga"].to_numpy(float)

    eh = fit_ensemble(gh, o["mu_h"].to_numpy(float), o["rt_mu_h"].to_numpy(float))
    ea = fit_ensemble(ga, o["mu_a"].to_numpy(float), o["rt_mu_a"].to_numpy(float))
    P["ens"] = {"h": {"a": eh["a"], "w": eh["w"]}, "a": {"a": ea["a"], "w": ea["w"]}}
    mh = ensemble_mu(o["mu_h"].to_numpy(float), o["rt_mu_h"].to_numpy(float), P["ens"]["h"])
    ma = ensemble_mu(o["mu_a"].to_numpy(float), o["rt_mu_a"].to_numpy(float), P["ens"]["a"])

    u = u_thin(o["n_eff_h"], o["n_eff_a"])
    sd = fit_score_distribution(gh, ga, mh, ma, u)
    P.update(r0_h=sd["r0_h"], r0_a=sd["r0_a"], rho=sd["rho"], c_unc=sd["c_unc"])

    mf = market_probs_model(mh, ma, effective_r(sd["r0_h"], sd["c_unc"], u),
                            effective_r(sd["r0_a"], sd["c_unc"], u), sd["rho"])
    mk = market_probs(o, "odds")
    y = o["y"].to_numpy(int) if "y" in o else np.where(gh > ga, 0, np.where(gh == ga, 1, 2))
    b1 = fit_blend_weight(np.column_stack([mf["H"], mf["D"], mf["A"]]),
                          np.column_stack([mk["H"], mk["D"], mk["A"]]), y)
    over = ((gh + ga) > 2.5).astype(int)
    bo = fit_blend_weight(np.column_stack([mf["over25"], 1 - mf["over25"]]),
                          np.column_stack([mk["over25"], 1 - mk["over25"]]), 1 - over)   # class 0 = over
    P["blend"] = {"1x2": b1["w"], "ou": bo["w"]}

    # SE floor, measured: the typical distance between our final (blended) probability and the
    # sharpest estimate available, the Shin-de-margined CLOSING line. The delta method only sees
    # goal-mean uncertainty; this sees everything else (team news, model misspecification).
    floor_src = "default"
    if {"close_H", "close_D", "close_A"}.issubset(o.columns):
        mc = market_probs(o, "close")
        B = blended_markets({**mf, **{"se_" + k: np.zeros(len(o)) for k in MASKS}}, mk, {**P, "se_floor": 0.0})
        ok = np.isfinite(mc["H"])
        if ok.sum() > 500:
            dev = np.concatenate([B[k][ok] - mc[k][ok] for k in ("H", "D", "A")])
            P["se_floor"] = float(np.sqrt(np.mean(dev * dev)))
            floor_src = f"rms(blend - closing) on {int(ok.sum()):,} matches"
    P["fitted"] = True
    P["diagnostics"] = {"n": int(len(o)), "ensemble_home": eh, "ensemble_away": ea,
                        "score_distribution": sd, "blend_1x2": b1, "blend_ou": bo,
                        "se_floor_source": floor_src}
    if not quiet:
        print(f"    ensemble  home: w_lgb={eh['w']:.2f} (poisson nll lgb {eh['nll_lgb']:.4f} rt {eh['nll_rt']:.4f} "
              f"ens {eh['nll']:.4f})  away: w_lgb={ea['w']:.2f} ({ea['nll_lgb']:.4f}/{ea['nll_rt']:.4f}/{ea['nll']:.4f})")
        print(f"    scoreline ll  poisson {sd['ll_poisson']:.4f}  +DC {sd['ll_dixon_coles']:.4f}  "
              f"+NB {sd['ll_nb_dc']:.4f}  +uncertainty {sd['ll_nb_dc_unc']:.4f}   "
              f"(r0 {sd['r0_h']:.0f}/{sd['r0_a']:.0f}, rho {sd['rho']:+.3f}, c {sd['c_unc']:.3f})")
        print(f"    blend w_model  1X2 {b1['w']:.2f} (ll model {b1['ll_model']:.4f} market {b1['ll_market']:.4f} "
              f"blend {b1['ll_blend']:.4f})   O/U {bo['w']:.2f} (ll {bo['ll_model']:.4f}/{bo['ll_market']:.4f}/{bo['ll_blend']:.4f})")
        print(f"    SE floor {P['se_floor']:.4f} ({floor_src})")
    return P


def tune_ratings(feats: pd.DataFrame, fit_ids, grid=((365, 6), (365, 12), (500, 12), (250, 12), (365, 20))) -> dict:
    """Pick the ratings half-life / prior by Poisson likelihood on the given (pre-test) match ids."""
    ids = pd.Index(fit_ids)
    best = None
    for hl, k in grid:
        rt = online_ratings(feats, half_life_days=hl, prior_goals=k)
        rt = rt[rt["match_id"].isin(ids)].merge(feats[["match_id", "gh", "ga"]], on="match_id").dropna()
        nll = _pois_nll(rt["gh"].to_numpy(), rt["rt_mu_h"].to_numpy()) + _pois_nll(rt["ga"].to_numpy(), rt["rt_mu_a"].to_numpy())
        if best is None or nll < best[0]:
            best = (nll, hl, k)
    return {"half_life_days": float(best[1]), "prior_goals": float(best[2]), "league_prior_matches": 30.0}


def ratings_for(feats: pd.DataFrame, params: dict) -> pd.DataFrame:
    r = params.get("ratings", DEFAULT_PARAMS["ratings"])
    return online_ratings(feats, r["half_life_days"], r["prior_goals"], r["league_prior_matches"])
