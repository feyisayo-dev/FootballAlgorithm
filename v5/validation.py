"""
validation.py — forecast-quality evaluation for the parquet.py pipeline.

Design rules (why this file looks the way it does)
  1. Every model is scored on the SAME rows (matches with valid 1X2 + O/U odds).
  2. Distribution parameters (NB dispersion, Dixon-Coles rho, bivariate alpha) are fitted on
     chronological OUT-OF-FOLD goal predictions, never on the goal model's own training rows.
  3. Probabilities AND scoreline NLL come from the same normalised joint grid, so they are
     always consistent with each other.
  4. The LightGBM classifier has no scoreline distribution -> its scoreline NLL is NaN.
  5. Nothing here touches betting logic.

Public API
  generate_oof_goal_predictions(...)   -> DataFrame   (stage: oof_goals)
  generate_outer_predictions(...)      -> DataFrame   (stage: outer_preds)
  generate_reports(preds, out_dir)                    (stage: outer_preds)
  run_distribution_comparison(preds, oof, out_dir)    (stage: distributions)
"""
import json
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson
from sklearn.metrics import log_loss, mean_absolute_error, mean_poisson_deviance

warnings.filterwarnings("ignore")

TAIL = 1e-10          # probability mass allowed outside the score grid
MIN_GRID, MAX_GRID = 12, 80
EPS = 1e-12


# ──────────────────────────────────────────────────────────────────────────── #
# ROW SELECTION
# ──────────────────────────────────────────────────────────────────────────── #

def valid_odds_mask(df: pd.DataFrame) -> pd.Series:
    """True where 1X2 and O/U2.5 odds are all finite and > 1."""
    cols = ["odds_H", "odds_D", "odds_A", "ou_over", "ou_under"]
    o = df[cols].apply(pd.to_numeric, errors="coerce")
    return np.isfinite(o).all(axis=1) & (o > 1.0).all(axis=1)


# ──────────────────────────────────────────────────────────────────────────── #
# SCORELINE GRIDS  (rows = home goals, cols = away goals; all return normalised grids)
# ──────────────────────────────────────────────────────────────────────────── #

def _clip_n(n: int) -> int:
    return int(min(max(n, MIN_GRID), MAX_GRID))


def _pois_n(mu: float) -> int:
    return int(poisson.isf(TAIL, max(mu, 1e-6))) + 2


def _nb_n(mu: float, r: float) -> int:
    p = r / (r + max(mu, 1e-6))
    return int(nbinom.isf(TAIL, r, p)) + 2


def _normalise(joint: np.ndarray) -> np.ndarray:
    s = joint.sum()
    if not np.isfinite(s) or s <= 0:
        raise ValueError("degenerate joint distribution")
    return joint / s


def joint_indep_poisson(mu_h: float, mu_a: float) -> np.ndarray:
    mu_h, mu_a = max(mu_h, 1e-6), max(mu_a, 1e-6)
    n = _clip_n(max(_pois_n(mu_h), _pois_n(mu_a)))
    k = np.arange(n)
    return _normalise(np.outer(poisson.pmf(k, mu_h), poisson.pmf(k, mu_a)))


def joint_negative_binomial(mu_h: float, mu_a: float, r_h: float, r_a: float) -> np.ndarray:
    """NB2 marginals with mean mu and variance mu + mu^2/r. Grid sized from NB quantiles."""
    mu_h, mu_a = max(mu_h, 1e-6), max(mu_a, 1e-6)
    n = _clip_n(max(_nb_n(mu_h, r_h), _nb_n(mu_a, r_a)))
    k = np.arange(n)
    ph = nbinom.pmf(k, r_h, r_h / (r_h + mu_h))
    pa = nbinom.pmf(k, r_a, r_a / (r_a + mu_a))
    return _normalise(np.outer(ph, pa))


def joint_dixon_coles(mu_h: float, mu_a: float, rho: float) -> np.ndarray:
    mu_h, mu_a = max(mu_h, 1e-6), max(mu_a, 1e-6)
    n = _clip_n(max(_pois_n(mu_h), _pois_n(mu_a)))
    k = np.arange(n)
    j = np.outer(poisson.pmf(k, mu_h), poisson.pmf(k, mu_a))
    j[0, 0] *= max(1.0 - mu_h * mu_a * rho, 0.0)
    j[0, 1] *= max(1.0 + mu_h * rho, 0.0)
    j[1, 0] *= max(1.0 + mu_a * rho, 0.0)
    j[1, 1] *= max(1.0 - rho, 0.0)
    return _normalise(j)


def joint_bivariate_poisson(mu_h: float, mu_a: float, alpha: float) -> np.ndarray:
    """X = X1 + Z, Y = X2 + Z with Z ~ Poisson(lam3), lam3 = alpha * min(mu_h, mu_a).
    Because alpha < 1 the constraint lam3 <= min(mu_h, mu_a) holds for EVERY match,
    and the marginal means stay exactly mu_h and mu_a."""
    mu_h, mu_a = max(mu_h, 1e-6), max(mu_a, 1e-6)
    alpha = float(np.clip(alpha, 0.0, 0.95))
    lam3 = alpha * min(mu_h, mu_a)
    if lam3 < 1e-9:
        return joint_indep_poisson(mu_h, mu_a)
    l1, l2 = mu_h - lam3, mu_a - lam3
    n = _clip_n(max(_pois_n(mu_h), _pois_n(mu_a)))
    k = np.arange(n)
    p1, p2 = poisson.pmf(k, l1), poisson.pmf(k, l2)
    joint = np.zeros((n, n))
    for z in range(min(n, _pois_n(lam3))):
        pz = poisson.pmf(z, lam3)
        if pz < 1e-14:
            break
        px = np.zeros(n)
        py = np.zeros(n)
        px[z:] = p1[: n - z]
        py[z:] = p2[: n - z]
        joint += pz * np.outer(px, py)
    return _normalise(joint)


def outcome_probs(joint: np.ndarray) -> Tuple[float, float, float, float]:
    """(P_home, P_draw, P_away, P_over2.5) from a normalised grid."""
    n = joint.shape[0]
    idx = np.arange(n)
    p_h = joint[np.tril_indices(n, k=-1)].sum()
    p_a = joint[np.triu_indices(n, k=1)].sum()
    p_d = np.trace(joint)
    p_o = joint[(idx[:, None] + idx[None, :]) >= 3].sum()
    return float(p_h), float(p_d), float(p_a), float(p_o)


def scoreline_nll_from_joint(joint: np.ndarray, h: int, a: int) -> float:
    n = joint.shape[0]
    p = joint[h, a] if (h < n and a < n) else 0.0
    return float(-np.log(max(p, EPS)))


# ──────────────────────────────────────────────────────────────────────────── #
# PARAMETER FITS  (called ONLY with out-of-fold predictions)
# ──────────────────────────────────────────────────────────────────────────── #

def fit_nb_dispersion(y: np.ndarray, mu: np.ndarray) -> float:
    """Maximum-likelihood NB2 size r given fixed means. Large r ~ Poisson."""
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-6)

    def nll(log_r):
        r = np.exp(log_r)
        return -float(np.mean(nbinom.logpmf(y, r, r / (r + mu))))

    res = minimize_scalar(nll, bounds=(np.log(0.5), np.log(5000.0)), method="bounded")
    return float(np.exp(res.x))


def fit_dc_rho(y_h, y_a, mu_h, mu_a) -> float:
    y_h, y_a = np.asarray(y_h, float), np.asarray(y_a, float)
    mu_h = np.maximum(np.asarray(mu_h, float), 1e-6)
    mu_a = np.maximum(np.asarray(mu_a, float), 1e-6)
    base = poisson.logpmf(y_h, mu_h) + poisson.logpmf(y_a, mu_a)
    m00, m11 = (y_h == 0) & (y_a == 0), (y_h == 1) & (y_a == 1)
    m10, m01 = (y_h == 1) & (y_a == 0), (y_h == 0) & (y_a == 1)

    # rho range keeping every tau > 0 on the fitting data
    lo = max(-0.2, -1.0 / mu_h.max(), -1.0 / mu_a.max()) * 0.99
    hi = min(0.2, 1.0 / (mu_h.max() * mu_a.max()), 1.0) * 0.99

    def nll(rho):
        tau = np.ones_like(y_h)
        tau[m00] = 1.0 - mu_h[m00] * mu_a[m00] * rho
        tau[m11] = 1.0 - rho
        tau[m10] = 1.0 + mu_a[m10] * rho
        tau[m01] = 1.0 + mu_h[m01] * rho
        return -float(np.mean(base + np.log(np.maximum(tau, 1e-10))))

    return float(minimize_scalar(nll, bounds=(lo, hi), method="bounded").x)


def fit_bivar_alpha(y_h, y_a, mu_h, mu_a) -> Tuple[float, float]:
    """Moment estimate: Cov(X,Y) = lam3 = alpha*min(mu). Returns (clipped_alpha, raw_alpha).
    A raw alpha <= 0 means goals are NOT positively dependent -> bivariate == independent."""
    y_h, y_a = np.asarray(y_h, float), np.asarray(y_a, float)
    mu_h, mu_a = np.asarray(mu_h, float), np.asarray(mu_a, float)
    raw = float(np.sum((y_h - mu_h) * (y_a - mu_a)) / np.sum(np.minimum(mu_h, mu_a)))
    return float(np.clip(raw, 0.0, 0.95)), raw


def fit_distribution_params(oof: pd.DataFrame) -> dict:
    yh, ya = oof["gh"].to_numpy(float), oof["ga"].to_numpy(float)
    mh, ma = oof["mu_h"].to_numpy(float), oof["mu_a"].to_numpy(float)
    alpha, alpha_raw = fit_bivar_alpha(yh, ya, mh, ma)
    return {
        "n_oof": int(len(oof)),
        "oof_seasons": f"{int(oof['season'].min())}-{int(oof['season'].max())}",
        "nb_r_h": fit_nb_dispersion(yh, mh),
        "nb_r_a": fit_nb_dispersion(ya, ma),
        "dc_rho": fit_dc_rho(yh, ya, mh, ma),
        "bivar_alpha": alpha,
        "bivar_alpha_raw": alpha_raw,
        "resid_corr": float(np.corrcoef(yh - mh, ya - ma)[0, 1]),
    }


# ──────────────────────────────────────────────────────────────────────────── #
# PREDICTION GENERATION (walk-forward; no betting)
# ──────────────────────────────────────────────────────────────────────────── #

_META_COLS = ["match_id", "date", "season", "div", "gh", "ga", "y", "y_ou",
              "odds_H", "odds_D", "odds_A", "ou_over", "ou_under",
              "close_H", "close_D", "close_A", "close_over", "close_under"]


def generate_oof_goal_predictions(df: pd.DataFrame, features_xg: List[str],
                                  oof_seasons: List[int], xg_rounds: int = 800,
                                  quiet: bool = False) -> pd.DataFrame:
    """For each season t: train goal models on seasons < t, predict season t.
    These honest out-of-sample means are what the distribution parameters are fitted on."""
    from parquet import train_poisson_xg

    df = df[valid_odds_mask(df) & df["played"]].copy()
    parts = []
    for t in oof_seasons:
        train, test = df[df["season"] < t], df[df["season"] == t]
        if len(train) < 500 or test.empty:
            print(f"  oof {t}: skipped (train={len(train)}, test={len(test)})")
            continue
        if not quiet:
            print(f"  oof {t}: train={len(train):,} -> predict {len(test):,}", flush=True)
        mh, ma, _, _ = train_poisson_xg(train, test, features_xg, rounds=xg_rounds, quiet=True)
        part = test[["match_id", "season", "div", "gh", "ga"]].copy()
        part["mu_h"], part["mu_a"] = mh.astype(float), ma.astype(float)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def generate_outer_predictions(df: pd.DataFrame, features_xg: List[str], features_1x2: List[str],
                               features_ou: List[str], seasons: List[int],
                               xg_rounds: int = 800, clf_rounds: int = 2000,
                               clf_early: int = 100, quiet: bool = False) -> pd.DataFrame:
    """Walk-forward predictions for the outer test seasons. float64, unrounded."""
    from parquet import train_poisson_xg, train_and_predict_calibrated

    df = df[valid_odds_mask(df) & df["played"]].copy()
    out = []
    for s in seasons:
        train, test = df[df["season"] < s], df[df["season"] == s]
        if len(train) < 500 or test.empty:
            print(f"  fold {s}: skipped (train={len(train)}, test={len(test)}) "
                  f"- is season {s} present in leagues_data?")
            continue
        if not quiet:
            print(f"  fold {s}/{s+1}: train={len(train):,} test={len(test):,}", flush=True)

        mh, ma, _, _ = train_poisson_xg(train, test, features_xg, rounds=xg_rounds, quiet=quiet)
        p1x2 = train_and_predict_calibrated(train, test, features_1x2, target="y", rounds=clf_rounds,
                                            early_stop=clf_early, quiet=quiet)
        pou = train_and_predict_calibrated(train, test, features_ou, target="y_ou", rounds=clf_rounds,
                                           early_stop=clf_early, quiet=quiet)

        # league-average baseline: per-league means from the training window only
        lg = train.groupby("div")[["gh", "ga"]].mean()
        g_h, g_a = float(train["gh"].mean()), float(train["ga"].mean())

        t = test[_META_COLS].copy().reset_index(drop=True)
        t["div"] = t["div"].fillna("UNK").astype(str)    # a missing division would break sorting in the reports
        t["pred_gh"], t["pred_ga"] = mh.astype(float), ma.astype(float)
        t["prob_H"], t["prob_D"], t["prob_A"] = (p1x2[:, k].astype(float) for k in range(3))
        t["prob_over25"] = pou[:, 1].astype(float)
        t["lg_mu_h"] = t["div"].map(lg["gh"]).fillna(g_h).astype(float)
        t["lg_mu_a"] = t["div"].map(lg["ga"]).fillna(g_a).astype(float)
        t["fold"] = int(s)
        out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ──────────────────────────────────────────────────────────────────────────── #
# METRICS
# ──────────────────────────────────────────────────────────────────────────── #

def market_probs(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Overround-removed 1X2 probabilities and P(over 2.5), by Shin's method (v5). Requires valid odds."""
    from goalmodel import shin
    p1x2 = shin(df[["odds_H", "odds_D", "odds_A"]].to_numpy(float))
    p_over = shin(df[["ou_over", "ou_under"]].to_numpy(float))[:, 0]
    return p1x2, p_over


def _norm_probs(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, float), 1e-9, 1.0)
    return P / P.sum(axis=1, keepdims=True)


def per_match_log_loss(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(_norm_probs(P)[np.arange(len(y)), y])


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append({"bin_low": bins[b], "bin_high": bins[b + 1], "n": int(m.sum()),
                         "mean_pred": float(y_prob[m].mean()),
                         "actual_rate": float(y_true[m].mean()),
                         "gap": float(y_prob[m].mean() - y_true[m].mean())})
    t = pd.DataFrame(rows)
    ece = float((t["gap"].abs() * t["n"]).sum() / t["n"].sum()) if len(t) else float("nan")
    return t, ece


def goal_calibration_table(actual: np.ndarray, predicted: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"actual": actual, "predicted": predicted})
    d["bin"] = "all"
    if d["predicted"].nunique() > 1:
        try:
            binned = pd.qcut(d["predicted"], q=n_bins, duplicates="drop")
            if binned.notna().all():
                d["bin"] = binned
        except ValueError:
            pass
    g = d.groupby("bin", observed=True).agg(n=("actual", "size"), mean_predicted=("predicted", "mean"),
                                            mean_actual=("actual", "mean")).reset_index()
    g["bias"] = g["mean_predicted"] - g["mean_actual"]
    g["bin"] = g["bin"].astype(str)
    return g


def _rps(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    from goalmodel import rps
    return rps(P, y)


def evaluate_forecasts(df: pd.DataFrame) -> dict:
    """Goal, 1X2 and O/U quality for one slice of the predictions frame."""
    ah, aa = df["gh"].to_numpy(float), df["ga"].to_numpy(float)
    y = df["y"].to_numpy(int)
    ph, pa = df["pred_gh"].to_numpy(float), df["pred_ga"].to_numpy(float)
    P = _norm_probs(df[["prob_H", "prob_D", "prob_A"]].to_numpy(float))
    one_hot = np.eye(3)[y]
    over = ((ah + aa) > 2.5).astype(int)
    po = np.clip(df["prob_over25"].to_numpy(float), 1e-9, 1 - 1e-9)
    return {
        "goals": {
            "n": int(len(df)),
            "home_mae": float(mean_absolute_error(ah, ph)), "away_mae": float(mean_absolute_error(aa, pa)),
            "home_rmse": float(np.sqrt(np.mean((ah - ph) ** 2))), "away_rmse": float(np.sqrt(np.mean((aa - pa) ** 2))),
            "home_poisson_dev": float(mean_poisson_deviance(ah, np.maximum(ph, 1e-8))),
            "away_poisson_dev": float(mean_poisson_deviance(aa, np.maximum(pa, 1e-8))),
            "home_bias": float(np.mean(ph - ah)), "away_bias": float(np.mean(pa - aa)),
        },
        "outcomes": {
            "log_loss": float(log_loss(y, P, labels=[0, 1, 2])),
            "rps": float(_rps(P, y).mean()),
            "brier": float(np.mean(np.sum((P - one_hot) ** 2, axis=1))),
            "accuracy": float(np.mean(P.argmax(axis=1) == y)),
            "prob_H_mean": float(P[:, 0].mean()), "prob_D_mean": float(P[:, 1].mean()),
            "prob_A_mean": float(P[:, 2].mean()),
            "actual_H_rate": float((y == 0).mean()), "actual_D_rate": float((y == 1).mean()),
            "actual_A_rate": float((y == 2).mean()),
        },
        "over_under": {
            "ou_log_loss": float(log_loss(over, np.column_stack([1 - po, po]), labels=[0, 1])),
            "ou_brier": float(np.mean((po - over) ** 2)),
            "ou_accuracy": float(np.mean((po > 0.5).astype(int) == over)),
            "ou_actual_rate": float(over.mean()), "ou_prob_mean": float(po.mean()),
        },
    }


def generate_reports(preds: pd.DataFrame, out_dir: str, label: str = "outer"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = preds.assign(div=preds["div"].fillna("UNK").astype(str))
    folds = sorted(preds["fold"].unique())

    goal_rows, outcome_rows = [], []
    for f in folds + ["ALL"]:
        sub = preds if f == "ALL" else preds[preds["fold"] == f]
        m = evaluate_forecasts(sub)
        mkt_p, _ = market_probs(sub)
        y = sub["y"].to_numpy(int)
        mkt = {"mkt_log_loss": float(per_match_log_loss(mkt_p, y).mean()),
               "mkt_rps": float(_rps(mkt_p, y).mean()),
               "mkt_brier": float(np.mean(np.sum((mkt_p - np.eye(3)[y]) ** 2, axis=1))),
               "mkt_accuracy": float(np.mean(mkt_p.argmax(axis=1) == y))}
        goal_rows.append({"fold": f, **m["goals"], **m["over_under"]})
        outcome_rows.append({"fold": f, **m["outcomes"], **mkt})
    pd.DataFrame(goal_rows).to_csv(out / f"report_goals_{label}.csv", index=False)
    pd.DataFrame(outcome_rows).to_csv(out / f"report_outcomes_{label}.csv", index=False)

    over = ((preds["gh"] + preds["ga"]) > 2.5).astype(int).to_numpy()
    ece = {}
    for name, yt, pr in (("home", (preds["y"] == 0), preds["prob_H"]), ("draw", (preds["y"] == 1), preds["prob_D"]),
                         ("away", (preds["y"] == 2), preds["prob_A"]), ("ou25", over, preds["prob_over25"])):
        t, e = calibration_table(np.asarray(yt, int), pr.to_numpy(float))
        t.to_csv(out / f"calibration_{name}_{label}.csv", index=False)
        ece[f"ece_{name}"] = e
    (out / f"calibration_summary_{label}.json").write_text(json.dumps(ece, indent=2))

    goal_calibration_table(preds["gh"].to_numpy(), preds["pred_gh"].to_numpy()).to_csv(
        out / f"goal_calibration_home_{label}.csv", index=False)
    goal_calibration_table(preds["ga"].to_numpy(), preds["pred_ga"].to_numpy()).to_csv(
        out / f"goal_calibration_away_{label}.csv", index=False)

    rows = []
    for s in sorted(preds["season"].unique()):
        m = evaluate_forecasts(preds[preds["season"] == s])
        rows.append({"season": int(s), **m["goals"], **m["outcomes"]})
    pd.DataFrame(rows).to_csv(out / f"report_by_season_{label}.csv", index=False)

    rows = []
    for d in sorted(preds["div"].unique()):
        sub = preds[preds["div"] == d]
        if len(sub) >= 50:
            m = evaluate_forecasts(sub)
            rows.append({"div": d, **m["goals"], **m["outcomes"]})
    pd.DataFrame(rows).to_csv(out / f"report_by_league_{label}.csv", index=False)
    print(f"✓ reports written to {out} (label={label})")


# ──────────────────────────────────────────────────────────────────────────── #
# DISTRIBUTION COMPARISON  (no retraining: reads saved predictions + OOF table)
# ──────────────────────────────────────────────────────────────────────────── #

DIST_METHODS = ["indep_poisson", "negative_binomial", "dixon_coles", "bivariate_poisson",
                "league_mean_poisson", "lgb_classifier", "market"]
_MU_BASED = {"indep_poisson", "negative_binomial", "dixon_coles", "bivariate_poisson"}


def _slice_metrics(name: str, mask: np.ndarray, store: dict, meta: dict, mkt_ll: np.ndarray) -> dict:
    P, po, nll = store[name]["P"][mask], store[name]["over"][mask], store[name]["nll"][mask]
    y = meta["y"][mask]
    over = meta["over"][mask]
    po = np.clip(po, 1e-9, 1 - 1e-9)
    ll = per_match_log_loss(P, y)
    d = ll - mkt_ll[mask]
    row = {
        "method": name, "n": int(mask.sum()),
        "log_loss": float(ll.mean()),
        "brier": float(np.mean(np.sum((_norm_probs(P) - np.eye(3)[y]) ** 2, axis=1))),
        "accuracy": float(np.mean(P.argmax(axis=1) == y)),
        "ou_log_loss": float(log_loss(over, np.column_stack([1 - po, po]), labels=[0, 1])),
        "ou_brier": float(np.mean((po - over) ** 2)),
        "scoreline_nll": float(np.nanmean(nll)) if np.isfinite(nll).any() else float("nan"),
        "ll_minus_market": float(d.mean()),
        "ll_minus_market_se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"),
    }
    mu = store[name].get("mu")
    if mu is not None:
        mh, ma = mu[0][mask], mu[1][mask]
        row["goal_mae"] = float((mean_absolute_error(meta["gh"][mask], mh) +
                                 mean_absolute_error(meta["ga"][mask], ma)) / 2)
        row["goal_poisson_dev"] = float((mean_poisson_deviance(meta["gh"][mask], np.maximum(mh, 1e-8)) +
                                         mean_poisson_deviance(meta["ga"][mask], np.maximum(ma, 1e-8))) / 2)
    else:
        row["goal_mae"] = row["goal_poisson_dev"] = float("nan")
    return row


def run_distribution_comparison(preds: pd.DataFrame, oof: pd.DataFrame, out_dir: str,
                                min_oof: int = 1000) -> Optional[pd.DataFrame]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if preds.empty or oof.empty:
        print("⚠️  Missing predictions or OOF table - nothing to compare.")
        return None

    preds = preds.reset_index(drop=True)
    n = len(preds)
    yh, ya = preds["gh"].to_numpy(int), preds["ga"].to_numpy(int)
    y = preds["y"].to_numpy(int)
    meta = {"y": y, "gh": yh, "ga": ya, "over": ((yh + ya) > 2.5).astype(int)}
    fold = preds["fold"].to_numpy(int)

    store = {m: {"P": np.full((n, 3), np.nan), "over": np.full(n, np.nan), "nll": np.full(n, np.nan)}
             for m in DIST_METHODS}
    mu_h, mu_a = preds["pred_gh"].to_numpy(float), preds["pred_ga"].to_numpy(float)
    lg_h, lg_a = preds["lg_mu_h"].to_numpy(float), preds["lg_mu_a"].to_numpy(float)

    param_rows = []
    for f in sorted(set(fold)):
        o = oof[oof["season"] < f]
        if len(o) < min_oof:
            raise RuntimeError(f"fold {f}: only {len(o)} OOF rows (<{min_oof}). "
                               f"Run stage 'oof_goals' with earlier seasons.")
        prm = fit_distribution_params(o)
        param_rows.append({"fold": int(f), **prm})
        print(f"  fold {f}: params from OOF {prm['oof_seasons']} (n={prm['n_oof']:,}) "
              f"r_h={prm['nb_r_h']:.1f} r_a={prm['nb_r_a']:.1f} rho={prm['dc_rho']:+.4f} "
              f"alpha={prm['bivar_alpha']:.3f} (raw {prm['bivar_alpha_raw']:+.3f})", flush=True)

        for i in np.where(fold == f)[0]:
            h, a = yh[i], ya[i]
            grids = {
                "indep_poisson": joint_indep_poisson(mu_h[i], mu_a[i]),
                "negative_binomial": joint_negative_binomial(mu_h[i], mu_a[i], prm["nb_r_h"], prm["nb_r_a"]),
                "dixon_coles": joint_dixon_coles(mu_h[i], mu_a[i], prm["dc_rho"]),
                "bivariate_poisson": joint_bivariate_poisson(mu_h[i], mu_a[i], prm["bivar_alpha"]),
                "league_mean_poisson": joint_indep_poisson(lg_h[i], lg_a[i]),
            }
            for name, g in grids.items():
                ph_, pd_, pa_, po_ = outcome_probs(g)
                store[name]["P"][i] = (ph_, pd_, pa_)
                store[name]["over"][i] = po_
                store[name]["nll"][i] = scoreline_nll_from_joint(g, h, a)

    for name in _MU_BASED:
        store[name]["mu"] = (mu_h, mu_a)
    store["league_mean_poisson"]["mu"] = (lg_h, lg_a)

    store["lgb_classifier"]["P"] = preds[["prob_H", "prob_D", "prob_A"]].to_numpy(float)
    store["lgb_classifier"]["over"] = preds["prob_over25"].to_numpy(float)        # nll stays NaN
    mp, mo = market_probs(preds)
    store["market"]["P"], store["market"]["over"] = mp, mo                         # nll stays NaN

    mkt_ll = per_match_log_loss(mp, y)
    by_fold, overall = [], []
    for f in sorted(set(fold)):
        mask = fold == f
        for name in DIST_METHODS:
            by_fold.append({"fold": int(f), **_slice_metrics(name, mask, store, meta, mkt_ll)})
    allmask = np.ones(n, bool)
    for name in DIST_METHODS:
        overall.append(_slice_metrics(name, allmask, store, meta, mkt_ll))
    summary = pd.DataFrame(overall).sort_values("log_loss").reset_index(drop=True)

    summary.to_csv(out / "distribution_grid_summary.csv", index=False)
    pd.DataFrame(by_fold).to_csv(out / "distribution_grid_by_fold.csv", index=False)
    pd.DataFrame(param_rows).to_csv(out / "distribution_params_by_fold.csv", index=False)

    _print_leaderboard(summary, pd.DataFrame(param_rows))
    return summary


def _print_leaderboard(s: pd.DataFrame, params: pd.DataFrame):
    line = "=" * 112
    print(f"\n{line}\nMODEL LEADERBOARD (same rows for every model; sorted by 1X2 log loss; lower is better)\n{line}")
    print(f"  {'method':<21}{'n':>6}{'log_loss':>10}{'brier':>8}{'acc':>7}{'ou_ll':>8}"
          f"{'score_nll':>11}{'goal_mae':>10}{'Δll vs mkt':>12}{'±se':>8}")
    for _, r in s.iterrows():
        f = lambda v, w, p: f"{v:>{w}.{p}f}" if np.isfinite(v) else f"{'-':>{w}}"
        print(f"  {r['method']:<21}{int(r['n']):>6}{f(r['log_loss'],10,4)}{f(r['brier'],8,4)}"
              f"{f(r['accuracy'],7,3)}{f(r['ou_log_loss'],8,4)}{f(r['scoreline_nll'],11,4)}"
              f"{f(r['goal_mae'],10,4)}{f(r['ll_minus_market'],12,4)}"
              f"{f(r['ll_minus_market_se'],8,4)}")
    print(line)

    g = s.set_index("method")
    clf = g.loc["lgb_classifier"]
    d, se = clf["ll_minus_market"], clf["ll_minus_market_se"]
    verdict = ("BEATS the market" if d + 1.96 * se < 0 else
               "WORSE than the market" if d - 1.96 * se > 0 else "statistically indistinguishable from the market")
    print(f"  classifier vs market: Δlog_loss = {d:+.4f} ± {1.96*se:.4f} (95%)  -> {verdict}")
    print("  NOTE: the 1X2/OU classifiers receive market features (mkt_*), so this is a market-informed "
          "model vs the market, not a football-only model vs the market.")
    ind = g.loc["indep_poisson", "scoreline_nll"]
    for m in ("dixon_coles", "negative_binomial", "bivariate_poisson"):
        print(f"  scoreline_nll {m:<18} vs indep_poisson: {g.loc[m, 'scoreline_nll'] - ind:+.4f} "
              f"(negative = better)")
    print(f"  fitted params: rho range [{params['dc_rho'].min():+.4f}, {params['dc_rho'].max():+.4f}], "
          f"alpha(raw) range [{params['bivar_alpha_raw'].min():+.3f}, {params['bivar_alpha_raw'].max():+.3f}], "
          f"NB r_h range [{params['nb_r_h'].min():.1f}, {params['nb_r_h'].max():.1f}]")
    print(f"{line}\n")