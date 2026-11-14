"""
Leak forensics.

Purpose: localise an implausible edge over the closing line to a specific
feature group, league, or join. Run this BEFORE tuning anything.

Order of use: uniqueness -> timestamps -> target correlation -> ablation.
Those four localise a self-referential leak. The permutation test is a
secondary check for a different failure class; see its docstring for what it
does and does not detect.

Reference points for reading the output
---------------------------------------
Pinnacle closing on 1X2 sits at roughly 0.98-1.02 logloss with ~0.53 accuracy.
Strong published models MATCH that. They do not beat it by 0.15 nats.

A 0.83 logloss paired with 0.58 accuracy is internally inconsistent: for
3-class football, 0.58 accuracy normally implies ~0.95-0.98 logloss. Logloss
that far below what the hit rate supports means the model is extremely
confident and extremely correct on a SUBSET of rows -- the signature of a
partial leak contaminating some fixtures rather than a uniform edge.

A delta that is stable across seven folds of very different sample size is
also diagnostic: genuine edge is unstable and decays as markets sharpen.
Structural leakage is stable, because it is a property of the join.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import Config
from .features import FeatureEngineer
from .utils import LOGGER, multiclass_logloss


# --------------------------------------------------------------------------- #
# 1. Structural checks -- run these first, they are nearly free
# --------------------------------------------------------------------------- #

def check_uniqueness(frames: Dict[str, pd.DataFrame], key: str = "fixture_id") -> pd.DataFrame:
    """
    Duplicate fixture rows are the number-one cause of this failure mode.

    A duplicated fixture appears twice in the team-long frame, so shift(1)
    pulls the match's own result into its own rolling window. That produces
    catastrophic accuracy on the duplicated subset and market-level accuracy
    elsewhere -- exactly the low-logloss / modest-accuracy signature.
    """
    rows = []
    for name, df in frames.items():
        if key not in df.columns:
            continue
        n, u = len(df), int(df[key].nunique())
        rows.append({"frame": name, "n_rows": n, "n_unique": u,
                     "n_duplicated": n - u,
                     "rows_per_key": round(n / max(u, 1), 5),
                     "VERDICT": "OK" if n == u else "*** DUPLICATES ***"})
    out = pd.DataFrame(rows)
    for _, r in out.iterrows():
        if r["VERDICT"] != "OK":
            LOGGER.error("%s: %s duplicated rows on %s", r["frame"], f"{r['n_duplicated']:,}", key)
    return out


def check_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Date-only timestamps make within-day ordering arbitrary, which silently
    defeats the known_at leak guard: stats_known_at is derived from the same
    broken kickoff time, so the guard compares a fiction to a fiction.
    """
    t = df["date_utc"]
    midnight = (t.dt.hour == 0) & (t.dt.minute == 0)
    same_day = df.groupby(["home_team_id", t.dt.date]).size()
    rows = [{
        "n_fixtures": len(df),
        "pct_midnight_ts": round(float(midnight.mean() * 100), 2),
        "distinct_times": int(t.dt.time.nunique()),
        "teams_with_multi_match_days": int((same_day > 1).sum()),
    }]
    out = pd.DataFrame(rows)
    if float(midnight.mean()) > 0.05:
        LOGGER.error("%.1f%% date-only timestamps: same-day ordering is not recoverable",
                     midnight.mean() * 100)
    return out


def check_target_leak_correlation(feats: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    """
    Rank features by |mutual correlation| with the realised outcome.

    Any single pre-match feature correlating above ~0.35 with the home-win
    indicator is suspect. The closing line itself lands around 0.30-0.35; a
    form feature beating the market's own correlation is not plausible.
    """
    lab = feats[feats["y"] >= 0]
    cols = FeatureEngineer.feature_columns(lab)
    y_home = (lab["y"].to_numpy() == 0).astype(float)
    rows = []
    for c in cols:
        s = lab[c]
        if not pd.api.types.is_numeric_dtype(s):
            continue
        v = s.to_numpy(dtype=np.float64)
        m = np.isfinite(v)
        if m.sum() < 500 or np.nanstd(v[m]) == 0:
            continue
        rows.append({"feature": c, "corr_home": float(np.corrcoef(v[m], y_home[m])[0, 1]),
                     "coverage": float(m.mean())})
    out = pd.DataFrame(rows)
    out["abs_corr"] = out["corr_home"].abs()
    out = out.sort_values("abs_corr", ascending=False).head(top_n).reset_index(drop=True)
    hot = out[out["abs_corr"] > 0.35]
    if len(hot):
        LOGGER.error("features correlating > 0.35 with outcome: %s", list(hot["feature"])[:8])
    return out


# --------------------------------------------------------------------------- #
# 2. Ablation -- localises the leak to a feature group in a handful of runs
# --------------------------------------------------------------------------- #

GROUP_PREFIXES: Dict[str, tuple] = {
    "market": ("mkt_", "has_odds"),
    "elo": ("elo_",),
    "form": ("h_", "a_", "d_"),
    "dc": ("dc_",),
}


def _fit_single_fold(feats: pd.DataFrame, year: int, features: List[str],
                     cfg: Config) -> Dict:
    import lightgbm as lgb
    train = feats[(feats["season_year"] < year) & (feats["y"] >= 0)]
    test = feats[(feats["season_year"] == year) & (feats["y"] >= 0)]
    if len(train) < 3000 or test.empty:
        return {}

    seasons = np.sort(train["season_year"].unique())
    cut = seasons[-1]
    tr, va = train[train["season_year"] < cut], train[train["season_year"] >= cut]

    params = dict(cfg.base_params, metric="multi_logloss")
    booster = lgb.train(
        params,
        lgb.Dataset(tr[features], label=tr["y"]),
        num_boost_round=cfg.base_num_rounds,
        valid_sets=[lgb.Dataset(va[features], label=va["y"])],
        callbacks=[lgb.early_stopping(cfg.base_early_stopping, verbose=False),
                   lgb.log_evaluation(0)],
    )
    p = booster.predict(test[features], num_iteration=booster.best_iteration)
    y = test["y"].to_numpy()
    mkt = test[["mkt_shin_H", "mkt_shin_D", "mkt_shin_A"]].to_numpy(dtype=np.float64)
    ok = np.isfinite(mkt).all(axis=1)
    return {
        "n_features": len(features),
        "logloss": multiclass_logloss(y, p),
        "market_logloss": multiclass_logloss(y[ok], mkt[ok]),
        "delta": multiclass_logloss(y[ok], p[ok]) - multiclass_logloss(y[ok], mkt[ok]),
        "accuracy": float((p.argmax(1) == y).mean()),
    }


def feature_group_ablation(feats: pd.DataFrame, cfg: Config,
                           year: Optional[int] = None) -> pd.DataFrame:
    """
    Cumulative ablation on one fold.

    Expected shape of an honest result:
        market only         delta ~ +0.02   (slightly worse than the line)
        market + elo        delta ~ +0.01
        market + elo + form delta ~  0.00
    Whichever group drops delta by ~0.15 in one step contains the leak.
    """
    year = year or (cfg.walk_end_year - 1)
    all_cols = FeatureEngineer.feature_columns(feats)
    rows = []

    ladders = [
        ("market_only", ("market",)),
        ("market+elo", ("market", "elo")),
        ("market+elo+dc", ("market", "elo", "dc")),
        ("market+elo+dc+form", ("market", "elo", "dc", "form")),
        ("form_only", ("form",)),
        ("all", tuple(GROUP_PREFIXES)),
    ]
    for label, groups in ladders:
        pref = tuple(p for g in groups for p in GROUP_PREFIXES[g])
        sel = [c for c in all_cols if c.startswith(pref) or c in {"league_id", "month", "dow"}]
        if not sel:
            continue
        res = _fit_single_fold(feats, year, sel, cfg)
        if res:
            rows.append({"config": label, **res})
            LOGGER.info("ablation %-22s nfeat=%-4d ll=%.5f delta=%+.5f acc=%.3f",
                        label, res["n_features"], res["logloss"], res["delta"], res["accuracy"])
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Permutation -- distinguishes model skill from join artefact
# --------------------------------------------------------------------------- #

def label_permutation_test(feats: pd.DataFrame, cfg: Config,
                           year: Optional[int] = None, seed: int = 0) -> Dict:
    """
    Shuffle y within each training season, retrain, score against the true
    test labels.

    WHAT THIS CATCHES: information reaching the test set through a channel
    that does not depend on training labels being correctly aligned -- test
    rows present in the training window, target-encoded features computed over
    the full dataset, or an index misalignment in the OOF join. A permuted
    model that still beats the market confirms one of those.

    WHAT THIS DOES NOT CATCH -- and this matters: self-referential feature
    leaks. If a rolling feature contains its own match's result (the duplicate
    -fixture failure), permuting the training labels destroys the alignment
    the model would need to exploit it, so the permuted model collapses to the
    prior and looks clean. Verified empirically: injecting a feature correlated
    0.82 with the outcome still produced a permuted delta of +0.05.

    Treat this as a secondary check. `check_target_leak_correlation` and
    `feature_group_ablation` are the tools that actually localise a
    self-referential leak, and they are the two to run first.

    Expected clean result: logloss ~1.05-1.10, delta ~ +0.05, accuracy ~0.41.
    """
    year = year or (cfg.walk_end_year - 1)
    rng = np.random.default_rng(seed)
    shuffled = feats.copy()
    mask = (shuffled["season_year"] < year) & (shuffled["y"] >= 0)
    for _, idx in shuffled[mask].groupby("season_year").groups.items():
        vals = np.array(shuffled.loc[idx, "y"].to_numpy(), copy=True)
        rng.shuffle(vals)
        shuffled.loc[idx, "y"] = vals

    cols = FeatureEngineer.feature_columns(shuffled)
    res = _fit_single_fold(shuffled, year, cols, cfg)
    LOGGER.info("permutation: ll=%.5f delta=%+.5f acc=%.3f",
                res.get("logloss", np.nan), res.get("delta", np.nan),
                res.get("accuracy", np.nan))
    if res and res["delta"] < -0.02:
        LOGGER.error("PERMUTED labels still beat the market -- confirmed join artefact")
    return res


# --------------------------------------------------------------------------- #
# 4. Decomposition -- is the gain concentrated or diffuse?
# --------------------------------------------------------------------------- #

def per_league_delta(ov: pd.DataFrame, min_n: int = 300) -> pd.DataFrame:
    """
    Logloss delta by league. Concentration in a few leagues points at a merge
    artefact on those leagues' odds or stats, not a model property.
    """
    from .utils import devig_shin
    odds = ov[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
    ok = np.isfinite(odds).all(axis=1) & (odds > 1).all(axis=1)
    mkt = np.full_like(odds, np.nan)
    mkt[ok] = devig_shin(odds[ok])

    df = ov.copy()
    df["_ok"] = ok
    for i, c in enumerate("HDA"):
        df[f"_m{c}"] = mkt[:, i]

    rows = []
    for lid, g in df[df["_ok"]].groupby("league_id"):
        if len(g) < min_n:
            continue
        y = g["y"].to_numpy()
        p = g[["prob_H", "prob_D", "prob_A"]].to_numpy(dtype=np.float64)
        m = g[["_mH", "_mD", "_mA"]].to_numpy(dtype=np.float64)
        rows.append({"league_id": int(lid), "n": len(g),
                     "model_ll": multiclass_logloss(y, p),
                     "market_ll": multiclass_logloss(y, m),
                     "delta": multiclass_logloss(y, p) - multiclass_logloss(y, m)})
    out = pd.DataFrame(rows).sort_values("delta").reset_index(drop=True)
    if len(out):
        LOGGER.info("per-league delta: best %+.4f (league %d), worst %+.4f, median %+.4f",
                    out["delta"].iloc[0], out["league_id"].iloc[0],
                    out["delta"].iloc[-1], out["delta"].median())
    return out


def per_odds_bucket(ov: pd.DataFrame) -> pd.DataFrame:
    """
    Where does the claimed gain live? If it is concentrated on short prices,
    it is worthless even if real -- you cannot bet 1.15 into a sharp book.
    """
    df = ov.copy()
    best = df[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64).min(axis=1)
    df["_bucket"] = pd.cut(best, [1.0, 1.3, 1.6, 2.0, 2.6, 3.5, 6.0, 100.0])
    rows = []
    for b, g in df.groupby("_bucket", observed=True):
        if len(g) < 100:
            continue
        y = g["y"].to_numpy()
        p = g[["prob_H", "prob_D", "prob_A"]].to_numpy(dtype=np.float64)
        rows.append({"fav_odds_bucket": str(b), "n": len(g),
                     "logloss": multiclass_logloss(y, p),
                     "accuracy": float((p.argmax(1) == y).mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_full_diagnostics(feats: pd.DataFrame, cfg: Config,
                         ov: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    LOGGER.info("--- 1. structural ---")
    out["uniqueness"] = check_uniqueness({"feature_store": feats})
    out["timestamps"] = check_timestamps(feats)
    out["target_corr"] = check_target_leak_correlation(feats)

    LOGGER.info("--- 2. ablation ---")
    out["ablation"] = feature_group_ablation(feats, cfg)

    LOGGER.info("--- 3. permutation ---")
    perm = label_permutation_test(feats, cfg)
    out["permutation"] = pd.DataFrame([perm]) if perm else pd.DataFrame()

    if ov is not None and len(ov):
        LOGGER.info("--- 4. decomposition ---")
        out["per_league"] = per_league_delta(ov)
        out["per_odds_bucket"] = per_odds_bucket(ov)

    for name, df in out.items():
        if len(df):
            df.to_csv(cfg.out_dir / f"diag_{name}.csv", index=False)
    LOGGER.info("diagnostics written to %s", cfg.out_dir)
    return out
