"""
unified_engine.py — Single Pipeline: Calibrated Classifier (Tier 1) + Blind Poisson xG (Tier 2)
=================================================================================================
"""

import os
from env_loader import load_env_file
load_env_file()

import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────── #
# CONFIG
# ──────────────────────────────────────────────────────────────────────────── #

DATA_DIR = "./leagues_data"
OUTPUT_DIR = "./frontend_data"

BANKROLL_START = 5000.0
MIN_BET = 20.0
KELLY_FRACTION = 0.10
MAX_BET_FRAC = 0.05

TRAIN_START = 2014
TEST_START = 2016
TEST_END = 2026

XG_THRESH = {
    "MIN_PROB_OU": 0.70,
    "MIN_PROB_HOME": 0.60,
    "MIN_PROB_AWAY": 0.42,
    "MAX_EDGE": 0.08,
    "MIN_EDGE_OU": 0.03,
    "MIN_EDGE_1X2": 0.06,
    "MAX_ODDS": 2.80,
}

CLF_THRESH = {
    "MIN_PROB_OU": 0.60,
    "MIN_PROB_DC": 0.70,
    "MIN_PROB_HOME": 0.30,
    "MIN_PROB_AWAY": 0.35,
    "MAX_EDGE": 0.05,
    "MIN_EDGE_OU": 0.03,
    "MIN_EDGE_DC": 0.03,
    "MIN_EDGE_1X2": 0.04,
    "MAX_ODDS": 3.50,
}

WEB_CHECK_ENABLED = False
USE_LLM = False
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = "qwen/qwen3.8-27b"

# ──────────────────────────────────────────────────────────────────────────── #
# 1. DATA LOADING 
# ──────────────────────────────────────────────────────────────────────────── #

def load_all_csvs(data_dir: str) -> pd.DataFrame:
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"❌ Directory '{data_dir}' not found.")

    frames = []
    for root, _, fnames in os.walk(data_dir):
        for fn in fnames:
            if not fn.endswith(".csv"):
                continue
            path = os.path.join(root, fn)
            try:
                df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
                df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
                df.columns = [c.strip().strip("\ufeff") for c in df.columns]
                if "HomeTeam" not in df.columns or "AwayTeam" not in df.columns:
                    continue
                df = df.dropna(subset=["HomeTeam", "AwayTeam"])
                if df.empty:
                    continue
                df["_source"] = fn
                frames.append(df)
            except Exception:
                continue

    raw = pd.concat(frames, ignore_index=True, sort=False)

    d1 = pd.to_datetime(raw["Date"], format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(raw["Date"], format="%d/%m/%y", errors="coerce")
    d3 = pd.to_datetime(raw["Date"], format="%Y-%m-%d", errors="coerce")
    raw["date"] = d1.fillna(d2).fillna(d3)

    if "Time" in raw.columns:
        t = pd.to_timedelta(raw["Time"].astype(str).str.strip() + ":00", errors="coerce")
        raw["date"] = raw["date"] + t.fillna(pd.Timedelta(hours=15))
    else:
        raw["date"] = raw["date"] + pd.Timedelta(hours=15)

    raw = raw[raw["date"].notna()].copy()
    raw["season"] = np.where(raw["date"].dt.month >= 7, raw["date"].dt.year, raw["date"].dt.year - 1).astype(int)
    raw["div"] = raw["Div"].astype(str).str.strip() if "Div" in raw.columns else "UNK"

    raw["gh"] = pd.to_numeric(raw.get("FTHG", raw.get("HG")), errors="coerce")
    raw["ga"] = pd.to_numeric(raw.get("FTAG", raw.get("AG")), errors="coerce")
    raw["played"] = raw["gh"].notna() & raw["ga"].notna()

    raw["result"] = np.where(raw["gh"] > raw["ga"], "H", np.where(raw["gh"] < raw["ga"], "A", "D"))
    raw.loc[~raw["played"], "result"] = np.nan
    raw["y"] = raw["result"].map({"H": 0, "D": 1, "A": 2}).astype("Int8")
    raw["y_ou"] = ((raw["gh"] + raw["ga"]) > 2).astype(int)

    raw["Referee"] = raw.get("Referee", "Unknown").fillna("Unknown").astype(str).str.strip().str.title()

    teams = sorted(set(raw["HomeTeam"].astype(str)) | set(raw["AwayTeam"].astype(str)))
    tmap = {t: i for i, t in enumerate(teams)}
    raw["home_id"] = raw["HomeTeam"].astype(str).map(tmap).astype(int)
    raw["away_id"] = raw["AwayTeam"].astype(str).map(tmap).astype(int)

    for src, dst in [("HS", "pm_hs"), ("AS", "pm_as"), ("HST", "pm_hst"), ("AST", "pm_ast"),
                      ("HC", "pm_hc"), ("AC", "pm_ac"), ("HF", "pm_hf"), ("AF", "pm_af"),
                      ("HY", "pm_hy"), ("AY", "pm_ay"), ("HR", "pm_hr"), ("AR", "pm_ar")]:
        raw[dst] = pd.to_numeric(raw.get(src), errors="coerce").astype("float32")

    for h, d, a, prefix in [("PSH", "PSD", "PSA", "pin"), ("B365H", "B365D", "B365A", "b365"),
                             ("AvgH", "AvgD", "AvgA", "avg"), ("MaxH", "MaxD", "MaxA", "max")]:
        for col, sfx in [(h, "_H"), (d, "_D"), (a, "_A")]:
            raw[f"open_{prefix}{sfx}"] = pd.to_numeric(raw.get(col), errors="coerce")

    def get_col(col_name):
        return pd.to_numeric(raw.get(col_name, pd.Series(dtype=float, index=raw.index)), errors="coerce")

    pin_o = get_col("PS>2.5").fillna(get_col("P>2.5"))
    max_o = get_col("BbMx>2.5").fillna(get_col("Max>2.5"))
    avg_o = get_col("BbAv>2.5").fillna(get_col("Avg>2.5"))
    raw["ou_over"] = pin_o.fillna(max_o).fillna(avg_o)

    pin_u = get_col("PS<2.5").fillna(get_col("P<2.5"))
    max_u = get_col("BbMx<2.5").fillna(get_col("Max<2.5"))
    avg_u = get_col("BbAv<2.5").fillna(get_col("Avg<2.5"))
    raw["ou_under"] = pin_u.fillna(max_u).fillna(avg_u)

    for side in ("_H", "_D", "_A"):
        raw[f"odds{side}"] = (raw[f"open_pin{side}"].fillna(raw[f"open_max{side}"])
                               .fillna(raw[f"open_avg{side}"]).fillna(raw[f"open_b365{side}"]))

    key = raw["div"] + "|" + raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["HomeTeam"].astype(str) + "|" + raw["AwayTeam"].astype(str)
    raw = raw[~key.duplicated(keep="first")].copy()

    raw = raw.sort_values(["date", "div"]).reset_index(drop=True)
    raw["match_id"] = np.arange(len(raw))
    return raw

# ──────────────────────────────────────────────────────────────────────────── #
# 2. FEATURE ENGINEERING 
# ──────────────────────────────────────────────────────────────────────────── #

def build_elo_with_streaks(df: pd.DataFrame, k_base: float = 25.0, home_adv: float = 65.0,
                            start: float = 1500.0) -> Tuple[pd.DataFrame, Dict[int, float]]:
    ordered = df.sort_values("date").copy()
    home = ordered["home_id"].to_numpy()
    away = ordered["away_id"].to_numpy()
    y = ordered["y"].to_numpy()

    ratings: Dict[int, float] = {}
    loss_streaks: Dict[int, int] = {}

    elo_h = np.empty(len(ordered), dtype=np.float32)
    elo_a = np.empty(len(ordered), dtype=np.float32)

    for i in range(len(ordered)):
        h_id, a_id = int(home[i]), int(away[i])
        rh = ratings.get(h_id, start)
        ra = ratings.get(a_id, start)
        elo_h[i], elo_a[i] = rh, ra

        if pd.isna(y[i]):
            continue

        e_h = 1.0 / (1.0 + 10.0 ** (-((rh + home_adv) - ra) / 400.0))
        e_a = 1.0 - e_h

        s_h = 1.0 if y[i] == 0 else (0.5 if y[i] == 1 else 0.0)
        s_a = 1.0 - s_h

        k_h = k_base * (1.0 + 0.20 * min(loss_streaks.get(h_id, 0), 4))
        k_a = k_base * (1.0 + 0.20 * min(loss_streaks.get(a_id, 0), 4))

        ratings[h_id] = rh + k_h * (s_h - e_h)
        ratings[a_id] = ra + k_a * (s_a - e_a)

        loss_streaks[h_id] = 0 if s_h == 1.0 else loss_streaks.get(h_id, 0) + 1
        loss_streaks[a_id] = 0 if s_a == 1.0 else loss_streaks.get(a_id, 0) + 1

    elo_df = pd.DataFrame({
        "match_id": ordered["match_id"].to_numpy(),
        "elo_home": elo_h,
        "elo_away": elo_a,
        "elo_diff": (elo_h - elo_a).astype(np.float32),
    })
    return elo_df, ratings


def build_form(df: pd.DataFrame, windows: Tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    played = df[df["played"]].copy()

    def side(is_home: bool):
        me = "home" if is_home else "away"
        return pd.DataFrame({
            "match_id": played["match_id"].to_numpy(),
            "date": played["date"].to_numpy(),
            "team_id": played[f"{me}_id"].to_numpy(),
            "gf": played["gh" if is_home else "ga"].to_numpy(),
            "ga": played["ga" if is_home else "gh"].to_numpy(),
            "sf": played[f"pm_{'hs' if is_home else 'as'}"].to_numpy(),
            "sa": played[f"pm_{'as' if is_home else 'hs'}"].to_numpy(),
            "stf": played[f"pm_{'hst' if is_home else 'ast'}"].to_numpy(),
            "sta": played[f"pm_{'ast' if is_home else 'hst'}"].to_numpy(),
            "is_home": np.uint8(1 if is_home else 0),
        })

    long = pd.concat([side(True), side(False)], ignore_index=True)
    long["gd"] = long["gf"] - long["ga"]
    long["pts"] = np.where(long["gd"] > 0, 3.0, np.where(long["gd"] == 0, 1.0, 0.0))
    long["won"] = (long["gd"] > 0).astype(float)
    long["xg_proxy"] = (long["stf"].fillna(0) * 0.28) + ((long["sf"].fillna(0) - long["stf"].fillna(0)).clip(lower=0) * 0.03)
    long["xga_proxy"] = (long["sta"].fillna(0) * 0.28) + ((long["sa"].fillna(0) - long["sta"].fillna(0)).clip(lower=0) * 0.03)
    long = long.sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)

    roll_cols = ["gf", "ga", "gd", "pts", "won", "sf", "sa", "stf", "sta", "xg_proxy", "xga_proxy"]
    g = long.groupby("team_id", sort=False)
    lagged = g[roll_cols].shift(1).astype(np.float32)
    pieces = [pd.DataFrame({"match_id": long["match_id"], "is_home": long["is_home"]})]
    for w in windows:
        r = lagged.groupby(long["team_id"]).rolling(w, min_periods=3).mean().reset_index(level=0, drop=True).sort_index()
        r.columns = [f"{c}_r{w}" for c in roll_cols]
        pieces.append(r.astype(np.float32))

    form = pd.concat(pieces, axis=1)
    home_form = form[form["is_home"] == 1].drop(columns=["is_home"]).rename(columns={c: f"h_{c}" for c in form.columns if c != "match_id"})
    away_form = form[form["is_home"] == 0].drop(columns=["is_home"]).rename(columns={c: f"a_{c}" for c in form.columns if c != "match_id"})

    merged = df[["match_id"]].merge(home_form, on="match_id", how="left").merge(away_form, on="match_id", how="left")
    for c in roll_cols:
        for w in windows:
            hcol, acol = f"h_{c}_r{w}", f"a_{c}_r{w}"
            if hcol in merged.columns and acol in merged.columns:
                merged[f"d_{c}_r{w}"] = (merged[hcol] - merged[acol]).astype(np.float32)
    return merged


def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    odds = df[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
    
    # Safe validation to prevent NaN warning crashes
    valid_1x2 = np.isfinite(odds).all(axis=1)
    valid_mask = valid_1x2.copy()
    if valid_1x2.any():
        valid_mask[valid_1x2] = (odds[valid_1x2] > 1.0).all(axis=1)
        
    raw_prob = np.full_like(odds, np.nan)
    if valid_mask.any():
        inv = 1.0 / odds[valid_mask]
        raw_prob[valid_mask] = inv / inv.sum(axis=1, keepdims=True)

    # Use nested np.where to prevent divide-by-zero or NaN sum calculations on invalid rows
    mkt_overround = np.where(valid_mask, (1.0 / np.where(valid_mask[:, None], odds, 1.0)).sum(axis=1) - 1.0, np.nan)

    out = pd.DataFrame({
        "match_id": df["match_id"].to_numpy(),
        "mkt_H": raw_prob[:, 0].astype(np.float32),
        "mkt_D": raw_prob[:, 1].astype(np.float32),
        "mkt_A": raw_prob[:, 2].astype(np.float32),
        "has_odds": valid_mask.astype(np.uint8),
        "mkt_overround": mkt_overround.astype(np.float32),
    })
    out["mkt_fav_margin"] = (out["mkt_H"] - out["mkt_A"]).astype(np.float32)

    ou_over, ou_under = df["ou_over"].to_numpy(dtype=np.float64), df["ou_under"].to_numpy(dtype=np.float64)
    valid_ou = np.isfinite(ou_over) & np.isfinite(ou_under)
    if valid_ou.any():
        valid_ou[valid_ou] = (ou_over[valid_ou] > 1.0) & (ou_under[valid_ou] > 1.0)
        
    mkt_over = np.full(len(df), np.nan, dtype=np.float32)
    if valid_ou.any():
        inv_over, inv_under = 1.0 / ou_over[valid_ou], 1.0 / ou_under[valid_ou]
        mkt_over[valid_ou] = (inv_over / (inv_over + inv_under)).astype(np.float32)
        
    out["mkt_OU_over"], out["mkt_OU_under"] = mkt_over, 1.0 - mkt_over
    return out


def build_referee_form(df: pd.DataFrame) -> pd.DataFrame:
    df_ref = df[['match_id', 'date', 'Referee', 'gh', 'ga', 'pm_hf', 'pm_af', 'pm_hy', 'pm_ay', 'pm_hr', 'pm_ar', 'y']].copy()
    df_ref['total_goals'] = df_ref['gh'] + df_ref['ga']
    df_ref['total_fouls'] = df_ref['pm_hf'].fillna(0) + df_ref['pm_af'].fillna(0)
    df_ref['total_cards'] = df_ref['pm_hy'].fillna(0) + df_ref['pm_ay'].fillna(0) + df_ref['pm_hr'].fillna(0) + df_ref['pm_ar'].fillna(0)
    df_ref['home_win'] = (df_ref['y'] == 0).fillna(False).astype(int)

    df_ref = df_ref.sort_values(['date', 'match_id'])
    grouped = df_ref.groupby('Referee')

    df_ref['ref_avg_goals'] = grouped['total_goals'].transform(lambda x: x.shift().expanding().mean()).fillna(2.6)
    df_ref['ref_avg_fouls'] = grouped['total_fouls'].transform(lambda x: x.shift().expanding().mean()).fillna(22.0)
    df_ref['ref_avg_cards'] = grouped['total_cards'].transform(lambda x: x.shift().expanding().mean()).fillna(3.5)
    df_ref['ref_hw_pct'] = grouped['home_win'].transform(lambda x: x.shift().expanding().mean()).fillna(0.45)

    return df_ref[['match_id', 'ref_avg_goals', 'ref_avg_fouls', 'ref_avg_cards', 'ref_hw_pct']]


def assemble_features(df: pd.DataFrame, elo_df: pd.DataFrame) -> pd.DataFrame:
    form = build_form(df)
    mkt = build_market_features(df)
    ref = build_referee_form(df)

    feats = df[["match_id", "date", "season", "div", "home_id", "away_id", "HomeTeam", "AwayTeam",
                "Referee", "gh", "ga", "y", "y_ou", "played", "odds_H", "odds_D", "odds_A",
                "ou_over", "ou_under", "result"]].copy()
    feats = (feats.merge(elo_df, on="match_id", how="left")
                  .merge(form, on="match_id", how="left")
                  .merge(mkt, on="match_id", how="left")
                  .merge(ref, on="match_id", how="left"))
    feats["div_code"] = feats["div"].astype("category")
    
    # League Style Profiling (Mathematical Baseline for F1 vs N1 style discrepancies)
    feats["total_match_goals"] = feats["gh"] + feats["ga"]
    feats["league_avg_goals"] = feats.groupby("div")["total_match_goals"].transform(
        lambda x: x.shift().expanding().mean()
    ).fillna(2.6).astype(np.float32)
    feats = feats.drop(columns=["total_match_goals"])
    
    return feats


def feature_cols(df: pd.DataFrame, tier: str) -> List[str]:
    banned = {"match_id", "y", "y_ou", "gh", "ga", "played", "odds_H", "odds_D", "odds_A",
              "ou_over", "ou_under", "season", "home_id", "away_id", "result", "div_code"}
    market_only = {"mkt_H", "mkt_D", "mkt_A", "has_odds", "mkt_overround", "mkt_fav_margin",
                   "mkt_OU_over", "mkt_OU_under"}
    cols = []
    for c in df.columns:
        if c in banned or c.startswith("pm_") or c in ("HomeTeam", "AwayTeam", "Referee", "div", "date"):
            continue
        if tier == "XG" and c in market_only:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or c == "div_code":
            cols.append(c)
    return cols

# ──────────────────────────────────────────────────────────────────────────── #
# 3. TIER 2 — BLIND POISSON xG ENGINE
# ──────────────────────────────────────────────────────────────────────────── #

def train_poisson_xg(train: pd.DataFrame, test: pd.DataFrame, features: List[str]):
    params = {
        "objective": "poisson", "metric": "poisson", "learning_rate": 0.05, "num_leaves": 31,
        "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "verbosity": -1, "seed": 42,
    }
    m_h = lgb.train(params, lgb.Dataset(train[features], label=train["gh"]), num_boost_round=800)
    m_a = lgb.train(params, lgb.Dataset(train[features], label=train["ga"]), num_boost_round=800)
    return m_h.predict(test[features]), m_a.predict(test[features]), m_h, m_a


def bivariate_poisson_probs(xg_h: float, xg_a: float, max_g: int = 10):
    p1x2 = np.zeros(3)
    p_over = 0.0
    for h in range(max_g):
        for a in range(max_g):
            p = poisson.pmf(h, xg_h) * poisson.pmf(a, xg_a)
            if h > a:
                p1x2[0] += p
            elif h == a:
                p1x2[1] += p
            else:
                p1x2[2] += p
            if h + a > 2.5:
                p_over += p
    return p1x2[0], p1x2[1], p1x2[2], p_over

# ──────────────────────────────────────────────────────────────────────────── #
# 4. TIER 1 — CALIBRATED CLASSIFIER (1X2 + OU)
# ──────────────────────────────────────────────────────────────────────────── #

def train_and_predict_calibrated(train: pd.DataFrame, test: pd.DataFrame, features: List[str],
                                  target: str, calibrate: bool = True) -> np.ndarray:
    X, y = train[features].copy(), train[target].copy()
    if calibrate and len(train) > 1000:
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, random_state=42)
    else:
        X_tr, X_val, y_tr, y_val = X, None, y, None

    if target == "y":
        mkt = train[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(dtype=np.float64)
        w = np.nan_to_num(1.0 / np.clip(np.nanmax(mkt, axis=1), 0.2, 1.0), nan=1.0)
    else:
        mkt_over = train["mkt_OU_over"].to_numpy(dtype=np.float64)
        w = np.nan_to_num(1.0 / np.clip(mkt_over, 0.2, 1.0), nan=1.0)

    w_tr = w[:len(X_tr)] if X_val is not None else w
    w_val = w[len(X_tr):] if X_val is not None else None

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    dvalid = lgb.Dataset(X_val, label=y_val, weight=w_val, reference=dtrain) if X_val is not None else None

    if target == "y":
        params = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
                  "learning_rate": 0.05, "num_leaves": 48, "min_data_in_leaf": 150,
                  "feature_fraction": 0.7, "bagging_fraction": 0.85, "verbosity": -1, "seed": 42}
    else:
        params = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
                  "num_leaves": 31, "min_data_in_leaf": 100, "feature_fraction": 0.7,
                  "bagging_fraction": 0.8, "verbosity": -1, "seed": 42}

    booster = lgb.train(params, dtrain, num_boost_round=2000,
                         valid_sets=[dvalid] if dvalid else None,
                         callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])

    proba_raw = booster.predict(test[features], num_iteration=booster.best_iteration)
    if target != "y":
        proba_raw = np.column_stack((1 - proba_raw, proba_raw))

    if calibrate and X_val is not None:
        val_preds = booster.predict(X_val, num_iteration=booster.best_iteration)
        if target == "y":
            cal = np.zeros_like(proba_raw)
            for c in range(3):
                lr = LogisticRegression(C=1e-2, solver="lbfgs").fit(val_preds[:, c].reshape(-1, 1), (y_val == c).astype(int))
                cal[:, c] = lr.predict_proba(proba_raw[:, c].reshape(-1, 1))[:, 1]
            return cal / cal.sum(axis=1, keepdims=True)
        else:
            lr = LogisticRegression(C=1e-2, solver="lbfgs").fit(val_preds.reshape(-1, 1), y_val)
            over_p = lr.predict_proba(proba_raw[:, 1].reshape(-1, 1))[:, 1]
            return np.column_stack((1 - over_p, over_p))
    return proba_raw

# ──────────────────────────────────────────────────────────────────────────── #
# 5. OPTIONAL WEB / LLM VERIFICATION
# ──────────────────────────────────────────────────────────────────────────── #

def check_team_news(team: str) -> str:
    if not WEB_CHECK_ENABLED:
        return "NOT_CHECKED"
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        return search.run(f"{team} injury news suspension latest squad update")[:500]
    except Exception as e:
        return f"CHECK_FAILED: {e}"

def llm_audit(context: str) -> Tuple[str, str]:
    if not USE_LLM or not GROQ_API_KEY:
        return "NOT_CHECKED", "LLM audit disabled (USE_LLM=False or no GROQ_API_KEY)"
    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(model=LLM_MODEL, temperature=0.0, api_key=GROQ_API_KEY)
        resp = llm.invoke(f"You are a betting risk auditor. Given this context, reply with "
                           f"'AGREE' or 'FLAG' then a one-sentence reason.\n\n{context}")
        text = resp.content if hasattr(resp, "content") else str(resp)
        verdict = "FLAG" if "FLAG" in text.upper() else "AGREE"
        return verdict, text[:500]
    except Exception as e:
        return "CHECK_FAILED", str(e)

# ──────────────────────────────────────────────────────────────────────────── #
# 6. UNIFIED WALK-FORWARD TELEMETRY SIMULATION
# ──────────────────────────────────────────────────────────────────────────── #

def _dynamic_adjust(kelly_base: float, edge_bases: dict, bet_history: list):
    kelly, edges = kelly_base, dict(edge_bases)
    if len(bet_history) >= 25:
        recent = bet_history[-25:]
        staked = sum(b["stake"] for b in recent)
        roi = sum(b["pnl"] for b in recent) / staked if staked > 0 else 0.0
        if roi < -0.15:
            kelly *= 0.5
            edges = {k: v + 0.02 for k, v in edges.items()}
        elif roi > 0.10:
            kelly *= 1.25
    return kelly, edges

def _league_trust(league_memory: dict, div: str):
    m = league_memory.setdefault(div, {"staked": 0.0, "pnl": 0.0})
    if m["staked"] >= 200:
        return max(0.1, min(1.5, 1.0 + (m["pnl"] / m["staked"])))
    return 1.0

def run_unified_simulation(df: pd.DataFrame, final_ratings: Dict[int, float]):
    Path(OUTPUT_DIR).mkdir(exist_ok=True, parents=True)

    # Capture 100% of global teams before dropping matches without odds
    id_to_name: Dict[int, str] = {}
    id_to_name.update(dict(zip(df["away_id"], df["AwayTeam"])))
    id_to_name.update(dict(zip(df["home_id"], df["HomeTeam"]))) 

    # Filter out un-bettable matches before walk-forward testing
    valid_mask = df["odds_H"].notna() & df["ou_over"].notna()
    df = df[valid_mask].copy()

    features_xg = [f for f in feature_cols(df, "XG") if df[f].nunique() > 1 and not df[f].isna().all()]
    features_1x2 = [f for f in feature_cols(df, "1X2") if df[f].nunique() > 1 and not df[f].isna().all()]
    features_ou = [f for f in feature_cols(df, "OU") if df[f].nunique() > 1 and not df[f].isna().all()]

    seasons = sorted(df[df["played"]]["season"].unique())
    test_seasons = [s for s in seasons if TEST_START <= s <= TEST_END]

    bank_xg, bank_clf = BANKROLL_START, BANKROLL_START
    history_xg, history_clf = [], []
    league_mem_xg, league_mem_clf = {}, {}
    telemetry = []

    print(f"⚡ Unified walk-forward simulation, seasons {TEST_START}-{TEST_END} ...")

    for s in test_seasons:
        train = df[(df["season"] < s) & df["played"]].copy()
        test = df[(df["season"] == s) & df["played"]].copy()
        if len(train) < 500 or test.empty:
            continue

        print(f"  --> Season {s}/{s+1} ({len(test)} fixtures)")

        xg_h_arr, xg_a_arr, _, _ = train_poisson_xg(train, test, features_xg)
        proba_1x2 = train_and_predict_calibrated(train, test, features_1x2, target="y", calibrate=True)
        proba_ou = train_and_predict_calibrated(train, test, features_ou, target="y_ou", calibrate=True)

        test = test.reset_index(drop=True)

        for i in range(len(test)):
            row = test.iloc[i]
            gh, ga = int(row["gh"]), int(row["ga"])
            tot = gh + ga
            div = row["div"]

            o_h, o_d, o_a = float(row["odds_H"]), float(row["odds_D"]), float(row["odds_A"])
            o_over, o_under = float(row["ou_over"]), float(row["ou_under"])
            odds_1x = 1.0 / ((1.0 / o_h) + (1.0 / o_d))
            odds_x2 = 1.0 / ((1.0 / o_d) + (1.0 / o_a))
            mkt_ph, mkt_pa = 1.0 / o_h, 1.0 / o_a
            mkt_over, mkt_under = 1.0 / o_over, 1.0 / o_under
            mkt_p_over = mkt_over / (mkt_over + mkt_under)

            xg_h_val, xg_a_val = float(xg_h_arr[i]), float(xg_a_arr[i])
            p_ph, p_pd, p_pa, p_p_over = bivariate_poisson_probs(xg_h_val, xg_a_val)
            edge_h_xg = (p_ph / mkt_ph) - 1.0
            edge_a_xg = (p_pa / mkt_pa) - 1.0
            edge_over_xg = (p_p_over / mkt_p_over) - 1.0

            kelly_xg, edges_xg = _dynamic_adjust(KELLY_FRACTION, {
                "OU": XG_THRESH["MIN_EDGE_OU"], "1X2": XG_THRESH["MIN_EDGE_1X2"]}, history_xg)
            trust_xg = _league_trust(league_mem_xg, div)
            kelly_xg *= trust_xg

            xg_status, xg_skip = "SKIPPED_THRESHOLD", "No edge satisfied criteria"
            xg_pick, xg_odds, xg_prob, xg_edge, xg_stake, xg_pnl, xg_won = "NONE", 0.0, 0.0, 0.0, 0.0, 0.0, 0

            if edges_xg["OU"] < edge_over_xg < XG_THRESH["MAX_EDGE"] and p_p_over > XG_THRESH["MIN_PROB_OU"] and o_over <= XG_THRESH["MAX_ODDS"]:
                xg_pick, xg_odds, xg_prob, xg_edge = "OVER25", o_over, p_p_over, edge_over_xg
            elif edges_xg["1X2"] < edge_h_xg < XG_THRESH["MAX_EDGE"] and p_ph > XG_THRESH["MIN_PROB_HOME"] and o_h <= XG_THRESH["MAX_ODDS"]:
                xg_pick, xg_odds, xg_prob, xg_edge = "H", o_h, p_ph, edge_h_xg
            elif edges_xg["1X2"] < edge_a_xg < XG_THRESH["MAX_EDGE"] and p_pa > XG_THRESH["MIN_PROB_AWAY"] and o_a <= XG_THRESH["MAX_ODDS"]:
                xg_pick, xg_odds, xg_prob, xg_edge = "A", o_a, p_pa, edge_a_xg
            else:
                if edge_over_xg >= XG_THRESH["MAX_EDGE"] or edge_h_xg >= XG_THRESH["MAX_EDGE"] or edge_a_xg >= XG_THRESH["MAX_EDGE"]:
                    xg_skip = "Toxic edge: exceeds MAX_EDGE ceiling"
                elif not (o_h <= XG_THRESH["MAX_ODDS"] or o_a <= XG_THRESH["MAX_ODDS"] or o_over <= XG_THRESH["MAX_ODDS"]):
                    xg_skip = "Odds out of bounds for all candidate markets"
                elif p_p_over <= XG_THRESH["MIN_PROB_OU"] and p_ph <= XG_THRESH["MIN_PROB_HOME"] and p_pa <= XG_THRESH["MIN_PROB_AWAY"]:
                    xg_skip = "No market cleared its minimum probability floor"

            if xg_pick != "NONE":
                xg_status, xg_skip = "EXECUTED", "Approved by xG quantitative edge filter"
                b = xg_odds - 1.0
                k = (xg_prob * b - (1.0 - xg_prob)) / b if b > 0 else 0.0
                xg_stake = max(bank_xg * min(k * kelly_xg, MAX_BET_FRAC), MIN_BET) if k > 0 else 0.0
                if xg_stake > 0:
                    xg_won = int(tot > 2) if xg_pick == "OVER25" else int(gh > ga if xg_pick == "H" else ga > gh)
                    xg_pnl = xg_stake * (xg_odds - 1.0) if xg_won else -xg_stake
                    bank_xg += xg_pnl
                    league_mem_xg.setdefault(div, {"staked": 0.0, "pnl": 0.0})
                    league_mem_xg[div]["staked"] += xg_stake
                    league_mem_xg[div]["pnl"] += xg_pnl
                    history_xg.append({"stake": xg_stake, "pnl": xg_pnl})
                else:
                    xg_status, xg_skip = "SKIPPED_THRESHOLD", "Kelly stake sizing came out non-positive"

            c_ph, c_pd, c_pa = proba_1x2[i]
            c_p_over, c_p_under = proba_ou[i]

            edge_over_c = (c_p_over / mkt_p_over) - 1.0
            prob_1x, prob_x2 = c_ph + c_pd, c_pa + c_pd
            mkt_1x, mkt_x2 = 1.0 / odds_1x, 1.0 / odds_x2
            edge_1x = (prob_1x / mkt_1x) - 1.0 if mkt_1x > 0 else -1.0
            edge_x2 = (prob_x2 / mkt_x2) - 1.0 if mkt_x2 > 0 else -1.0
            edge_h_c = c_ph / mkt_ph - 1.0
            edge_a_c = c_pa / mkt_pa - 1.0

            kelly_c, edges_c = _dynamic_adjust(KELLY_FRACTION, {
                "OU": CLF_THRESH["MIN_EDGE_OU"], "DC": CLF_THRESH["MIN_EDGE_DC"],
                "1X2": CLF_THRESH["MIN_EDGE_1X2"]}, history_clf)
            trust_c = _league_trust(league_mem_clf, div)
            kelly_c *= trust_c

            clf_status, clf_skip = "SKIPPED_THRESHOLD", "No edge satisfied criteria"
            clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "NONE", 0.0, 0.0, 0.0, "NONE"
            clf_stake, clf_pnl, clf_won = 0.0, 0.0, 0

            if edges_c["OU"] < edge_over_c < CLF_THRESH["MAX_EDGE"] and c_p_over > CLF_THRESH["MIN_PROB_OU"] and o_over <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "OVER25", o_over, c_p_over, edge_over_c, "OU"
            elif edges_c["DC"] < edge_1x < CLF_THRESH["MAX_EDGE"] and prob_1x > CLF_THRESH["MIN_PROB_DC"] and odds_1x <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "1X", odds_1x, prob_1x, edge_1x, "DC"
            elif edges_c["DC"] < edge_x2 < CLF_THRESH["MAX_EDGE"] and prob_x2 > CLF_THRESH["MIN_PROB_DC"] and odds_x2 <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "X2", odds_x2, prob_x2, edge_x2, "DC"
            elif edges_c["1X2"] < edge_h_c < CLF_THRESH["MAX_EDGE"] and c_ph > CLF_THRESH["MIN_PROB_HOME"] and o_h <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "H", o_h, c_ph, edge_h_c, "1X2"
            elif edges_c["1X2"] < edge_a_c < CLF_THRESH["MAX_EDGE"] and c_pa > CLF_THRESH["MIN_PROB_AWAY"] and o_a <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "A", o_a, c_pa, edge_a_c, "1X2"
            else:
                clf_skip = "No market (OU/DC/1X2) cleared its probability floor + edge band"

            if clf_pick != "NONE":
                clf_status, clf_skip = "EXECUTED", f"Approved by classifier edge filter ({clf_market})"
                b = clf_odds - 1.0
                k = (clf_prob * b - (1.0 - clf_prob)) / b if b > 0 else 0.0
                clf_stake = max(bank_clf * min(k * kelly_c, MAX_BET_FRAC), MIN_BET) if k > 0 else 0.0
                if clf_stake > 0:
                    if clf_pick == "OVER25": clf_won = int(tot > 2)
                    elif clf_pick == "1X": clf_won = int(gh >= ga)
                    elif clf_pick == "X2": clf_won = int(ga >= gh)
                    elif clf_pick == "H": clf_won = int(gh > ga)
                    elif clf_pick == "A": clf_won = int(ga > gh)
                    clf_pnl = clf_stake * (clf_odds - 1.0) if clf_won else -clf_stake
                    bank_clf += clf_pnl
                    league_mem_clf.setdefault(div, {"staked": 0.0, "pnl": 0.0})
                    league_mem_clf[div]["staked"] += clf_stake
                    league_mem_clf[div]["pnl"] += clf_pnl
                    history_clf.append({"stake": clf_stake, "pnl": clf_pnl})
                else:
                    clf_status, clf_skip = "SKIPPED_THRESHOLD", "Kelly stake sizing came out non-positive"

            web_home_note, web_away_note = "NOT_CHECKED", "NOT_CHECKED"
            llm_verdict, llm_reasoning = "NOT_CHECKED", "LLM audit disabled"
            if xg_pick != "NONE" or clf_pick != "NONE":
                if WEB_CHECK_ENABLED:
                    web_home_note = check_team_news(str(row["HomeTeam"]))
                    web_away_note = check_team_news(str(row["AwayTeam"]))
                if USE_LLM:
                    ctx = (f"{row['HomeTeam']} vs {row['AwayTeam']} | xG model: {xg_h_val:.2f}-{xg_a_val:.2f} "
                           f"pick={xg_pick} | Classifier pick={clf_pick} edge={clf_edge:.3f} | "
                           f"News home: {web_home_note} | News away: {web_away_note}")
                    llm_verdict, llm_reasoning = llm_audit(ctx)

            telemetry.append({
                "date": row["date"].strftime("%Y-%m-%d"), "season": s, "div": div,
                "home": row["HomeTeam"], "away": row["AwayTeam"], "ft_score": f"{gh}-{ga}",
                "referee": row["Referee"],
                "ref_avg_goals": round(float(row["ref_avg_goals"]), 2),
                "ref_avg_fouls": round(float(row["ref_avg_fouls"]), 2),
                "ref_avg_cards": round(float(row["ref_avg_cards"]), 2),
                "ref_home_win_pct": round(float(row["ref_hw_pct"]), 3),
                "odds_H": o_h, "odds_D": o_d, "odds_A": o_a,
                "odds_over25": o_over, "odds_under25": o_under,
                "odds_1X": round(odds_1x, 2), "odds_X2": round(odds_x2, 2),
                "mkt_prob_H": round(mkt_ph, 3), "mkt_prob_A": round(mkt_pa, 3),
                "mkt_prob_over25": round(mkt_p_over, 3),
                "xg_proj_home": round(xg_h_val, 2), "xg_proj_away": round(xg_a_val, 2),
                "xg_proj_total": round(xg_h_val + xg_a_val, 2),
                "xg_prob_H": round(p_ph, 3), "xg_prob_D": round(p_pd, 3), "xg_prob_A": round(p_pa, 3),
                "xg_prob_over25": round(p_p_over, 3),
                "xg_edge_H": round(edge_h_xg * 100, 2), "xg_edge_A": round(edge_a_xg * 100, 2),
                "xg_edge_over25": round(edge_over_xg * 100, 2),
                "xg_decision_status": xg_status, "xg_skip_reason": xg_skip,
                "xg_target_pick": xg_pick, "xg_target_odds": xg_odds, "xg_target_edge_pct": round(xg_edge * 100, 2),
                "xg_stake": round(xg_stake, 2), "xg_won": xg_won, "xg_pnl": round(xg_pnl, 2),
                "xg_bankroll_after": round(bank_xg, 2),
                "clf_prob_H": round(float(c_ph), 3), "clf_prob_D": round(float(c_pd), 3), "clf_prob_A": round(float(c_pa), 3),
                "clf_prob_over25": round(float(c_p_over), 3),
                "clf_prob_1X": round(prob_1x, 3), "clf_prob_X2": round(prob_x2, 3),
                "clf_decision_status": clf_status, "clf_skip_reason": clf_skip,
                "clf_target_market": clf_market, "clf_target_pick": clf_pick,
                "clf_target_odds": clf_odds, "clf_target_edge_pct": round(clf_edge * 100, 2),
                "clf_stake": round(clf_stake, 2), "clf_won": clf_won, "clf_pnl": round(clf_pnl, 2),
                "clf_bankroll_after": round(bank_clf, 2),
                "web_note_home": web_home_note, "web_note_away": web_away_note,
                "llm_verdict": llm_verdict, "llm_reasoning": llm_reasoning,
                "hit_o15": int(tot > 1.5), "hit_u35": int(tot < 3.5),
                "hit_1X": int(gh >= ga), "hit_X2": int(ga >= gh),
            })

    tel_df = pd.DataFrame(telemetry)
    out_csv = Path(OUTPUT_DIR) / "match_telemetry_master.csv"
    out_json = Path(OUTPUT_DIR) / "match_telemetry_master.json"
    tel_df.to_csv(out_csv, index=False)
    tel_df.to_json(out_json, orient="records", indent=2)

    print("\n" + "=" * 90)
    print("✅ UNIFIED TELEMETRY PIPELINE COMPLETE")
    print(f"   Matches evaluated:      {len(tel_df):,}")
    print("=" * 90)

    # Rebuild Dictionary using all evaluated teams to prevent overwriting missing odds teams
    latest_named_ratings = {id_to_name[tid]: round(r, 1) for tid, r in final_ratings.items() if tid in id_to_name}
    with open(Path(OUTPUT_DIR) / "latest_team_elo.json", "w") as f:
        json.dump(latest_named_ratings, f, indent=2)
    print(f"🚀 Latest team Elo ratings saved to '{OUTPUT_DIR}/latest_team_elo.json' (Contains {len(latest_named_ratings)} Teams)")

    # Save both master production model sets on full data
    full = df[df["played"]].copy()

    m_h, m_a = train_poisson_xg(full, full, features_xg)[2:4]
    m_h.save_model("master_xg_home_model.txt")
    m_a.save_model("master_xg_away_model.txt")
    with open("master_features_xg.json", "w") as f:
        json.dump(features_xg, f)

    mkt_1x2 = full[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(dtype=np.float64)
    w_1x2 = np.nan_to_num(1.0 / np.clip(np.nanmax(mkt_1x2, axis=1), 0.2, 1.0), nan=1.0)
    master_1x2 = lgb.train({"objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
                             "learning_rate": 0.05, "num_leaves": 48, "min_data_in_leaf": 150,
                             "feature_fraction": 0.7, "bagging_fraction": 0.85, "verbosity": -1, "seed": 42},
                            lgb.Dataset(full[features_1x2], label=full["y"], weight=w_1x2), num_boost_round=1500)
    master_1x2.save_model("master_1x2_model.txt")

    w_ou = np.nan_to_num(1.0 / np.clip(full["mkt_OU_over"].to_numpy(dtype=np.float64), 0.2, 1.0), nan=1.0)
    master_ou = lgb.train({"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
                            "num_leaves": 31, "min_data_in_leaf": 100, "feature_fraction": 0.7,
                            "bagging_fraction": 0.8, "verbosity": -1, "seed": 42},
                           lgb.Dataset(full[features_ou], label=full["y_ou"], weight=w_ou), num_boost_round=1500)
    master_ou.save_model("master_ou_model.txt")

    with open("master_features_1x2.json", "w") as f: json.dump(features_1x2, f)
    with open("master_features_ou.json", "w") as f: json.dump(features_ou, f)
    print("🚀 Master models and artifacts compiled.")


if __name__ == "__main__":
    raw_data = load_all_csvs(DATA_DIR)
    elo_df, final_ratings = build_elo_with_streaks(raw_data)
    featured_data = assemble_features(raw_data, elo_df)
    run_unified_simulation(featured_data, final_ratings)