"""
ov2_sim_llm.py — Walk-forward 1X2 + OU + DC betting with optional LLM verification
==================================================================================

Same as ov2_sim_fixed, but before each bet we ask a Groq LLM agent
to search the web for breaking team news and either CONFIRM or ABORT.
"""

import os
from env_loader import load_env_file
load_env_file()

import sys
import warnings
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
import random

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import lightgbm as lgb

# ---------- LLM imports ----------
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate
# ---------------------------------

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────── #
# CONFIG
# ──────────────────────────────────────────────────────────────────────────── #

DATA_DIR = "./leagues_data"        # change to your path
BANKROLL_PER_SEASON = 5000.0
MIN_BET = 20.0
KELLY_FRACTION = 0.10
MAX_BET_FRAC = 0.05

# Lowered edges to 3-4% (Standard professional target)
MIN_EDGE_OU = 0.03
MIN_EDGE_DC = 0.03
MIN_EDGE_1X2 = 0.04

# Lowered probability floors to allow underdog/value bets
MIN_PROB_OU = 0.58     # Down from 0.58
MIN_PROB_DC = 0.72     # Down from 0.72
MIN_PROB_1X2 = 0.65    # Down from 0.65
MIN_PROB_HOME = 0.45
MIN_PROB_DRAW = 0.28
MIN_PROB_AWAY = 0.45

MAX_ODDS = 15.0

TRAIN_START = 2014
TEST_START = 2016
TEST_END = 2026
ROLLING_WINDOW = None          # None = all past data

# ---------- LLM Configuration ----------
USE_LLM = False                  # Set to False to disable LLM verification
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or ""
LLM_MODEL = "qwen/qwen3.8-27b"
LLM_TEMPERATURE = 0.0
# ---------------------------------------

# ──────────────────────────────────────────────────────────────────────────── #
# 1. LOAD ALL DATA
# ──────────────────────────────────────────────────────────────────────────── #

def load_all_csvs(data_dir: str) -> pd.DataFrame:
    """Read every CSV, infer season, extract 1X2 and OU odds."""
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"❌ Directory '{data_dir}' not found. Please create it and upload your CSVs.")
        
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

    if not frames:
        raise ValueError(f"❌ No valid CSVs with 'HomeTeam' and 'AwayTeam' found in '{data_dir}'.")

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

    raw["season"] = np.where(raw["date"].dt.month >= 7,
                             raw["date"].dt.year,
                             raw["date"].dt.year - 1).astype(int)

    if "Div" in raw.columns:
        raw["div"] = raw["Div"].astype(str).str.strip()
    else:
        raw["div"] = "UNK"
        
    raw.loc[raw["div"].isin(["?", "nan", ""]), "div"] = "UNK"
    for idx in raw[raw["div"] == "UNK"].index:
        src = str(raw.at[idx, "_source"])
        if "E0" in src: raw.at[idx, "div"] = "E0"
        elif "D1" in src: raw.at[idx, "div"] = "D1"
        elif "F1" in src: raw.at[idx, "div"] = "F1"
        elif "SP1" in src or "SP" in src: raw.at[idx, "div"] = "SP1"
        elif "N1" in src: raw.at[idx, "div"] = "N1"

    raw["gh"] = pd.to_numeric(raw.get("FTHG", raw.get("HG")), errors="coerce")
    raw["ga"] = pd.to_numeric(raw.get("FTAG", raw.get("AG")), errors="coerce")
    raw["played"] = raw["gh"].notna() & raw["ga"].notna()

    raw["result"] = np.where(raw["gh"] > raw["ga"], "H",
                    np.where(raw["gh"] < raw["ga"], "A", "D"))
    raw.loc[~raw["played"], "result"] = np.nan
    raw["y"] = raw["result"].map({"H": 0, "D": 1, "A": 2}).astype("Int8")
    raw["y_ou"] = ((raw["gh"] + raw["ga"]) > 2).astype(int)

    teams = sorted(set(raw["HomeTeam"].astype(str)) | set(raw["AwayTeam"].astype(str)))
    tmap = {t: i for i, t in enumerate(teams)}
    raw["home_id"] = raw["HomeTeam"].astype(str).map(tmap).astype(int)
    raw["away_id"] = raw["AwayTeam"].astype(str).map(tmap).astype(int)

    for src, dst in [("HS","pm_hs"),("AS","pm_as"),("HST","pm_hst"),("AST","pm_ast"),
                     ("HC","pm_hc"),("AC","pm_ac"),("HF","pm_hf"),("AF","pm_af"),
                     ("HY","pm_hy"),("AY","pm_ay"),("HR","pm_hr"),("AR","pm_ar"),
                     ("HTHG","pm_hthg"),("HTAG","pm_htag")]:
        raw[dst] = pd.to_numeric(raw.get(src), errors="coerce").astype("float32")

    # 1X2 odds
    for h, d, a, prefix in [("PSH","PSD","PSA","pin"), ("B365H","B365D","B365A","b365"), ("BbMxH","BbMxD","BbMxA","bbmx"), ("AvgH","AvgD","AvgA","avg"), ("MaxH","MaxD","MaxA","max")]:
        for col, sfx in [(h,"_H"),(d,"_D"),(a,"_A")]:
            raw[f"open_{prefix}{sfx}"] = pd.to_numeric(raw.get(col), errors="coerce")

    # OU ODDS (Handles 2019+ naming change)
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
        raw[f"odds{side}"] = (raw[f"open_pin{side}"]
                              .fillna(raw[f"open_max{side}"])
                              .fillna(raw[f"open_avg{side}"])
                              .fillna(raw[f"open_b365{side}"]))

    raw = raw[raw["odds_H"].notna() & raw["odds_D"].notna() & raw["odds_A"].notna()]
    raw = raw[raw["ou_over"].notna() & raw["ou_under"].notna()]

    key = raw["div"] + "|" + raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["HomeTeam"].astype(str) + "|" + raw["AwayTeam"].astype(str)
    dups = key.duplicated(keep="first")
    if dups.any():
        print(f"  dropped {dups.sum()} duplicate fixtures")
        raw = raw[~dups].copy()

    raw = raw.sort_values(["date", "div"]).reset_index(drop=True)
    raw["match_id"] = np.arange(len(raw))

    print(f"  loaded {len(raw):,} matches | {raw['div'].nunique()} leagues | seasons {raw['season'].min()}-{raw['season'].max()}")
    print(f"  odds coverage: 1X2 {raw['odds_H'].notna().mean():.1%}, OU {raw['ou_over'].notna().mean():.1%}")
    return raw


# ──────────────────────────────────────────────────────────────────────────── #
# 2. FEATURES (same as fixed)
# ──────────────────────────────────────────────────────────────────────────── #

def build_elo(df: pd.DataFrame, k: float = 25.0, home_adv: float = 65.0,
              start: float = 1500.0) -> pd.DataFrame:
    ordered = df.sort_values("date")
    home = ordered["home_id"].to_numpy()
    away = ordered["away_id"].to_numpy()
    y = ordered["y"].to_numpy()
    ratings: Dict[int, float] = {}
    elo_h = np.empty(len(ordered), dtype=np.float32)
    elo_a = np.empty(len(ordered), dtype=np.float32)
    for i in range(len(ordered)):
        rh = ratings.get(int(home[i]), start)
        ra = ratings.get(int(away[i]), start)
        elo_h[i], elo_a[i] = rh, ra
        if pd.isna(y[i]):
            continue
        e = 1.0 / (1.0 + 10.0 ** (-((rh + home_adv) - ra) / 400.0))
        s = 1.0 if y[i] == 0 else (0.5 if y[i] == 1 else 0.0)
        d = k * (s - e)
        ratings[int(home[i])] = rh + d
        ratings[int(away[i])] = ra - d
    return pd.DataFrame({
        "match_id": ordered["match_id"].to_numpy(),
        "elo_home": elo_h, "elo_away": elo_a,
        "elo_diff": (elo_h - elo_a).astype(np.float32),
    })


def build_form(df: pd.DataFrame, windows: Tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    played = df[df["played"]].copy()
    def side(is_home: bool):
        me, opp = ("home", "away") if is_home else ("away", "home")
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
    long = long.sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)
    roll_cols = ["gf", "ga", "gd", "pts", "won", "sf", "sa", "stf", "sta"]
    g = long.groupby("team_id", sort=False)
    lagged = g[roll_cols].shift(1).astype(np.float32)
    pieces = [pd.DataFrame({"match_id": long["match_id"], "is_home": long["is_home"]})]
    for w in windows:
        r = lagged.groupby(long["team_id"]).rolling(w, min_periods=3).mean()
        r = r.reset_index(level=0, drop=True).sort_index()
        r.columns = [f"{c}_r{w}" for c in roll_cols]
        pieces.append(r.astype(np.float32))
    prev = g["date"].shift(1)
    pieces.append(pd.DataFrame({
        "rest_days": ((long["date"] - prev).dt.total_seconds() / 86400).astype(np.float32)
    }))
    form = pd.concat(pieces, axis=1)
    home_form = form[form["is_home"] == 1].drop(columns=["is_home"]).copy()
    away_form = form[form["is_home"] == 0].drop(columns=["is_home"]).copy()
    hcols = {c: f"h_{c}" for c in home_form.columns if c != "match_id"}
    acols = {c: f"a_{c}" for c in away_form.columns if c != "match_id"}
    home_form = home_form.rename(columns=hcols)
    away_form = away_form.rename(columns=acols)
    merged = df[["match_id"]].merge(home_form, on="match_id", how="left")
    merged = merged.merge(away_form, on="match_id", how="left")
    for c in roll_cols:
        for w in windows:
            h, a = f"h_{c}_r{w}", f"a_{c}_r{w}"
            if h in merged.columns and a in merged.columns:
                merged[f"d_{c}_r{w}"] = (merged[h] - merged[a]).astype(np.float32)
    return merged


def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    odds = df[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
    valid = np.isfinite(odds).all(axis=1) & (odds > 1.0).all(axis=1)
    raw_prob = np.full_like(odds, np.nan)
    if valid.any():
        inv = 1.0 / odds[valid]
        raw_prob[valid] = inv / inv.sum(axis=1, keepdims=True)
    out = pd.DataFrame({
        "match_id": df["match_id"].to_numpy(),
        "mkt_H": raw_prob[:, 0].astype(np.float32),
        "mkt_D": raw_prob[:, 1].astype(np.float32),
        "mkt_A": raw_prob[:, 2].astype(np.float32),
        "has_odds": valid.astype(np.uint8),
        "mkt_overround": np.where(valid, (1.0 / odds).sum(axis=1) - 1.0, np.nan).astype(np.float32),
    })
    out["mkt_fav_margin"] = (out["mkt_H"] - out["mkt_A"]).astype(np.float32)

    ou_over = df["ou_over"].to_numpy(dtype=np.float64)
    ou_under = df["ou_under"].to_numpy(dtype=np.float64)
    valid_ou = np.isfinite(ou_over) & np.isfinite(ou_under) & (ou_over > 1.0) & (ou_under > 1.0)
    mkt_over = np.full(len(df), np.nan, dtype=np.float32)
    if valid_ou.any():
        inv_over = 1.0 / ou_over[valid_ou]
        inv_under = 1.0 / ou_under[valid_ou]
        total = inv_over + inv_under
        mkt_over[valid_ou] = (inv_over / total).astype(np.float32)
    out["mkt_OU_over"] = mkt_over
    out["mkt_OU_under"] = 1.0 - mkt_over
    return out


def assemble_features(df: pd.DataFrame) -> pd.DataFrame:
    print("  building Elo...")
    elo = build_elo(df)
    print("  building form...")
    form = build_form(df)
    print("  building market features...")
    mkt = build_market_features(df)

    feats = df[["match_id", "date", "season", "div", "home_id", "away_id",
                "HomeTeam", "AwayTeam", "gh", "ga", "y", "y_ou", "played",
                "odds_H", "odds_D", "odds_A", "ou_over", "ou_under", "result"]].copy()
    feats = feats.merge(elo, on="match_id", how="left")
    feats = feats.merge(form, on="match_id", how="left")
    feats = feats.merge(mkt, on="match_id", how="left")
    feats["month"] = feats["date"].dt.month.astype(np.int8)
    feats["dow"] = feats["date"].dt.dayofweek.astype(np.int8)
    feats["div_code"] = feats["div"].astype("category")
    return feats


def feature_cols(df: pd.DataFrame, target: str = "1X2") -> List[str]:
    banned = {
        "match_id", "y", "y_ou", "gh", "ga", "played", "odds_H", "odds_D", "odds_A",
        "ou_over", "ou_under", "season", "home_id", "away_id", "result", "div_code"
    }
    extra = {"mkt_OU_over", "mkt_OU_under"} if target == "OU" else set()
    cols = []
    for c in df.columns:
        if c in banned or c.startswith("pm_") or c in ("HomeTeam", "AwayTeam", "div", "date"):
            continue
        if c in extra or pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


# ──────────────────────────────────────────────────────────────────────────── #
# 3. MODEL TRAINING WITH CALIBRATION
# ──────────────────────────────────────────────────────────────────────────── #

def train_and_predict(train: pd.DataFrame, test: pd.DataFrame,
                      features: List[str], target: str = "y",
                      calibrate: bool = True) -> np.ndarray:
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression

    X = train[features].copy()
    y = train[target].copy()

    if calibrate and len(train) > 1000:
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, random_state=42)
    else:
        X_tr, X_val, y_tr, y_val = X, None, y, None

    if target == "y":
        mkt = train[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(dtype=np.float64)
        max_p = np.nanmax(mkt, axis=1)
        w = 1.0 / np.clip(max_p, 0.2, 1.0)
        w = np.nan_to_num(w, nan=1.0)
        if X_val is not None:
            w_tr = w[:len(X_tr)]
            w_val = w[len(X_tr):]
        else:
            w_tr = w
    else:
        mkt_over = train["mkt_OU_over"].to_numpy(dtype=np.float64)
        w = 1.0 / np.clip(mkt_over, 0.2, 1.0)
        w = np.nan_to_num(w, nan=1.0)
        if X_val is not None:
            w_tr = w[:len(X_tr)]
            w_val = w[len(X_tr):]
        else:
            w_tr = w

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    if X_val is not None:
        dvalid = lgb.Dataset(X_val, label=y_val, weight=w_val, reference=dtrain)
    else:
        dvalid = None

    if target == "y":
        params = {
            "objective": "multiclass", "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.05, "num_leaves": 48,
            "min_data_in_leaf": 150, "feature_fraction": 0.7,
            "bagging_fraction": 0.85, "bagging_freq": 1,
            "lambda_l1": 0.3, "lambda_l2": 8.0,
            "verbosity": -1, "seed": 42,
        }
    else:
        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05, "num_leaves": 31,
            "min_data_in_leaf": 100, "feature_fraction": 0.7,
            "bagging_fraction": 0.8, "bagging_freq": 1,
            "lambda_l1": 0.1, "lambda_l2": 5.0,
            "verbosity": -1, "seed": 42,
        }

    booster = lgb.train(params, dtrain, num_boost_round=2000,
                        valid_sets=[dvalid] if dvalid else None,
                        callbacks=[lgb.early_stopping(100, verbose=False),
                                   lgb.log_evaluation(0)])

    if target == "y":
        proba_raw = booster.predict(test[features], num_iteration=booster.best_iteration)
    else:
        proba_raw = booster.predict(test[features], num_iteration=booster.best_iteration)
        proba_raw = np.column_stack((1 - proba_raw, proba_raw))

    if calibrate and X_val is not None:
        if target == "y":
            val_preds = booster.predict(X_val, num_iteration=booster.best_iteration)
            cal_proba = np.zeros_like(proba_raw)
            for c in range(3):
                lr = LogisticRegression(C=1e-2, solver='lbfgs')
                lr.fit(val_preds[:, c].reshape(-1, 1), (y_val == c).astype(int))
                cal_proba[:, c] = lr.predict_proba(proba_raw[:, c].reshape(-1, 1))[:, 1]
            cal_proba = cal_proba / cal_proba.sum(axis=1, keepdims=True)
            return cal_proba
        else:
            val_preds = booster.predict(X_val, num_iteration=booster.best_iteration)
            lr = LogisticRegression(C=1e-2, solver='lbfgs')
            lr.fit(val_preds.reshape(-1, 1), y_val)
            over_proba = lr.predict_proba(proba_raw[:, 1].reshape(-1, 1))[:, 1]
            return np.column_stack((1 - over_proba, over_proba))
    else:
        return proba_raw


# ──────────────────────────────────────────────────────────────────────────── #
# 4. LLM VERIFICATION (MANUAL PIPELINE - UNBREAKABLE)
# ──────────────────────────────────────────────────────────────────────────── #

def setup_llm_agent(api_key: str, model: str = "llama3-70b-8192", temperature: float = 0.0):
    """Initialize Groq LLM and DuckDuckGo directly."""
    if not api_key or api_key == "gsk_your_key_here":
        print("⚠️  No valid GROQ_API_KEY found. LLM verification disabled.")
        return None, None

    llm = ChatGroq(temperature=temperature, model_name=model, api_key=api_key)
    search_tool = DuckDuckGoSearchRun()
    return llm, search_tool


REASONING_PROMPT = PromptTemplate.from_template("""
You are a senior sports betting risk officer.
We are considering a bet on: {team} against {opponent}.

Here is the latest breaking news and injury reports from the web regarding {team}:
---
{search_results}
---

Based ONLY on the news above, evaluate the risk:
1. Is the regular starting goalkeeper or top goal scorer injured/suspended?
2. Has the manager indicated they will rotate or rest key starters?
3. Is the club in severe internal crisis?

If you see ANY of these red flags in the news text, reply on the final line:
DECISION: ABORT - [Brief 1-sentence reason]

If the squad is healthy and normal based on the news, reply on the final line:
DECISION: CONFIRM - Clear to bet
""")

def llm_verify_bet(home_team: str, away_team: str, pick_label: str, llm_setup) -> bool:
    """
    Manually searches the web and feeds the results to the LLM to verify the bet.
    Returns True if CONFIRMED, False if ABORTED.
    """
    if llm_setup is None or llm_setup == (None, None):
        return True   # Proceed blindly if LLM is disabled

    llm, search_tool = llm_setup

    # Determine which team to investigate
    if pick_label in ("H", "1X", "OVER25", "UNDER25"):
        target_team = home_team
        opponent_team = away_team
    elif pick_label in ("A", "X2"):
        target_team = away_team
        opponent_team = home_team
    else:  # DRAW
        target_team = f"{home_team} and {away_team}"
        opponent_team = "each other"

    try:
        time.sleep(0.2)
        # 1. Force the search query programmatically
        query = f"{target_team} football injury news starting lineup rotation today"
        search_results = search_tool.invoke(query)

        # 2. Feed the search results directly into the LLM prompt
        prompt_text = REASONING_PROMPT.format(
            team=target_team,
            opponent=opponent_team,
            search_results=search_results
        )

        # 3. Get the verdict
        result = llm.invoke(prompt_text)
        final_answer = result.content

        # 4. Parse the answer
        if "CONFIRM" in final_answer.upper():
            print(f"   ✅ LLM VERDICT: CONFIRM ({target_team})")
            return True
        elif "ABORT" in final_answer.upper():
            print(f"   ❌ LLM VERDICT: ABORT ({target_team})")
            return False
        else:
            print(f"   ⚠️ LLM response unclear, defaulting to ABORT.")
            return False

    except Exception as e:
        print(f"   ⚠️ LLM execution error: {e}. Aborting bet out of caution.")
        return False


# ──────────────────────────────────────────────────────────────────────────── #
# 5. BETTING ENGINE — Waterfall with LLM override
# ──────────────────────────────────────────────────────────────────────────── #

CLASS_NAMES = ("H", "D", "A")

def kelly_stake(bankroll: float, prob: float, odds: float) -> float:
    b = odds - 1.0
    if b <= 0:
        return 0.0
    k = (prob * b - (1 - prob)) / b
    if k <= 0:
        return 0.0
    stake = bankroll * min(k * KELLY_FRACTION, MAX_BET_FRAC)
    return max(stake, MIN_BET)


def simulate_season(test: pd.DataFrame,
                    proba_1x2: np.ndarray,
                    proba_ou: np.ndarray,
                    bankroll: float = BANKROLL_PER_SEASON,
                    llm_agent=None) -> pd.DataFrame:
    """
    Same as fixed version, but before finalizing a bet we call llm_verify_bet.
    If the LLM returns False, we skip the bet.
    """
    bank = bankroll
    bets = []

    odds_1x2 = test[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
    ou_over_odds = test["ou_over"].to_numpy(dtype=np.float64)
    ou_under_odds = test["ou_under"].to_numpy(dtype=np.float64)

    odds_1x = 1.0 / ((1.0 / odds_1x2[:, 0]) + (1.0 / odds_1x2[:, 1]))
    odds_x2 = 1.0 / ((1.0 / odds_1x2[:, 1]) + (1.0 / odds_1x2[:, 2]))

    mkt_over = 1.0 / ou_over_odds
    mkt_under = 1.0 / ou_under_odds
    total_ou = mkt_over + mkt_under
    mkt_over_prob = mkt_over / total_ou
    mkt_under_prob = mkt_under / total_ou

    y_1x2 = test["y"].to_numpy()
    y_ou = test["y_ou"].to_numpy()

    for i in range(len(test)):
        if bank < MIN_BET:
            break

        # -------- Stage 1: Over/Under --------
        over_prob = proba_ou[i, 1]
        under_prob = proba_ou[i, 0]
        edge_over = over_prob / mkt_over_prob[i] - 1.0 if mkt_over_prob[i] > 0 else -1.0
        edge_under = under_prob / mkt_under_prob[i] - 1.0 if mkt_under_prob[i] > 0 else -1.0

        bet_placed = False
        if edge_over > MIN_EDGE_OU and over_prob > MIN_PROB_OU:
            odds = ou_over_odds[i]
            if odds <= MAX_ODDS:
                stake = kelly_stake(bank, over_prob, odds)
                if stake >= MIN_BET and stake <= bank:
                    # ---- LLM CHECK ----
                    if llm_agent is not None and USE_LLM:
                        if not llm_verify_bet(test.iloc[i]["HomeTeam"], test.iloc[i]["AwayTeam"], "OVER25", llm_agent):
                            continue   # skip this bet
                    # ---- place bet ----
                    won = (y_ou[i] == 1)
                    pnl = stake * (odds - 1.0) if won else -stake
                    bank += pnl
                    bets.append({
                        "date": test.iloc[i]["date"],
                        "div": test.iloc[i]["div"],
                        "home": test.iloc[i]["HomeTeam"],
                        "away": test.iloc[i]["AwayTeam"],
                        "pick": "OVER25",
                        "actual": "OVER" if y_ou[i] == 1 else "UNDER",
                        "prob": round(over_prob, 3),
                        "odds": round(odds, 2),
                        "edge": round(edge_over * 100, 1),
                        "stake": stake,
                        "won": int(won),
                        "pnl": round(pnl, 2),
                        "bank": round(bank, 2),
                        "market": "OU",
                    })
                    bet_placed = True
        if not bet_placed and edge_under > MIN_EDGE_OU and under_prob > MIN_PROB_OU:
            odds = ou_under_odds[i]
            if odds <= MAX_ODDS:
                stake = kelly_stake(bank, under_prob, odds)
                if stake >= MIN_BET and stake <= bank:
                    if llm_agent is not None and USE_LLM:
                        if not llm_verify_bet(test.iloc[i]["HomeTeam"], test.iloc[i]["AwayTeam"], "UNDER25", llm_agent):
                            continue
                    won = (y_ou[i] == 0)
                    pnl = stake * (odds - 1.0) if won else -stake
                    bank += pnl
                    bets.append({
                        "date": test.iloc[i]["date"],
                        "div": test.iloc[i]["div"],
                        "home": test.iloc[i]["HomeTeam"],
                        "away": test.iloc[i]["AwayTeam"],
                        "pick": "UNDER25",
                        "actual": "UNDER" if y_ou[i] == 0 else "OVER",
                        "prob": round(under_prob, 3),
                        "odds": round(odds, 2),
                        "edge": round(edge_under * 100, 1),
                        "stake": stake,
                        "won": int(won),
                        "pnl": round(pnl, 2),
                        "bank": round(bank, 2),
                        "market": "OU",
                    })
                    bet_placed = True

        # -------- Stage 2: Double Chance --------
        if not bet_placed:
            home_prob = proba_1x2[i, 0]
            draw_prob = proba_1x2[i, 1]
            away_prob = proba_1x2[i, 2]

            prob_1x = home_prob + draw_prob
            prob_x2 = draw_prob + away_prob

            mkt_1x = 1.0 / odds_1x[i]
            mkt_x2 = 1.0 / odds_x2[i]
            edge_1x = prob_1x / mkt_1x - 1.0 if mkt_1x > 0 else -1.0
            edge_x2 = prob_x2 / mkt_x2 - 1.0 if mkt_x2 > 0 else -1.0

            if edge_1x > MIN_EDGE_DC and prob_1x > MIN_PROB_DC:
                odds = odds_1x[i]
                if odds <= MAX_ODDS:
                    stake = kelly_stake(bank, prob_1x, odds)
                    if stake >= MIN_BET and stake <= bank:
                        if llm_agent is not None and USE_LLM:
                            if not llm_verify_bet(test.iloc[i]["HomeTeam"], test.iloc[i]["AwayTeam"], "1X", llm_agent):
                                continue
                        won = (y_1x2[i] in (0, 1))
                        pnl = stake * (odds - 1.0) if won else -stake
                        bank += pnl
                        bets.append({
                            "date": test.iloc[i]["date"],
                            "div": test.iloc[i]["div"],
                            "home": test.iloc[i]["HomeTeam"],
                            "away": test.iloc[i]["AwayTeam"],
                            "pick": "1X",
                            "actual": CLASS_NAMES[int(y_1x2[i])],
                            "prob": round(prob_1x, 3),
                            "odds": round(odds, 2),
                            "edge": round(edge_1x * 100, 1),
                            "stake": stake,
                            "won": int(won),
                            "pnl": round(pnl, 2),
                            "bank": round(bank, 2),
                            "market": "DC",
                        })
                        bet_placed = True
            if not bet_placed and edge_x2 > MIN_EDGE_DC and prob_x2 > MIN_PROB_DC:
                odds = odds_x2[i]
                if odds <= MAX_ODDS:
                    stake = kelly_stake(bank, prob_x2, odds)
                    if stake >= MIN_BET and stake <= bank:
                        if llm_agent is not None and USE_LLM:
                            if not llm_verify_bet(test.iloc[i]["HomeTeam"], test.iloc[i]["AwayTeam"], "X2", llm_agent):
                                continue
                        won = (y_1x2[i] in (1, 2))
                        pnl = stake * (odds - 1.0) if won else -stake
                        bank += pnl
                        bets.append({
                            "date": test.iloc[i]["date"],
                            "div": test.iloc[i]["div"],
                            "home": test.iloc[i]["HomeTeam"],
                            "away": test.iloc[i]["AwayTeam"],
                            "pick": "X2",
                            "actual": CLASS_NAMES[int(y_1x2[i])],
                            "prob": round(prob_x2, 3),
                            "odds": round(odds, 2),
                            "edge": round(edge_x2 * 100, 1),
                            "stake": stake,
                            "won": int(won),
                            "pnl": round(pnl, 2),
                            "bank": round(bank, 2),
                            "market": "DC",
                        })
                        bet_placed = True

        # -------- Stage 3: 1X2 --------
        if not bet_placed:
            home_prob = proba_1x2[i, 0]
            draw_prob = proba_1x2[i, 1]
            away_prob = proba_1x2[i, 2]

            mkt_h = 1.0 / odds_1x2[i, 0]
            mkt_d = 1.0 / odds_1x2[i, 1]
            mkt_a = 1.0 / odds_1x2[i, 2]

            if (home_prob > MIN_PROB_HOME and
                (edge_h := home_prob / mkt_h - 1.0) > MIN_EDGE_1X2 and
                home_prob > MIN_PROB_1X2):
                odds = odds_1x2[i, 0]
                if odds <= MAX_ODDS:
                    stake = kelly_stake(bank, home_prob, odds)
                    if stake >= MIN_BET and stake <= bank:
                        if llm_agent is not None and USE_LLM:
                            if not llm_verify_bet(test.iloc[i]["HomeTeam"], test.iloc[i]["AwayTeam"], "H", llm_agent):
                                continue
                        won = (y_1x2[i] == 0)
                        pnl = stake * (odds - 1.0) if won else -stake
                        bank += pnl
                        bets.append({
                            "date": test.iloc[i]["date"],
                            "div": test.iloc[i]["div"],
                            "home": test.iloc[i]["HomeTeam"],
                            "away": test.iloc[i]["AwayTeam"],
                            "pick": "H",
                            "actual": CLASS_NAMES[int(y_1x2[i])],
                            "prob": round(home_prob, 3),
                            "odds": round(odds, 2),
                            "edge": round(edge_h * 100, 1),
                            "stake": stake,
                            "won": int(won),
                            "pnl": round(pnl, 2),
                            "bank": round(bank, 2),
                            "market": "1X2",
                        })
                        bet_placed = True
            if not bet_placed and (draw_prob > MIN_PROB_DRAW and
                                   (edge_d := draw_prob / mkt_d - 1.0) > MIN_EDGE_1X2 and
                                   draw_prob > MIN_PROB_1X2):
                odds = odds_1x2[i, 1]
                if odds <= MAX_ODDS:
                    stake = kelly_stake(bank, draw_prob, odds)
                    if stake >= MIN_BET and stake <= bank:
                        if llm_agent is not None and USE_LLM:
                            if not llm_verify_bet(test.iloc[i]["HomeTeam"], test.iloc[i]["AwayTeam"], "D", llm_agent):
                                continue
                        won = (y_1x2[i] == 1)
                        pnl = stake * (odds - 1.0) if won else -stake
                        bank += pnl
                        bets.append({
                            "date": test.iloc[i]["date"],
                            "div": test.iloc[i]["div"],
                            "home": test.iloc[i]["HomeTeam"],
                            "away": test.iloc[i]["AwayTeam"],
                            "pick": "D",
                            "actual": CLASS_NAMES[int(y_1x2[i])],
                            "prob": round(draw_prob, 3),
                            "odds": round(odds, 2),
                            "edge": round(edge_d * 100, 1),
                            "stake": stake,
                            "won": int(won),
                            "pnl": round(pnl, 2),
                            "bank": round(bank, 2),
                            "market": "1X2",
                        })
                        bet_placed = True
            if not bet_placed and (away_prob > MIN_PROB_AWAY and
                                   (edge_a := away_prob / mkt_a - 1.0) > MIN_EDGE_1X2 and
                                   away_prob > MIN_PROB_1X2):
                odds = odds_1x2[i, 2]
                if odds <= MAX_ODDS:
                    stake = kelly_stake(bank, away_prob, odds)
                    if stake >= MIN_BET and stake <= bank:
                        if llm_agent is not None and USE_LLM:
                            if not llm_verify_bet(test.iloc[i]["HomeTeam"], test.iloc[i]["AwayTeam"], "A", llm_agent):
                                continue
                        won = (y_1x2[i] == 2)
                        pnl = stake * (odds - 1.0) if won else -stake
                        bank += pnl
                        bets.append({
                            "date": test.iloc[i]["date"],
                            "div": test.iloc[i]["div"],
                            "home": test.iloc[i]["HomeTeam"],
                            "away": test.iloc[i]["AwayTeam"],
                            "pick": "A",
                            "actual": CLASS_NAMES[int(y_1x2[i])],
                            "prob": round(away_prob, 3),
                            "odds": round(odds, 2),
                            "edge": round(edge_a * 100, 1),
                            "stake": stake,
                            "won": int(won),
                            "pnl": round(pnl, 2),
                            "bank": round(bank, 2),
                            "market": "1X2",
                        })
                        bet_placed = True

    return pd.DataFrame(bets)


# ──────────────────────────────────────────────────────────────────────────── #
# 6. WALK-FORWARD LOOP with LLM agent
# ──────────────────────────────────────────────────────────────────────────── #

def run_walk_forward(feats: pd.DataFrame):
    # Setup LLM agent if enabled
    if USE_LLM:
        llm_setup = setup_llm_agent(GROQ_API_KEY, model=LLM_MODEL, temperature=LLM_TEMPERATURE)
        if llm_setup == (None, None):
            print("⚠️  LLM setup failed. Proceeding without LLM verification.")
    else:
        llm_setup = None

    features_1x2 = feature_cols(feats, target="1X2")
    features_ou = feature_cols(feats, target="OU")

    def clean_features(df, feats_list):
        keep = []
        for f in feats_list:
            if f not in df.columns:
                continue
            if df[f].nunique(dropna=False) < 2:
                continue
            if df[f].isna().all():
                continue
            keep.append(f)
        return keep

    features_1x2 = clean_features(feats, features_1x2)
    features_ou = clean_features(feats, features_ou)

    print(f"\n  Features: 1X2 = {len(features_1x2)}, OU = {len(features_ou)}")
    if USE_LLM and llm_setup is not None and llm_setup != (None, None):
      print(f"  LLM verification ENABLED (Groq + DuckDuckGo)")

    all_bets = []
    season_log = []

    seasons = sorted(feats[feats["played"]]["season"].unique())
    test_seasons = [s for s in seasons if TEST_START <= s <= TEST_END]

    print(f"\n{'='*90}")
    print(f"  WALK-FORWARD FIXED + LLM SIMULATION")
    print(f"  Bankroll per season: £{BANKROLL_PER_SEASON:,.0f}")
    print(f"  Min bet: £{MIN_BET:.0f} | Kelly fraction: {KELLY_FRACTION} | Max bet: {MAX_BET_FRAC*100:.0f}%")
    print(f"  Edge thresholds: OU {MIN_EDGE_OU*100:.0f}%, DC {MIN_EDGE_DC*100:.0f}%, 1X2 {MIN_EDGE_1X2*100:.0f}%")
    print(f"  Probability thresholds: OU {MIN_PROB_OU:.2f}, DC {MIN_PROB_DC:.2f}, 1X2 {MIN_PROB_1X2:.2f}")
    print(f"{'='*90}\n")

    for season in test_seasons:
        train = feats[(feats["season"] < season) & (feats["played"])].copy()
        if ROLLING_WINDOW is not None:
            min_season = season - ROLLING_WINDOW
            train = train[train["season"] >= min_season]

        test = feats[(feats["season"] == season) & (feats["played"])].copy()

        if len(train) < 500:
            print(f"  season {season}/{season+1}: skipped (only {len(train)} training rows)")
            continue
        if test.empty:
            continue

        print(f"  ┌─ SEASON {season}/{season+1} ─────────────────────────────────────")
        print(f"  │  training: {len(train):,} matches from {int(train['season'].min())}/{int(train['season'].min())+1}"
              f" to {int(train['season'].max())}/{int(train['season'].max())+1}")
        print(f"  │  testing:  {len(test):,} matches")

        print("  │  Training 1X2 model...")
        proba_1x2 = train_and_predict(train, test, features_1x2, target="y", calibrate=True)

        print("  │  Training OU model...")
        proba_ou = train_and_predict(train, test, features_ou, target="y_ou", calibrate=True)

        bet_log = simulate_season(test, proba_1x2, proba_ou, bankroll=BANKROLL_PER_SEASON, llm_agent=llm_setup)

        if bet_log.empty:
            print(f"  │  no qualifying bets this season")
            print(f"  └{'─'*60}\n")
            continue

        n_bets = len(bet_log)
        n_won = int(bet_log["won"].sum())
        total_staked = bet_log["stake"].sum()
        total_pnl = bet_log["pnl"].sum()
        final_bank = bet_log["bank"].iloc[-1]
        roi = total_pnl / total_staked * 100 if total_staked > 0 else 0
        accuracy = n_won / n_bets * 100 if n_bets > 0 else 0
        avg_odds = bet_log["odds"].mean()
        avg_edge = bet_log["edge"].mean()

        all_correct = (proba_1x2.argmax(axis=1) == test["y"].to_numpy())
        model_accuracy = float(all_correct.mean()) * 100

        print(f"  │")
        print(f"  │  Starting bank:  £{BANKROLL_PER_SEASON:>10,.2f}")
        print(f"  │  Final bank:     £{final_bank:>10,.2f}  ({'▲' if total_pnl >= 0 else '▼'} £{abs(total_pnl):,.2f})")
        print(f"  │  Total staked:   £{total_staked:>10,.2f}")
        print(f"  │  ROI:            {roi:>+9.1f}%")
        print(f"  │  Bets placed:    {n_bets:>5} / {len(test)} matches ({n_bets/len(test)*100:.0f}%)")
        print(f"  │  Bets won:       {n_won:>5} / {n_bets}  ({accuracy:.1f}%)")
        print(f"  │  Model accuracy: {model_accuracy:.1f}% (1X2 on all {len(test)} matches)")
        print(f"  │  Avg odds:       {avg_odds:.2f}")
        print(f"  │  Avg edge:       {avg_edge:.1f}%")
        pick_counts = bet_log["pick"].value_counts()
        picks_str = "  ".join(f"{k}:{v}" for k, v in sorted(pick_counts.items()))
        print(f"  │  Selections:     {picks_str}")
        print(f"  └{'─'*60}\n")

        bet_log["season"] = season
        all_bets.append(bet_log)
        season_log.append({
            "season": f"{season}/{season+1}",
            "start_bank": BANKROLL_PER_SEASON,
            "final_bank": round(final_bank, 2),
            "pnl": round(total_pnl, 2),
            "total_staked": round(total_staked, 2),
            "roi_pct": round(roi, 1),
            "n_matches": len(test),
            "n_bets": n_bets,
            "bet_pct": round(n_bets / len(test) * 100, 1),
            "bets_won": n_won,
            "bet_accuracy": round(accuracy, 1),
            "model_accuracy": round(model_accuracy, 1),
            "avg_odds": round(avg_odds, 2),
            "avg_edge": round(avg_edge, 1),
            "train_matches": len(train),
        })

    if not season_log:
        print("  No seasons produced bets.")
        return

    sl = pd.DataFrame(season_log)
    all_b = pd.concat(all_bets, ignore_index=True) if all_bets else pd.DataFrame()

    print(f"\n{'='*90}")
    print(f"  SEASON SUMMARY")
    print(f"{'='*90}")
    print(sl.to_string(index=False))

    total_pnl = sl["pnl"].sum()
    total_staked = sl["total_staked"].sum()
    total_bets = int(sl["n_bets"].sum())
    total_won = int(sl["bets_won"].sum())
    winning_seasons = int((sl["pnl"] > 0).sum())

    print(f"\n{'─'*90}")
    print(f"  TOTALS across {len(sl)} seasons:")
    print(f"    Total P&L:        £{total_pnl:>+10,.2f}")
    print(f"    Total staked:     £{total_staked:>10,.2f}")
    print(f"    Overall ROI:      {total_pnl/total_staked*100:>+9.1f}%")
    print(f"    Bets placed:      {total_bets:>5}")
    print(f"    Bets won:         {total_won:>5} ({total_won/total_bets*100:.1f}%)")
    print(f"    Winning seasons:  {winning_seasons} / {len(sl)}")
    print(f"    Mean season ROI:  {sl['roi_pct'].mean():>+.1f}%")
    print(f"{'─'*90}")

    out_dir = Path("./sim_output_llm")
    out_dir.mkdir(exist_ok=True)
    sl.to_csv(out_dir / "season_summary_llm.csv", index=False)
    if len(all_b):
        all_b.to_csv(out_dir / "all_bets_llm.csv", index=False)
    print(f"\n  Saved to {out_dir}/")

    return sl, all_b

def train_and_save_master_models(feats: pd.DataFrame):
    print("\n=======================================================")
    print("🧠 TRAINING MASTER PRODUCTION MODELS (ALL DATA)")
    print("=======================================================")

    # 1. Filter for all completed matches
    train_data = feats[feats["played"] == True].copy()
    print(f"Training on {len(train_data):,} historical matches...")

    # 2. Get feature columns
    features_1x2 = feature_cols(feats, target="1X2")
    features_ou = feature_cols(feats, target="OU")

    # Clean features (remove empty/static columns)
    features_1x2 = [f for f in features_1x2 if f in train_data.columns and train_data[f].nunique() > 1]
    features_ou = [f for f in features_ou if f in train_data.columns and train_data[f].nunique() > 1]

    # 3. Save the exact feature lists so the live script uses the same columns
    import json
    with open("master_features_1x2.json", "w") as f:
        json.dump(features_1x2, f)
    with open("master_features_ou.json", "w") as f:
        json.dump(features_ou, f)

    # 4. Train the 1X2 Master Model
    print("⏳ Training 1X2 Master Model...")
    mkt_1x2 = train_data[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(dtype=np.float64)
    w_1x2 = 1.0 / np.clip(np.nanmax(mkt_1x2, axis=1), 0.2, 1.0)
    w_1x2 = np.nan_to_num(w_1x2, nan=1.0)

    dtrain_1x2 = lgb.Dataset(train_data[features_1x2], label=train_data["y"], weight=w_1x2)
    params_1x2 = {
        "objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
        "learning_rate": 0.05, "num_leaves": 48, "min_data_in_leaf": 150,
        "feature_fraction": 0.7, "bagging_fraction": 0.85, "bagging_freq": 1,
        "lambda_l1": 0.3, "lambda_l2": 8.0, "verbosity": -1, "seed": 42
    }
    master_1x2 = lgb.train(params_1x2, dtrain_1x2, num_boost_round=1500)
    master_1x2.save_model("master_1x2_model.txt")
    print("✅ Saved 'master_1x2_model.txt'")

    # 5. Train the Over/Under Master Model
    print("⏳ Training OU Master Model...")
    w_ou = 1.0 / np.clip(train_data["mkt_OU_over"].to_numpy(dtype=np.float64), 0.2, 1.0)
    w_ou = np.nan_to_num(w_ou, nan=1.0)

    dtrain_ou = lgb.Dataset(train_data[features_ou], label=train_data["y_ou"], weight=w_ou)
    params_ou = {
        "objective": "binary", "metric": "binary_logloss",
        "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 100,
        "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l1": 0.1, "lambda_l2": 5.0, "verbosity": -1, "seed": 42
    }
    master_ou = lgb.train(params_ou, dtrain_ou, num_boost_round=1500)
    master_ou.save_model("master_ou_model.txt")
    print("✅ Saved 'master_ou_model.txt'")
    print("🚀 Master setup complete. Ready for live inference.")

# ──────────────────────────────────────────────────────────────────────────── #
# MAIN
# ──────────────────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    print("Loading data...")
    raw = load_all_csvs(DATA_DIR)
    print("Building features...")
    feats = assemble_features(raw)
    print("Running walk-forward simulation...")
    run_walk_forward(feats)
    print("Running walk-forward fixed simulation with LLM integration...")
    train_and_save_master_models(feats)