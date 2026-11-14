"""
ov2_sim_llm.py — Walk-forward Poisson xG Engine
===============================================
Upgrades:
1. Referee Bias Profiling (Cards, Fouls, Goals, HW%)
2. Algorithmic League Rating (Dynamic Trust Multiplier)
3. Maximum Odds & Edge Chokeholds
"""

import os
import sys
import warnings
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import lightgbm as lgb

from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────── #
# CONFIG
# ──────────────────────────────────────────────────────────────────────────── #

DATA_DIR = "./leagues_data"
BANKROLL_PER_SEASON = 5000.0
MIN_BET = 20.0
KELLY_FRACTION = 0.10
MAX_BET_FRAC = 0.05

# Tightened edge thresholds based on X-Ray
MIN_EDGE_OU = 0.03
MIN_EDGE_DC = 0.03
MIN_EDGE_1X2 = 0.06

# Ceilings to prevent overconfidence and underdog traps
MAX_EDGE = 0.08
MAX_ODDS = 2.80

MIN_PROB_OU = 0.7
MIN_PROB_DC = 0.60
MIN_PROB_1X2 = 0.70
MIN_PROB_HOME = 0.6
MIN_PROB_DRAW = 0.28
MIN_PROB_AWAY = 0.42

TRAIN_START = 2014
TEST_START = 2016
TEST_END = 2026
ROLLING_WINDOW = None

USE_LLM = False
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "gsk_your_key_here")
LLM_MODEL = "qwen/qwen3.8-27b"
LLM_TEMPERATURE = 0.0

# ──────────────────────────────────────────────────────────────────────────── #
# 1. LOAD ALL DATA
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

    if "Div" in raw.columns:
        raw["div"] = raw["Div"].astype(str).str.strip()
    else:
        raw["div"] = "UNK"

    raw["gh"] = pd.to_numeric(raw.get("FTHG", raw.get("HG")), errors="coerce")
    raw["ga"] = pd.to_numeric(raw.get("FTAG", raw.get("AG")), errors="coerce")
    raw["played"] = raw["gh"].notna() & raw["ga"].notna()

    raw["result"] = np.where(raw["gh"] > raw["ga"], "H", np.where(raw["gh"] < raw["ga"], "A", "D"))
    raw.loc[~raw["played"], "result"] = np.nan
    raw["y"] = raw["result"].map({"H": 0, "D": 1, "A": 2}).astype("Int8")
    raw["y_ou"] = ((raw["gh"] + raw["ga"]) > 2).astype(int)

    # Extract Referee Data
    raw["Referee"] = raw.get("Referee", "Unknown").fillna("Unknown").astype(str).str.strip().str.title()

    teams = sorted(set(raw["HomeTeam"].astype(str)) | set(raw["AwayTeam"].astype(str)))
    tmap = {t: i for i, t in enumerate(teams)}
    raw["home_id"] = raw["HomeTeam"].astype(str).map(tmap).astype(int)
    raw["away_id"] = raw["AwayTeam"].astype(str).map(tmap).astype(int)

    for src, dst in [("HS","pm_hs"),("AS","pm_as"),("HST","pm_hst"),("AST","pm_ast"),
                     ("HC","pm_hc"),("AC","pm_ac"),("HF","pm_hf"),("AF","pm_af"),
                     ("HY","pm_hy"),("AY","pm_ay"),("HR","pm_hr"),("AR","pm_ar")]:
        raw[dst] = pd.to_numeric(raw.get(src), errors="coerce").astype("float32")

    for h, d, a, prefix in [("PSH","PSD","PSA","pin"), ("B365H","B365D","B365A","b365"), ("AvgH","AvgD","AvgA","avg"), ("MaxH","MaxD","MaxA","max")]:
        for col, sfx in [(h,"_H"),(d,"_D"),(a,"_A")]:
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
        raw[f"odds{side}"] = (raw[f"open_pin{side}"]
                              .fillna(raw[f"open_max{side}"])
                              .fillna(raw[f"open_avg{side}"])
                              .fillna(raw[f"open_b365{side}"]))

    raw = raw[raw["odds_H"].notna() & raw["odds_D"].notna() & raw["odds_A"].notna()]
    raw = raw[raw["ou_over"].notna() & raw["ou_under"].notna()]

    key = raw["div"] + "|" + raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["HomeTeam"].astype(str) + "|" + raw["AwayTeam"].astype(str)
    dups = key.duplicated(keep="first")
    if dups.any():
        raw = raw[~dups].copy()

    raw = raw.sort_values(["date", "div"]).reset_index(drop=True)
    raw["match_id"] = np.arange(len(raw))
    return raw

# ──────────────────────────────────────────────────────────────────────────── #
# 2. XG PROXY & REFEREE FORM BUILDER
# ──────────────────────────────────────────────────────────────────────────── #

def build_elo(df: pd.DataFrame, k: float = 25.0, home_adv: float = 65.0, start: float = 1500.0) -> pd.DataFrame:
    ordered = df.sort_values("date")
    home, away, y = ordered["home_id"].to_numpy(), ordered["away_id"].to_numpy(), ordered["y"].to_numpy()
    ratings: Dict[int, float] = {}
    elo_h = np.empty(len(ordered), dtype=np.float32)
    elo_a = np.empty(len(ordered), dtype=np.float32)
    for i in range(len(ordered)):
        rh, ra = ratings.get(int(home[i]), start), ratings.get(int(away[i]), start)
        elo_h[i], elo_a[i] = rh, ra
        if pd.isna(y[i]): continue
        e = 1.0 / (1.0 + 10.0 ** (-((rh + home_adv) - ra) / 400.0))
        s = 1.0 if y[i] == 0 else (0.5 if y[i] == 1 else 0.0)
        d = k * (s - e)
        ratings[int(home[i])], ratings[int(away[i])] = rh + d, ra - d
    return pd.DataFrame({"match_id": ordered["match_id"].to_numpy(), "elo_home": elo_h, "elo_away": elo_a, "elo_diff": (elo_h - elo_a).astype(np.float32)})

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

    # Mathematical Proxy for xG (0.28 per shot on target, 0.03 per off-target shot)
    long["xg_proxy"] = (long["stf"].fillna(0) * 0.28) + ((long["sf"].fillna(0) - long["stf"].fillna(0)).clip(lower=0) * 0.03)
    long["xga_proxy"] = (long["sta"].fillna(0) * 0.28) + ((long["sa"].fillna(0) - long["sta"].fillna(0)).clip(lower=0) * 0.03)

    long = long.sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)
    roll_cols = ["gf", "ga", "gd", "sf", "sa", "stf", "sta", "xg_proxy", "xga_proxy"]

    g = long.groupby("team_id", sort=False)
    lagged = g[roll_cols].shift(1).astype(np.float32)
    pieces = [pd.DataFrame({"match_id": long["match_id"], "is_home": long["is_home"]})]
    for w in windows:
        r = lagged.groupby(long["team_id"]).rolling(w, min_periods=3).mean()
        r = r.reset_index(level=0, drop=True).sort_index()
        r.columns = [f"{c}_r{w}" for c in roll_cols]
        pieces.append(r.astype(np.float32))

    form = pd.concat(pieces, axis=1)
    home_form = form[form["is_home"] == 1].drop(columns=["is_home"]).rename(columns={c: f"h_{c}" for c in form.columns if c != "match_id"})
    away_form = form[form["is_home"] == 0].drop(columns=["is_home"]).rename(columns={c: f"a_{c}" for c in form.columns if c != "match_id"})

    merged = df[["match_id"]].merge(home_form, on="match_id", how="left").merge(away_form, on="match_id", how="left")
    for c in roll_cols:
        for w in windows:
            h, a = f"h_{c}_r{w}", f"a_{c}_r{w}"
            if h in merged.columns and a in merged.columns:
                merged[f"d_{c}_r{w}"] = (merged[h] - merged[a]).astype(np.float32)
    return merged

def build_referee_form(df: pd.DataFrame) -> pd.DataFrame:
    df_ref = df[['match_id', 'date', 'Referee', 'gh', 'ga', 'pm_hf', 'pm_af', 'pm_hy', 'pm_ay', 'pm_hr', 'pm_ar', 'y']].copy()
    df_ref['total_goals'] = df_ref['gh'] + df_ref['ga']
    df_ref['total_fouls'] = df_ref['pm_hf'].fillna(0) + df_ref['pm_af'].fillna(0)
    df_ref['total_cards'] = df_ref['pm_hy'].fillna(0) + df_ref['pm_ay'].fillna(0) + df_ref['pm_hr'].fillna(0) + df_ref['pm_ar'].fillna(0)

    # FIX: Use .fillna(False) before casting to integer to handle upcoming unplayed matches
    df_ref['home_win'] = (df_ref['y'] == 0).fillna(False).astype(int)

    df_ref = df_ref.sort_values(['date', 'match_id'])
    grouped = df_ref.groupby('Referee')

    # Calculate expanding means shifted by 1 to prevent data leakage
    df_ref['ref_avg_goals'] = grouped['total_goals'].transform(lambda x: x.shift().expanding().mean()).fillna(2.6)
    df_ref['ref_avg_fouls'] = grouped['total_fouls'].transform(lambda x: x.shift().expanding().mean()).fillna(22.0)
    df_ref['ref_avg_cards'] = grouped['total_cards'].transform(lambda x: x.shift().expanding().mean()).fillna(3.5)
    df_ref['ref_hw_pct']  = grouped['home_win'].transform(lambda x: x.shift().expanding().mean()).fillna(0.45)

    return df_ref[['match_id', 'ref_avg_goals', 'ref_avg_fouls', 'ref_avg_cards', 'ref_hw_pct']]
def assemble_features(df: pd.DataFrame) -> pd.DataFrame:
    elo = build_elo(df)
    form = build_form(df)
    ref = build_referee_form(df)

    feats = df[["match_id", "date", "season", "div", "home_id", "away_id", "HomeTeam", "AwayTeam", "Referee", "gh", "ga", "y", "y_ou", "played", "odds_H", "odds_D", "odds_A", "ou_over", "ou_under", "result"]].copy()
    feats = feats.merge(elo, on="match_id", how="left").merge(form, on="match_id", how="left").merge(ref, on="match_id", how="left")
    feats["div_code"] = feats["div"].astype("category")
    return feats

def feature_cols(df: pd.DataFrame) -> List[str]:
    # 100% BLIND TO BOOKIE ODDS.
    banned = {"match_id", "y", "y_ou", "gh", "ga", "played", "odds_H", "odds_D", "odds_A", "ou_over", "ou_under", "season", "home_id", "away_id", "result"}
    cols = []
    for c in df.columns:
        if c in banned or c.startswith("open_") or c.startswith("ou_") or c.startswith("odds_") or c in ("HomeTeam", "AwayTeam", "Referee", "div", "date"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or c == "div_code":
            cols.append(c)
    return cols

# ──────────────────────────────────────────────────────────────────────────── #
# 3. POISSON EXPECTED GOALS ENGINE
# ──────────────────────────────────────────────────────────────────────────── #

def train_and_predict_poisson(train: pd.DataFrame, test: pd.DataFrame, features: List[str]) -> Tuple[np.ndarray, np.ndarray, any, any]:
    X_tr = train[features].copy()
    y_h, y_a = train["gh"].copy(), train["ga"].copy()

    params = {
        "objective": "poisson",
        "metric": "poisson",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbosity": -1,
        "seed": 42
    }

    dtrain_h = lgb.Dataset(X_tr, label=y_h)
    model_h = lgb.train(params, dtrain_h, num_boost_round=800)

    dtrain_a = lgb.Dataset(X_tr, label=y_a)
    model_a = lgb.train(params, dtrain_a, num_boost_round=800)

    xg_h = model_h.predict(test[features])
    xg_a = model_a.predict(test[features])

    return xg_h, xg_a, model_h, model_a

def get_poisson_probabilities(xg_h: np.ndarray, xg_a: np.ndarray, max_goals=10) -> Tuple[np.ndarray, np.ndarray]:
    N = len(xg_h)
    prob_1x2 = np.zeros((N, 3))
    prob_ou = np.zeros((N, 2))

    for h in range(max_goals):
        for a in range(max_goals):
            p = poisson.pmf(h, xg_h) * poisson.pmf(a, xg_a)
            if h > a: prob_1x2[:, 0] += p
            elif h == a: prob_1x2[:, 1] += p
            else: prob_1x2[:, 2] += p

            if h + a > 2.5: prob_ou[:, 1] += p
            else: prob_ou[:, 0] += p

    return prob_1x2, prob_ou

# ──────────────────────────────────────────────────────────────────────────── #
# 4. BETTING EXECUTION & REPORTING
# ──────────────────────────────────────────────────────────────────────────── #

def kelly_stake_dynamic(bankroll: float, prob: float, odds: float, kelly_frac: float) -> float:
    b = odds - 1.0
    if b <= 0: return 0.0
    k = (prob * b - (1 - prob)) / b
    if k <= 0: return 0.0
    return max(bankroll * min(k * kelly_frac, MAX_BET_FRAC), MIN_BET)

def simulate_season(test: pd.DataFrame, proba_1x2: np.ndarray, proba_ou: np.ndarray, xg_h_arr: np.ndarray, xg_a_arr: np.ndarray, bankroll: float = BANKROLL_PER_SEASON) -> pd.DataFrame:
    bank = bankroll
    bets = []
    league_memory = {} # {div: {'staked': 0.0, 'pnl': 0.0}}

    odds_1x2 = test[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
    ou_over_odds, ou_under_odds = test["ou_over"].to_numpy(dtype=np.float64), test["ou_under"].to_numpy(dtype=np.float64)

    odds_1x = 1.0 / ((1.0 / odds_1x2[:, 0]) + (1.0 / odds_1x2[:, 1]))
    odds_x2 = 1.0 / ((1.0 / odds_1x2[:, 1]) + (1.0 / odds_1x2[:, 2]))

    mkt_over, mkt_under = 1.0 / ou_over_odds, 1.0 / ou_under_odds
    mkt_over_prob = mkt_over / (mkt_over + mkt_under)
    mkt_under_prob = mkt_under / (mkt_over + mkt_under)

    for i in range(len(test)):
        if bank < MIN_BET: break
        div = test.iloc[i]["div"]

        # Track League Reputation
        if div not in league_memory:
            league_memory[div] = {'staked': 0.0, 'pnl': 0.0}

        # -------------------------------------------------------------
        # ALGORITHMIC SYNDICATE MEMORY & LEAGUE RATING
        # -------------------------------------------------------------
        dyn_kelly, dyn_edge_ou, dyn_edge_dc, dyn_edge_1x2 = KELLY_FRACTION, MIN_EDGE_OU, MIN_EDGE_DC, MIN_EDGE_1X2

        # 1. Global Memory (Last 25 bets)
        if len(bets) >= 25:
            recent = bets[-25:]
            rolling_roi = sum(b['pnl'] for b in recent) / sum(b['stake'] for b in recent) if sum(b['stake'] for b in recent) > 0 else 0
            if rolling_roi < -0.15:
                dyn_kelly *= 0.5
                dyn_edge_ou += 0.02
                dyn_edge_1x2 += 0.02
            elif rolling_roi > 0.10:
                dyn_kelly *= 1.25

        # 2. Local League Rating Multiplier
        l_staked = league_memory[div]['staked']
        l_pnl = league_memory[div]['pnl']
        league_roi = l_pnl / l_staked if l_staked > 0 else 0.0

        league_trust_multiplier = 1.0
        if l_staked >= 200: # Needs a baseline sample size to judge the league
            # Scale stakes mathematically based on league ROI (-50% ROI halves stakes, +20% ROI raises stakes)
            league_trust_multiplier = max(0.1, min(1.5, 1.0 + league_roi))

        dyn_kelly *= league_trust_multiplier

        over_prob, under_prob = proba_ou[i, 1], proba_ou[i, 0]
        edge_over = over_prob / mkt_over_prob[i] - 1.0 if mkt_over_prob[i] > 0 else -1.0
        edge_under = under_prob / mkt_under_prob[i] - 1.0 if mkt_under_prob[i] > 0 else -1.0

        bet_placed = False

        # O/U Market
        if dyn_edge_ou < edge_over < MAX_EDGE and over_prob > MIN_PROB_OU and ou_over_odds[i] <= MAX_ODDS:
            stake = kelly_stake_dynamic(bank, over_prob, ou_over_odds[i], dyn_kelly)
            if stake >= MIN_BET:
                won = (test["y_ou"].iloc[i] == 1)
                pnl = stake * (ou_over_odds[i] - 1.0) if won else -stake
                bank += pnl
                league_memory[div]['staked'] += stake
                league_memory[div]['pnl'] += pnl
                bets.append({"date": test.iloc[i]["date"], "div": div, "home": test.iloc[i]["HomeTeam"], "away": test.iloc[i]["AwayTeam"], "referee": test.iloc[i]["Referee"],
                             "xG": f"{xg_h_arr[i]:.2f} - {xg_a_arr[i]:.2f}", "pick": "OVER25", "prob": round(over_prob, 3), "odds": round(ou_over_odds[i], 2),
                             "edge": round(edge_over * 100, 1), "stake": stake, "won": int(won), "pnl": round(pnl, 2), "bank": round(bank, 2)})
                bet_placed = True

        # 1X2 Market Fallback
        if not bet_placed:
            home_prob, draw_prob, away_prob = proba_1x2[i, 0], proba_1x2[i, 1], proba_1x2[i, 2]
            edge_h = home_prob / (1.0 / odds_1x2[i, 0]) - 1.0
            edge_a = away_prob / (1.0 / odds_1x2[i, 2]) - 1.0

            if dyn_edge_1x2 < edge_h < MAX_EDGE and home_prob > MIN_PROB_HOME and odds_1x2[i, 0] <= MAX_ODDS:
                stake = kelly_stake_dynamic(bank, home_prob, odds_1x2[i, 0], dyn_kelly)
                if stake >= MIN_BET:
                    won = (test["y"].iloc[i] == 0)
                    pnl = stake * (odds_1x2[i, 0] - 1.0) if won else -stake
                    bank += pnl
                    league_memory[div]['staked'] += stake
                    league_memory[div]['pnl'] += pnl
                    bets.append({"date": test.iloc[i]["date"], "div": div, "home": test.iloc[i]["HomeTeam"], "away": test.iloc[i]["AwayTeam"], "referee": test.iloc[i]["Referee"],
                                 "xG": f"{xg_h_arr[i]:.2f} - {xg_a_arr[i]:.2f}", "pick": "H", "prob": round(home_prob, 3), "odds": round(odds_1x2[i, 0], 2),
                                 "edge": round(edge_h * 100, 1), "stake": stake, "won": int(won), "pnl": round(pnl, 2), "bank": round(bank, 2)})
            elif dyn_edge_1x2 < edge_a < MAX_EDGE and away_prob > MIN_PROB_AWAY and odds_1x2[i, 2] <= MAX_ODDS:
                stake = kelly_stake_dynamic(bank, away_prob, odds_1x2[i, 2], dyn_kelly)
                if stake >= MIN_BET:
                    won = (test["y"].iloc[i] == 2)
                    pnl = stake * (odds_1x2[i, 2] - 1.0) if won else -stake
                    bank += pnl
                    league_memory[div]['staked'] += stake
                    league_memory[div]['pnl'] += pnl
                    bets.append({"date": test.iloc[i]["date"], "div": div, "home": test.iloc[i]["HomeTeam"], "away": test.iloc[i]["AwayTeam"], "referee": test.iloc[i]["Referee"],
                                 "xG": f"{xg_h_arr[i]:.2f} - {xg_a_arr[i]:.2f}", "pick": "A", "prob": round(away_prob, 3), "odds": round(odds_1x2[i, 2], 2),
                                 "edge": round(edge_a * 100, 1), "stake": stake, "won": int(won), "pnl": round(pnl, 2), "bank": round(bank, 2)})

    return pd.DataFrame(bets)

def run_walk_forward(feats: pd.DataFrame):
    features_all = feature_cols(feats)
    features_all = [f for f in features_all if f in feats.columns and feats[f].nunique() > 1 and not feats[f].isna().all()]

    all_bets, season_log = [], []
    seasons = sorted(feats[feats["played"]]["season"].unique())
    test_seasons = [s for s in seasons if TEST_START <= s <= TEST_END]

    print(f"\n{'='*90}\n  WALK-FORWARD POISSON xG SIMULATION\n{'='*90}")

    for season in test_seasons:
        train = feats[(feats["season"] < season) & (feats["played"])].copy()
        test = feats[(feats["season"] == season) & (feats["played"])].copy()

        if len(train) < 500 or test.empty: continue

        print(f"\n  ┌─ SEASON {season}/{season+1} ─────────────────────────────────────")
        print("  │  Training Bivariate Poisson xG Models (100% Blind to Market)...")
        xg_h, xg_a, _, _ = train_and_predict_poisson(train, test, features_all)

        print("  │  Converting Goal Expectations to Probabilities...")
        proba_1x2, prob_ou = get_poisson_probabilities(xg_h, xg_a)

        bet_log = simulate_season(test, proba_1x2, prob_ou, xg_h, xg_a, bankroll=BANKROLL_PER_SEASON)
        if bet_log.empty: continue

        total_staked, total_pnl = bet_log["stake"].sum(), bet_log["pnl"].sum()
        print(f"  │  Bets placed: {len(bet_log)} | Won: {bet_log['won'].sum()} | ROI: {total_pnl/total_staked*100:+.1f}% | PnL: £{total_pnl:+.2f}")

        bet_log["season"] = season
        all_bets.append(bet_log)

    if all_bets:
        all_b = pd.concat(all_bets, ignore_index=True)
        out_dir = Path("./sim_output_llm")
        out_dir.mkdir(exist_ok=True)
        all_b.to_csv(out_dir / "all_bets_llm.csv", index=False)
        print(f"\n  ✅ Saved complete bet breakdown (including xG logic) to {out_dir}/all_bets_llm.csv")

def train_and_save_master_models(feats: pd.DataFrame):
    print("\n=======================================================")
    print("🧠 TRAINING POISSON xG MASTER PRODUCTION MODELS")
    print("=======================================================")

    train_data = feats[feats["played"] == True].copy()
    features_all = [f for f in feature_cols(feats) if f in train_data.columns and train_data[f].nunique() > 1]

    import json
    with open("master_features_xg.json", "w") as f:
        json.dump(features_all, f)

    print("⏳ Compiling xG Arrays...")
    _, _, master_h, master_a = train_and_predict_poisson(train_data, train_data, features_all)

    master_h.save_model("master_xg_home_model.txt")
    master_a.save_model("master_xg_away_model.txt")
    print("🚀 Execution files saved: 'master_xg_home_model.txt' and 'master_xg_away_model.txt'")

if __name__ == "__main__":
    raw = load_all_csvs(DATA_DIR)
    feats = assemble_features(raw)
    run_walk_forward(feats)
    train_and_save_master_models(feats)