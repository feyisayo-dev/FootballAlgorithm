import os
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.model_selection import train_test_split
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────── #
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────── #

DATA_DIR = "./leagues_data"
OUTPUT_DIR = "./frontend_data"

TRAIN_START = 2014
TEST_START = 2016
TEST_END = 2026

# Target Lines (Standard market lines to evaluate backtest performance)
TARGET_CARD_LINE = 4.5
TARGET_FOUL_LINE = 22.5

# ──────────────────────────────────────────────────────────────────────────── #
# 1. DATA LOADING & TARGET ISOLATION
# ──────────────────────────────────────────────────────────────────────────── #

def load_referee_data(data_dir: str) -> pd.DataFrame:
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"❌ Directory '{data_dir}' not found.")

    frames = []
    for root, _, fnames in os.walk(data_dir):
        for fn in fnames:
            if not fn.endswith(".csv"): continue
            path = os.path.join(root, fn)
            try:
                df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
                df.columns = [c.strip().strip("\ufeff") for c in df.columns]
                if "HomeTeam" not in df.columns or "AwayTeam" not in df.columns:
                    continue
                df["_source"] = fn
                frames.append(df)
            except Exception: pass

    raw = pd.concat(frames, ignore_index=True, sort=False)
    
    raw["date"] = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")
    raw = raw[raw["date"].notna()].copy()
    raw["season"] = np.where(raw["date"].dt.month >= 7, raw["date"].dt.year, raw["date"].dt.year - 1).astype(int)
    raw["div"] = raw["Div"].astype(str).str.strip() if "Div" in raw.columns else "UNK"

    # Extract Disciplinary Actions
    for src, dst in [("HF", "pm_hf"), ("AF", "pm_af"), 
                     ("HY", "pm_hy"), ("AY", "pm_ay"), 
                     ("HR", "pm_hr"), ("AR", "pm_ar")]:
        raw[dst] = pd.to_numeric(raw.get(src), errors="coerce").fillna(0).astype("float32")

    raw["Referee"] = raw.get("Referee", "Unknown").fillna("Unknown").astype(str).str.strip().str.title()
    
    # Target Variables for Poisson
    raw["total_fouls"] = (raw["pm_hf"] + raw["pm_af"]).astype(int)
    raw["total_cards"] = (raw["pm_hy"] + raw["pm_ay"] + raw["pm_hr"] + raw["pm_ar"]).astype(int)
    
    # Require at least some foul/card data to consider a match "played" for this engine
    raw["played"] = raw["total_fouls"] > 0

    teams = sorted(set(raw["HomeTeam"].astype(str)) | set(raw["AwayTeam"].astype(str)))
    tmap = {t: i for i, t in enumerate(teams)}
    raw["home_id"] = raw["HomeTeam"].astype(str).map(tmap).astype(int)
    raw["away_id"] = raw["AwayTeam"].astype(str).map(tmap).astype(int)

    key = raw["div"] + "|" + raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["HomeTeam"].astype(str)
    raw = raw[~key.duplicated(keep="first")].copy()
    
    raw = raw.sort_values(["date", "div"]).reset_index(drop=True)
    raw["match_id"] = np.arange(len(raw))
    return raw

# ──────────────────────────────────────────────────────────────────────────── #
# 2. REFEREE & TEAM DISCIPLINARY PROFILING
# ──────────────────────────────────────────────────────────────────────────── #

def build_referee_profiles(df: pd.DataFrame) -> pd.DataFrame:
    df_ref = df[['match_id', 'date', 'Referee', 'total_fouls', 'total_cards']].copy()
    
    # Only profile played matches
    df_ref = df_ref.sort_values(['date', 'match_id'])
    grouped = df_ref.groupby('Referee')

    # Expanding window strictly before the current match
    df_ref['ref_avg_cards'] = grouped['total_cards'].transform(lambda x: x.shift().expanding().mean()).fillna(4.0)
    df_ref['ref_avg_fouls'] = grouped['total_fouls'].transform(lambda x: x.shift().expanding().mean()).fillna(23.0)
    
    # Strictness Ratio: How often does a foul become a card for this ref?
    df_ref['ref_strictness'] = np.where(df_ref['ref_avg_fouls'] > 0, 
                                        df_ref['ref_avg_cards'] / df_ref['ref_avg_fouls'], 0.17)
    df_ref['ref_experience'] = grouped.cumcount()
    
    return df_ref[['match_id', 'ref_avg_cards', 'ref_avg_fouls', 'ref_strictness', 'ref_experience']]


def build_team_discipline_form(df: pd.DataFrame, windows: Tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    played = df[df["played"]].copy()

    def side(is_home: bool):
        me = "home" if is_home else "away"
        return pd.DataFrame({
            "match_id": played["match_id"].to_numpy(),
            "date": played["date"].to_numpy(),
            "team_id": played[f"{me}_id"].to_numpy(),
            "fc": played["pm_hf" if is_home else "pm_af"].to_numpy(), # Fouls Committed
            "fd": played["pm_af" if is_home else "pm_hf"].to_numpy(), # Fouls Drawn (opponent committed)
            "cc": played["pm_hy" if is_home else "pm_ay"].to_numpy() + played["pm_hr" if is_home else "pm_ar"].to_numpy(), # Cards Committed
            "cd": played["pm_ay" if is_home else "pm_hy"].to_numpy() + played["pm_ar" if is_home else "pm_hr"].to_numpy(), # Cards Drawn
            "is_home": np.uint8(1 if is_home else 0),
        })

    long = pd.concat([side(True), side(False)], ignore_index=True)
    long = long.sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)

    roll_cols = ["fc", "fd", "cc", "cd"]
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
    
    # Calculate differentials (Home Form vs Away Form)
    for c in roll_cols:
        for w in windows:
            hcol, acol = f"h_{c}_r{w}", f"a_{c}_r{w}"
            if hcol in merged.columns and acol in merged.columns:
                merged[f"d_{c}_r{w}"] = (merged[hcol] - merged[acol]).astype(np.float32)
                
    return merged

def assemble_features(df: pd.DataFrame) -> pd.DataFrame:
    form = build_team_discipline_form(df)
    ref = build_referee_profiles(df)

    feats = df[["match_id", "date", "season", "div", "home_id", "away_id", "HomeTeam", "AwayTeam",
                "Referee", "total_fouls", "total_cards", "played"]].copy()
                
    feats = (feats.merge(form, on="match_id", how="left")
                  .merge(ref, on="match_id", how="left"))
                  
    feats["div_code"] = feats["div"].astype("category")
    
    # League Environmental Tempo Baseline
    feats["league_avg_cards"] = feats.groupby("div")["total_cards"].transform(lambda x: x.shift().expanding().mean()).fillna(4.0)
    feats["league_avg_fouls"] = feats.groupby("div")["total_fouls"].transform(lambda x: x.shift().expanding().mean()).fillna(23.0)
    
    return feats

def feature_cols(df: pd.DataFrame) -> List[str]:
    banned = {"match_id", "total_fouls", "total_cards", "played", "season", "home_id", "away_id", "div_code"}
    cols = []
    for c in df.columns:
        if c in banned or c in ("HomeTeam", "AwayTeam", "Referee", "div", "date"):
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or c == "div_code":
            cols.append(c)
    return cols

# ──────────────────────────────────────────────────────────────────────────── #
# 3. DUAL POISSON ENGINE (CARDS & FOULS)
# ──────────────────────────────────────────────────────────────────────────── #

def train_referee_models(train: pd.DataFrame, test: pd.DataFrame, features: List[str]):
    params = {
        "objective": "poisson", "metric": "poisson", "learning_rate": 0.05, "num_leaves": 31,
        "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "verbosity": -1, "seed": 42,
    }
    
    # Train independent models for projected total fouls and total cards
    m_cards = lgb.train(params, lgb.Dataset(train[features], label=train["total_cards"]), num_boost_round=800)
    m_fouls = lgb.train(params, lgb.Dataset(train[features], label=train["total_fouls"]), num_boost_round=800)
    
    return m_cards.predict(test[features]), m_fouls.predict(test[features]), m_cards, m_fouls

# ──────────────────────────────────────────────────────────────────────────── #
# 4. TELEMETRY WALK-FORWARD PIPELINE
# ──────────────────────────────────────────────────────────────────────────── #

def run_referee_simulation(df: pd.DataFrame):
    Path(OUTPUT_DIR).mkdir(exist_ok=True, parents=True)
    
    # Filter to played matches with disciplinary stats
    df = df[df["played"]].copy()
    features = [f for f in feature_cols(df) if df[f].nunique() > 1 and not df[f].isna().all()]
    
    seasons = sorted(df["season"].unique())
    test_seasons = [s for s in seasons if TEST_START <= s <= TEST_END]

    telemetry = []
    print(f"⚖️ Referee Engine walk-forward simulation, seasons {TEST_START}-{TEST_END} ...")

    for s in test_seasons:
        train = df[df["season"] < s].copy()
        test = df[df["season"] == s].copy()
        if len(train) < 500 or test.empty:
            continue

        print(f"  --> Season {s}/{s+1} ({len(test)} fixtures)")
        
        proj_cards, proj_fouls, _, _ = train_referee_models(train, test, features)
        test = test.reset_index(drop=True)

        for i in range(len(test)):
            row = test.iloc[i]
            actual_cards, actual_fouls = int(row["total_cards"]), int(row["total_fouls"])
            
            p_cards = float(proj_cards[i])
            p_fouls = float(proj_fouls[i])
            
            # Use Poisson CDF (Cumulative Distribution Function) to extract True Probability of going OVER the market line
            # Probability of Over X = 1.0 - Prob(X or fewer)
            prob_over_cards = 1.0 - poisson.cdf(np.floor(TARGET_CARD_LINE), p_cards)
            prob_over_fouls = 1.0 - poisson.cdf(np.floor(TARGET_FOUL_LINE), p_fouls)

            telemetry.append({
                "date": row["date"].strftime("%Y-%m-%d"), 
                "season": s, 
                "div": row["div"],
                "home": row["HomeTeam"], 
                "away": row["AwayTeam"],
                "referee": row["Referee"],
                "ref_avg_cards": round(float(row["ref_avg_cards"]), 2),
                "ref_avg_fouls": round(float(row["ref_avg_fouls"]), 2),
                "ref_strictness": round(float(row["ref_strictness"]), 3),
                "actual_cards": actual_cards,
                "actual_fouls": actual_fouls,
                "proj_total_cards": round(p_cards, 2),
                "proj_total_fouls": round(p_fouls, 2),
                f"prob_over_{TARGET_CARD_LINE}_cards": round(prob_over_cards, 3),
                f"prob_over_{TARGET_FOUL_LINE}_fouls": round(prob_over_fouls, 3),
                "hit_over_cards": int(actual_cards > TARGET_CARD_LINE),
                "hit_over_fouls": int(actual_fouls > TARGET_FOUL_LINE),
            })

    tel_df = pd.DataFrame(telemetry)
    out_csv = Path(OUTPUT_DIR) / "referee_telemetry_master.csv"
    tel_df.to_csv(out_csv, index=False)
    
    print("\n" + "=" * 80)
    print("✅ REFEREE TELEMETRY PIPELINE COMPLETE")
    print(f"   Matches evaluated:      {len(tel_df):,}")
    print("=" * 80)

    # Master Model compilation
    m_cards, m_fouls = train_referee_models(df, df, features)[2:4]
    m_cards.save_model("master_ref_cards_model.txt")
    m_fouls.save_model("master_ref_fouls_model.txt")
    
    with open("master_features_referee.json", "w") as f:
        json.dump(features, f)
        
    print("🚀 Master referee artifacts compiled to root directory.")

if __name__ == "__main__":
    raw_data = load_referee_data(DATA_DIR)
    featured_data = assemble_features(raw_data)
    run_referee_simulation(featured_data)