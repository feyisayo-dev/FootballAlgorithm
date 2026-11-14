import os
from env_loader import load_env_file
load_env_file()

import time
import json
import difflib
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import poisson

from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------- #
# CONFIGURATION
# ---------------------------------------------------------------------------- #
DATA_DIR = "./leagues_data"
LIVE_ODDS_FILE = "live_sportybet_odds.csv"
OUTPUT_BETS_FILE = "final_live_bets.csv"

# New Poisson Model Paths
MODEL_XG_HOME_PATH = "master_xg_home_model.txt"
MODEL_XG_AWAY_PATH = "master_xg_away_model.txt"
FEATS_XG_PATH = "master_features_xg.json"

# Edge thresholds (your specified values)
MIN_EDGE_OU = 0.03
MIN_EDGE_DC = 0.03
MIN_EDGE_1X2 = 0.06
MAX_EDGE = 0.08                    # <-- as in your print
MAX_ODDS = 2.10                    # <-- changed from 2.80

# Probability thresholds (your specified values)
MIN_PROB_OU = 0.68                 # <-- from print
MIN_PROB_DC = 0.60                 # not used in current betting logic
MIN_PROB_1X2 = 0.70                # not used in current betting logic
MIN_PROB_HOME = 0.60               # <-- from print
MIN_PROB_DRAW = 0.28               # not used
MIN_PROB_AWAY = 0.56               # <-- from print

USE_LLM = True
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or ""
LLM_MODEL = "qwen/qwen3.8-27b"

# ---------------------------------------------------------------------------- #
# 1. POISSON MATH ENGINE
# ---------------------------------------------------------------------------- #
def get_poisson_probabilities(xg_h: float, xg_a: float, max_goals=10):
    prob_1x2 = np.zeros(3)
    prob_ou = np.zeros(2)

    for h in range(max_goals):
        for a in range(max_goals):
            p = poisson.pmf(h, xg_h) * poisson.pmf(a, xg_a)
            if h > a: prob_1x2[0] += p
            elif h == a: prob_1x2[1] += p
            else: prob_1x2[2] += p

            if h + a > 2.5: prob_ou[1] += p
            else: prob_ou[0] += p

    return prob_1x2, prob_ou

# ---------------------------------------------------------------------------- #
# 2. FEATURE COMPILER (xG PROXY & FORM)
# ---------------------------------------------------------------------------- #
def load_historical_database(data_dir: str):
    frames = []
    for root, _, fnames in os.walk(data_dir):
        for fn in fnames:
            if not fn.endswith(".csv"): continue
            try:
                df = pd.read_csv(os.path.join(root, fn), encoding="latin-1", on_bad_lines="skip", low_memory=False)
                df.columns = [c.strip().strip("\ufeff") for c in df.columns]
                if "HomeTeam" in df.columns and "AwayTeam" in df.columns:
                    frames.append(df)
            except: continue

    raw = pd.concat(frames, ignore_index=True, sort=False)
    d1 = pd.to_datetime(raw["Date"], format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(raw["Date"], format="%d/%m/%y", errors="coerce")
    d3 = pd.to_datetime(raw["Date"], format="%Y-%m-%d", errors="coerce")
    raw["date"] = d1.fillna(d2).fillna(d3)
    raw = raw[raw["date"].notna()].sort_values("date").reset_index(drop=True)

    raw["gh"] = pd.to_numeric(raw.get("FTHG", raw.get("HG")), errors="coerce")
    raw["ga"] = pd.to_numeric(raw.get("FTAG", raw.get("AG")), errors="coerce")
    raw["played"] = raw["gh"].notna() & raw["ga"].notna()

    for src, dst in [("HS","pm_hs"),("AS","pm_as"),("HST","pm_hst"),("AST","pm_ast")]:
        raw[dst] = pd.to_numeric(raw.get(src), errors="coerce").fillna(0).astype("float32")

    return raw[raw["played"]].copy()

def compute_team_states(hist_df: pd.DataFrame, start_elo: float = 1500.0):
    elo_ratings = {}
    team_history = {}

    for _, row in hist_df.iterrows():
        h, a = str(row["HomeTeam"]).strip(), str(row["AwayTeam"]).strip()
        gh, ga = row["gh"], row["ga"]

        rh = elo_ratings.get(h, start_elo)
        ra = elo_ratings.get(a, start_elo)
        e = 1.0 / (1.0 + 10.0 ** (-((rh + 65.0) - ra) / 400.0))
        s = 1.0 if gh > ga else (0.5 if gh == ga else 0.0)
        d = 25.0 * (s - e)
        elo_ratings[h], elo_ratings[a] = rh + d, ra - d

        # xG Proxy
        stf_h, sf_h = row["pm_hst"], row["pm_hs"]
        stf_a, sf_a = row["pm_ast"], row["pm_as"]
        xg_h = (stf_h * 0.28) + (max(0, sf_h - stf_h) * 0.03)
        xg_a = (stf_a * 0.28) + (max(0, sf_a - stf_a) * 0.03)

        team_history.setdefault(h, []).append({"date": row["date"], "gf": gh, "ga": ga, "gd": gh - ga, "sf": sf_h, "sa": sf_a, "stf": stf_h, "sta": stf_a, "xg_proxy": xg_h, "xga_proxy": xg_a})
        team_history.setdefault(a, []).append({"date": row["date"], "gf": ga, "ga": gh, "gd": ga - gh, "sf": sf_a, "sa": sf_h, "stf": stf_a, "sta": stf_h, "xg_proxy": xg_a, "xga_proxy": xg_h})

    return elo_ratings, team_history

def compile_fixture_features(home: str, away: str, elo_map: dict, form_map: dict, feature_cols: list) -> pd.DataFrame:
    row = {"elo_home": elo_map.get(home, 1500.0), "elo_away": elo_map.get(away, 1500.0)}
    row["elo_diff"] = row["elo_home"] - row["elo_away"]

    roll_keys = ["gf", "ga", "gd", "sf", "sa", "stf", "sta", "xg_proxy", "xga_proxy"]
    for prefix, team in [("h", home), ("a", away)]:
        history = form_map.get(team, [])
        for w in (5, 10):
            recent = history[-w:] if history else []
            for k in roll_keys:
                row[f"{prefix}_{k}_r{w}"] = np.mean([entry[k] for entry in recent]) if recent else 0.0

    for k in roll_keys:
        for w in (5, 10):
            row[f"d_{k}_r{w}"] = row[f"h_{k}_r{w}"] - row[f"a_{k}_r{w}"]

    df_row = pd.DataFrame([row])
    for c in feature_cols:
        if c not in df_row.columns: df_row[c] = 0.0
    return df_row[feature_cols].copy()

# ---------------------------------------------------------------------------- #
# 3. LLM VERIFICATION
# ---------------------------------------------------------------------------- #
REASONING_PROMPT = PromptTemplate.from_template("""
We are betting on: {home} vs {away} (Market: {market}, Pick: {pick}).
Live Web Search News:
{search_results}

Is a key striker or goalkeeper missing? Is the team rotating players?
DECISION: [CONFIRM or ABORT] - [1-sentence reason]
""")

def verify_risk_with_llm(home: str, away: str, pick: str, market: str, llm_engine, search_engine) -> bool:
    if not llm_engine: return True
    try:
        time.sleep(1.2)
        search_res = search_engine.invoke(f"{home} vs {away} last 5 matches injury lineup")
        resp = llm_engine.invoke(REASONING_PROMPT.format(home=home, away=away, market=market, pick=pick, search_results=search_res[:1500])).content
        print(f"   [LLM AUDIT]: {resp.strip().splitlines()[-1]}")
        return "CONFIRM" in resp.strip().upper()
    except Exception as e:
        print(f"   [LLM ERROR]: {e}")
        return False

# ---------------------------------------------------------------------------- #
# 4. MAIN LIVE PIPELINE
# ---------------------------------------------------------------------------- #
def run_live_pipeline():
    print("🚀 INITIALIZING LIVE POISSON xG INFERENCE ENGINE")
    if not os.path.exists(LIVE_ODDS_FILE): return print(f"❌ Error: {LIVE_ODDS_FILE} not found.")

    model_xg_h = lgb.Booster(model_file=MODEL_XG_HOME_PATH)
    model_xg_a = lgb.Booster(model_file=MODEL_XG_AWAY_PATH)
    with open(FEATS_XG_PATH, "r") as f: feats_xg = json.load(f)

    print("📚 Syncing Historical ELO & xG State...")
    hist_df = load_historical_database(DATA_DIR)
    elo_ratings, team_histories = compute_team_states(hist_df)
    valid_db_teams = list(set(hist_df["HomeTeam"].unique()) | set(hist_df["AwayTeam"].unique()))

    llm_engine, search_engine = None, None
    if USE_LLM and GROQ_API_KEY:
        llm_engine = ChatGroq(temperature=0.0, model_name=LLM_MODEL, api_key=GROQ_API_KEY)
        search_engine = DuckDuckGoSearchRun()

    live_df = pd.read_csv(LIVE_ODDS_FILE)
    cleared_bets = []

    for _, row in live_df.iterrows():
        raw_h, raw_a = str(row["home"]).strip(), str(row["away"]).strip()

        # Simple string match fallback
        home = difflib.get_close_matches(raw_h, valid_db_teams, n=1, cutoff=0.6)
        away = difflib.get_close_matches(raw_a, valid_db_teams, n=1, cutoff=0.6)
        if not home or not away: continue
        home, away = home[0], away[0]

        X_mat = compile_fixture_features(home, away, elo_ratings, team_histories, feats_xg).to_numpy(dtype=np.float32)

        # 1. PREDICT EXACT GOALS
        xg_h = model_xg_h.predict(X_mat)[0]
        xg_a = model_xg_a.predict(X_mat)[0]

        # 2. CONVERT TO PROBABILITIES
        p_1x2, p_ou = get_poisson_probabilities(xg_h, xg_a)

        o_h, o_d, o_a = float(row["OddHome"]), float(row["OddDraw"]), float(row["OddAway"])
        o_over, o_under = float(row.get("OddOver", 1.90)), float(row.get("OddUnder", 1.90))

        inv_ou_tot = (1.0 / o_over) + (1.0 / o_under)
        mkt_over, mkt_under = (1.0 / o_over) / inv_ou_tot, (1.0 / o_under) / inv_ou_tot

        candidate = None

        # Stage 1: Over/Under 2.5
        edge_over = p_ou[1] / mkt_over - 1.0
        edge_under = p_ou[0] / mkt_under - 1.0

        if MIN_EDGE_OU < edge_over < MAX_EDGE and p_ou[1] > MIN_PROB_OU and o_over <= MAX_ODDS:
            candidate = {"market": "OU", "pick": "OVER25", "odds": o_over, "prob": p_ou[1], "edge": edge_over}
        elif MIN_EDGE_OU < edge_under < MAX_EDGE and p_ou[0] > MIN_PROB_OU and o_under <= MAX_ODDS:
            candidate = {"market": "OU", "pick": "UNDER25", "odds": o_under, "prob": p_ou[0], "edge": edge_under}

        # Stage 2: 1X2 Straight
        if not candidate:
            mkt_h, mkt_a = 1.0 / o_h, 1.0 / o_a
            edge_h, edge_a = p_1x2[0] / mkt_h - 1.0, p_1x2[2] / mkt_a - 1.0

            if MIN_EDGE_1X2 < edge_h < MAX_EDGE and p_1x2[0] > MIN_PROB_HOME and o_h <= MAX_ODDS:
                candidate = {"market": "1X2", "pick": "H", "odds": o_h, "prob": p_1x2[0], "edge": edge_h}
            elif MIN_EDGE_1X2 < edge_a < MAX_EDGE and p_1x2[2] > MIN_PROB_AWAY and o_a <= MAX_ODDS:
                candidate = {"market": "1X2", "pick": "A", "odds": o_a, "prob": p_1x2[2], "edge": edge_a}

        if candidate:
            print(f"🎯 POISSON EDGE: {home} ({xg_h:.2f}) vs {away} ({xg_a:.2f}) | Pick: {candidate['pick']} (Edge: +{candidate['edge']*100:.1f}%)")
            if verify_risk_with_llm(home, away, candidate["pick"], candidate["market"], llm_engine, search_engine):
                cleared_bets.append({
                    "home_matched": home, "away_matched": away,
                    "xG_Proj": f"{xg_h:.2f} - {xg_a:.2f}",
                    "market": candidate["market"], "pick": candidate["pick"],
                    "odds": candidate["odds"], "prob": round(candidate["prob"], 3),
                    "edge_pct": round(candidate["edge"] * 100, 1)
                })

    if cleared_bets:
        pd.DataFrame(cleared_bets).to_csv(OUTPUT_BETS_FILE, index=False)
        print(f"\n✅ PIPELINE COMPLETE: {len(cleared_bets)} bets saved to {OUTPUT_BETS_FILE}")
    else:
        print("\n❌ Pipeline Complete. No bets passed the strict xG edge chokeholds.")

if __name__ == "__main__":
    run_live_pipeline()