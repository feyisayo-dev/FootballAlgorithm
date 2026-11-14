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

from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------- #
# CONFIGURATION & THRESHOLDS
# ---------------------------------------------------------------------------- #
DATA_DIR = "./leagues_data"
LIVE_ODDS_FILE = "live_sportybet_odds.csv"
OUTPUT_BETS_FILE = "final_live_bets.csv"
HISTORY_BETS_FILE = "all_bets_llm.csv"

# Model files
MODEL_1X2_PATH = "master_1x2_model.txt"
MODEL_OU_PATH = "master_ou_model.txt"
FEATS_1X2_PATH = "master_features_1x2.json"
FEATS_OU_PATH = "master_features_ou.json"

# Syndicate Edge & Probability Thresholds
MIN_EDGE_OU = 0.03
MIN_EDGE_DC = 0.03
MIN_EDGE_1X2 = 0.04

MIN_PROB_OU = 0.52
MIN_PROB_DC = 0.60
MIN_PROB_1X2 = 0.45
MIN_PROB_HOME = 0.45
MIN_PROB_DRAW = 0.28
MIN_PROB_AWAY = 0.45

MAX_ODDS = 15.0

# LLM Configuration
USE_LLM = True
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or ""
LLM_MODEL = "qwen/qwen3.8-27b"
LLM_TEMPERATURE = 0.0
REQUEST_DELAY_SEC = 1.2

# ---------------------------------------------------------------------------- #
# 1. HISTORICAL STATE BUILDER (ELO & FORM TRACKING)
# ---------------------------------------------------------------------------- #
def load_historical_database(data_dir: str):
    frames = []
    for root, _, fnames in os.walk(data_dir):
        for fn in fnames:
            if not fn.endswith(".csv"):
                continue
            path = os.path.join(root, fn)
            try:
                df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
                df.columns = [c.strip().strip("\ufeff") for c in df.columns]
                if "HomeTeam" in df.columns and "AwayTeam" in df.columns:
                    frames.append(df)
            except Exception:
                continue

    raw = pd.concat(frames, ignore_index=True, sort=False)
    d1 = pd.to_datetime(raw["Date"], format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(raw["Date"], format="%d/%m/%y", errors="coerce")
    d3 = pd.to_datetime(raw["Date"], format="%Y-%m-%d", errors="coerce")
    raw["date"] = d1.fillna(d2).fillna(d3)
    raw = raw[raw["date"].notna()].sort_values("date").reset_index(drop=True)

    raw["gh"] = pd.to_numeric(raw.get("FTHG", raw.get("HG")), errors="coerce")
    raw["ga"] = pd.to_numeric(raw.get("FTAG", raw.get("AG")), errors="coerce")
    raw["played"] = raw["gh"].notna() & raw["ga"].notna()

    stat_cols = {
        "HS": "pm_hs", "AS": "pm_as", "HST": "pm_hst", "AST": "pm_ast",
        "HC": "pm_hc", "AC": "pm_ac", "HF": "pm_hf", "AF": "pm_af",
        "HY": "pm_hy", "AY": "pm_ay", "HR": "pm_hr", "AR": "pm_ar"
    }
    for src, dst in stat_cols.items():
        raw[dst] = pd.to_numeric(raw.get(src), errors="coerce").fillna(0).astype("float32")

    return raw[raw["played"]].copy()

def compute_current_team_states(hist_df: pd.DataFrame, k: float = 25.0, home_adv: float = 65.0, start_elo: float = 1500.0):
    elo_ratings = {}
    team_history = {}

    for _, row in hist_df.iterrows():
        h = str(row["HomeTeam"]).strip()
        a = str(row["AwayTeam"]).strip()
        gh, ga = row["gh"], row["ga"]

        rh = elo_ratings.get(h, start_elo)
        ra = elo_ratings.get(a, start_elo)
        e = 1.0 / (1.0 + 10.0 ** (-((rh + home_adv) - ra) / 400.0))
        s = 1.0 if gh > ga else (0.5 if gh == ga else 0.0)
        d = k * (s - e)
        elo_ratings[h] = rh + d
        elo_ratings[a] = ra - d

        h_stats = {
            "date": row["date"], "gf": gh, "ga": ga, "gd": gh - ga,
            "pts": 3.0 if gh > ga else (1.0 if gh == ga else 0.0), "won": 1.0 if gh > ga else 0.0,
            "sf": row["pm_hs"], "sa": row["pm_as"], "stf": row["pm_hst"], "sta": row["pm_ast"]
        }
        a_stats = {
            "date": row["date"], "gf": ga, "ga": gh, "gd": ga - gh,
            "pts": 3.0 if ga > gh else (1.0 if gh == ga else 0.0), "won": 1.0 if ga > gh else 0.0,
            "sf": row["pm_as"], "sa": row["pm_hs"], "stf": row["pm_ast"], "sta": row["pm_hst"]
        }

        team_history.setdefault(h, []).append(h_stats)
        team_history.setdefault(a, []).append(a_stats)

    return elo_ratings, team_history

# ---------------------------------------------------------------------------- #
# 2. SYNDICATE SELF-REFLECTION (PERFORMANCE AUDIT)
# ---------------------------------------------------------------------------- #
def load_syndicate_reflection(history_file: str) -> str:
    """Evaluates recent win/loss streaks and mistakes to adapt risk thresholds."""
    if not os.path.exists(history_file):
        return "No recent betting history on file. Maintain standard baseline scrutiny."

    try:
        df = pd.read_csv(history_file)
        if df.empty or "won" not in df.columns:
            return "Bet history has no outcome results yet. Maintain standard baseline scrutiny."

        recent = df.tail(20)
        total_recent = len(recent)
        wins = int(recent["won"].sum())
        losses = total_recent - wins
        win_rate = (wins / total_recent) * 100.0

        # Calculate current streak
        streak_type = "WIN" if recent.iloc[-1]["won"] == 1 else "LOSS"
        streak_count = 0
        for val in reversed(recent["won"].tolist()):
            if (val == 1 and streak_type == "WIN") or (val == 0 and streak_type == "LOSS"):
                streak_count += 1
            else:
                break

        # Recent market weaknesses
        loss_df = recent[recent["won"] == 0]
        vulnerable_market = loss_df["market"].mode()[0] if not loss_df.empty and "market" in loss_df.columns else "None"

        reflection = (
            f"Recent Performance (Last {total_recent} bets): {wins}W - {losses}L ({win_rate:.1f}% Win Rate). "
            f"Current Streak: {streak_count} {streak_type}(s). "
            f"Most frequent recent mistake market: {vulnerable_market}. "
        )
        if streak_type == "LOSS" and streak_count >= 2:
            reflection += "CRITICAL: You are on a drawdown streak. Enforce strict skepticism and veto any marginal edge."
        return reflection
    except Exception as e:
        return f"Historical audit unavailable ({e}). Maintain standard scrutiny."

# ---------------------------------------------------------------------------- #
# 3. NAME RESOLVER (FUZZY MATCHING & ALIASES)
# ---------------------------------------------------------------------------- #
NAME_ALIASES = {
    "man utd": "manchester united",
    "man city": "manchester city",
    "spurs": "tottenham",
    "tottenham hotspur": "tottenham",
    "sheff utd": "sheffield united",
    "sheff wed": "sheffield wednesday",
    "nottm forest": "nottingham forest",
    "inter": "inter milan",
    "ac milan": "milan",
    "bayern munich": "bayern munchen",
    "borussia m´gladbach": "b monchengladbach",
    "mgladbach": "b monchengladbach",
    "bayer leverkusen": "leverkusen",
    "atletico madrid": "ath madrid",
    "athletic bilbao": "ath bilbao",
    "celta": "celta vigo",
    "betis": "real betis",
    "sporting cp": "sporting lisbon",
    "psg": "paris sg",
}

def resolve_team_name(scraped_name: str, valid_names: list, cutoff: float = 0.6) -> str:
    cleaned = str(scraped_name).strip().lower()
    cleaned = NAME_ALIASES.get(cleaned, cleaned)
    valid_lower = {v.lower(): v for v in valid_names}
    if cleaned in valid_lower:
        return valid_lower[cleaned]
    matches = difflib.get_close_matches(cleaned, list(valid_lower.keys()), n=1, cutoff=cutoff)
    return valid_lower[matches[0]] if matches else scraped_name

# ---------------------------------------------------------------------------- #
# 4. LIVE FEATURE COMPILER
# ---------------------------------------------------------------------------- #
def compile_fixture_features(home: str, away: str, odds: dict, elo_map: dict, form_map: dict, feature_cols: list) -> pd.DataFrame:
    row = {}

    rh = elo_map.get(home, 1500.0)
    ra = elo_map.get(away, 1500.0)
    row["elo_home"] = rh
    row["elo_away"] = ra
    row["elo_diff"] = rh - ra

    roll_keys = ["gf", "ga", "gd", "pts", "won", "sf", "sa", "stf", "sta"]
    for side_prefix, team in [("h", home), ("a", away)]:
        history = form_map.get(team, [])
        if history:
            last_date = history[-1]["date"]
            row[f"{side_prefix}_rest_days"] = max(1.0, (pd.Timestamp.now() - last_date).total_seconds() / 86400.0)
        else:
            row[f"{side_prefix}_rest_days"] = 7.0

        for w in (5, 10):
            recent = history[-w:] if history else []
            for k in roll_keys:
                col = f"{side_prefix}_{k}_r{w}"
                row[col] = np.mean([entry[k] for entry in recent]) if recent else 0.0

    for k in roll_keys:
        for w in (5, 10):
            row[f"d_{k}_r{w}"] = row[f"h_{k}_r{w}"] - row[f"a_{k}_r{w}"]

    oh, od, oa = odds["OddHome"], odds["OddDraw"], odds["OddAway"]
    inv_sum = (1.0 / oh) + (1.0 / od) + (1.0 / oa)
    row["mkt_H"] = (1.0 / oh) / inv_sum
    row["mkt_D"] = (1.0 / od) / inv_sum
    row["mkt_A"] = (1.0 / oa) / inv_sum
    row["mkt_overround"] = (1.0 / oh) + (1.0 / od) + (1.0 / oa) - 1.0
    row["mkt_fav_margin"] = row["mkt_H"] - row["mkt_A"]
    row["has_odds"] = 1

    o_over = odds.get("OddOver", 1.90)
    o_under = odds.get("OddUnder", 1.90)
    inv_ou = (1.0 / o_over) + (1.0 / o_under)
    row["mkt_OU_over"] = (1.0 / o_over) / inv_ou
    row["mkt_OU_under"] = (1.0 / o_under) / inv_ou

    now = pd.Timestamp.now()
    row["month"] = now.month
    row["dow"] = now.dayofweek

    df_row = pd.DataFrame([row])
    for c in feature_cols:
        if c not in df_row.columns:
            df_row[c] = 0.0

    return df_row[feature_cols].copy()

# ---------------------------------------------------------------------------- #
# 5. DUAL-VALIDATION LLM AGENT (FORM + HISTORY + INJURIES)
# ---------------------------------------------------------------------------- #
REASONING_PROMPT = PromptTemplate.from_template("""
You are a senior sports betting risk officer for a quantitative syndicate.
We have identified a mathematical edge on: {home} vs {away} (Market: {market}, Pick: {pick} @ {odds:.2f}).

Syndicate Performance & Memory:
---
{syndicate_reflection}
---

Live Web Search (Last 5 Games, Recent Form & Injury News):
---
{search_results}
---

Audit this bet against these core risk criteria:
1. Online Recent Form: Do the real-world results of their last 5 games corroborate this bet, or are they experiencing an un-modeled collapse?
2. Lineup/Absences: Is the starting goalkeeper, primary goalscorer, or key central playmaker injured or suspended?
3. Tactical/Fixture Congestion: Is the manager resting key starters ahead of European or Cup fixtures?
4. Syndicate Memory: If we are on a losing streak or struggling in this market, veto any pick without strong form backing.

Output Format:
ANALYSIS: [2 concise sentences explaining form, injury, and tactical alignment]
DECISION: [CONFIRM or ABORT] - [Clear 1-sentence rationale]
""")

def verify_risk_with_llm(home: str, away: str, pick: str, market: str, odds: float, syndicate_reflection: str, llm_engine, search_engine) -> bool:
    if not llm_engine or not search_engine:
        return True

    try:
        time.sleep(REQUEST_DELAY_SEC)
        # Search specifically for the last 5 matches and fresh lineup news
        query = f"{home} vs {away} last 5 matches results form injury news"
        search_res = search_engine.invoke(query)

        prompt = REASONING_PROMPT.format(
            home=home,
            away=away,
            market=market,
            pick=pick,
            odds=odds,
            syndicate_reflection=syndicate_reflection,
            search_results=search_res[:2000]
        )

        resp = llm_engine.invoke(prompt).content
        print(f"   [LLM AUDIT]:\n   {resp.strip().replace(chr(10), chr(10) + '   ')}")

        last_line = resp.strip().splitlines()[-1]
        if "CONFIRM" in last_line.upper():
            return True
        else:
            return False
    except Exception as e:
        print(f"   [LLM ERROR] {e}. Aborting for capital protection.")
        return False

# ---------------------------------------------------------------------------- #
# 6. MAIN LIVE PIPELINE
# ---------------------------------------------------------------------------- #
def run_live_pipeline():
    print("================================================================")
    print("🚀 INITIALIZING LIVE QUANT + REFLECTIVE LLM INFERENCE ENGINE")
    print("================================================================")

    if not os.path.exists(LIVE_ODDS_FILE):
        print(f"❌ Error: {LIVE_ODDS_FILE} not found. Run the Playwright scraper first.")
        return

    print("📦 Loading Master Models and Feature Schemas...")
    model_1x2 = lgb.Booster(model_file=MODEL_1X2_PATH)
    model_ou = lgb.Booster(model_file=MODEL_OU_PATH)

    with open(FEATS_1X2_PATH, "r") as f:
        feats_1x2 = json.load(f)
    with open(FEATS_OU_PATH, "r") as f:
        feats_ou = json.load(f)

    # Ingest historical database (including yesterday's results if saved into DATA_DIR)
    print("📚 Syncing Historical ELO & Form State from Database...")
    hist_df = load_historical_database(DATA_DIR)
    elo_ratings, team_histories = compute_current_team_states(hist_df)
    valid_db_teams = list(set(hist_df["HomeTeam"].unique()) | set(hist_df["AwayTeam"].unique()))

    # Audit syndicate performance memory
    syndicate_reflection = load_syndicate_reflection(HISTORY_BETS_FILE)
    print(f"🧠 Syndicate Memory State: {syndicate_reflection}\n")

    # Setup LLM & Search
    llm_engine, search_engine = None, None
    if USE_LLM and GROQ_API_KEY:
        print(f"🤖 Initializing Groq Agent ({LLM_MODEL})...")
        llm_engine = ChatGroq(temperature=LLM_TEMPERATURE, model_name=LLM_MODEL, api_key=GROQ_API_KEY)
        search_engine = DuckDuckGoSearchRun()

    live_df = pd.read_csv(LIVE_ODDS_FILE)
    print(f"🔍 Processing {len(live_df)} live fixtures from SportyBet...\n")

    cleared_bets = []

    for idx, row in live_df.iterrows():
        raw_h, raw_a = str(row["home"]).strip(), str(row["away"]).strip()
        home = resolve_team_name(raw_h, valid_db_teams)
        away = resolve_team_name(raw_a, valid_db_teams)

        if home not in elo_ratings or away not in elo_ratings:
            print(f"⚠️ Skipping: {raw_h} vs {raw_a} (Insufficient historical state in database)")
            continue

        odds_dict = {
            "OddHome": float(row["OddHome"]),
            "OddDraw": float(row["OddDraw"]),
            "OddAway": float(row["OddAway"]),
            "OddOver": float(row.get("OddOver", 1.90)),
            "OddUnder": float(row.get("OddUnder", 1.90))
        }

        # Build feature matrices
        X_1x2 = compile_fixture_features(home, away, odds_dict, elo_ratings, team_histories, feats_1x2)
        X_ou = compile_fixture_features(home, away, odds_dict, elo_ratings, team_histories, feats_ou)

        # Pure NumPy conversion prevents categorical mismatch errors
        X_1x2_mat = X_1x2.to_numpy(dtype=np.float32)
        X_ou_mat = X_ou.to_numpy(dtype=np.float32)

        p_1x2 = model_1x2.predict(X_1x2_mat)[0]
        p_ou_val = model_ou.predict(X_ou_mat)[0]
        p_ou = [1.0 - p_ou_val, p_ou_val]

        inv_ou_tot = (1.0 / odds_dict["OddOver"]) + (1.0 / odds_dict["OddUnder"])
        mkt_over = (1.0 / odds_dict["OddOver"]) / inv_ou_tot
        mkt_under = (1.0 / odds_dict["OddUnder"]) / inv_ou_tot

        odds_1x = 1.0 / ((1.0 / odds_dict["OddHome"]) + (1.0 / odds_dict["OddDraw"]))
        odds_x2 = 1.0 / ((1.0 / odds_dict["OddDraw"]) + (1.0 / odds_dict["OddAway"]))

        mkt_h = 1.0 / odds_dict["OddHome"]
        mkt_d = 1.0 / odds_dict["OddDraw"]
        mkt_a = 1.0 / odds_dict["OddAway"]

        # -------------------------------------------------------------
        # WATERFALL SELECTION LOGIC
        # -------------------------------------------------------------
        candidate = None

        # Stage 1: Over/Under 2.5
        edge_over = p_ou[1] / mkt_over - 1.0
        edge_under = p_ou[0] / mkt_under - 1.0

        if edge_over > MIN_EDGE_OU and p_ou[1] > MIN_PROB_OU and odds_dict["OddOver"] <= MAX_ODDS:
            candidate = {"market": "OU", "pick": "OVER25", "odds": odds_dict["OddOver"], "prob": p_ou[1], "edge": edge_over}
        elif edge_under > MIN_EDGE_OU and p_ou[0] > MIN_PROB_OU and odds_dict["OddUnder"] <= MAX_ODDS:
            candidate = {"market": "OU", "pick": "UNDER25", "odds": odds_dict["OddUnder"], "prob": p_ou[0], "edge": edge_under}

        # Stage 2: Double Chance
        if not candidate:
            prob_1x = p_1x2[0] + p_1x2[1]
            prob_x2 = p_1x2[1] + p_1x2[2]
            edge_1x = prob_1x / (1.0 / odds_1x) - 1.0
            edge_x2 = prob_x2 / (1.0 / odds_x2) - 1.0

            if edge_1x > MIN_EDGE_DC and prob_1x > MIN_PROB_DC and odds_1x <= MAX_ODDS:
                candidate = {"market": "DC", "pick": "1X", "odds": odds_1x, "prob": prob_1x, "edge": edge_1x}
            elif edge_x2 > MIN_EDGE_DC and prob_x2 > MIN_PROB_DC and odds_x2 <= MAX_ODDS:
                candidate = {"market": "DC", "pick": "X2", "odds": odds_x2, "prob": prob_x2, "edge": edge_x2}

        # Stage 3: Straight 1X2
        if not candidate:
            edge_h = p_1x2[0] / mkt_h - 1.0
            edge_d = p_1x2[1] / mkt_d - 1.0
            edge_a = p_1x2[2] / mkt_a - 1.0

            if p_1x2[0] > MIN_PROB_HOME and edge_h > MIN_EDGE_1X2 and p_1x2[0] > MIN_PROB_1X2 and odds_dict["OddHome"] <= MAX_ODDS:
                candidate = {"market": "1X2", "pick": "H", "odds": odds_dict["OddHome"], "prob": p_1x2[0], "edge": edge_h}
            elif p_1x2[1] > MIN_PROB_DRAW and edge_d > MIN_EDGE_1X2 and p_1x2[1] > MIN_PROB_1X2 and odds_dict["OddDraw"] <= MAX_ODDS:
                candidate = {"market": "1X2", "pick": "D", "odds": odds_dict["OddDraw"], "prob": p_1x2[1], "edge": edge_d}
            elif p_1x2[2] > MIN_PROB_AWAY and edge_a > MIN_EDGE_1X2 and p_1x2[2] > MIN_PROB_1X2 and odds_dict["OddAway"] <= MAX_ODDS:
                candidate = {"market": "1X2", "pick": "A", "odds": odds_dict["OddAway"], "prob": p_1x2[2], "edge": edge_a}

        if candidate:
            print(f"🎯 QUANT EDGE: {home} vs {away} | Pick: {candidate['pick']} @ {candidate['odds']:.2f} (Edge: +{candidate['edge']*100:.1f}%)")

            is_cleared = verify_risk_with_llm(
                home=home,
                away=away,
                pick=candidate["pick"],
                market=candidate["market"],
                odds=candidate["odds"],
                syndicate_reflection=syndicate_reflection,
                llm_engine=llm_engine,
                search_engine=search_engine
            )

            if is_cleared:
                cleared_bets.append({
                    "home_raw": raw_h,
                    "away_raw": raw_a,
                    "home_matched": home,
                    "away_matched": away,
                    "market": candidate["market"],
                    "pick": candidate["pick"],
                    "odds": round(candidate["odds"], 2),
                    "model_prob": round(candidate["prob"], 3),
                    "edge_pct": round(candidate["edge"] * 100, 1)
                })

    if cleared_bets:
        out_df = pd.DataFrame(cleared_bets)
        out_df.to_csv(OUTPUT_BETS_FILE, index=False)
        print("\n================================================================")
        print(f"✅ PIPELINE COMPLETE: {len(out_df)} bets approved and written to '{OUTPUT_BETS_FILE}'")
        print("================================================================")
        print(out_df.to_string(index=False))
    else:
        print("\n❌ Pipeline Complete. No bets passed both quantitative and online form criteria.")

if __name__ == "__main__":
    run_live_pipeline()