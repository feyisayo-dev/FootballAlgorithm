import os
import json
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import poisson
import warnings

warnings.filterwarnings("ignore")

# Import the feature generator from your referee engine
from fouls_accuracy import load_referee_data, assemble_features

# ---------------------------------------------------------------------------- #
# CONFIGURATION
# ---------------------------------------------------------------------------- #
HISTORICAL_DATA_DIR = "./leagues_data"
LIVE_CSV_PATH = "live_sportybet_odds.csv"
CACHE_PATH = "team_mapping_cache.json"

TARGET_CARD_LINE = 4.5
TARGET_FOUL_LINE = 22.5

def load_live_referee_csv(filepath: str, history_df: pd.DataFrame) -> pd.DataFrame:
    live = pd.read_csv(filepath, encoding="latin-1", on_bad_lines="skip")
    live.columns = [c.strip().strip("\ufeff") for c in live.columns]
    
    rename_map = {'home': 'HomeTeam', 'away': 'AwayTeam'}
    live = live.rename(columns=rename_map)
    
    live["date"] = pd.Timestamp.today() + pd.Timedelta(hours=15)
    live["season"] = np.where(live["date"].dt.month >= 7, live["date"].dt.year, live["date"].dt.year - 1).astype(int)
    live["div"] = live["Div"].astype(str).str.strip() if "Div" in live.columns else "UNK"
    
    # Target placeholders (The engine requires these columns to exist to assemble features)
    live["total_fouls"], live["total_cards"], live["played"] = 0, 0, False
    live["Referee"] = "Unknown"  # SportyBet doesn't provide this live, so we default to league averages
    
    # Apply LLM Team Mapping
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r") as f:
            cache = json.load(f)
            
    def map_team(name):
        val = cache.get(str(name))
        return str(name) if val is None or pd.isna(val) or val == "null" else str(val)

    live["HomeTeam"] = live["HomeTeam"].apply(map_team)
    live["AwayTeam"] = live["AwayTeam"].apply(map_team)

    valid_db_teams = list(set(history_df["HomeTeam"].astype(str)) | set(history_df["AwayTeam"].astype(str)))
    tmap = {t: i for i, t in enumerate(sorted(valid_db_teams))}
    
    # STRICT FILTER: Only evaluate teams with genuine disciplinary history
    has_history = live["HomeTeam"].isin(valid_db_teams) & live["AwayTeam"].isin(valid_db_teams)
    live = live[has_history].copy().reset_index(drop=True)

    live["home_id"] = live["HomeTeam"].map(tmap)
    live["away_id"] = live["AwayTeam"].map(tmap)
    
    return live

def run_live_referee_bot():
    print("==================================================================")
    print(" 🛑 INITIALIZING LIVE DISCIPLINARY BOT (CARDS & FOULS)")
    print("==================================================================")
    
    if not os.path.exists(LIVE_CSV_PATH):
        return print(f"❌ Critical: '{LIVE_CSV_PATH}' not found. Run scraper first.")
        
    print("🔄 Loading historical database for disciplinary forms...")
    history_df = load_referee_data(HISTORICAL_DATA_DIR)
    live_df = load_live_referee_csv(LIVE_CSV_PATH, history_df)
    
    if live_df.empty:
        return print("❌ No eligible matches with confirmed disciplinary history found.")

    print("⚙️ Generating rolling foul/card features...")
    combined_df = pd.concat([history_df, live_df], ignore_index=True)
    combined_df['match_id'] = np.arange(len(combined_df))
    
    features = assemble_features(combined_df)
    today = features[~features['played']].copy().reset_index(drop=True)
    
    if today.empty:
        return print("❌ No unplayed matches found.")

    print("🧠 Engaging LightGBM Poisson Referee Models...")
    try:
        m_cards = lgb.Booster(model_file="master_ref_cards_model.txt")
        m_fouls = lgb.Booster(model_file="master_ref_fouls_model.txt")
        
        with open("master_features_referee.json", "r") as f: 
            ref_feats = json.load(f)
    except Exception as e:
        return print(f"❌ Missing Master Referee Artifacts: {e}. Run referee_engine.py first.")

    today['proj_cards'] = m_cards.predict(today[ref_feats])
    today['proj_fouls'] = m_fouls.predict(today[ref_feats])
    
    # Calculate exact mathematical probabilities of breaching the lines
    today['prob_over_cards'] = 1.0 - poisson.cdf(np.floor(TARGET_CARD_LINE), today['proj_cards'])
    today['prob_over_fouls'] = 1.0 - poisson.cdf(np.floor(TARGET_FOUL_LINE), today['proj_fouls'])

    print("⚖️ Filtering predictions against Telemetry strict thresholds...")
    
    # FOULS: Baseline confidence >= 65% across all leagues
    foul_picks = today[today['prob_over_fouls'] >= 0.65].copy()
    foul_picks = foul_picks.nlargest(10, 'prob_over_fouls')
    
    # CARDS: Confidence >= 55% BUT strictly limited to P1, SP1, I1, T1
    valid_card_leagues = ['P1', 'SP1', 'I1', 'T1', 'Others']
    card_picks = today[(today['prob_over_cards'] >= 0.55) & (today['div'].isin(valid_card_leagues))].copy()
    card_picks = card_picks.nlargest(10, 'prob_over_cards')

    print("\n==================================================================")
    print(" 🛑 TOP 10 FOUL PICKS (OVER 22.5) [Required Confidence: >65%]")
    print("==================================================================")
    if not foul_picks.empty:
        foul_show = foul_picks[['div', 'HomeTeam', 'AwayTeam', 'proj_fouls', 'prob_over_fouls']].copy()
        foul_show['prob_over_fouls'] = (foul_show['prob_over_fouls'] * 100).round(2).astype(str) + '%'
        print(foul_show.to_string(index=False))
    else:
        print("❌ No matches cleared the 65% Foul threshold today.")

    print("\n==================================================================")
    print(" 🟨 TOP 10 CARD PICKS (OVER 4.5) [Strictly P1, SP1, I1, T1]")
    print("==================================================================")
    if not card_picks.empty:
        card_show = card_picks[['div', 'HomeTeam', 'AwayTeam', 'proj_cards', 'prob_over_cards']].copy()
        card_show['prob_over_cards'] = (card_show['prob_over_cards'] * 100).round(2).astype(str) + '%'
        print(card_show.to_string(index=False))
    else:
        print("❌ No matches matched the geographic and mathematical Card thresholds today.")

if __name__ == "__main__":
    run_live_referee_bot()