import json
import os
import itertools
import warnings
import logging
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import poisson

# Silence LangChain deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("langchain_core").setLevel(logging.ERROR)

from langchain_community.tools import DuckDuckGoSearchRun

warnings.filterwarnings("ignore")

from llm import ask_json, available as llm_available
from parquet import (
    load_all_csvs, build_elo_with_streaks, assemble_features,
    build_contextual_features, compute_league_entropy_features,
    attach_parquet_layer, build_advanced_tactical_features,
    apply_vector_scaling_1x2,
    XG_THRESH, CLF_THRESH, load_best_toggles,
)
from settings import (
    DATA_DIR, PQ_DIR, OUTPUT_DIR, LIVE_CSV_PATH, TEAM_MAP_CACHE_PATH, ELO_PATH,
)
from staking import Ledger, print_summary

ACCA_JSON_PATH = Path(OUTPUT_DIR) / "live_acca_tickets.json"
LEDGER_PATH = Path(OUTPUT_DIR) / "live_bankroll_state.json"
SINGLES_JSON_PATH = Path(OUTPUT_DIR) / "live_single_bets.json"

if not llm_available():
    print("⚠️  GROQ_API_KEY is not set (.env or environment): LLM injury check and acca audit will be SKIPPED.")

# ============================================================================ #
# 🎛️ MASTER TOGGLES
# ============================================================================ #
USE_LLM_PREMATCH_INJURY = False    
USE_LLM_POST_ACCA_AUDIT = True     

ACCA_LEG_MIN_PROB = 0.70
ACCA_LEG_MIN_EDGE = 0.02
ACCA_LEG_MAX_ODDS = 2.80
ACCA_SIZES = (2, 3, 4, 5, 6, 7, 8, 9, 10)
MIN_ACCA_EDGE = 0.10
MAX_ACCAS_SHOWN = 5
MAX_APPEARANCES_PER_LEG = 1
MAX_ACCA_LEGS_CONSIDERED = 20

# ── LLM RATE/TOKEN LIMIT CONTROLS ──
LLM_CACHE_PATH = "llm_audit_cache.json"
LLM_BATCH_SIZE = 5

# ---------------------------------------------------------------------------- #
# 0. JOINT POISSON GRID
# ---------------------------------------------------------------------------- #
def live_bivariate_poisson_probs(xg_h: float, xg_a: float, max_g: int = None):
    """Independent-Poisson grid, tail-sized and renormalised (same maths as parquet.py's
    backtest function). Returns the same 10-tuple as before; max_g is ignored."""
    xg_h, xg_a = max(float(xg_h), 1e-6), max(float(xg_a), 1e-6)
    n = max(15, int(poisson.isf(1e-10, xg_h)) + 2, int(poisson.isf(1e-10, xg_a)) + 2)
    k = np.arange(n)
    joint = np.outer(poisson.pmf(k, xg_h), poisson.pmf(k, xg_a))
    joint /= joint.sum()
    over = (k[:, None] + k[None, :]) > 2.5
    home, draw, away = np.tril(np.ones((n, n), bool), -1), np.eye(n, dtype=bool), np.triu(np.ones((n, n), bool), 1)
    f = lambda m: float(joint[m].sum())
    return (f(home), f(draw), f(away), f(over),
            f(home & over), f(home & ~over), f(draw & over), f(draw & ~over),
            f(away & over), f(away & ~over))

# ---------------------------------------------------------------------------- #
# 1. LIVE DATA FORMATTING
# ---------------------------------------------------------------------------- #
def flag_live_by_known_elo(live_df: pd.DataFrame) -> pd.DataFrame:
    live_df['elo_verified'] = True
    live_df['home_known'] = True
    live_df['away_known'] = True
    
    if not ELO_PATH.exists():
        return live_df

    with open(ELO_PATH, "r") as f:
        known_elos = json.load(f)

    live_df['home_known'] = live_df["HomeTeam"].isin(known_elos)
    live_df['away_known'] = live_df["AwayTeam"].isin(known_elos)
    live_df['elo_verified'] = live_df['home_known'] & live_df['away_known']
    return live_df

def prep_live_data(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError("Live file not found.")

    live = pd.read_csv(filepath, encoding="latin-1", on_bad_lines="skip")
    live.columns = [c.strip().strip("\ufeff") for c in live.columns]

    rename_map = {
        'home': 'HomeTeam', 'away': 'AwayTeam',
        'OddHome': 'odds_H', 'OddDraw': 'odds_D', 'OddAway': 'odds_A',
        'OddOver': 'ou_over', 'OddUnder': 'ou_under',
        'Odd1X': 'odds_1X', 'Odd12': 'odds_12', 'OddX2': 'odds_X2'
    }
    live = live.rename(columns=rename_map)

    cache = {}
    cache_path = TEAM_MAP_CACHE_PATH
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            cache = json.load(f)

    def map_team(name):
        val = cache.get(str(name))
        return str(val) if val and not pd.isna(val) and val != "null" else str(name)

    live["HomeTeam"] = live["HomeTeam"].apply(map_team)
    live["AwayTeam"] = live["AwayTeam"].apply(map_team)

    live["date"] = pd.Timestamp.today() + pd.Timedelta(hours=15)
    live["season"] = np.where(live["date"].dt.month >= 7, live["date"].dt.year, live["date"].dt.year - 1).astype(int)
    live["div"] = live["Div"].astype(str).str.strip() if "Div" in live.columns else "UNK"
    live["gh"], live["ga"], live["played"], live["result"] = np.nan, np.nan, False, np.nan
    live["y"] = pd.Series(dtype="Int8")
    live["y_ou"] = pd.Series(dtype=int)
    live["Referee"] = "Unknown"
    live["match_id"] = -1

    return live

# ---------------------------------------------------------------------------- #
# 1b. DEEP-DIVE EXPORT (why each market passed or failed, for every match)
# ---------------------------------------------------------------------------- #
DEEP_DIVE_DIR = Path(OUTPUT_DIR) / "full_acca_analysis"
DEEP_DIVE_JSON = DEEP_DIVE_DIR / "all_matches_deep_dive.json"
DEEP_DIVE_CSV = DEEP_DIVE_DIR / "all_matches_summary.csv"

def _jsonable(x):
    """numpy -> python, NaN/inf -> None (strict JSON, so the dashboard's JSON.parse accepts it)."""
    if isinstance(x, dict): return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_jsonable(v) for v in x]
    if hasattr(x, "item"): x = x.item()
    if isinstance(x, float) and not np.isfinite(x): return None
    return x

def save_deep_dive(records: list) -> None:
    """Write every match's market-by-market verdict to frontend_data/full_acca_analysis/."""
    DEEP_DIVE_DIR.mkdir(parents=True, exist_ok=True)
    clean = _jsonable(records)
    with open(DEEP_DIVE_JSON, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    rows = [{"Match": r["Match"], "League": r["League"], "Is_Verified": r["Is_Verified"], "Market": market, **ev}
            for r in clean for market, ev in r["Market_Evaluations"].items()]
    pd.DataFrame(rows).to_csv(DEEP_DIVE_CSV, index=False)

def load_llm_cache() -> dict:
    if os.path.exists(LLM_CACHE_PATH):
        try:
            with open(LLM_CACHE_PATH, "r") as f: return json.load(f)
        except (json.JSONDecodeError, OSError): pass
    return {}

def save_llm_cache(cache: dict) -> None:
    with open(LLM_CACHE_PATH, "w") as f: json.dump(cache, f, indent=2)

def _llm_cache_key(home: str, away: str, date) -> str:
    return f"{home}|{away}|{pd.Timestamp(date).date()}"

def enrich_live_data_with_groq(live_df: pd.DataFrame) -> pd.DataFrame:
    if not USE_LLM_PREMATCH_INJURY or not llm_available(): return live_df
    # (Pre-match logic kept exactly the same)
    verified_mask = live_df['elo_verified'] if 'elo_verified' in live_df.columns else pd.Series(True, index=live_df.index)
    auditable_idx = live_df.index[verified_mask].tolist()
    
    if not auditable_idx: return live_df
    print("\n🤖 Engaging Groq LLM for Pre-Match Injury Audit...")
    
    cache = load_llm_cache()
    search_tool = DuckDuckGoSearchRun()
    vetoed_indices, cache_dirty = [], False
    batches = [auditable_idx[i:i + LLM_BATCH_SIZE] for i in range(0, len(auditable_idx), LLM_BATCH_SIZE)]

    for batch_idx in batches:
        entries = [(idx, live_df.loc[idx, 'HomeTeam'], live_df.loc[idx, 'AwayTeam'], _llm_cache_key(live_df.loc[idx, 'HomeTeam'], live_df.loc[idx, 'AwayTeam'], live_df.loc[idx, 'date'])) for idx in batch_idx]
        misses = [e for e in entries if e[3] not in cache]
        if misses:
            contexts = {}
            for idx, home, away, key in misses:
                try: contexts[idx] = search_tool.run(f"{home} vs {away} football match referee injuries lineup news today")[:1000]
                except Exception: contexts[idx] = ""
            prompt_lines = ["Analyze these live football matches and return ONLY a valid JSON array.", 'Each object: {"referee": "Exact name or Unknown", "league_code": "2-char", "risk_veto": boolean}', ""]
            for n, (idx, home, away, key) in enumerate(misses, 1):
                prompt_lines.append(f"Match {n}: {home} vs {away} (default league code: {live_df.loc[idx, 'div']})\nContext: {contexts[idx]}\n")
            try:
                results = ask_json("\n".join(prompt_lines))
                if isinstance(results, list) and len(results) == len(misses):
                    for (idx, home, away, key), data in zip(misses, results):
                        cache[key] = data; cache_dirty = True
            except Exception: pass

        for idx, home, away, key in entries:
            data = cache.get(key)
            if not data: continue
            if data.get("referee") and data.get("referee") != "Unknown": live_df.at[idx, 'Referee'] = str(data["referee"]).title()
            if data.get("league_code"): live_df.at[idx, 'div'] = str(data["league_code"])
            if data.get("risk_veto") is True: vetoed_indices.append(idx)

    if cache_dirty: save_llm_cache(cache)
    if vetoed_indices:
        live_df = live_df.drop(vetoed_indices).reset_index(drop=True)
        print(f"🛡️ Dropped {len(vetoed_indices)} matches due to injury vetoes.")
    return live_df

# ---------------------------------------------------------------------------- #
# 2. CALIBRATION LOADING
# ---------------------------------------------------------------------------- #
def load_calibrators():
    try: return joblib.load("master_1x2_calibrators.pkl"), joblib.load("master_ou_calibrator.pkl"), True
    except FileNotFoundError: return None, None, False

def apply_1x2_calibration(raw_preds: np.ndarray, calibrators) -> np.ndarray:
    if calibrators is None: return raw_preds
    # New format: a vector-scaling dict written by parquet.train_production_models.
    if isinstance(calibrators, dict):
        return apply_vector_scaling_1x2(raw_preds, calibrators)
    # Legacy format: three one-vs-rest sklearn LRs from an older master_1x2_calibrators.pkl.
    cal = np.column_stack([calibrators[c].predict_proba(raw_preds[:, c].reshape(-1, 1))[:, 1] for c in range(3)])
    return cal / cal.sum(axis=1, keepdims=True)

def apply_ou_calibration(raw_preds: np.ndarray, calibrator) -> np.ndarray:
    if calibrator is None: return raw_preds
    # O/U is stored as an explicit identity: the ablation showed a Platt layer hurt.
    if isinstance(calibrator, dict): return raw_preds
    return calibrator.predict_proba(raw_preds.reshape(-1, 1))[:, 1]

# ---------------------------------------------------------------------------- #
# 3. LIVE PIPELINE EXECUTION
# ---------------------------------------------------------------------------- #
def run_live_parquet_bot():
    print("\n==================================================================")
    print(" 🚀 INITIALIZING LIVE PARQUET SNIPER BOT")
    print("==================================================================")

    # ── Force bet.py to load the winning toggles from parquet.py's sweep ──
    print("🔄 Loading optimal feature toggles from backtest sweep...")
    load_best_toggles()

    history_df = load_all_csvs(DATA_DIR)
    live_df = prep_live_data(LIVE_CSV_PATH)
    live_df = flag_live_by_known_elo(live_df)

    if live_df.empty: return print("❌ No valid matches available.")

    live_df = enrich_live_data_with_groq(live_df)
    if live_df.empty: return print("❌ All matches were vetoed by the LLM.")

    print("\n⚙️ Computing full Parquet feature matrices...")
    team_to_id = dict(zip(history_df['HomeTeam'], history_df['home_id']))
    team_to_id.update(dict(zip(history_df['AwayTeam'], history_df['away_id'])))
    max_id = max(team_to_id.values()) if team_to_id else 0

    def get_team_id(team_name):
        nonlocal max_id
        if team_name not in team_to_id:
            max_id += 1; team_to_id[team_name] = max_id
        return team_to_id[team_name]

    live_df['home_id'] = live_df['HomeTeam'].apply(get_team_id).astype(int)
    live_df['away_id'] = live_df['AwayTeam'].apply(get_team_id).astype(int)

    combined_df = pd.concat([history_df, live_df], ignore_index=True)
    combined_df['match_id'] = np.arange(len(combined_df))

    elo_df, _ = build_elo_with_streaks(combined_df)
    features = assemble_features(combined_df, elo_df)
    features = features.merge(build_contextual_features(combined_df, elo_df), on="match_id", how="left")
    features = features.merge(compute_league_entropy_features(combined_df), on="match_id", how="left")
    features = attach_parquet_layer(features, combined_df, PQ_DIR)
    features = build_advanced_tactical_features(features)

    today = features[~features['played']].copy().reset_index(drop=True)
    today = today.merge(live_df[['HomeTeam', 'AwayTeam', 'elo_verified', 'home_known', 'away_known']], on=['HomeTeam', 'AwayTeam'], how='left')

    print("\n🧠 Executing LightGBM Inference & Market Analysis...")
    try:
        xg_home = lgb.Booster(model_file="master_xg_home_model.txt")
        xg_away = lgb.Booster(model_file="master_xg_away_model.txt")
        clf_1x2 = lgb.Booster(model_file="master_1x2_model.txt")
        clf_ou = lgb.Booster(model_file="master_ou_model.txt")
        with open("master_features_xg.json", "r") as f: xg_feats = json.load(f)
        with open("master_features_1x2.json", "r") as f: clf_feats = json.load(f)
        with open("master_features_ou.json", "r") as f: ou_feats = json.load(f)
    except Exception as e:
        return print(f"❌ Missing Master Artifacts: {e}")

    cal_1x2, cal_ou, _ = load_calibrators()

    today['xg_proj_home'] = xg_home.predict(today[xg_feats])
    today['xg_proj_away'] = xg_away.predict(today[xg_feats])

    xg_stats = [live_bivariate_poisson_probs(r['xg_proj_home'], r['xg_proj_away']) for _, r in today.iterrows()]
    today['xg_prob_H'], today['xg_prob_D'], today['xg_prob_A'], today['xg_prob_over25'] = [x[0] for x in xg_stats], [x[1] for x in xg_stats], [x[2] for x in xg_stats], [x[3] for x in xg_stats]
    today['xg_prob_1X'] = today['xg_prob_H'] + today['xg_prob_D']
    today['xg_prob_X2'] = today['xg_prob_A'] + today['xg_prob_D']

    clf_raw = clf_1x2.predict(today[clf_feats])
    clf_cal = apply_1x2_calibration(clf_raw, cal_1x2)
    today['clf_prob_H'], today['clf_prob_D'], today['clf_prob_A'] = clf_cal[:, 0], clf_cal[:, 1], clf_cal[:, 2]
    today['clf_prob_1X'] = today['clf_prob_H'] + today['clf_prob_D']
    today['clf_prob_X2'] = today['clf_prob_A'] + today['clf_prob_D']

    ou_raw = clf_ou.predict(today[ou_feats])
    today['clf_prob_over25'] = apply_ou_calibration(ou_raw, cal_ou)

    candidates, deep_dive_records = [], []

    def evaluate_gate(prob, edge, min_prob, min_edge, max_edge, max_odds, actual_odds, is_verified):
        if not is_verified: return "Unverified Elo Mapping"
        if pd.isna(actual_odds) or actual_odds <= 1.0: return "Missing/Invalid Market Odds"
        if actual_odds > max_odds: return "Odds Exceed Max"
        if prob < min_prob: return "Probability Below Floor"
        if edge < min_edge: return "Edge Below Floor"
        if edge > max_edge: return "Toxic Edge"
        return "PASSED"

    for _, row in today.iterrows():
        if not row.get('home_known', True) and not row.get('away_known', True): continue
        match_str = f"{row['HomeTeam']} vs {row['AwayTeam']}"
        is_verified = row.get('elo_verified', True)
        
        o_h, o_d, o_a = row['odds_H'], row['odds_D'], row['odds_A']
        o_over = row.get('ou_over', np.nan)
        mkt_h = 1.0 / o_h if o_h > 1.0 else 1.0
        mkt_a = 1.0 / o_a if o_a > 1.0 else 1.0
        mkt_over = 1.0 / o_over if pd.notna(o_over) and o_over > 1.0 else np.nan

        scraped_1x, scraped_x2 = row.get('odds_1X', np.nan), row.get('odds_X2', np.nan)
        
        # Guard against a scraper bug where Match Winner odds are duplicated into DC columns.
        if pd.notna(scraped_1x) and scraped_1x == o_h: scraped_1x = np.nan
        if pd.notna(scraped_x2) and scraped_x2 == o_a: scraped_x2 = np.nan
        
        # Use the scraped Double Chance odds directly if valid, otherwise fallback to probability math
        odds_1x = scraped_1x if pd.notna(scraped_1x) else (1.0 / ((1.0 / o_h) + (1.0 / o_d)) if (o_h > 1.0 and o_d > 1.0) else np.nan)
        odds_x2 = scraped_x2 if pd.notna(scraped_x2) else (1.0 / ((1.0 / o_d) + (1.0 / o_a)) if (o_d > 1.0 and o_a > 1.0) else np.nan)
        
        mkt_1x = 1.0 / odds_1x if pd.notna(odds_1x) else np.nan
        mkt_x2 = 1.0 / odds_x2 if pd.notna(odds_x2) else np.nan

        xg_e_h = (row['xg_prob_H'] / mkt_h) - 1.0
        xg_e_a = (row['xg_prob_A'] / mkt_a) - 1.0
        xg_e_1x = (row['xg_prob_1X'] / mkt_1x) - 1.0 if pd.notna(mkt_1x) else -1.0
        xg_e_x2 = (row['xg_prob_X2'] / mkt_x2) - 1.0 if pd.notna(mkt_x2) else -1.0
        xg_e_o = (row['xg_prob_over25'] / mkt_over) - 1.0 if pd.notna(mkt_over) else -1.0

        match_analysis = {
            "Match": match_str, "League": row["div"], "Is_Verified": is_verified,
            "Raw_Market_Odds": {"H": o_h, "D": o_d, "A": o_a, "1X": round(odds_1x,2), "X2": round(odds_x2,2), "Over2.5": o_over},
            "Market_Evaluations": {}
        }

        evals = [
            ("xG_HOME", xg_e_h, row['xg_prob_H'], XG_THRESH["MIN_PROB_HOME"], XG_THRESH["MIN_EDGE_1X2"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_h),
            ("xG_AWAY", xg_e_a, row['xg_prob_A'], XG_THRESH["MIN_PROB_AWAY"], XG_THRESH["MIN_EDGE_1X2"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_a),
            ("xG_1X", xg_e_1x, row['xg_prob_1X'], CLF_THRESH["MIN_PROB_DC"], CLF_THRESH["MIN_EDGE_DC"], XG_THRESH["MAX_ODDS"], XG_THRESH["MAX_ODDS"], odds_1x),
            ("xG_X2", xg_e_x2, row['xg_prob_X2'], CLF_THRESH["MIN_PROB_DC"], CLF_THRESH["MIN_EDGE_DC"], XG_THRESH["MAX_ODDS"], XG_THRESH["MAX_ODDS"], odds_x2),
            ("xG_OVER25", xg_e_o, row['xg_prob_over25'], XG_THRESH["MIN_PROB_OU"], XG_THRESH["MIN_EDGE_OU"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_over)
        ]

        for code, edge, prob, min_prob, min_edge, max_edge, max_odds, odds in evals:
            status = evaluate_gate(prob, edge, min_prob, min_edge, max_edge, max_odds, odds, is_verified)
            match_analysis["Market_Evaluations"][code] = {"Model_Prob": round(prob, 3), "Edge": round(edge, 3), "Status": status}
            if status == "PASSED":
                tier, pick = code.split('_', 1)
                candidates.append({"Match": match_str, "League": row["div"], "Pick": pick, "Tier": tier, "Odds": odds, "Prob": prob, "Edge": edge, "Verified": is_verified, "Raw_Odds_H": o_h, "Raw_Odds_D": o_d, "Raw_Odds_A": o_a,
                                   "Min_Edge": min_edge, "Home": row["HomeTeam"], "Away": row["AwayTeam"], "Date": str(row["date"])[:10]})
        deep_dive_records.append(match_analysis)

    save_deep_dive(deep_dive_records)

    ticket = pd.DataFrame(candidates)
    if ticket.empty: return print("\n🛑 Pipeline Finished. No matches passed the filters today.")

    ticket = ticket.sort_values(by="Edge", ascending=False).drop_duplicates(subset=["Match", "Pick", "Tier"])

    # ── SINGLES: size stakes from the live ledger (bankroll + recent-ROI "pain penalty") ──
    try:
        ledger = Ledger.load(LEDGER_PATH)
        run_date = pd.Timestamp.now().strftime("%Y-%m-%d")
        placed, skipped = ledger.plan_and_record(candidates, run_date)
        ledger.save()
        print("\n💰 SINGLE BET STAKES (one bet per match per tier)")
        for b in placed:
            print(f"   [{b['tier']}] {b['match']:<40} {b['pick']:<8} @ {b['odds']:.2f} | prob {b['prob']*100:.1f}% | "
                  f"edge {b['edge']*100:.1f}% | STAKE {b['stake']:,.0f}  ({b['mode']})")
        for sk in skipped:
            print(f"   (skipped) {sk['Match'] if 'Match' in sk else sk['match']}: {sk['reason']}")
        with open(SINGLES_JSON_PATH, "w") as f:
            json.dump({"run_date": run_date, "placed": placed, "skipped": [
                {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v)) for k, v in sk.items()}
                for sk in skipped]}, f, indent=2)
        print_summary(ledger)
    except FileNotFoundError as e:
        print(f"\n⚠️  No stakes computed. {e}")
    acca_legs = [c for c in candidates if c["Verified"] is True and c["Tier"] == "xG" and c["Prob"] >= ACCA_LEG_MIN_PROB and c["Edge"] >= ACCA_LEG_MIN_EDGE and c["Odds"] <= ACCA_LEG_MAX_ODDS]

    built_accas = []
    if len(acca_legs) >= 2:
        acca_legs = sorted(acca_legs, key=lambda x: x["Edge"], reverse=True)[:MAX_ACCA_LEGS_CONSIDERED]
        for size in ACCA_SIZES:
            if len(acca_legs) < size: continue
            for combo in itertools.combinations(acca_legs, size):
                if len(set([l["Match"] for l in combo])) < size: continue 
                joint_prob, combined_odds = np.prod([l["Prob"] for l in combo]), np.prod([l["Odds"] for l in combo])
                edge = (joint_prob * combined_odds) - 1.0
                if edge >= MIN_ACCA_EDGE: built_accas.append({"size": size, "legs": combo, "odds": combined_odds, "prob": joint_prob, "edge": edge})

    top_accas = []
    if built_accas:
        built_accas.sort(key=lambda x: x["edge"], reverse=True)
        leg_usage = {}
        for acca in built_accas:
            if len(top_accas) >= MAX_ACCAS_SHOWN: break
            if all(leg_usage.get(l["Match"], 0) < MAX_APPEARANCES_PER_LEG for l in acca["legs"]):
                top_accas.append(acca)
                for l in acca["legs"]: leg_usage[l["Match"]] = leg_usage.get(l["Match"], 0) + 1

    # ────────────────────────────────────────────────────────────────────────
    # 🌟 FIXED: LLM POST-ACCA AUDIT LAYER (WITH CHAIN-OF-THOUGHT)
    # ────────────────────────────────────────────────────────────────────────
    if USE_LLM_POST_ACCA_AUDIT and top_accas and llm_available():
        print("\n🔍 Executing Final LLM Audit on Finalized Accumulator Tickets...")
        audit_records = []
        for i, acca in enumerate(top_accas, 1):
            audit_records.append(f"Ticket {i}: {acca['size']} legs.")
            for leg in acca["legs"]:
                audit_records.append(
                    f"Match: {leg['Match']} | Pick: {leg['Pick']} | Odds for Pick: {leg['Odds']:.2f} | "
                    f"Model Prob: {leg['Prob']:.2f} | Standard Match Odds (1X2): Home {leg['Raw_Odds_H']:.2f}, "
                    f"Draw {leg['Raw_Odds_D']:.2f}, Away {leg['Raw_Odds_A']:.2f}"
                )
            audit_records.append("---")
            
        prompt = (
            "You are a professional, deep-thinking football analyst and sports betting quant. Review these accumulator tickets generated by a predictive algorithm.\n\n"
            "CRITICAL DECIMAL ODDS RULE:\n"
            "- LOWER decimal odds = Higher probability (Market Favorite).\n"
            "- HIGHER decimal odds = Lower probability (Market Underdog).\n\n"
            "ALGORITHMIC CONTEXT:\n"
            "This algorithm is specifically tuned to exploit hidden value using four advanced tactical triggers. You must evaluate if the pick aligns with one of these narratives:\n"
            "1. STYLE CLASH: Counter-attacking lethality against vulnerable high-possession teams.\n"
            "2. FORTRESS: Extreme home-field dominance defying overall league position.\n"
            "3. DESPERATION: Late-season relegation survival urgency overperforming basic stats.\n"
            "4. EURO HANGOVER: Favorite vulnerability due to midweek European fixture fatigue on short rest.\n\n"
            "For EACH leg in the ticket, apply this reasoning:\n"
            "Step 1: Identify the market favorite using the Standard Match Odds.\n"
            "Step 2: Evaluate the true football context (pedigree, league dynamics, typical home advantage).\n"
            "Step 3: Evaluate the algorithm's 'Pick'. If it backs a market underdog (e.g., X2 against a favorite), DOES IT MAKE TACTICAL SENSE? Is the home team a false favorite vulnerable to a 'Style Clash'? Is the underdog fighting for 'Desperation' survival? If the tactical narrative justifies the algorithmic edge, mark it 'bam'.\n"
            "Step 4: Look at previous H2H between both teams while playing away and home in their last 5 matches.\n"
            "Step 5: If the pick contradicts strong historical H2H trends, or if the algorithm is forcing a tactical narrative that doesn't actually fit the teams, mark it 'risky'. Only flag a pick as 'off' if it is utterly illogical (e.g., backing a severely outclassed relegation team away at a rested title contender, or a team with bad losing streak and they are facing a team with a good streak).\n\n"
            "Return ONLY a valid JSON object in this exact structure without markdown formatting:\n"
            "{\n"
            '  "ticket_1": {\n'
            '    "Match Name": {"market_favorite": "Home/Away/None", "status": "bam", "risky", or "off", "remark": "Brief explanation blending odds analysis, the algorithm\'s tactical angles (Fortress/Style Clash/etc.), and real football context."}\n'
            "  }\n"
            "}\n\n"
            "Tickets to audit:\n" + "\n".join(audit_records)
        )
        
        try:
            llm_audit_results = ask_json(prompt)
            
            for i, acca in enumerate(top_accas, 1):
                ticket_key = f"ticket_{i}"
                if ticket_key in llm_audit_results:
                    for leg in acca["legs"]:
                        match_name = leg["Match"]
                        if match_name in llm_audit_results[ticket_key]:
                            leg["llm_audit"] = llm_audit_results[ticket_key][match_name]
                        else:
                            leg["llm_audit"] = {"status": "unreviewed", "remark": "Match missing from LLM response"}
        except Exception as e:
            print(f"⚠️ LLM Audit failed ({e}). Proceeding without audit remarks.")
            for acca in top_accas:
                for leg in acca["legs"]: leg["llm_audit"] = {"status": "error", "remark": str(e)}
    
    acca_export = []
    for i, acca in enumerate(top_accas, 1):
        print(f"\n🔥 TICKET {i}: {acca['size']}-Leg Acca | Total Odds: {acca['odds']:.2f} | True Edge: {acca['edge']*100:.1f}%")
        for leg in acca["legs"]:
            audit_str = f" | 🤖 LLM: {leg.get('llm_audit', {}).get('status', 'N/A').upper()} - {leg.get('llm_audit', {}).get('remark', '')}" if 'llm_audit' in leg else ""
            print(f"   -> [{leg['League']}] {leg['Match']} ({leg['Pick']}) | Odds: {leg['Odds']:.2f} | True Prob: {leg['Prob']*100:.1f}%{audit_str}")
        
        acca_export.append({
            "ticket_num": i, "size": acca["size"], "combined_odds": round(acca["odds"], 3),
            "combined_prob": round(acca["prob"], 4), "combined_edge": round(acca["edge"], 4),
            "legs": [{"league": l["League"], "match": l["Match"], "pick": l["Pick"], "odds": l["Odds"], "prob": l["Prob"], "edge": l["Edge"], "llm_audit": l.get("llm_audit")} for l in acca["legs"]],
        })
    with open(ACCA_JSON_PATH, "w") as f:
        json.dump(acca_export, f, indent=2)

if __name__ == "__main__":
    run_live_parquet_bot()