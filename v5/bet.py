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
from auditor import audit_candidates, save_audit, SINGLE_VERDICTS, ACCA_VERDICTS
from parquet import (
    load_all_csvs, build_feature_matrix,
    apply_vector_scaling_1x2,
    XG_THRESH, CLF_THRESH, load_best_toggles,
    USE_V5_MATHS, V5_THRESH, V5_PARAMS_PATH,
)
import goalmodel as G
from settings import (
    DATA_DIR, PQ_DIR, OUTPUT_DIR, LIVE_CSV_PATH, TEAM_MAP_CACHE_PATH, ELO_PATH,
)
from staking import Ledger, print_summary

ACCA_JSON_PATH = Path(OUTPUT_DIR) / "live_acca_tickets.json"
LEDGER_PATH = Path(OUTPUT_DIR) / "live_bankroll_state.json"
SINGLES_JSON_PATH = Path(OUTPUT_DIR) / "live_single_bets.json"

if not llm_available():
    print("⚠️  GROQ_API_KEY is not set (.env or environment): LLM injury check and AI audit will be SKIPPED.")

# ============================================================================ #
# 🎛️ MASTER TOGGLES
# ============================================================================ #
USE_LLM_PREMATCH_INJURY = False    
USE_AI_AUDIT = True              # AI scrutinises every ML pick BEFORE stakes and accas
MAX_SMALL_BAM_PER_ACCA = 1
AUDIT_FOCUS = "Check for these angles and credit one only if the fact sheet shows it: STYLE CLASH (scoring/conceding profiles), FORTRESS (home record far above overall record), DESPERATION (near the bottom late in the season), FATIGUE (very short rest). A backed team on a bad losing run against an opponent on a good run is a major red flag."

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

    # a scraped league code we don't train on (e.g. 'UNK') -> the home team's own league in our data
    last_div = history_df.sort_values("date").groupby("HomeTeam")["div"].last()
    known_divs = set(history_df["div"].astype(str))
    live_df["div"] = [d if d in known_divs else last_div.get(h, d) for d, h in zip(live_df["div"].astype(str), live_df["HomeTeam"])]

    combined_df = pd.concat([history_df, live_df], ignore_index=True)
    combined_df['match_id'] = np.arange(len(combined_df))

    features, _ = build_feature_matrix(combined_df, PQ_DIR)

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

    v5_on = USE_V5_MATHS and V5_PARAMS_PATH.exists()
    if USE_V5_MATHS and not v5_on:
        print(f"⚠️  {V5_PARAMS_PATH} missing (run_pipeline.py stage 11): using the v4 independent-Poisson xG tier.")
    for k in ("H", "D", "A", "1X", "X2", "over25"):
        today[f"xg_se_{k}"] = 0.0
    if v5_on:
        # v5: ratings/LightGBM ensemble mean -> NB + Dixon-Coles grid -> log-space blend with the
        # Shin-de-margined live market. Prob is the BLENDED probability; every pick carries its SE.
        params = G.load_params(V5_PARAMS_PATH)
        rt = G.ratings_for(combined_df, params).set_index("match_id").reindex(today["match_id"].to_numpy())
        mf = G.model_frame(today["xg_proj_home"].to_numpy(), today["xg_proj_away"].to_numpy(),
                           rt["rt_mu_h"].to_numpy(), rt["rt_mu_a"].to_numpy(),
                           rt["n_eff_h"].to_numpy(), rt["n_eff_a"].to_numpy(), params)
        B = G.blended_markets(mf, G.market_probs(today, "odds"), params)
        today["xg_model_H"], today["xg_model_D"], today["xg_model_A"] = mf["H"], mf["D"], mf["A"]
        today["xg_model_over25"] = mf["over25"]
        today["xg_proj_home"], today["xg_proj_away"] = mf["mu_h"], mf["mu_a"]
        for k in ("H", "D", "A", "1X", "X2", "over25"):
            today[f"xg_prob_{k}"] = B[k]
            today[f"xg_se_{k}"] = B["se_" + k]
        print(f"   v5 maths: blend weight on the model 1X2 {params['blend']['1x2']:.2f} / O/U {params['blend']['ou']:.2f}, "
              f"SE floor {params['se_floor']:.3f}")
    else:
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

    def evaluate_gate(prob, edge, min_prob, min_edge, max_edge, max_odds, actual_odds, is_verified, se_edge=0.0):
        if not is_verified: return "Unverified Elo Mapping"
        if pd.isna(actual_odds) or actual_odds <= 1.0: return "Missing/Invalid Market Odds"
        if actual_odds > max_odds: return "Odds Exceed Max"
        if prob < min_prob: return "Probability Below Floor"
        if edge < min_edge: return "Edge Below Floor"
        if edge > max_edge: return "Toxic Edge"
        if se_edge and edge <= V5_THRESH["Z_SE"] * se_edge: return "Edge Within Its Own Standard Error"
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

        if v5_on:
            V = V5_THRESH
            evals = [(code, edge, row[f"xg_prob_{k}"], V["MIN_PROB"], V["MIN_EDGE"], 999.0, V["MAX_ODDS"], odds,
                      (odds * row[f"xg_se_{k}"]) if pd.notna(odds) else 0.0)
                     for code, k, edge, odds in (("xG_HOME", "H", xg_e_h, o_h), ("xG_AWAY", "A", xg_e_a, o_a),
                                                 ("xG_1X", "1X", xg_e_1x, odds_1x), ("xG_X2", "X2", xg_e_x2, odds_x2),
                                                 ("xG_OVER25", "over25", xg_e_o, o_over))]
        else:
            evals = [
                ("xG_HOME", xg_e_h, row['xg_prob_H'], XG_THRESH["MIN_PROB_HOME"], XG_THRESH["MIN_EDGE_1X2"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_h, 0.0),
                ("xG_AWAY", xg_e_a, row['xg_prob_A'], XG_THRESH["MIN_PROB_AWAY"], XG_THRESH["MIN_EDGE_1X2"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_a, 0.0),
                ("xG_1X", xg_e_1x, row['xg_prob_1X'], CLF_THRESH["MIN_PROB_DC"], CLF_THRESH["MIN_EDGE_DC"], XG_THRESH["MAX_ODDS"], XG_THRESH["MAX_ODDS"], odds_1x, 0.0),
                ("xG_X2", xg_e_x2, row['xg_prob_X2'], CLF_THRESH["MIN_PROB_DC"], CLF_THRESH["MIN_EDGE_DC"], XG_THRESH["MAX_ODDS"], XG_THRESH["MAX_ODDS"], odds_x2, 0.0),
                ("xG_OVER25", xg_e_o, row['xg_prob_over25'], XG_THRESH["MIN_PROB_OU"], XG_THRESH["MIN_EDGE_OU"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_over, 0.0)
            ]

        for code, edge, prob, min_prob, min_edge, max_edge, max_odds, odds, se_edge in evals:
            status = evaluate_gate(prob, edge, min_prob, min_edge, max_edge, max_odds, odds, is_verified, se_edge)
            match_analysis["Market_Evaluations"][code] = {"Model_Prob": round(prob, 3), "Edge": round(edge, 3),
                                                          "Edge_SE": round(float(se_edge), 4), "Status": status}
            if status == "PASSED":
                tier, pick = code.split('_', 1)
                clf_key = {"HOME": "clf_prob_H", "AWAY": "clf_prob_A", "1X": "clf_prob_1X", "X2": "clf_prob_X2", "OVER25": "clf_prob_over25"}[pick]
                # safer market the AI may SWITCH to: only with real scraped odds that clear the double-chance floors
                alternatives = {}
                alt_name, alt_odds, alt_prob, alt_edge = {"HOME": ("1X", scraped_1x, row["xg_prob_1X"], xg_e_1x),
                                                        "AWAY": ("X2", scraped_x2, row["xg_prob_X2"], xg_e_x2)}.get(pick, (None, np.nan, 0, -1))
                if alt_name and pd.notna(alt_odds) and 1.0 < alt_odds <= XG_THRESH["MAX_ODDS"] and alt_prob >= CLF_THRESH["MIN_PROB_DC"] and alt_edge >= CLF_THRESH["MIN_EDGE_DC"]:
                    alternatives[alt_name] = {"odds": float(alt_odds), "prob": float(alt_prob), "edge": float(alt_edge), "min_edge": CLF_THRESH["MIN_EDGE_DC"]}
                prob_se = float(se_edge / odds) if se_edge and odds else 0.0
                candidates.append({"Match": match_str, "League": row["div"], "Pick": pick, "Tier": tier, "Odds": odds, "Prob": prob, "Edge": edge,
                                   "Edge_SE": float(se_edge) if se_edge else None, "Prob_SE": prob_se,
                                   "Verified": is_verified, "Raw_Odds_H": o_h, "Raw_Odds_D": o_d, "Raw_Odds_A": o_a,
                                   "Home": row["HomeTeam"], "Away": row["AwayTeam"], "Min_Edge": min_edge, "Date": str(row["date"])[:10],
                                   "Context": {"xg_home": float(row["xg_proj_home"]), "xg_away": float(row["xg_proj_away"]), "clf_prob": float(row[clf_key])},
                                   "Alternatives": alternatives})
        deep_dive_records.append(match_analysis)

    save_deep_dive(deep_dive_records)

    if not candidates:
        # clear today's files so the booker can't book an old ticket
        save_audit([], OUTPUT_DIR, False)
        with open(ACCA_JSON_PATH, "w") as f: json.dump([], f)
        return print("\n🛑 Pipeline Finished. No matches passed the filters today.")

    # the odds file can list a match twice; keep the best-edge copy of each pick so the AI judges it once
    unique = {}
    for c in sorted(candidates, key=lambda c: c['Edge'], reverse=True):
        unique.setdefault((c['Match'], c['Tier'], c['Pick']), c)
    candidates = list(unique.values())

    # ── AI AUDIT: the ML brings the games, the AI scrutinises them ──
    audit_ran = USE_AI_AUDIT and llm_available()
    if audit_ran:
        reviewed = audit_candidates(candidates, history_df, OUTPUT_DIR, AUDIT_FOCUS)
        singles = [c for c in reviewed if c["Verdict"] in SINGLE_VERDICTS]
        acca_source = [c for c in reviewed if c["Verdict"] in ACCA_VERDICTS]
        print(f"\n🧾 AI passed {len(singles)} of {len(reviewed)} pick(s).")
    else:
        print("\n⚠️  AI audit is off: ML picks go through unaudited (the booker will not book them).")
        reviewed = singles = acca_source = candidates
    save_audit(reviewed, OUTPUT_DIR, audit_ran)

    # ── SINGLES: size stakes from the live ledger (bankroll + recent-ROI "pain penalty") ──
    try:
        ledger = Ledger.load(LEDGER_PATH)
        run_date = pd.Timestamp.now().strftime("%Y-%m-%d")
        placed, skipped = ledger.plan_and_record(singles, run_date)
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
    acca_legs = [c for c in acca_source if c["Verified"] is True and c["Tier"] == "xG" and c["Prob"] >= ACCA_LEG_MIN_PROB and c["Edge"] >= ACCA_LEG_MIN_EDGE and c["Odds"] <= ACCA_LEG_MAX_ODDS]

    built_accas = []
    if len(acca_legs) >= 2:
        acca_legs = sorted(acca_legs, key=lambda x: x["Edge"] / x["Edge_SE"] if x.get("Edge_SE") else x["Edge"],
                           reverse=True)[:MAX_ACCA_LEGS_CONSIDERED]
        for size in ACCA_SIZES:
            if len(acca_legs) < size: continue
            for combo in itertools.combinations(acca_legs, size):
                if len(set([l["Match"] for l in combo])) < size: continue
                if sum(l.get("Verdict") == "small bam" for l in combo) > MAX_SMALL_BAM_PER_ACCA: continue
                # v5: legs carry their own SE; same-league legs share correlated model error, and the
                # joint probability is discounted by ACCA_Z SDs of the summed log-probabilities.
                # (Two legs from the SAME match are still never combined: that needs the joint score grid.)
                ap = G.acca_price([l["Prob"] for l in combo], [l.get("Prob_SE") or 0.0 for l in combo],
                                  [l["Odds"] for l in combo], [l["League"] for l in combo])
                if ap["edge_conservative"] >= MIN_ACCA_EDGE:
                    built_accas.append({"size": size, "legs": combo, "odds": ap["odds"], "prob": ap["prob"],
                                        "prob_conservative": ap["prob_conservative"], "edge": ap["edge"],
                                        "edge_conservative": ap["edge_conservative"], "t": ap["t"]})

    top_accas = []
    if built_accas:
        built_accas.sort(key=lambda x: x["edge_conservative"], reverse=True)
        leg_usage = {}
        for acca in built_accas:
            if len(top_accas) >= MAX_ACCAS_SHOWN: break
            if all(leg_usage.get(l["Match"], 0) < MAX_APPEARANCES_PER_LEG for l in acca["legs"]):
                top_accas.append(acca)
                for l in acca["legs"]: leg_usage[l["Match"]] = leg_usage.get(l["Match"], 0) + 1

    def _leg(l):
        return {"league": l["League"], "match": l["Match"], "pick": l["Pick"], "odds": l["Odds"], "prob": l["Prob"],
                "edge": l["Edge"], "verdict": l.get("Verdict"), "llm_audit": l.get("llm_audit")}

    acca_export = []
    for i, acca in enumerate(top_accas, 1):
        print(f"\n🔥 TICKET {i}: {acca['size']}-Leg Acca | Total Odds: {acca['odds']:.2f} | Edge: {acca['edge']*100:.1f}% "
              f"(after uncertainty discount {acca['edge_conservative']*100:.1f}%)")
        for leg in acca["legs"]:
            audit_str = f" | 🤖 LLM: {leg.get('llm_audit', {}).get('status', 'N/A').upper()} - {leg.get('llm_audit', {}).get('remark', '')}" if 'llm_audit' in leg else ""
            print(f"   -> [{leg['League']}] {leg['Match']} ({leg['Pick']}) | Odds: {leg['Odds']:.2f} | True Prob: {leg['Prob']*100:.1f}%{audit_str}")
        acca_export.append({
            "ticket_num": i, "kind": "acca", "size": acca["size"], "combined_odds": round(acca["odds"], 3),
            "combined_prob": round(acca["prob"], 4), "combined_edge": round(acca["edge"], 4),
            "combined_prob_conservative": round(acca["prob_conservative"], 4),
            "combined_edge_conservative": round(acca["edge_conservative"], 4),
            "legs": [_leg(l) for l in acca["legs"]],
        })

    # Nothing the ML picked is lost: picks the AI passed but that fit no accumulator, and picks the AI
    # rejected, are written as extra entries so you can read every verdict. The booker only books legs whose
    # verdict is bookable, so the "rejected" entry is never booked.
    if audit_ran:
        in_acca = {l["Match"] for a in top_accas for l in a["legs"]}
        def _extra(kind, legs, note):
            if not legs: return
            odds, prob = float(np.prod([l["Odds"] for l in legs])), float(np.prod([l["Prob"] for l in legs]))
            print(f"\n📋 {note}")
            for l in legs:
                print(f"   -> [{l['League']}] {l['Match']} ({l['Pick']}) | Odds: {l['Odds']:.2f} | {l.get('llm_audit', {}).get('status', '').upper()} - {l.get('llm_audit', {}).get('remark', '')}")
            acca_export.append({"ticket_num": len(acca_export) + 1, "kind": kind, "note": note, "size": len(legs),
                                "combined_odds": round(odds, 3), "combined_prob": round(prob, 4),
                                "combined_edge": round(prob * odds - 1.0, 4), "legs": [_leg(l) for l in legs]})
        best = {}
        for c in sorted((c for c in reviewed if c.get("Verdict") in ACCA_VERDICTS and c["Match"] not in in_acca),
                        key=lambda c: c["Edge"], reverse=True):
            best.setdefault(c["Match"], c)
        _extra("spare", list(best.values()), "AI-PASSED picks that fit no accumulator (spare legs, listed together)")
        _extra("rejected", [c for c in reviewed if c.get("Verdict") not in ACCA_VERDICTS],
               "ML picks the AI did NOT pass (never booked)")
    with open(ACCA_JSON_PATH, "w") as f:
        json.dump(acca_export, f, indent=2)

if __name__ == "__main__":
    run_live_parquet_bot()