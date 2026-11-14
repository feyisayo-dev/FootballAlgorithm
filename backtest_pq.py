import os
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")

from parquet import (
    DATA_DIR, PQ_DIR, OUTPUT_DIR,
    build_contextual_features, build_player_lineup_features, build_leakfree_tactical_features, 
    build_crosswalk, compute_league_entropy_features
)
from unified_engine import (
    load_all_csvs, build_elo_with_streaks, assemble_features, feature_cols, train_poisson_xg, bivariate_poisson_probs
)

def run_sniper_backtest():
    print("==================================================================")
    print(" 🎯 UNCALIBRATED SNIPER BACKTEST (FLAT $100 STAKES)")
    print("==================================================================")
    
    # 1. Feature Assembly
    raw = load_all_csvs(DATA_DIR)
    elo_df, _ = build_elo_with_streaks(raw)
    
    feats = assemble_features(raw, elo_df)
    ctx_feats = build_contextual_features(raw, elo_df)
    entropy_feats = compute_league_entropy_features(raw)
    
    feats = feats.merge(ctx_feats, on="match_id", how="left").merge(entropy_feats, on="match_id", how="left")
    
    if os.path.exists(PQ_DIR):
        crosswalk = build_crosswalk(raw, PQ_DIR)
        feats = feats.merge(crosswalk, on="match_id", how="left")
        lineups = build_player_lineup_features(PQ_DIR)
        tactics = build_leakfree_tactical_features(PQ_DIR)
        fx = pd.read_parquet(Path(PQ_DIR) / "fixtures.parquet")[["id", "home_team_id", "away_team_id"]].rename(columns={"id": "fixture_id"})
        feats = feats.merge(fx, on="fixture_id", how="left")

        if not lineups.empty:
            h_line = lineups.rename(columns={c: f"h_{c}" for c in lineups.columns if c not in ("fixture_id", "team_id")})
            a_line = lineups.rename(columns={c: f"a_{c}" for c in lineups.columns if c not in ("fixture_id", "team_id")})
            feats = feats.merge(h_line, left_on=["fixture_id", "home_team_id"], right_on=["fixture_id", "team_id"], how="left")
            feats = feats.merge(a_line, left_on=["fixture_id", "away_team_id"], right_on=["fixture_id", "team_id"], how="left", suffixes=("", "_away_drop"))
            feats["d_lineup_strength"] = (feats["h_lineup_strength_delta"].fillna(0) - feats["a_lineup_strength_delta"].fillna(0)).astype(np.float32)

        if not tactics.empty:
            h_tac = tactics[tactics["is_home"] == 1].drop(columns=["is_home"])
            a_tac = tactics[tactics["is_home"] == 0].drop(columns=["is_home"])
            h_tac = h_tac.rename(columns={c: f"h_{c}" for c in h_tac.columns if c not in ("fixture_id", "team_id")})
            a_tac = a_tac.rename(columns={c: f"a_{c}" for c in a_tac.columns if c not in ("fixture_id", "team_id")})
            feats = feats.merge(h_tac, left_on=["fixture_id", "home_team_id"], right_on=["fixture_id", "team_id"], how="left")
            feats = feats.merge(a_tac, left_on=["fixture_id", "away_team_id"], right_on=["fixture_id", "team_id"], how="left", suffixes=("", "_tac_drop"))

        feats = feats.drop(columns=[c for c in feats.columns if "_drop" in c or c in ("team_id", "home_team_id", "away_team_id")], errors="ignore")

    df = feats[(feats["odds_H"].notna()) & (feats["ou_over"].notna()) & (feats["played"])].copy()

    # 2. Strict Timeline Split
    print("⚙️ Training RAW LightGBM models strictly on Parquet Era data (2020 - 2021)...")
    train_data = df[(df["season"] >= 2020) & (df["season"] < 2022)].copy()
    test_data = df[df["season"] >= 2022].copy()

    features_xg = [f for f in feature_cols(train_data, "XG") if train_data[f].nunique() > 1 and not train_data[f].isna().all()]
    features_1x2 = [f for f in feature_cols(train_data, "1X2") if train_data[f].nunique() > 1 and not train_data[f].isna().all()]
    features_ou = [f for f in feature_cols(train_data, "OU") if train_data[f].nunique() > 1 and not train_data[f].isna().all()]

    for ef in ["league_upset_rate", "league_dispersion", "div_overround", "h_early_season_trap", "a_early_season_trap", "h_winter_fatigue", "a_winter_fatigue", "h_rest_days", "a_rest_days"]:
        if ef in train_data.columns:
            if ef not in features_1x2: features_1x2.append(ef)
            if ef not in features_ou: features_ou.append(ef)
            if ef in ["league_dispersion", "div_overround", "h_rest_days", "a_rest_days"] and ef not in features_xg: features_xg.append(ef)

    # Train Raw Models
    xg_h_preds, xg_a_preds, m_xg_h, m_xg_a = train_poisson_xg(train_data, test_data, features_xg)
    
    mkt_1x2 = train_data[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(dtype=np.float64)
    w_1x2 = np.nan_to_num(1.0 / np.clip(np.nanmax(mkt_1x2, axis=1), 0.2, 1.0), nan=1.0)
    m_1x2 = lgb.train({"objective": "multiclass", "num_class": 3, "verbosity": -1, "seed": 42}, lgb.Dataset(train_data[features_1x2], label=train_data["y"], weight=w_1x2), 1500)

    w_ou = np.nan_to_num(1.0 / np.clip(train_data["mkt_OU_over"].to_numpy(dtype=np.float64), 0.2, 1.0), nan=1.0)
    m_ou = lgb.train({"objective": "binary", "metric": "binary_logloss", "verbosity": -1, "seed": 42}, lgb.Dataset(train_data[features_ou], label=train_data["y_ou"], weight=w_ou), 1500)

    # 3. Predict Blindly
    print(f"🧠 Running raw inference on {len(test_data)} test matches...")
    test_data["xg_proj_home"] = m_xg_h.predict(test_data[features_xg])
    test_data["xg_proj_away"] = m_xg_a.predict(test_data[features_xg])
    
    clf_1x2 = m_1x2.predict(test_data[features_1x2])
    test_data["clf_H"] = clf_1x2[:, 0]
    test_data["clf_A"] = clf_1x2[:, 2]
    test_data["clf_over"] = m_ou.predict(test_data[features_ou])

    # 4. Bankroll Simulation
    MIN_EDGE = 0.05
    MIN_ODDS = 1.60
    MAX_ODDS = 3.30
    FLAT_STAKE = 100.0
    
    telemetry_logs = []
    bets_1x2, wins_1x2, pnl_1x2 = 0, 0, 0.0

    for _, row in test_data.iterrows():
        gh, ga = int(row["gh"]), int(row["ga"])
        home_won, away_won = (gh > ga), (ga > gh)
        o_h, o_a = float(row["odds_H"]), float(row["odds_A"])
        mkt_h, mkt_a = 1.0 / o_h, 1.0 / o_a

        edge_h = (row["clf_H"] / mkt_h) - 1.0
        edge_a = (row["clf_A"] / mkt_a) - 1.0

        log_entry = {"date": row["date"], "league": row["div"], "home": row["HomeTeam"], "away": row["AwayTeam"], "1x2_market": "NONE"}

        if edge_h >= MIN_EDGE and row["clf_H"] > 0.30 and MIN_ODDS <= o_h <= MAX_ODDS:
            bets_1x2 += 1
            log_entry.update({"1x2_market": "HOME", "1x2_odds": o_h, "1x2_stake": FLAT_STAKE})
            if home_won:
                wins_1x2 += 1
                profit = FLAT_STAKE * (o_h - 1.0)
                pnl_1x2 += profit
                log_entry["1x2_pnl"] = profit
            else:
                pnl_1x2 -= FLAT_STAKE
                log_entry["1x2_pnl"] = -FLAT_STAKE
            telemetry_logs.append(log_entry)

        elif edge_a >= MIN_EDGE and row["clf_A"] > 0.30 and MIN_ODDS <= o_a <= MAX_ODDS:
            bets_1x2 += 1
            log_entry.update({"1x2_market": "AWAY", "1x2_odds": o_a, "1x2_stake": FLAT_STAKE})
            if away_won:
                wins_1x2 += 1
                profit = FLAT_STAKE * (o_a - 1.0)
                pnl_1x2 += profit
                log_entry["1x2_pnl"] = profit
            else:
                pnl_1x2 -= FLAT_STAKE
                log_entry["1x2_pnl"] = -FLAT_STAKE
            telemetry_logs.append(log_entry)

    pd.DataFrame(telemetry_logs).to_csv(Path(OUTPUT_DIR) / "backtest_telemetry_results.csv", index=False)

    print("\n==================================================================")
    print(" 🏆 UNCALIBRATED PERFORMANCE REPORT (FLAT $100 STAKES)")
    print("==================================================================")
    if bets_1x2 > 0:
        print(f"  Target Odds Bracket: {MIN_ODDS} to {MAX_ODDS}")
        print(f"  Total Bets Placed:   {bets_1x2:,}")
        print(f"  Hit Rate:            {(wins_1x2 / bets_1x2) * 100:.1f}% ({wins_1x2} wins)")
        print(f"  Net Profit:          ${pnl_1x2:,.2f}")
        print(f"  ROI (Yield):         {(pnl_1x2 / (bets_1x2 * FLAT_STAKE)) * 100:+.2f}%")
    print("==================================================================")

if __name__ == "__main__":
    run_sniper_backtest()