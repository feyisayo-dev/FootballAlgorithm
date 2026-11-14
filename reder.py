import os
import json
import pandas as pd
import lightgbm as lgb

TELEMETRY_PATH = "./frontend_data/match_telemetry_master.csv"
MODEL_PATH = "master_1x2_model.txt"
FEATURES_PATH = "master_features_1x2.json"

def analyze_drivers():
    if not os.path.exists(TELEMETRY_PATH):
        return print(f"❌ '{TELEMETRY_PATH}' not found.")

    df = pd.read_csv(TELEMETRY_PATH, low_memory=False)

    # 1. LightGBM Gain Importance (What the AI relies on most)
    if os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH):
        model = lgb.Booster(model_file=MODEL_PATH)
        with open(FEATURES_PATH, "r") as f:
            feat_names = json.load(f)
            
        importances = model.feature_importance(importance_type="gain")
        feat_df = pd.DataFrame({"Feature": feat_names, "Importance_Gain": importances})
        top_feats = feat_df.sort_values(by="Importance_Gain", ascending=False).head(10)

        print("\n========================================================")
        print("🧠 TOP 10 VARIABLES DRIVING MODEL PREDICTIONS (GAIN)")
        print("========================================================")
        print(top_feats.to_string(index=False))

    # 2. P&L by League (Where the funds come from)
    print("\n========================================================")
    print("🏆 PROFIT & LOSS BY LEAGUE (DIV)")
    print("========================================================")
    for tier in ["xg", "clf"]:
        executed = df[df[f"{tier}_decision_status"] == "EXECUTED"].copy()
        if executed.empty:
            continue
        summary = executed.groupby("div").agg(
            Bets=(f"{tier}_won", "count"),
            Wins=(f"{tier}_won", "sum"),
            Staked=(f"{tier}_stake", "sum"),
            PnL=(f"{tier}_pnl", "sum")
        )
        summary["ROI_%"] = (summary["PnL"] / summary["Staked"]) * 100
        print(f"\n--- Tier: {tier.upper()} ---")
        print(summary.sort_values(by="PnL", ascending=False).head(8).to_string())

    # 3. P&L by Market Target
    print("\n========================================================")
    print("🎯 PROFIT & LOSS BY MARKET PICK")
    print("========================================================")
    for tier in ["xg", "clf"]:
        executed = df[df[f"{tier}_decision_status"] == "EXECUTED"].copy()
        if executed.empty:
            continue
        mkt_summary = executed.groupby(f"{tier}_target_pick").agg(
            Bets=(f"{tier}_won", "count"),
            Wins=(f"{tier}_won", "sum"),
            Staked=(f"{tier}_stake", "sum"),
            PnL=(f"{tier}_pnl", "sum")
        )
        mkt_summary["ROI_%"] = (mkt_summary["PnL"] / mkt_summary["Staked"]) * 100
        print(f"\n--- Tier: {tier.upper()} Picks ---")
        print(mkt_summary.sort_values(by="PnL", ascending=False).to_string())

if __name__ == "__main__":
    analyze_drivers()