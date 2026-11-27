import os
import pandas as pd

TELEMETRY_PATH = "./frontend_data/referee_telemetry_master.csv"

def check_accuracy():
    if not os.path.exists(TELEMETRY_PATH):
        return print(f"❌ '{TELEMETRY_PATH}' not found. Run referee_engine.py first.")

    df = pd.read_csv(TELEMETRY_PATH, low_memory=False)
    
    # 1. Evaluate Total Cards (Over 4.5 Line)
    print("\n========================================================")
    print(" 🟨 TOTAL CARDS (OVER 4.5) - ACCURACY BY CONFIDENCE")
    print("========================================================")
    for thresh in [0.50, 0.55, 0.60, 0.65, 0.70]:
        mask = df['prob_over_4.5_cards'] >= thresh
        subset = df[mask]
        if len(subset) == 0: 
            continue
        hit_rate = subset['hit_over_cards'].mean() * 100
        print(f"Model Confidence >= {thresh*100:.0f}% | Matches Found: {len(subset):>5,}| Actual Hit Rate: {hit_rate:.2f}%")

    # 2. Evaluate Total Fouls (Over 22.5 Line)
    print("\n========================================================")
    print(" 🛑 TOTAL FOULS (OVER 22.5) - ACCURACY BY CONFIDENCE")
    print("========================================================")
    for thresh in [0.50, 0.55, 0.60, 0.65, 0.70]:
        mask = df['prob_over_22.5_fouls'] >= thresh
        subset = df[mask]
        if len(subset) == 0: 
            continue
        hit_rate = subset['hit_over_fouls'].mean() * 100
        print(f"Model Confidence >= {thresh*100:.0f}% | Matches Found: {len(subset):>5,}| Actual Hit Rate: {hit_rate:.2f}%")

    # 3. Find the most exploitable leagues for Cards
    print("\n========================================================")
    print(" 🏆 MOST PREDICTABLE LEAGUES FOR CARDS (At >55% Confidence)")
    print("========================================================")
    card_bets = df[df['prob_over_4.5_cards'] >= 0.55].copy()
    
    if not card_bets.empty:
        league_acc = card_bets.groupby('div').agg(
            Matches=('hit_over_cards', 'count'),
            Wins=('hit_over_cards', 'sum')
        )
        league_acc['Accuracy_%'] = (league_acc['Wins'] / league_acc['Matches']) * 100
        
        # Only show leagues where the model found at least 50 high-confidence edges
        league_acc = league_acc[league_acc['Matches'] >= 50].sort_values(by='Accuracy_%', ascending=False)
        print(league_acc.head(10).to_string())
    else:
        print("Not enough high-confidence data to rank leagues yet.")

if __name__ == "__main__":
    check_accuracy()