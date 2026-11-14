import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

TELEMETRY_PATH = Path("./frontend_data/match_telemetry_master.json")
OUTPUT_DIR = Path("./frontend_data")

# ── per-leg quality gate (Weekdays) ──
LEG_MIN_PROB = 0.80             
LEG_MIN_EDGE = 0.02              
LEG_MAX_ODDS = 2.80              
MAX_LEGS_CONSIDERED_PER_DAY = 15 

# ── per-leg quality gate (Weekends - Stricter to reduce volume trap) ──
WEEKEND_MIN_PROB = 0.85
WEEKEND_MIN_EDGE = 0.05

# ── accumulator construction ──
ACCA_SIZES = (2, 3, 4, 5)        
MIN_ACCA_EDGE = 0.10             
MAX_ACCAS_PER_DAY = 5            

# ── staking & scheduling ──
FLAT_STAKE_FRACTION = 0.01
FLAT_SINGLE_STAKE = 50.0  
BANKROLL_START = 5000.0
AVOID_DAYS_OF_WEEK = [''] 


def _single_leg_candidates(df: pd.DataFrame) -> pd.DataFrame:
    legs = []
    
    for _, row in df.iterrows():
        # Raw Odds
        o_h = row.get("odds_H")
        o_d = row.get("odds_D")
        o_a = row.get("odds_A")
        o_over = row.get("odds_over25")
        
        # Calculate standard Double Chance odds if not directly present in telemetry
        odds_1x = row.get("odds_1X")
        if pd.isna(odds_1x) and pd.notna(o_h) and pd.notna(o_d) and o_h > 1 and o_d > 1:
            odds_1x = 1.0 / ((1.0 / o_h) + (1.0 / o_d))
            
        odds_x2 = row.get("odds_X2")
        if pd.isna(odds_x2) and pd.notna(o_a) and pd.notna(o_d) and o_a > 1 and o_d > 1:
            odds_x2 = 1.0 / ((1.0 / o_a) + (1.0 / o_d))

        # Probabilities
        p_h = row.get("xg_prob_H")
        p_d = row.get("xg_prob_D")
        p_a = row.get("xg_prob_A")
        
        p_1x = (p_h + p_d) if pd.notna(p_h) and pd.notna(p_d) else np.nan
        p_x2 = (p_a + p_d) if pd.notna(p_a) and pd.notna(p_d) else np.nan

        # All 5 Core Markets
        markets = [
            ("H", p_h, o_h, lambda r: r["gh"] > r["ga"]),
            ("A", p_a, o_a, lambda r: r["ga"] > r["gh"]),
            ("1X", p_1x, odds_1x, lambda r: r["gh"] >= r["ga"]),
            ("X2", p_x2, odds_x2, lambda r: r["ga"] >= r["gh"]),
            ("OVER25", row.get("xg_prob_over25"), o_over, lambda r: (r["gh"] + r["ga"]) > 2.5),
        ]
        
        for market, p, o, won_fn in markets:
            if pd.isna(p) or pd.isna(o) or o <= 1.0:
                continue
            edge = (p * o) - 1.0
            
            # Dynamic Gating for Weekends
            dow = row.get("dow")
            if dow in ["Saturday", "Sunday"]:
                min_p = WEEKEND_MIN_PROB
                min_e = WEEKEND_MIN_EDGE
            else:
                min_p = LEG_MIN_PROB
                min_e = LEG_MIN_EDGE

            if p >= min_p and edge >= min_e and o <= LEG_MAX_ODDS:
                legs.append({
                    "date": row["date"], 
                    "dow": dow, 
                    "div": row["div"], 
                    "match": f"{row['home']} v {row['away']}",
                    "market": market, "prob": float(p), "odds": float(o), "edge": float(edge),
                    "won": bool(won_fn(row)),
                    "ft_score": str(row.get("ft_score", "UNK")),
                    "is_draw": bool(row["gh"] == row["ga"]) 
                })
    return pd.DataFrame(legs)


def build_and_backtest_full_analysis(telemetry_path: Path = TELEMETRY_PATH):
    if not telemetry_path.exists():
        print(f"telemetry not found at {telemetry_path} — run engine.py first.")
        return

    df = pd.read_json(telemetry_path)
    df["date"] = pd.to_datetime(df["date"])
    df["dow"] = df["date"].dt.day_name()
    
    if AVOID_DAYS_OF_WEEK:
        df = df[~df["dow"].isin(AVOID_DAYS_OF_WEEK)]

    df["gh"] = df["ft_score"].str.split("-").str[0].astype(float)
    df["ga"] = df["ft_score"].str.split("-").str[1].astype(float)

    legs = _single_leg_candidates(df)
    if legs.empty:
        print("no legs cleared the gate.")
        return

    # ========================================================================= #
    # 1. SINGLES STRATEGY (Flat Staking 1% per leg - Professional Risk Mgmt)
    # ========================================================================= #
    bankroll_singles = BANKROLL_START
    singles_records = []
    
    total_single_wins = 0
    total_single_bets = 0
    draw_losses_singles = 0

    for date, day_legs in legs.groupby("date"):
        day_legs = day_legs.sort_values("edge", ascending=False).head(MAX_LEGS_CONSIDERED_PER_DAY).reset_index(drop=True)
        if len(day_legs) == 0: continue
        
        daily_pnl = 0
        daily_staked = 0
        
        for _, leg in day_legs.iterrows():
            total_single_bets += 1
            daily_staked += FLAT_SINGLE_STAKE
            if leg["won"]:
                daily_pnl += FLAT_SINGLE_STAKE * (leg["odds"] - 1.0)
                total_single_wins += 1
            else:
                daily_pnl -= FLAT_SINGLE_STAKE
                if leg["is_draw"] and leg["market"] in ["H", "A"]:
                    draw_losses_singles += 1
                
        bankroll_singles += daily_pnl
        singles_records.append({
            "date": date.strftime("%Y-%m-%d"),
            "staked": daily_staked,
            "pnl": daily_pnl,
            "bankroll_after": bankroll_singles
        })

    # ========================================================================= #
    # 2. ACCUMULATOR STRATEGY & DEEP DIAGNOSTICS
    # ========================================================================= #
    bankroll_accas = BANKROLL_START
    acca_records = []
    
    total_ha_losses = 0
    total_ha_draw_kills = 0
    nm_under_5 = 0
    nm_under_5_draw = 0
    nm_5_plus = 0
    nm_5_plus_draw = 0

    for date, day_legs in legs.groupby("date"):
        day_legs = day_legs.sort_values("edge", ascending=False).head(MAX_LEGS_CONSIDERED_PER_DAY).reset_index(drop=True)
        if len(day_legs) < 2: continue  

        candidates = []
        for size in ACCA_SIZES:
            if len(day_legs) < size: continue
            for combo_idx in itertools.combinations(day_legs.index, size):
                combo = day_legs.loc[list(combo_idx)]
                if combo["match"].duplicated().any(): continue
                
                joint_prob = float(combo["prob"].prod())
                combined_odds = float(combo["odds"].prod())
                combined_edge = (joint_prob * combined_odds) - 1.0
                
                if combined_edge < MIN_ACCA_EDGE: continue
                
                failed_count = len(combo) - combo["won"].sum()
                draw_ruined_this_ticket = False
                
                for _, leg in combo.iterrows():
                    if not leg["won"] and leg["market"] in ["H", "A"]:
                        total_ha_losses += 1
                        if leg["is_draw"]:
                            total_ha_draw_kills += 1
                            draw_ruined_this_ticket = True
                
                candidates.append({
                    "date": date.strftime("%Y-%m-%d"), 
                    "dow": day_legs.iloc[0]["dow"], 
                    "num_legs": size,
                    "legs": combo[["div", "match", "market", "prob", "odds", "won", "ft_score", "is_draw"]].to_dict("records"),
                    "combined_odds": combined_odds, 
                    "combined_edge": combined_edge,
                    "all_won": bool(combo["won"].all()),
                    "failed_legs": int(failed_count),
                    "draw_ruined": draw_ruined_this_ticket
                })

        if not candidates: continue

        candidates.sort(key=lambda c: c["combined_edge"], reverse=True)
        
        daily_staked = 0
        daily_pnl = 0
        
        for acca in candidates[:MAX_ACCAS_PER_DAY]:
            stake = round(bankroll_accas * FLAT_STAKE_FRACTION, 2)
            pnl = stake * (acca["combined_odds"] - 1.0) if acca["all_won"] else -stake
            daily_staked += stake
            daily_pnl += pnl
            
            acca.update({"stake": stake, "pnl": round(pnl, 2), "bankroll_after": round(bankroll_accas + daily_pnl, 2)})
            acca_records.append(acca)
            
            if acca["num_legs"] < 5 and acca["failed_legs"] == 1:
                nm_under_5 += 1
                if acca["draw_ruined"]: nm_under_5_draw += 1
            elif acca["num_legs"] >= 5 and acca["failed_legs"] == 2:
                nm_5_plus += 1
                if acca["draw_ruined"]: nm_5_plus_draw += 1
                
        bankroll_accas += daily_pnl

    with open(OUTPUT_DIR / "acca_diagnostics.json", "w") as f:
        json.dump(acca_records, f, indent=2, default=str)

    # ========================================================================= #
    # 3. PRINT THE FULL-BLOWN ANALYSIS
    # ========================================================================= #
    df_singles = pd.DataFrame(singles_records)
    rdf = pd.DataFrame(acca_records)

    print("\n" + "=" * 80)
    print(" 📊 FULL PIPELINE ANALYSIS: DOUBLE CHANCE SINGLES vs ACCAS")
    print("=" * 80)
    
    if len(df_singles):
        s_staked = df_singles['staked'].sum()
        s_pnl = df_singles['pnl'].sum()
        s_roi = (s_pnl / s_staked) * 100 if s_staked > 0 else 0
        s_hit_rate = (total_single_wins / total_single_bets) * 100 if total_single_bets > 0 else 0
        
        print("\n 🟢 1. SINGLES STRATEGY (1% Flat Stake per Game)")
        print(f"  Total Staked: {s_staked:,.2f}")
        print(f"  Total Profit/Loss: {s_pnl:+,.2f}")
        print(f"  Final Bankroll: {bankroll_singles:,.2f}")
        print(f"  Overall ROI: {s_roi:+.2f}%")
        print(f"  Singles Hit Rate: {s_hit_rate:.1f}% ({total_single_wins}/{total_single_bets} bets won)")
        
        if total_single_bets - total_single_wins > 0:
            print(f"  ↳ Straight Wins Lost specifically to Draws: {draw_losses_singles} ({draw_losses_singles/(total_single_bets-total_single_wins)*100:.1f}% of all lost bets)")
        
    if len(rdf):
        wins = int(rdf["all_won"].sum())
        staked = float(rdf["stake"].sum())
        pnl = float(rdf["pnl"].sum())
        a_roi = (pnl / staked) * 100 if staked > 0 else 0
        
        print("\n 🔵 2. ACCUMULATOR STRATEGY (Max 5 Tickets/Day, 1% Stake)")
        print(f"  Hit rate: {wins/len(rdf):.1%} ({wins} won / {len(rdf)} tickets)")
        print(f"  Total Staked: {staked:,.2f}")
        print(f"  Total Profit/Loss: {pnl:+,.2f}")
        print(f"  Final Bankroll: {bankroll_accas:,.2f}")
        print(f"  Overall ROI: {a_roi:+.2f}%")
        print("-" * 80)
        
        print(" 📅 3. DAY OF WEEK PERFORMANCE (Accas):")
        dow_stats = rdf.groupby("dow").apply(lambda g: pd.Series({
            "Tickets": len(g),
            "Wins": g["all_won"].sum(),
            "Win %": (g["all_won"].sum() / len(g)) * 100,
            "Staked": g["stake"].sum(),
            "PnL": g["pnl"].sum(),
            "ROI %": (g["pnl"].sum() / g["stake"].sum()) * 100 if g["stake"].sum() > 0 else 0
        })).sort_values("ROI %", ascending=False)
        
        for dow, row in dow_stats.iterrows():
            print(f"  {dow:9s} | Tickets: {int(row['Tickets']):4d} | Win %: {row['Win %']:5.1f}% | PnL: {row['PnL']:+8.2f} | ROI: {row['ROI %']:+6.1f}%")
            
        print("-" * 80)
        
        cut_distribution = rdf['failed_legs'].value_counts().sort_index()
        print(f" ✂️ 4. TICKET CUT DISTRIBUTION:")
        for cuts, count in cut_distribution.items():
            if cuts == 0:
                print(f"  ✅ Won flawlessly: {count:,} tickets")
            else:
                print(f"  ❌ Cut by {cuts} leg(s): {count:,} tickets ({(count/len(rdf))*100:.1f}%)")
        
        print("-" * 80)
        print(" 💔 5. HEARTBREAK ANALYSIS (Why Accas Lose):")
        pct_under_5 = (nm_under_5_draw / nm_under_5 * 100) if nm_under_5 > 0 else 0
        pct_5_plus = (nm_5_plus_draw / nm_5_plus * 100) if nm_5_plus > 0 else 0
        
        print(f"  [< 5 Legs] Cut by exactly 1 game: {nm_under_5:,} tickets")
        print(f"      ↳ Ruined specifically by a Draw: {nm_under_5_draw:,} tickets ({pct_under_5:.1f}%)")
        
        print(f"  [5+ Legs]  Cut by exactly 2 games: {nm_5_plus:,} tickets")
        print(f"      ↳ Ruined specifically by a Draw: {nm_5_plus_draw:,} tickets ({pct_5_plus:.1f}%)")
            
    print("\n" + "=" * 80)


if __name__ == "__main__":
    build_and_backtest_full_analysis()