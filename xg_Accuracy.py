import os
import json
import pandas as pd
import numpy as np

FILE_PATH = "frontend_data/match_telemetry_master.json"
OUTPUT_JSON = "final_ensemble_accumulator_report.json"

# Best parameters from grid search
BEST_PARAMS = {
    'agreement': 0.25,
    'market_gap': 0.10,
    'prob_floor': 0.52,
    'odds_min': 1.10,
    'odds_max': 3.00,
    'edge_cap': 0.03,
    'over_xg_threshold': 2.60,
    'under_xg_threshold': 2.40,
}

def load_and_prepare_data():
    if not os.path.exists(FILE_PATH):
        print(f"❌ '{FILE_PATH}' not found.")
        return None

    df = pd.read_json(FILE_PATH)
    df = df.dropna(subset=['ft_score']).copy()

    df[['actual_gh', 'actual_ga']] = df['ft_score'].str.split('-', expand=True).astype(int)
    df['actual_total'] = df['actual_gh'] + df['actual_ga']
    df['actual_ou'] = np.where(df['actual_total'] > 2, 'OVER', 'UNDER')

    def get_winner(row):
        if row['actual_gh'] > row['actual_ga']:
            return 'H'
        elif row['actual_ga'] > row['actual_gh']:
            return 'A'
        else:
            return 'D'
    df['actual_winner'] = df.apply(get_winner, axis=1)

    required = [
        'xg_prob_H', 'xg_prob_A', 'xg_prob_D', 'xg_prob_over25',
        'clf_prob_H', 'clf_prob_A', 'clf_prob_D', 'clf_prob_over25',
        'clf_prob_1X', 'clf_prob_X2',
        'mkt_prob_H', 'mkt_prob_A',
        'xg_proj_total', 'ref_avg_goals',
        'odds_H', 'odds_A', 'odds_over25', 'odds_under25', 'odds_1X', 'odds_X2'
    ]
    for col in required:
        if col not in df.columns:
            df[col] = np.nan

    df['clf_prob_H'] = df['clf_prob_H'].fillna(df['xg_prob_H'])
    df['clf_prob_A'] = df['clf_prob_A'].fillna(df['xg_prob_A'])
    df['clf_prob_D'] = df['clf_prob_D'].fillna(df['xg_prob_D'])
    df['clf_prob_over25'] = df['clf_prob_over25'].fillna(df['xg_prob_over25'])
    df['clf_prob_1X'] = df['clf_prob_1X'].fillna(df['xg_prob_H'] + df['xg_prob_D'])
    df['clf_prob_X2'] = df['clf_prob_X2'].fillna(df['xg_prob_A'] + df['xg_prob_D'])
    df['mkt_prob_H'] = df['mkt_prob_H'].fillna(1.0 / df['odds_H'])
    df['mkt_prob_A'] = df['mkt_prob_A'].fillna(1.0 / df['odds_A'])
    df['xg_proj_total'] = df['xg_proj_total'].fillna(2.7)
    df['ref_avg_goals'] = df['ref_avg_goals'].fillna(2.5)

    df = df.dropna(subset=['xg_prob_H', 'xg_prob_A', 'xg_prob_D', 'xg_prob_over25',
                           'clf_prob_H', 'clf_prob_A', 'clf_prob_D', 'clf_prob_over25',
                           'clf_prob_1X', 'clf_prob_X2',
                           'odds_H', 'odds_A', 'odds_over25', 'odds_under25', 'odds_1X', 'odds_X2'])
    return df

def get_candidates(row, params):
    agr = params['agreement']
    gap = params['market_gap']
    prob_floor = params['prob_floor']
    odds_min = params['odds_min']
    odds_max = params['odds_max']
    edge_cap = params['edge_cap']
    over_xg = params['over_xg_threshold']
    under_xg = params['under_xg_threshold']

    h_blend = (row['xg_prob_H'] + row['clf_prob_H']) / 2.0
    a_blend = (row['xg_prob_A'] + row['clf_prob_A']) / 2.0
    d_blend = (row['xg_prob_D'] + row['clf_prob_D']) / 2.0
    ou_blend = (row['xg_prob_over25'] + row['clf_prob_over25']) / 2.0
    oneX_blend = (row['xg_prob_H'] + row['xg_prob_D'] + row['clf_prob_1X']) / 2.0
    X2_blend = (row['xg_prob_A'] + row['xg_prob_D'] + row['clf_prob_X2']) / 2.0

    h_valid = abs(row['xg_prob_H'] - row['clf_prob_H']) <= agr
    a_valid = abs(row['xg_prob_A'] - row['clf_prob_A']) <= agr
    ou_valid = abs(row['xg_prob_over25'] - row['clf_prob_over25']) <= agr
    oneX_valid = abs((row['xg_prob_H'] + row['xg_prob_D']) - row['clf_prob_1X']) <= agr
    X2_valid = abs((row['xg_prob_A'] + row['xg_prob_D']) - row['clf_prob_X2']) <= agr

    h_market_gap = h_blend - row['mkt_prob_H']
    a_market_gap = a_blend - row['mkt_prob_A']

    candidates = []
    if h_valid and h_market_gap < gap:
        candidates.append(('H', h_blend, row['odds_H']))
    if a_valid and a_market_gap < gap:
        candidates.append(('A', a_blend, row['odds_A']))
    if ou_valid and row['xg_proj_total'] >= over_xg and row['ref_avg_goals'] >= 2.5:
        candidates.append(('OVER', ou_blend, row['odds_over25']))
    if ou_valid and row['xg_proj_total'] <= under_xg and row['ref_avg_goals'] <= 2.8:
        candidates.append(('UNDER', 1.0 - ou_blend, row['odds_under25']))
    if oneX_valid:
        candidates.append(('1X', oneX_blend, row['odds_1X']))
    if X2_valid:
        candidates.append(('X2', X2_blend, row['odds_X2']))

    viable = [c for c in candidates
              if odds_min <= c[2] <= odds_max and c[1] >= prob_floor]

    if not viable:
        return pd.Series(['NONE', 0.0, 0.0, 0.0, 'NONE', 0.0, 0.0, 0.0])

    safe_pick, safe_prob, safe_odds = max(viable, key=lambda x: x[1])
    safe_edge = (safe_prob * safe_odds) - 1.0

    viable_with_edge = [(c[0], c[1], c[2], (c[1] * c[2]) - 1.0) for c in viable]
    capped = [c for c in viable_with_edge if c[3] <= edge_cap]

    if capped:
        edge_pick, edge_prob, edge_odds, max_edge = max(capped, key=lambda x: x[3])
    else:
        edge_pick, edge_prob, edge_odds, max_edge = 'NONE', 0.0, 0.0, 0.0

    return pd.Series([
        safe_pick, safe_prob, safe_odds, safe_edge,
        edge_pick, edge_prob, edge_odds, max_edge
    ])

def grade_pick(pick, actual_winner, actual_ou):
    if pick in ['H', 'A']:
        return actual_winner == pick
    elif pick == '1X':
        return actual_winner in ['H', 'D']
    elif pick == 'X2':
        return actual_winner in ['A', 'D']
    elif pick in ['OVER', 'UNDER']:
        return actual_ou == pick
    return False

def run_final_simulation():
    df = load_and_prepare_data()
    if df is None:
        return

    print("⏳ Applying best ensemble parameters...")
    df[['safe_pick', 'safe_prob', 'safe_odds', 'safe_edge',
        'edge_pick', 'edge_prob', 'edge_odds', 'max_edge']] = df.apply(
        lambda row: get_candidates(row, BEST_PARAMS), axis=1
    )

    df = df[(df['safe_pick'] != 'NONE') | (df['edge_pick'] != 'NONE')]

    dates = df['date'].unique()
    safe_history, edge_history = [], []

    print(f"📅 Simulating 10-leg accumulators across {len(dates):,} historical days...")

    for d in dates:
        day_games = df[df['date'] == d]

        # Safe strategy (10 legs)
        day_safe = day_games[day_games['safe_pick'] != 'NONE']
        if len(day_safe) >= 10:
            top_safe = day_safe.nlargest(10, 'safe_prob')
            cuts = sum(not grade_pick(row['safe_pick'],
                                      row['actual_winner'], row['actual_ou'])
                       for _, row in top_safe.iterrows())
            odds_acc = np.prod(top_safe['safe_odds'].values)
            safe_history.append({
                'date': str(d)[:10],
                'staked': 1.0,
                'returned': odds_acc if cuts == 0 else 0.0,
                'odds': odds_acc,
                'won': cuts == 0,
                'cuts': cuts,
                'leq2_cuts': cuts <= 2
            })

        # Edge strategy (10 legs)
        day_edge = day_games[day_games['edge_pick'] != 'NONE']
        if len(day_edge) >= 10:
            top_edge = day_edge.nlargest(10, 'max_edge')
            cuts = sum(not grade_pick(row['edge_pick'],
                                      row['actual_winner'], row['actual_ou'])
                       for _, row in top_edge.iterrows())
            odds_acc = np.prod(top_edge['edge_odds'].values)
            edge_history.append({
                'date': str(d)[:10],
                'staked': 1.0,
                'returned': odds_acc if cuts == 0 else 0.0,
                'odds': odds_acc,
                'won': cuts == 0,
                'cuts': cuts,
                'leq2_cuts': cuts <= 2
            })

    # Save to JSON
    with open(OUTPUT_JSON, 'w') as f:
        json.dump({
            'safe_10leg': safe_history,
            'edge_10leg': edge_history
        }, f, indent=4, default=str)

    def print_results(name, history):
        if not history:
            print(f"No qualifying days for {name}.")
            return

        tickets = len(history)
        wins = sum(1 for h in history if h['won'])
        staked = sum(h['staked'] for h in history)
        returned = sum(h['returned'] for h in history)
        profit = returned - staked
        avg_cuts = np.mean([h['cuts'] for h in history])
        leq2 = sum(1 for h in history if h['leq2_cuts'])
        pct_leq2 = (leq2 / tickets) * 100

        cut_counts = {i: sum(1 for h in history if h['cuts'] == i) for i in range(11)}

        print(f"\n==========================================================")
        print(f" 🎟️ STRATEGY: {name.upper()}")
        print(f"==========================================================")
        print(f" Tickets Played:      {tickets:,} daily 10-folds")
        print(f" Tickets Won (0 cuts):{wins:,}")
        print(f" Win Rate:            {(wins/tickets)*100:.2f}%")
        print(f" Days with ≤2 cuts:   {leq2:,} ({pct_leq2:.2f}%)")
        print(f" Average Cuts/Ticket: {avg_cuts:.2f}")
        print(f" Average Acca Odds:   {np.mean([h['odds'] for h in history]):,.2f}")
        print(f"----------------------------------------------------------")
        print(f" Cut Distribution:")
        for i in range(6):
            print(f"   {i} Cut{'s' if i != 1 else ''}: {cut_counts.get(i, 0)}")
        print(f"   4+ Cuts: {sum(cut_counts.get(i, 0) for i in range(4, 11))}")
        print(f"----------------------------------------------------------")
        print(f" Net Profit (U):      {profit:>+,.2f}")
        print(f" ROI:                 {(profit/staked)*100:>+8.2f}%")
        print(f"==========================================================")

    print("\n" + "="*58)
    print(" FINAL 10-LEG ENSEMBLE ACCUMULATOR SIMULATION")
    print("="*58)
    print_results("10 Safest Ensemble Picks", safe_history)
    print_results("10 Highest Edge Picks (Capped at 3%)", edge_history)
    print(f"\n💾 Full ticket breakdown exported to: {OUTPUT_JSON}")

if __name__ == "__main__":
    run_final_simulation()