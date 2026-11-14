"""
V16 SYNDICATE HYBRID ENGINE (Merged Data + V15 Logic)
- Brain: V30 Full-Pool History Training (No amnesia).
- Strategy: Rigid Waterfall Thresholds (Over/Under -> Double Chance -> 1X2 Snipes).
- Wallet: Isolated Seasonal Resets ($5,000 per season) with Weekly 50% Profit Sweeps.
- Data: Robust post-2019 parsing with native Elo & Form generation.
"""

import os
import math
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from collections import defaultdict

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. SYNDICATE CONFIGURATION
# ─────────────────────────────────────────────
DATA_DIR = "./leagues_data/"  # Target your specific folder
STARTING_BANKROLL = 5000.0
KELLY_FRACTION = 0.04  # Drop from 10% to 4% for severe variance protection
MAX_BET_PCT = 0.09  # Hard risk cap (9% per bet)
MIN_STAKE = 2.00
TEST_SEASONS = list(range(2019, 2026))  # Bet on 2019/2020 through 2025/2026

# Treasury Controls
WEEKLY_SWEEP_PCT = 0.50  # Secure 50% of weekly profits in the Vault
BAILOUT_THRESH = 500.0  # Trigger injection if bankroll falls below this
BAILOUT_INJECTION = 1500.0  # Refill size pulled from the Vault

# V30 Core Features
FEATURES = [
    "EloDiff",
    "Form3Diff",
    "Form5Diff",
    "ImpHome",
    "ImpDraw",
    "ImpAway",
    "Margin",
    "PoissonHome",
    "PoissonDraw",
    "PoissonAway",
]

# Corners: no market price exists to train an edge/EV feature against, so
# this leans harder on pace proxies (team corner rate, shot rate as a
# corner-generation proxy) instead of the odds-implied features above.
FEATURES_CORNERS = [
    "EloDiff",
    "Form3Diff",
    "Form5Diff",
    "CornersForDiff3",
    "CornersForDiff5",
    "CornersAgainstDiff3",
    "CornersAgainstDiff5",
    "ExpTotalCorners3",
    "ExpTotalCorners5",
]

# No bookmaker prices a corners market in this dataset -- chase win rate
# (calibrated confidence) instead of EV. Swept at report time so you can see
# the win-rate / volume tradeoff instead of a single hard-coded cutoff.
CORNER_LINE = 9.5
CORNER_THRESHOLDS = [0.55, 0.58, 0.60, 0.65, 0.70, 0.75]


# ─────────────────────────────────────────────
# 2. DATA LOADER & PARSER
# ─────────────────────────────────────────────
def load_and_clean_data(data_dir):
    print("🌍 Loading and Parsing Raw CSV Data...")
    frames = []
    for root, _, fnames in os.walk(data_dir):
        for fn in fnames:
            if fn.endswith(".csv"):
                try:
                    df = pd.read_csv(
                        os.path.join(root, fn),
                        encoding="latin-1",
                        on_bad_lines="skip",
                        low_memory=False,
                    )
                    # Clean BOM characters in columns
                    df.columns = [c.strip().strip("\ufeff") for c in df.columns]
                    if "HomeTeam" in df.columns and "AwayTeam" in df.columns:
                        frames.append(df)
                except Exception:
                    continue

    raw = pd.concat(frames, ignore_index=True, sort=False)
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])

    # Robust Date Parsing
    d1 = pd.to_datetime(raw["Date"], format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(raw["Date"], format="%d/%m/%y", errors="coerce")
    d3 = pd.to_datetime(raw["Date"], format="%Y-%m-%d", errors="coerce")
    raw["Date"] = d1.fillna(d2).fillna(d3)
    raw = raw.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # Standardize Base Columns
    raw["SeasonYear"] = np.where(
        raw["Date"].dt.month >= 7, raw["Date"].dt.year, raw["Date"].dt.year - 1
    ).astype(int)
    raw["YearWeek"] = (
        raw["Date"].dt.isocalendar().year.astype(str)
        + "-W"
        + raw["Date"].dt.isocalendar().week.astype(str).str.zfill(2)
    )
    raw["FTHome"] = pd.to_numeric(raw["FTHG"], errors="coerce")
    raw["FTAway"] = pd.to_numeric(raw["FTAG"], errors="coerce")
    raw["FTResult"] = np.where(
        raw["FTHome"] > raw["FTAway"],
        "H",
        np.where(raw["FTHome"] < raw["FTAway"], "A", "D"),
    )

    # Corners (result only -- no bookmaker in this export prices a corners
    # market, so there is no odds column to extract here, unlike 1X2/OU25).
    raw["HomeCorners"] = pd.to_numeric(raw.get("HC"), errors="coerce")
    raw["AwayCorners"] = pd.to_numeric(raw.get("AC"), errors="coerce")

    # Extract 1X2 Odds
    raw["OddHome"] = pd.to_numeric(raw.get("B365H", raw.get("MaxH")), errors="coerce")
    raw["OddDraw"] = pd.to_numeric(raw.get("B365D", raw.get("MaxD")), errors="coerce")
    raw["OddAway"] = pd.to_numeric(raw.get("B365A", raw.get("MaxA")), errors="coerce")

    # Robust Over/Under Odds (Fixes the 2019 data drop)
    ou_cols = {
        "BbMx>2.5": "O_max1",
        "BbAv>2.5": "O_avg1",
        "PS>2.5": "O_pin1",
        "Max>2.5": "O_max2",
        "Avg>2.5": "O_avg2",
        "P>2.5": "O_pin2",
        "B365>2.5": "O_b365",
        "BbMx<2.5": "U_max1",
        "BbAv<2.5": "U_avg1",
        "PS<2.5": "U_pin1",
        "Max<2.5": "U_max2",
        "Avg<2.5": "U_avg2",
        "P<2.5": "U_pin2",
        "B365<2.5": "U_b365",
    }
    for src, dst in ou_cols.items():
        raw[dst] = (
            pd.to_numeric(raw.get(src), errors="coerce")
            if src in raw.columns
            else np.nan
        )

    raw["Over25"] = (
        raw[["O_pin1", "O_pin2", "O_max1", "O_max2", "O_avg1", "O_avg2", "O_b365"]]
        .bfill(axis=1)
        .iloc[:, 0]
    )
    raw["Under25"] = (
        raw[["U_pin1", "U_pin2", "U_max1", "U_max2", "U_avg1", "U_avg2", "U_b365"]]
        .bfill(axis=1)
        .iloc[:, 0]
    )

    # Fill missing OU odds with a flat 1.90 baseline
    raw["Over25"] = raw["Over25"].fillna(1.90)
    raw["Under25"] = raw["Under25"].fillna(1.90)

    # 🚨 SAFETY FILTER: Fix ZeroDivisionError from corrupted odds data
    # Convert impossible odds (<= 1.0) to 1.90 for OU
    raw.loc[raw["Over25"] <= 1.0, "Over25"] = 1.90
    raw.loc[raw["Under25"] <= 1.0, "Under25"] = 1.90

    # Drop rows with missing 1X2 odds
    raw = raw.dropna(subset=["OddHome", "OddDraw", "OddAway"])

    # 🚨 SAFETY FILTER: Purge any match where 1X2 odds are 0.0 or <= 1.0
    raw = raw[(raw["OddHome"] > 1.0) & (raw["OddDraw"] > 1.0) & (raw["OddAway"] > 1.0)]

    return raw


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def add_vectorized_poisson(df, home_xg, away_xg):
    N = len(df)
    home_prob, draw_prob, away_prob = np.zeros(N), np.zeros(N), np.zeros(N)
    facts = [math.factorial(i) for i in range(8)]
    for h in range(8):
        p_h = (home_xg**h) * np.exp(-home_xg) / facts[h]
        for a in range(8):
            p_a = (away_xg**a) * np.exp(-away_xg) / facts[a]
            p_match = p_h * p_a
            if h > a:
                home_prob += p_match
            elif a > h:
                away_prob += p_match
            else:
                draw_prob += p_match
    df["PoissonHome"], df["PoissonDraw"], df["PoissonAway"] = (
        home_prob,
        draw_prob,
        away_prob,
    )
    return df


def build_features(df):
    print("⚙️ Engineering Elo, Form, and ML Features...")
    df = df.copy()

    # 1. Native Elo Calculation
    elo_dict = defaultdict(lambda: 1500.0)
    home_elos, away_elos = [], []
    for idx, row in df.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        he, ae = elo_dict[home], elo_dict[away]
        home_elos.append(he)
        away_elos.append(ae)

        # Update Elo
        e_home = 1 / (1 + 10 ** ((ae - (he + 65.0)) / 400.0))
        actual = (
            1.0
            if row["FTHome"] > row["FTAway"]
            else (0.5 if row["FTHome"] == row["FTAway"] else 0.0)
        )
        shift = 25.0 * (actual - e_home)
        elo_dict[home] += shift
        elo_dict[away] -= shift

    df["HomeElo"] = home_elos
    df["AwayElo"] = away_elos
    df["EloDiff"] = df["HomeElo"] - df["AwayElo"]

    # 2. Native Form Calculation (Points over last N games)
    team_points = defaultdict(list)
    # Corners rate per team, tracked the same lag-then-append way as points:
    # a team's own corner count feeds its "for" list, the opponent's feeds
    # "against" -- both read before this row's result is appended, so a
    # match never sees its own corners.
    team_corners_for = defaultdict(list)
    team_corners_against = defaultdict(list)
    h_form3, h_form5, a_form3, a_form5 = [], [], [], []
    h_cf3, h_cf5, h_ca3, h_ca5 = [], [], [], []
    a_cf3, a_cf5, a_ca3, a_ca5 = [], [], [], []

    for idx, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]

        # Calculate recent form before this match
        h_form3.append(
            sum(team_points[h][-3:])
            if len(team_points[h]) >= 3
            else sum(team_points[h])
        )
        h_form5.append(
            sum(team_points[h][-5:])
            if len(team_points[h]) >= 5
            else sum(team_points[h])
        )
        a_form3.append(
            sum(team_points[a][-3:])
            if len(team_points[a]) >= 3
            else sum(team_points[a])
        )
        a_form5.append(
            sum(team_points[a][-5:])
            if len(team_points[a]) >= 5
            else sum(team_points[a])
        )

        # Recent corner rate before this match (mean, not sum -- it's a pace stat)
        h_cf3.append(
            np.mean(team_corners_for[h][-3:]) if team_corners_for[h] else np.nan
        )
        h_cf5.append(
            np.mean(team_corners_for[h][-5:]) if team_corners_for[h] else np.nan
        )
        h_ca3.append(
            np.mean(team_corners_against[h][-3:]) if team_corners_against[h] else np.nan
        )
        h_ca5.append(
            np.mean(team_corners_against[h][-5:]) if team_corners_against[h] else np.nan
        )
        a_cf3.append(
            np.mean(team_corners_for[a][-3:]) if team_corners_for[a] else np.nan
        )
        a_cf5.append(
            np.mean(team_corners_for[a][-5:]) if team_corners_for[a] else np.nan
        )
        a_ca3.append(
            np.mean(team_corners_against[a][-3:]) if team_corners_against[a] else np.nan
        )
        a_ca5.append(
            np.mean(team_corners_against[a][-5:]) if team_corners_against[a] else np.nan
        )

        # Record points for future matches
        pts_h = (
            3
            if row["FTHome"] > row["FTAway"]
            else (1 if row["FTHome"] == row["FTAway"] else 0)
        )
        pts_a = (
            3
            if row["FTAway"] > row["FTHome"]
            else (1 if row["FTHome"] == row["FTAway"] else 0)
        )
        team_points[h].append(pts_h)
        team_points[a].append(pts_a)

        # Record corners for future matches (skip if this match has none)
        if pd.notna(row["HomeCorners"]) and pd.notna(row["AwayCorners"]):
            team_corners_for[h].append(row["HomeCorners"])
            team_corners_against[h].append(row["AwayCorners"])
            team_corners_for[a].append(row["AwayCorners"])
            team_corners_against[a].append(row["HomeCorners"])

    df["Form3Diff"] = np.array(h_form3) - np.array(a_form3)
    df["Form5Diff"] = np.array(h_form5) - np.array(a_form5)

    df["CornersForDiff3"] = np.array(h_cf3) - np.array(a_cf3)
    df["CornersForDiff5"] = np.array(h_cf5) - np.array(a_cf5)
    df["CornersAgainstDiff3"] = np.array(h_ca3) - np.array(a_ca3)
    df["CornersAgainstDiff5"] = np.array(h_ca5) - np.array(a_ca5)
    # Expected total match corners: each side's own pace blended with what
    # its opponent's recent opponents conceded.
    df["ExpTotalCorners3"] = (
        np.array(h_cf3) + np.array(h_ca3) + np.array(a_cf3) + np.array(a_ca3)
    ) / 2.0
    df["ExpTotalCorners5"] = (
        np.array(h_cf5) + np.array(h_ca5) + np.array(a_cf5) + np.array(a_ca5)
    ) / 2.0

    # 3. Implied Odds & Margins
    df["ImpHome"], df["ImpDraw"], df["ImpAway"] = (
        1 / df["OddHome"],
        1 / df["OddDraw"],
        1 / df["OddAway"],
    )
    total_margin = df["ImpHome"] + df["ImpDraw"] + df["ImpAway"]
    df["ImpHome"] /= total_margin
    df["ImpDraw"] /= total_margin
    df["ImpAway"] /= total_margin
    df["Margin"] = total_margin - 1.0

    # 4. Poisson Probabilities
    home_xg = np.clip(1.40 + df["EloDiff"] / 400 + df["Form5Diff"] / 25, 0.3, 3.5)
    away_xg = np.clip(1.15 - df["EloDiff"] / 400 - df["Form5Diff"] / 25, 0.3, 3.5)
    df = add_vectorized_poisson(df, home_xg.values, away_xg.values)

    # 5. ML Targets
    df["WDL_Target"] = df["FTResult"].map({"H": 0, "D": 1, "A": 2})
    df["OU25_Target"] = ((df["FTHome"] + df["FTAway"]) > 2).astype(int)

    # Corners target: no odds exist for this line, so it is intentionally
    # NOT included in the dropna below -- rows missing HC/AC still train
    # WDL/OU25 fine, they just get excluded from the corners model/report.
    df["TotalCorners"] = df["HomeCorners"] + df["AwayCorners"]
    df["Corners_Target"] = (df["TotalCorners"] > CORNER_LINE).astype(float)
    df.loc[df["TotalCorners"].isna(), "Corners_Target"] = np.nan

    return df.dropna(subset=["WDL_Target", "OU25_Target"])


# ─────────────────────────────────────────────
# 4. STRATEGY ENGINE (EXACT V30 RIGID WATERFALL)
# ─────────────────────────────────────────────
def kelly_stake(bankroll, prob, odds):
    b = odds - 1.0
    k = (b * prob - (1 - prob)) / b
    if k <= 0:
        return 0.0
    return bankroll * min(k * KELLY_FRACTION, MAX_BET_PCT)


def wilson_ci(wins, n, z=1.96):
    """Wilson score interval -- honest uncertainty on a win rate with no
    odds/ROI to bound it, the way bootstrap_ci bounds ROI elsewhere."""
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return ((centre - spread) / denom, (centre + spread) / denom)


def evaluate_waterfall(row, wdl_model, ou_model, features_list):
    # Hard safety check to prevent zero division
    if (
        row["Over25"] <= 1.0
        or row["Under25"] <= 1.0
        or row["OddHome"] <= 1.0
        or row["OddDraw"] <= 1.0
        or row["OddAway"] <= 1.0
    ):
        return None

    x = row[features_list].values.reshape(1, -1)
    wdl_preds = wdl_model.predict_proba(x)[0]
    home_prob, draw_prob, away_prob = wdl_preds[0], wdl_preds[1], wdl_preds[2]
    ou_preds = ou_model.predict_proba(x)[0]
    under_prob, over_prob = ou_preds[0], ou_preds[1]

    # Stage 1: Over/Under
    # Target even-money O/U lines (odds ~1.85 to ~2.20)
    if over_prob > 0.52 and (over_prob - (1 / row["Over25"])) > 0.06:
        return "OVER25", row["Over25"], over_prob
    if under_prob > 0.52 and (under_prob - (1 / row["Under25"])) > 0.06:
        return "UNDER25", row["Under25"], under_prob

    # Stage 2: Even-Money 1X2 Snipers
    # Strict odds limits: Only bet if the bookmaker odds are between 1.80 and 2.80.
    # This prevents betting on heavily taxed favorites AND uncalibrated longshots.
    if 1.80 <= row["OddHome"] <= 2.80:
        if home_prob > 0.45 and (home_prob - (1 / row["OddHome"])) > 0.07:
            return "HOME", row["OddHome"], home_prob

    if 1.80 <= row["OddAway"] <= 2.80:
        if away_prob > 0.45 and (away_prob - (1 / row["OddAway"])) > 0.07:
            return "AWAY", row["OddAway"], away_prob

    # Stage 3: The Draw Value
    # Draws are structurally under-bet by the public. Target a 5% edge.
    if 3.00 <= row["OddDraw"] <= 3.60:
        if draw_prob > 0.30 and (draw_prob - (1 / row["OddDraw"])) > 0.05:
            return "DRAW", row["OddDraw"], draw_prob

    return None


# ─────────────────────────────────────────────
# 5. CHRONOLOGICAL TREASURY RUN
# ─────────────────────────────────────────────
def run_hybrid_engine():
    raw_df = load_and_clean_data(DATA_DIR)
    df = build_features(raw_df)

    if df.empty:
        print("Data Error: Dataset is empty after processing.")
        return

    print(f"\n{'='*95}")
    print(f" 🏦 V16 SYNDICATE ENGINE: V30 BRAIN WITH REALISTIC TREASURY WALLET")
    print(
        f" Season Allocation: ${STARTING_BANKROLL} Reset | Sweep: {WEEKLY_SWEEP_PCT*100}% | Risk Hard-Cap: {MAX_BET_PCT*100}%"
    )
    print(f"{'='*95}")

    global_results = []
    global_corner_oof = []
    total_sweeps = total_bailouts = 0

    for season in TEST_SEASONS:
        # Train on EVERYTHING from 2000 up until the test season
        train = df[df["SeasonYear"] < season]
        test = df[df["SeasonYear"] == season].copy()

        if len(train) < 500 or test.empty:
            continue

        wdl_model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        wdl_model.fit(train[FEATURES], train["WDL_Target"])
        ou_model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
        ou_model.fit(train[FEATURES], train["OU25_Target"])

        X_te = test[FEATURES]
        wdl_proba = wdl_model.predict_proba(X_te)
        ou_proba = ou_model.predict_proba(X_te)

        # Corners: same walk-forward split, but no market to price it against,
        # so this is a standalone accuracy ledger, not part of the wallet.
        train_c = train.dropna(subset=["Corners_Target"])
        test_c = test.dropna(subset=["Corners_Target"])
        corner_season_rows = 0
        if len(train_c) >= 300 and not test_c.empty:
            corners_model = lgb.LGBMClassifier(
                n_estimators=500,
                learning_rate=0.03,
                num_leaves=31,
                random_state=42,
                n_jobs=-1,
                verbosity=-1,
            )
            corners_model.fit(train_c[FEATURES_CORNERS], train_c["Corners_Target"])
            over_prob = corners_model.predict_proba(test_c[FEATURES_CORNERS])[:, 1]
            global_corner_oof.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "over_prob": over_prob,
                        "actual_over": test_c["Corners_Target"].to_numpy(),
                    }
                )
            )
            corner_season_rows = len(test_c)

            primary_thr = 0.60
            fires = (over_prob >= primary_thr) | (over_prob <= 1 - primary_thr)
            if fires.sum() > 0:
                picks = np.where(over_prob[fires] >= primary_thr, 1.0, 0.0)
                c_won = int((picks == test_c["Corners_Target"].to_numpy()[fires]).sum())
                c_wr = c_won / fires.sum() * 100
                print(
                    f"    corners O/U{CORNER_LINE} @{primary_thr:.0%} conf | Trades: {int(fires.sum()):>5,} | WR: {c_wr:>4.1f}%"
                )

        # Reset pocket book
        bankroll = STARTING_BANKROLL
        secured_vault = 0.0
        s_bets = s_won = 0
        staked = profit = 0.0

        weeks = test.groupby("YearWeek")
        for week_id, week_df in weeks:

            # Bailout Check
            if bankroll < BAILOUT_THRESH:
                if secured_vault >= BAILOUT_INJECTION:
                    secured_vault -= BAILOUT_INJECTION
                    bankroll += BAILOUT_INJECTION
                    total_bailouts += 1
                else:
                    break  # Bankrupt

            sow_bankroll = bankroll  # Track start-of-week liquidity

            for i, row in week_df.iterrows():
                idx = test.index.get_loc(i)
                bet = evaluate_waterfall(row, wdl_model, ou_model, FEATURES)
                if bet is None:
                    continue

                market, odds, prob = bet
                stake = kelly_stake(bankroll, prob, odds)

                if stake < MIN_STAKE or bankroll < stake:
                    continue

                bankroll -= stake
                staked += stake
                s_bets += 1

                actual_result = row["FTResult"]
                total_goals = int(row["FTHome"]) + int(row["FTAway"])
                is_win = False

                if market == "OVER25" and total_goals > 2:
                    is_win = True
                elif market == "UNDER25" and total_goals < 3:
                    is_win = True
                elif market == "HOME" and actual_result == "H":
                    is_win = True
                elif market == "AWAY" and actual_result == "A":
                    is_win = True
                elif market == "1X" and actual_result in ["H", "D"]:
                    is_win = True
                elif market == "X2" and actual_result in ["A", "D"]:
                    is_win = True

                if is_win:
                    ret = stake * odds
                    bankroll += ret
                    profit += ret - stake
                    s_won += 1
                else:
                    profit -= stake

            # Weekly Sweep
            if bankroll > sow_bankroll:
                skim = (bankroll - sow_bankroll) * WEEKLY_SWEEP_PCT
                bankroll -= skim
                secured_vault += skim
                total_sweeps += 1

        wr = (s_won / s_bets * 100) if s_bets > 0 else 0
        roi = (profit / staked * 100) if staked > 0 else 0

        r = dict(
            season=f"{season}/{str(season+1)[-2:]}",
            bets=s_bets,
            win_rate=wr,
            staked=staked,
            profit=profit,
            roi=roi,
            bankroll=bankroll,
            vault=secured_vault,
        )
        global_results.append(r)

        print(
            f"  Season {r['season']} | Trades: {s_bets:>5,} | WR: {wr:>4.1f}% | ROI: {roi:>+5.1f}% | Active Wallet: ${bankroll:>9,.2f} | Vault Cash: ${secured_vault:>9,.2f}"
        )

    print(f"\n{'='*95}")
    print(f"  V16 CUMULATIVE FORENSIC REPORT")
    print(f"{'='*95}")

    if not global_results:
        print("No seasons produced qualifying bets.")
        print_corners_report(global_corner_oof)
        return

    ts = sum(r["staked"] for r in global_results)
    tp = sum(r["profit"] for r in global_results)
    tb = sum(r["bets"] for r in global_results)
    final_wallets = sum(r["bankroll"] for r in global_results)
    final_vaults = sum(r["vault"] for r in global_results)

    print(f"  Total Trades Audited:    {tb:,}")
    print(
        f"  True Market ROI:         {tp/ts*100:+.2f}%"
        if ts > 0
        else "  True Market ROI:         0.00%"
    )
    print(f"  Total Wealth Swept:      {total_sweeps} weeks")
    print(f"  Emergency Bailouts Used: {total_bailouts}")
    print(f"  ─────────────────────────────────────────────────────")
    print(f"  Liquid Wallet Capital:   ${final_wallets:,.2f}")
    print(f"  Secured Vault Balance:   ${final_vaults:,.2f}")
    print(
        f"  TOTAL NET PROFIT:        ${final_wallets + final_vaults - (STARTING_BANKROLL * len(global_results)):+,.2f}"
    )
    print(f"{'='*95}")

    print_corners_report(global_corner_oof)


def print_corners_report(global_corner_oof):
    """
    Corners has no priced market in this dataset (no HC/AC-line odds column
    in any provider export) -- there is no EV, no ROI, no Kelly stake to
    compute. This reports the only honest thing available: out-of-fold win
    rate at a swept confidence threshold, with a Wilson CI so a 20-bet
    82% "win rate" doesn't get mistaken for a 2,000-bet one.
    """
    print(f"\n{'='*95}")
    print(
        f"  CORNERS O/U {CORNER_LINE} -- WIN-RATE LEDGER (no market price exists; not staked)"
    )
    print(f"{'='*95}")

    if not global_corner_oof:
        print(
            "  No seasons had usable corner data (HC/AC missing for this data source/range)."
        )
        print(f"{'='*95}")
        return

    oof = pd.concat(global_corner_oof, ignore_index=True)
    print(
        f"  {'conf':>6} | {'trades':>7} | {'win rate':>9} | {'95% Wilson CI':>17} | {'bet rate':>8}"
    )
    print(f"  {'-'*6} | {'-'*7} | {'-'*9} | {'-'*17} | {'-'*8}")
    for thr in CORNER_THRESHOLDS:
        p = oof["over_prob"].to_numpy()
        fires = (p >= thr) | (p <= 1 - thr)
        n = int(fires.sum())
        if n == 0:
            continue
        picks = np.where(p[fires] >= thr, 1.0, 0.0)
        won = int((picks == oof["actual_over"].to_numpy()[fires]).sum())
        wr = won / n
        lo, hi = wilson_ci(won, n)
        bet_rate = n / len(oof) * 100
        print(
            f"  {thr:>5.0%} | {n:>7,} | {wr:>8.1%} | [{lo:>6.1%}, {hi:>6.1%}] | {bet_rate:>6.1f}%"
        )

    print(f"  {'-'*95}"[:97])
    print(f"  Total OOF fixtures with corner data: {len(oof):,}")
    print(
        f"  Higher confidence = fewer trades, tighter CI. Pick the row whose CI floor"
    )
    print(
        f"  you're comfortable staking on -- do not chase the point estimate at low n."
    )
    print(f"{'='*95}")


if __name__ == "__main__":
    run_hybrid_engine()
