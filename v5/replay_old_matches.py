import argparse
import itertools
import json
import os
import re
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from bet import (
    ACCA_LEG_MAX_ODDS,
    ACCA_LEG_MIN_EDGE,
    ACCA_LEG_MIN_PROB,
    ACCA_SIZES,
    MAX_ACCAS_SHOWN,
    MAX_ACCA_LEGS_CONSIDERED,
    MAX_APPEARANCES_PER_LEG,
    MIN_ACCA_EDGE,
    apply_1x2_calibration,
    apply_ou_calibration,
    flag_live_by_known_elo,
    live_bivariate_poisson_probs,
    load_calibrators,
    prep_live_data,
)
from parquet import (
    CLF_THRESH,
    XG_THRESH,
    assemble_features,
    build_advanced_tactical_features,
    build_contextual_features,
    build_elo_with_streaks,
    compute_league_entropy_features,
    load_all_csvs,
    load_best_toggles,
    attach_parquet_layer,
)
from settings import DATA_DIR, OUTPUT_DIR, PQ_DIR


def _infer_cutoff_date(csv_path: Path, df: pd.DataFrame) -> pd.Timestamp:
    """Extract snapshot date from filename (e.g. live_sportybet_20261118_124524.csv) or CSV columns."""
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", csv_path.name)
    if m:
        return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)} 00:00:00")
    for col in ("date", "Date", "MatchDate", "StartTime"):
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce").dropna()
            if not parsed.empty:
                return parsed.min().normalize()
    raise ValueError(f"Could not infer snapshot date from {csv_path.name}. Pass --date YYYY-MM-DD.")


def _settle_pick(pick: str, gh: int, ga: int) -> bool:
    tot = gh + ga
    if pick == "OVER25":
        return tot > 2
    if pick == "UNDER25":
        return tot < 3
    if pick == "H":
        return gh > ga
    if pick == "A":
        return ga > gh
    if pick == "D":
        return gh == ga
    if pick == "1X":
        return gh >= ga
    if pick == "X2":
        return ga >= gh
    if pick == "12":
        return gh != ga
    return False


def _match_actual_result(row: pd.Series, results_pool: pd.DataFrame, cutoff_date: pd.Timestamp):
    """Look up the actual played score in history_df within [-1d, +10d] of the snapshot date."""
    sub = results_pool[
        (results_pool["HomeTeam"] == row["HomeTeam"])
        & (results_pool["AwayTeam"] == row["AwayTeam"])
        & (results_pool["date"] >= cutoff_date - pd.Timedelta(days=1))
        & (results_pool["date"] <= cutoff_date + pd.Timedelta(days=10))
    ]
    if sub.empty:
        return None
    hit = sub.sort_values("date").iloc[0]
    return int(hit["gh"]), int(hit["ga"]), hit["date"].strftime("%Y-%m-%d")


def run_replay(
    old_csv: str,
    cutoff_override: str = None,
    compare_dir: str = None,
    out_dir: str = None,
):
    csv_path = Path(old_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Snapshot CSV not found: {csv_path}")

    replay_out = Path(out_dir) if out_dir else Path(OUTPUT_DIR) / f"replay_{csv_path.stem}"
    replay_out.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f" ⏪ HISTORICAL REPLAY: {csv_path.name}")
    print("=" * 78)

    load_best_toggles()

    # 1. Load full historical CSVs, then split strictly at cutoff_date (no future leakage!)
    full_history = load_all_csvs(DATA_DIR)
    live_df = prep_live_data(str(csv_path))
    cutoff_date = pd.Timestamp(cutoff_override) if cutoff_override else _infer_cutoff_date(csv_path, live_df)
    print(f"📅 Snapshot cutoff date: {cutoff_date.strftime('%Y-%m-%d')}")

    past_history = full_history[full_history["played"] & (full_history["date"] < cutoff_date)].copy()
    future_results = full_history[full_history["played"] & (full_history["date"] >= cutoff_date - pd.Timedelta(days=1))].copy()
    print(f"   Pre-snapshot played matches used for features: {len(past_history):,}")
    print(f"   Post-snapshot played matches available for grading: {len(future_results):,}")

    # Align replay dates to cutoff_date + 15h so rest_days / season / winter features match that week
    live_df["date"] = cutoff_date + pd.Timedelta(hours=15)
    live_df["season"] = np.where(live_df["date"].dt.month >= 7, live_df["date"].dt.year, live_df["date"].dt.year - 1).astype(int)
    live_df = flag_live_by_known_elo(live_df)

    # 2. Build features identically to bet.py using ONLY past_history
    team_to_id = dict(zip(past_history["HomeTeam"], past_history["home_id"]))
    team_to_id.update(dict(zip(past_history["AwayTeam"], past_history["away_id"])))
    max_id = max(team_to_id.values()) if team_to_id else 0

    def get_team_id(team_name):
        nonlocal max_id
        if team_name not in team_to_id:
            max_id += 1
            team_to_id[team_name] = max_id
        return team_to_id[team_name]

    live_df["home_id"] = live_df["HomeTeam"].apply(get_team_id).astype(int)
    live_df["away_id"] = live_df["AwayTeam"].apply(get_team_id).astype(int)

    combined_df = pd.concat([past_history, live_df], ignore_index=True)
    combined_df["match_id"] = np.arange(len(combined_df))

    elo_df, _ = build_elo_with_streaks(combined_df)
    features = assemble_features(combined_df, elo_df)
    features = features.merge(build_contextual_features(combined_df, elo_df), on="match_id", how="left")
    features = features.merge(compute_league_entropy_features(combined_df), on="match_id", how="left")
    features = attach_parquet_layer(features, combined_df, PQ_DIR)
    features = build_advanced_tactical_features(features)

    today = features[~features["played"]].copy().reset_index(drop=True)
    today = today.merge(
        live_df[["HomeTeam", "AwayTeam", "elo_verified", "home_known", "away_known"]],
        on=["HomeTeam", "AwayTeam"],
        how="left",
    )

    # 3. Model inference (exact same artifacts & calibration as bet.py)
    xg_home = lgb.Booster(model_file="master_xg_home_model.txt")
    xg_away = lgb.Booster(model_file="master_xg_away_model.txt")
    clf_1x2 = lgb.Booster(model_file="master_1x2_model.txt")
    clf_ou = lgb.Booster(model_file="master_ou_model.txt")
    xg_feats = json.loads(Path("master_features_xg.json").read_text())
    clf_feats = json.loads(Path("master_features_1x2.json").read_text())
    ou_feats = json.loads(Path("master_features_ou.json").read_text())
    cal_1x2, cal_ou, _ = load_calibrators()

    today["xg_proj_home"] = xg_home.predict(today[xg_feats])
    today["xg_proj_away"] = xg_away.predict(today[xg_feats])
    xg_stats = [live_bivariate_poisson_probs(r["xg_proj_home"], r["xg_proj_away"]) for _, r in today.iterrows()]
    today["xg_prob_H"] = [x[0] for x in xg_stats]
    today["xg_prob_D"] = [x[1] for x in xg_stats]
    today["xg_prob_A"] = [x[2] for x in xg_stats]
    today["xg_prob_over25"] = [x[3] for x in xg_stats]
    today["xg_prob_1X"] = today["xg_prob_H"] + today["xg_prob_D"]
    today["xg_prob_X2"] = today["xg_prob_A"] + today["xg_prob_D"]

    clf_cal = apply_1x2_calibration(clf_1x2.predict(today[clf_feats]), cal_1x2)
    today["clf_prob_H"], today["clf_prob_D"], today["clf_prob_A"] = clf_cal[:, 0], clf_cal[:, 1], clf_cal[:, 2]
    today["clf_prob_1X"] = today["clf_prob_H"] + today["clf_prob_D"]
    today["clf_prob_X2"] = today["clf_prob_A"] + today["clf_prob_D"]
    today["clf_prob_over25"] = apply_ou_calibration(clf_ou.predict(today[ou_feats]), cal_ou)

    # 4. Run bet.py's exact market gates & grade every passed pick
    def evaluate_gate(prob, edge, min_prob, min_edge, max_edge, max_odds, actual_odds, is_verified):
        if not is_verified:
            return "Unverified Elo Mapping"
        if pd.isna(actual_odds) or actual_odds <= 1.0:
            return "Missing/Invalid Market Odds"
        if actual_odds > max_odds:
            return "Odds Exceed Max"
        if prob < min_prob:
            return "Probability Below Floor"
        if edge < min_edge:
            return "Edge Below Floor"
        if edge > max_edge:
            return "Toxic Edge"
        return "PASSED"

    candidates = []
    for _, row in today.iterrows():
        if not row.get("home_known", True) and not row.get("away_known", True):
            continue
        match_str = f"{row['HomeTeam']} vs {row['AwayTeam']}"
        is_verified = row.get("elo_verified", True)

        o_h, o_d, o_a = row["odds_H"], row["odds_D"], row["odds_A"]
        o_over = row.get("ou_over", np.nan)
        mkt_h = 1.0 / o_h if o_h > 1.0 else 1.0
        mkt_a = 1.0 / o_a if o_a > 1.0 else 1.0
        mkt_over = 1.0 / o_over if pd.notna(o_over) and o_over > 1.0 else np.nan

        scraped_1x, scraped_x2 = row.get("odds_1X", np.nan), row.get("odds_X2", np.nan)
        if pd.notna(scraped_1x) and scraped_1x == o_h:
            scraped_1x = np.nan
        if pd.notna(scraped_x2) and scraped_x2 == o_a:
            scraped_x2 = np.nan

        odds_1x = scraped_1x if pd.notna(scraped_1x) else (1.0 / ((1.0 / o_h) + (1.0 / o_d)) if (o_h > 1.0 and o_d > 1.0) else np.nan)
        odds_x2 = scraped_x2 if pd.notna(scraped_x2) else (1.0 / ((1.0 / o_d) + (1.0 / o_a)) if (o_d > 1.0 and o_a > 1.0) else np.nan)
        mkt_1x = 1.0 / odds_1x if pd.notna(odds_1x) else np.nan
        mkt_x2 = 1.0 / odds_x2 if pd.notna(odds_x2) else np.nan

        evals = [
            ("xG_HOME", (row["xg_prob_H"] / mkt_h) - 1.0, row["xg_prob_H"], XG_THRESH["MIN_PROB_HOME"], XG_THRESH["MIN_EDGE_1X2"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_h),
            ("xG_AWAY", (row["xg_prob_A"] / mkt_a) - 1.0, row["xg_prob_A"], XG_THRESH["MIN_PROB_AWAY"], XG_THRESH["MIN_EDGE_1X2"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_a),
            ("xG_1X", (row["xg_prob_1X"] / mkt_1x) - 1.0 if pd.notna(mkt_1x) else -1.0, row["xg_prob_1X"], CLF_THRESH["MIN_PROB_DC"], CLF_THRESH["MIN_EDGE_DC"], XG_THRESH["MAX_ODDS"], XG_THRESH["MAX_ODDS"], odds_1x),
            ("xG_X2", (row["xg_prob_X2"] / mkt_x2) - 1.0 if pd.notna(mkt_x2) else -1.0, row["xg_prob_X2"], CLF_THRESH["MIN_PROB_DC"], CLF_THRESH["MIN_EDGE_DC"], XG_THRESH["MAX_ODDS"], XG_THRESH["MAX_ODDS"], odds_x2),
            ("xG_OVER25", (row["xg_prob_over25"] / mkt_over) - 1.0 if pd.notna(mkt_over) else -1.0, row["xg_prob_over25"], XG_THRESH["MIN_PROB_OU"], XG_THRESH["MIN_EDGE_OU"], XG_THRESH["MAX_EDGE"], XG_THRESH["MAX_ODDS"], o_over),
        ]

        actual = _match_actual_result(row, future_results, cutoff_date)

        for code, edge, prob, min_prob, min_edge, max_edge, max_odds, odds in evals:
            status = evaluate_gate(prob, edge, min_prob, min_edge, max_edge, max_odds, odds, is_verified)
            if status == "PASSED":
                tier, pick = code.split("_", 1)
                if actual is not None:
                    gh, ga, played_dt = actual
                    won = _settle_pick(pick, gh, ga)
                    unit_pnl = (float(odds) - 1.0) if won else -1.0
                    score_str = f"{gh}-{ga}"
                else:
                    won, unit_pnl, score_str, played_dt = None, None, "UNSETTLED", None

                candidates.append({
                    "Match": match_str,
                    "League": row["div"],
                    "Pick": pick,
                    "Tier": tier,
                    "Odds": round(float(odds), 3),
                    "Prob": round(float(prob), 4),
                    "Edge": round(float(edge), 4),
                    "Verified": bool(is_verified),
                    "Actual_Score": score_str,
                    "Played_Date": played_dt,
                    "Won": won,
                    "Flat_Unit_PnL": round(unit_pnl, 3) if unit_pnl is not None else None,
                })

    if not candidates:
        print("\n🛑 No matches passed filters on this historical snapshot.")
        return

    picks_df = pd.DataFrame(candidates).sort_values("Edge", ascending=False).drop_duplicates(subset=["Match", "Pick", "Tier"])
    picks_df.to_csv(replay_out / "replay_singles_graded.csv", index=False)

    settled = picks_df[picks_df["Won"].notna()].copy()
    print(f"\n📊 SINGLES REPLAY SUMMARY ({len(picks_df)} picks | {len(settled)} settled in leagues_data)")
    if not settled.empty:
        win_rate = settled["Won"].mean() * 100
        flat_units = settled["Flat_Unit_PnL"].sum()
        flat_roi = (flat_units / len(settled)) * 100
        print(f"   Hit Rate: {settled['Won'].sum()}/{len(settled)} ({win_rate:.1f}%)")
        print(f"   Flat 1U PnL: {flat_units:+.2f} units | Flat ROI: {flat_roi:+.2f}%\n")

    for _, r in picks_df.iterrows():
        icon = "✅" if r["Won"] is True else ("❌" if r["Won"] is False else "⏳")
        pnl_txt = f"{r['Flat_Unit_PnL']:+.2f}u" if pd.notna(r["Flat_Unit_PnL"]) else "N/A"
        print(f"  {icon} [{r['League']}] {r['Match']:<38} {r['Pick']:<7} @ {r['Odds']:.2f} | "
              f"prob={r['Prob']*100:5.1f}% edge={r['Edge']*100:5.1f}% | FT={r['Actual_Score']:<9} ({pnl_txt})")

    # 5. Build & grade Accumulator tickets (exact same builder as bet.py)
    acca_legs = [
        c for c in picks_df.to_dict("records")
        if c["Verified"] and c["Tier"] == "xG"
        and c["Prob"] >= ACCA_LEG_MIN_PROB
        and c["Edge"] >= ACCA_LEG_MIN_EDGE
        and c["Odds"] <= ACCA_LEG_MAX_ODDS
    ]

    built_accas = []
    if len(acca_legs) >= 2:
        acca_legs = sorted(acca_legs, key=lambda x: x["Edge"], reverse=True)[:MAX_ACCA_LEGS_CONSIDERED]
        for size in ACCA_SIZES:
            if len(acca_legs) < size:
                continue
            for combo in itertools.combinations(acca_legs, size):
                if len({l["Match"] for l in combo}) < size:
                    continue
                joint_prob = float(np.prod([l["Prob"] for l in combo]))
                combined_odds = float(np.prod([l["Odds"] for l in combo]))
                edge = (joint_prob * combined_odds) - 1.0
                if edge >= MIN_ACCA_EDGE:
                    built_accas.append({"size": size, "legs": combo, "odds": combined_odds, "prob": joint_prob, "edge": edge})

    top_accas = []
    if built_accas:
        built_accas.sort(key=lambda x: x["edge"], reverse=True)
        leg_usage = {}
        for acca in built_accas:
            if len(top_accas) >= MAX_ACCAS_SHOWN:
                break
            if all(leg_usage.get(l["Match"], 0) < MAX_APPEARANCES_PER_LEG for l in acca["legs"]):
                top_accas.append(acca)
                for l in acca["legs"]:
                    leg_usage[l["Match"]] = leg_usage.get(l["Match"], 0) + 1

    acca_export = []
    print("\n🎟️  ACCUMULATOR TICKETS REPLAY")
    for idx, acca in enumerate(top_accas, 1):
        leg_statuses = [l["Won"] for l in acca["legs"]]
        if any(s is False for s in leg_statuses):
            ticket_status, ticket_pnl = "LOST", -1.0
        elif all(s is True for s in leg_statuses):
            ticket_status, ticket_pnl = "WON", round(acca["odds"] - 1.0, 3)
        else:
            ticket_status, ticket_pnl = "UNSETTLED", None

        print(f"  Ticket #{idx} ({acca['size']} legs) @ {acca['odds']:.2f} | edge={acca['edge']*100:.1f}% -> {ticket_status} ({ticket_pnl if ticket_pnl is not None else 'N/A'}u)")
        for l in acca["legs"]:
            mark = "✅" if l["Won"] is True else ("❌" if l["Won"] is False else "⏳")
            print(f"     {mark} [{l['League']}] {l['Match']} ({l['Pick']}) @ {l['Odds']:.2f} | FT={l['Actual_Score']}")

        acca_export.append({
            "ticket_num": idx,
            "size": acca["size"],
            "combined_odds": round(acca["odds"], 3),
            "combined_prob": round(acca["prob"], 4),
            "combined_edge": round(acca["edge"], 4),
            "status": ticket_status,
            "flat_unit_pnl": ticket_pnl,
            "legs": acca["legs"],
        })

    (replay_out / "replay_acca_graded.json").write_text(json.dumps(acca_export, indent=2), encoding="utf-8")

    # 6. Optional side-by-side comparison against an earlier version's output folder
    if compare_dir:
        prev_dir = Path(compare_dir)
        print("\n" + "=" * 78)
        print(f" 🔄 COMPARISON vs PREVIOUS VERSION ({prev_dir})")
        print("=" * 78)
        prev_replay = prev_dir / "replay_singles_graded.csv"
        prev_acca_file = prev_dir / "live_acca_tickets.json"

        if prev_replay.exists():
            prev_df = pd.read_csv(prev_replay)
            prev_settled = prev_df[prev_df["Won"].notna()]
            prev_pnl = prev_settled["Flat_Unit_PnL"].sum() if not prev_settled.empty else 0.0
            prev_roi = (prev_pnl / len(prev_settled) * 100) if not prev_settled.empty else 0.0
            cur_pnl = settled["Flat_Unit_PnL"].sum() if not settled.empty else 0.0
            cur_roi = (cur_pnl / len(settled) * 100) if not settled.empty else 0.0
            print(f"  Previous Version: {len(prev_settled)} settled picks | Flat PnL={prev_pnl:+.2f}u | ROI={prev_roi:+.2f}%")
            print(f"  Current Version:  {len(settled)} settled picks | Flat PnL={cur_pnl:+.2f}u | ROI={cur_roi:+.2f}%")
        elif prev_acca_file.exists():
            prev_tickets = json.loads(prev_acca_file.read_text(encoding="utf-8"))
            prev_legs = {(l["match"], l["pick"]) for t in prev_tickets for l in t.get("legs", [])}
            cur_legs = {(r["Match"], r["Pick"]) for _, r in picks_df.iterrows()}
            print(f"  Previous live_acca_tickets.json had {len(prev_legs)} unique legs; current replay picked {len(cur_legs)} total legs.")
            print(f"  Overlap: {len(prev_legs & cur_legs)} | New in current: {len(cur_legs - prev_legs)} | Dropped from prev: {len(prev_legs - cur_legs)}")
        else:
            print(f"  ⚠️  No replay_singles_graded.csv or live_acca_tickets.json found in {prev_dir}")

    print(f"\n✅ Saved replay reports to: {replay_out}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Replay bet.py logic on historical SportyBet CSV snapshots.")
    ap.add_argument(
        "--csv",
        default=r"old_data\live_sportybet_20261118_124524.csv",
        help="Path to historical SportyBet CSV (default: old_data\\live_sportybet_20261118_124524.csv)",
    )
    ap.add_argument("--date", default=None, help="Override snapshot date YYYY-MM-DD (auto-detected from filename by default)")
    ap.add_argument("--compare-dir", default=None, help="Optional folder path of a previous version to compare results against")
    ap.add_argument("--out-dir", default=None, help="Optional output directory")
    args = ap.parse_args()
    run_replay(args.csv, cutoff_override=args.date, compare_dir=args.compare_dir, out_dir=args.out_dir)