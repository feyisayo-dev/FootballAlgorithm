#!/usr/bin/env python
"""
run_pipeline.py — staged, resumable runner for parquet.py + validation.py

    python run_pipeline.py check                 # what is installed / what data is present
    python run_pipeline.py status                # every stage: needs, produces, DONE/READY/BLOCKED/STALE
    python run_pipeline.py run --stage 1         # run one stage
    python run_pipeline.py run --from 3 --to 6   # run a range
    python run_pipeline.py run --all             # run everything not already DONE
    python run_pipeline.py run --stage 2 --force # re-run even if DONE
    python run_pipeline.py clean --yes           # delete stale model artifacts from older runs

Each stage reads the files the previous stage wrote (in ./pipeline_state and ./frontend_data),
so you can stop after any stage and resume later. A stage whose inputs are missing refuses
to run and tells you exactly what is missing. A stage whose outputs are OLDER than its inputs
is marked STALE (e.g. after you change features and rebuild stage 1).
"""
import argparse
import glob
import importlib
import json
import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

# Always run from this file's folder: settings.py resolves ./leagues_data, ../soccer_data, ./frontend_data ...
# relative to the working directory at import time, so the chdir has to happen first.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from settings import DATA_DIR  # noqa: E402

STATE = Path("./pipeline_state")
FEATURED = STATE / "featured.joblib"
RATINGS = STATE / "ratings.joblib"
FEATURE_LISTS = STATE / "feature_lists.json"
OOF = STATE / "oof_goal_predictions.parquet"

STALE_MODEL_FILES = [
    "master_xg_home_model.txt", "master_xg_away_model.txt", "master_1x2_model.txt",
    "master_ou_model.txt", "master_1x2_calibrators.pkl", "master_ou_calibrator.pkl",
    "master_features_xg.json", "master_features_1x2.json", "master_features_ou.json",
]


# ──────────────────────────────────────────────────────────────────────────── #
# helpers
# ──────────────────────────────────────────────────────────────────────────── #

def _P():
    return importlib.import_module("parquet")


def _V():
    return importlib.import_module("validation")


def _mtime(paths: List[Path]):
    ts = [p.stat().st_mtime for p in paths if p.exists()]
    return (min(ts), max(ts)) if ts else (None, None)


def _out_dir() -> Path:
    return Path(_P().OUTPUT_DIR)


def _need_toggles() -> dict:
    return _P().load_best_toggles()


def _load_featured():
    import joblib
    return joblib.load(FEATURED), joblib.load(RATINGS)


def _outer(P):
    return list(P.OUTER_TEST_SEASONS)


# ──────────────────────────────────────────────────────────────────────────── #
# stage implementations
# ──────────────────────────────────────────────────────────────────────────── #

def coverage_table(feats, V):
    """Per season: all rows, played, played with 1X2 odds, played with O/U odds, usable (both)."""
    import pandas as pd

    def priced(cols):
        return feats[cols].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1)

    played = feats["played"].astype(bool)
    t = pd.DataFrame({
        "season": feats["season"], "rows": 1, "played": played.astype(int),
        "x12": (played & priced(["odds_H", "odds_D", "odds_A"])).astype(int),
        "ou": (played & priced(["ou_over", "ou_under"])).astype(int),
        "usable": (played & V.valid_odds_mask(feats)).astype(int),
    })
    return t.groupby("season").sum()


def stage_features(args):
    P = _P()
    import joblib
    for need in ("teams.parquet", "fixtures.parquet"):
        if not (Path(P.PQ_DIR) / need).exists():
            raise SystemExit(
                f"\n⛔ {Path(P.PQ_DIR) / need} not found (resolved to {(Path(P.PQ_DIR) / need).resolve()}).\n"
                f"   The tactical features need the soccer_data parquet layer; without it stage 1 crashes later.\n"
                f"   Fix PQ_DIR / DATA_DIR in parquet.py, or move the folders. Working dir is {Path.cwd()}.")
    STATE.mkdir(exist_ok=True, parents=True)
    raw = P.load_all_csvs(DATA_DIR)
    feats, final_ratings = P.build_feature_matrix(raw, P.PQ_DIR)     # v5: one builder, + European context
    joblib.dump(feats, FEATURED, compress=3)
    joblib.dump(final_ratings, RATINGS)
    out = _out_dir()
    out.mkdir(exist_ok=True, parents=True)
    st = {k: v for k, v in P.ELO_STATE.items() if k != "team_league"}
    (out / "v5_elo_state.json").write_text(json.dumps(st, indent=2, default=float))
    ls = st.get("league_strength", {})
    print(f"\nElo: per-league home advantage {min(st['home_adv'].values()):.0f}..{max(st['home_adv'].values()):.0f} "
          f"(was a flat 65); European matches used: {st.get('n_euro', 0):,}")
    if ls:
        print("league strength (Elo points, learned from European results): "
              + ", ".join(f"{k} {v:+.0f}" for k, v in sorted(ls.items(), key=lambda kv: -kv[1])))

    cov = coverage_table(feats, _V())
    print("\nmatches per season (usable = played AND 1X2 odds AND over/under odds):")
    print(f"  {'season':<8}{'rows':>8}{'played':>8}{'1X2 odds':>10}{'O/U odds':>10}{'usable':>8}")
    for s, r in cov.iterrows():
        tag = " <- outer test" if s in P.OUTER_TEST_SEASONS else (" <- inner val" if s in P.INNER_VAL_SEASONS else "")
        print(f"  {int(s):<8}{int(r['rows']):>8,}{int(r['played']):>8,}{int(r['x12']):>10,}{int(r['ou']):>10,}{int(r['usable']):>8,}{tag}")
    for s, r in cov.iterrows():
        if r["played"] >= 200 and r["usable"] < 0.5 * r["played"]:
            why = [w for w, bad in (("1X2 odds missing", r["x12"] < 0.5 * r["played"]),
                                    ("over/under odds missing", r["ou"] < 0.5 * r["played"])) if bad]
            print(f"  ⚠️  {int(s)}: only {int(r['usable']):,} of {int(r['played']):,} played matches are usable "
                  f"({' and '.join(why) or 'check dates / team names'}).  Run: python run.py v3 run diagnose_loader.py")
    missing = [s for s in P.OUTER_TEST_SEASONS if s not in cov.index or cov.loc[s, "usable"] == 0]
    if missing:
        print(f"\n⚠️  OUTER_TEST_SEASONS {missing} have NO usable matches. Fix the data (see above) or edit "
              f"OUTER_TEST_SEASONS in parquet.py before running stage 5.")


def stage_sweep(args):
    P = _P()
    feats, ratings = _load_featured()
    out = _out_dir()
    out.mkdir(exist_ok=True, parents=True)
    if args.skip_sweep:
        cfg = dict(P._ACTIVE_TOGGLES)
        (out / "best_toggles.json").write_text(json.dumps(cfg, indent=2))
        print(f"sweep skipped, wrote module defaults: {cfg}")
        return
    best, _ = P.run_toggle_sweep(
        feats, ratings, fast=P.SWEEP_FAST,
        seasons_override=P.INNER_VAL_SEASONS,      # both sweep stages see inner val ONLY
        min_bets=P.SWEEP_MIN_BETS, finalize_top_n=P.SWEEP_FINALIZE_TOP_N)
    P._set_toggles(best)
    print(f"🔒 locked toggles (chosen on seasons {P.INNER_VAL_SEASONS}): {best}")


def stage_feature_lists(args):
    P, V = _P(), _V()
    toggles = _need_toggles()
    feats, _ = _load_featured()
    df = feats[V.valid_odds_mask(feats)]
    fit_part = df[df["season"] < min(_outer(P))]        # decide "non-constant" on pre-test data only

    def pick(tier):
        return [f for f in P.feature_cols(df, tier)
                if fit_part[f].nunique() > 1 and not fit_part[f].isna().all()]

    lists = {"xg": pick("XG"), "1x2": pick("1X2"), "ou": pick("OU"), "toggles": toggles}
    bad = {"mkt_H", "mkt_D", "mkt_A", "has_odds", "mkt_overround", "mkt_fav_margin", "mkt_OU_over",
           "mkt_OU_under", "match_overround_1x2", "div_overround", "league_upset_rate"}
    leaked = sorted(set(lists["xg"]) & bad)
    assert not leaked, f"market-derived features in xG tier: {leaked}"
    FEATURE_LISTS.write_text(json.dumps(lists, indent=2))
    print(f"features: xg={len(lists['xg'])}  1x2={len(lists['1x2'])}  ou={len(lists['ou'])}  "
          f"(xG tier verified free of market-derived columns)")


def _lists():
    d = json.loads(FEATURE_LISTS.read_text())
    return d["xg"], d["1x2"], d["ou"]


def stage_oof(args):
    P, V = _P(), _V()
    _need_toggles()
    feats, _ = _load_featured()
    fxg, _, _ = _lists()
    first = P.TRAIN_START + 4                         # need >= 4 seasons of history for the first OOF fit
    seasons = list(range(first, max(_outer(P))))      # up to the season before the last outer fold
    print(f"OOF goal predictions for seasons {seasons[0]}..{seasons[-1]} "
          f"(each trained only on earlier seasons)")
    oof = V.generate_oof_goal_predictions(feats, fxg, seasons)
    if oof.empty:
        raise SystemExit("No OOF rows produced - check season coverage (python run_pipeline.py check).")
    oof.to_parquet(OOF)
    print(f"saved {len(oof):,} OOF rows -> {OOF}")


def stage_outer(args):
    P, V = _P(), _V()
    _need_toggles()
    feats, _ = _load_featured()
    fxg, f1, fou = _lists()
    preds = V.generate_outer_predictions(feats, fxg, f1, fou, seasons=_outer(P))
    if preds.empty:
        raise SystemExit(f"No predictions for {_outer(P)} - those seasons are missing from leagues_data.")
    out = _out_dir()
    out.mkdir(exist_ok=True, parents=True)
    preds.to_parquet(out / "eval_predictions_outer.parquet")
    V.generate_reports(preds, out, label="outer")


def stage_distributions(args):
    import pandas as pd
    V = _V()
    out = _out_dir()
    preds = pd.read_parquet(out / "eval_predictions_outer.parquet")
    oof = pd.read_parquet(OOF)
    V.run_distribution_comparison(preds, oof, str(out))


def stage_betting(args):
    P = _P()
    _need_toggles()
    feats, ratings = _load_featured()
    P.run_unified_simulation(feats, ratings, output_subdir=P.OUTPUT_DIR, fast_mode=False,
                             seasons_override=_outer(P), quiet=False, write_diagnostics=True)


def stage_clv(args):
    """Route A: score the stage-7 picks against the closing line, and re-price them off it."""
    import numpy as np
    import pandas as pd
    import edges as E
    feats, _ = _load_featured()
    out = _out_dir()
    tele = out / "match_telemetry_master.csv"
    if not tele.exists():
        raise SystemExit("stage 7 telemetry missing - run stage 7 first")

    f = feats[["HomeTeam", "AwayTeam", "date", "season", "close_H", "close_D", "close_A",
               "close_over", "close_under", "odds_H", "odds_D", "odds_A", "ou_over", "ou_under", "gh", "ga"]].copy()
    f["day"] = pd.to_datetime(f["date"]).dt.strftime("%Y-%m-%d")
    t = pd.read_csv(tele)
    t["day"] = pd.to_datetime(t["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    t["home"] = t["home"].astype(str).str.strip()
    t["away"] = t["away"].astype(str).str.strip()
    f["home"] = f["HomeTeam"].astype(str).str.strip()
    f["away"] = f["AwayTeam"].astype(str).str.strip()

    m = t.merge(f.drop(columns=["HomeTeam", "AwayTeam", "date", "season"]),
                on=["day", "home", "away"], how="left", suffixes=("", "_feat"))
    print(f"telemetry rows {len(t):,} -> matched to closing prices {m['close_H'].notna().sum():,}")

    rows, summaries = [], []
    for tier in ("xg", "clf"):
        stake_col = f"{tier}_stake"
        bets = m[m[stake_col].fillna(0) > 0].copy()
        if bets.empty:
            print(f"  {tier}: no bets")
            continue
        taken, close = E.pick_prices(bets, tier)
        bets["clv"] = E.clv(taken.to_numpy(), close.to_numpy())
        s = E.summarise_clv(bets["clv"].to_numpy())
        s.update({"tier": tier, "bets": int(len(bets)), "roi_pct": 100 * bets[f"{tier}_pnl"].sum() / bets[stake_col].sum()})
        summaries.append(s)
        bets["tier"] = tier
        rows.append(bets[["tier", "day", "div", "home", "away", f"{tier}_target_pick", "odds_H", "close_H",
                          f"{tier}_target_odds", "clv"]].assign(taken=taken.to_numpy(), closing=close.to_numpy()))
        print(f"  {tier}: {s['bets']:,} bets, CLV {s['mean_clv'] * 100:+.2f}% +/- {s['ci95'] * 100:.2f} "
              f"(t={s['t']:.2f}), beat close {s['share_positive'] * 100:.1f}% of the time")
        for key, label in (("season", "by season"), (f"{tier}_target_pick", "by pick")):
            if key not in bets:
                continue
            g = bets.groupby(key)["clv"].agg(["size", "mean"])
            g["ci95"] = bets.groupby(key)["clv"].apply(lambda v: 1.96 * v.std(ddof=1) / np.sqrt(max(len(v), 1)))
            txt = "  ".join(f"{k}: {100 * r['mean']:+.2f}% (n={int(r['size'])})" for k, r in g.iterrows())
            print(f"      {label}: {txt}")

    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "v4_clv_summary.csv", index=False)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out / "v4_clv_bets.csv", index=False)

    # Control: a random pick per match at the same opening prices. If the picks carry no
    # information, their CLV must look like this.
    ctrl_rows = []
    rng = np.random.default_rng(0)
    for tier in ("xg", "clf"):
        bets = m[m[f"{tier}_stake"].fillna(0) > 0]
        if bets.empty:
            continue
        pick = rng.choice(["H", "A", "OVER25"], size=len(bets))
        taken_c = np.where(pick == "H", bets["odds_H"], np.where(pick == "A", bets["odds_A"], bets["odds_over25"]))
        close_c = np.where(pick == "H", bets["close_H"], np.where(pick == "A", bets["close_A"], bets["close_over"]))
        s = E.summarise_clv(E.clv(taken_c, close_c))
        s["tier"] = f"{tier} (random control)"
        ctrl_rows.append({k: s.get(k) for k in ("tier", "n", "mean_clv", "se", "t", "share_positive", "ci95")})
    if ctrl_rows:
        ctrl = pd.DataFrame(ctrl_rows)
        ctrl.to_csv(out / "v4_clv_random_control.csv", index=False)
        for _, r in ctrl.iterrows():
            print(f"  {r['tier']}: {int(r['n']):,} picks, CLV {100 * r['mean_clv']:+.2f}% "
                  f"(t={r['t']:.2f})")

    print(f"\nsaved {out / 'v4_clv_summary.csv'}")
    print("\nInterpretation: for fair stakes, long-run ROI ~= mean CLV. A CLV near zero means the")
    print("picks carried no information over the closing line, whatever the backtest ROI said.")


def stage_implied(args):
    """Route B: invert each 1X2 into a Dixon-Coles score distribution and price O/U 2.5 from it."""
    import numpy as np
    import pandas as pd
    import edges as E
    feats, _ = _load_featured()
    out = _out_dir()
    oof = pd.read_parquet(OOF)

    rho, curve = E.estimate_rho(oof)
    curve.to_csv(out / "v4_rho_curve.csv", index=False)
    print(f"Dixon-Coles rho = {rho:+.2f} (fitted on {len(oof):,} out-of-fold matches)")

    df = feats[(feats["played"].astype(bool)) & feats[["odds_H", "odds_D", "odds_A", "ou_over", "ou_under"]].gt(1.0).all(axis=1)].copy()
    print(f"matches with 1X2 + O/U prices: {len(df):,}")

    shin = np.array([E.shin_probs(r) for r in df[["odds_H", "odds_D", "odds_A"]].to_numpy(float)])
    over_mkt = df["ou_over"].to_numpy(float)
    under_mkt = df["ou_under"].to_numpy(float)
    p_over_mkt = (1 / over_mkt) / (1 / over_mkt + 1 / under_mkt)

    print("inverting 1X2 -> (mu_h, mu_a) ...", flush=True)
    p_over_imp, mu_h, mu_a, fit_err = E.implied_over_many(shin[:, 0], shin[:, 2], rho)
    df["p_over_implied"], df["mu_h"], df["mu_a"], df["fit_err"] = p_over_imp, mu_h, mu_a, fit_err

    # sanity check of the fast interpolated inversion against the exact solver
    chk = np.random.default_rng(0).choice(len(df), size=min(200, len(df)), replace=False)
    exact = np.array([E.implied_over(shin[i, 0], shin[i, 2], rho)[0] for i in chk])
    print(f"  interpolated vs exact solver: max |diff| {np.nanmax(np.abs(exact - p_over_imp[chk])):.4f}, "
          f"mean |diff| {np.nanmean(np.abs(exact - p_over_imp[chk])):.4f}")

    df["p_over_market"] = p_over_mkt
    df["gap"] = df["p_over_implied"] - df["p_over_market"]
    df["won_over"] = (df["gh"] + df["ga"]) > 2.5
    ok = np.isfinite(df["gap"]) & (df["fit_err"] < 0.02)

    print(f"\n  bias check (all {int(ok.sum()):,} solved matches):")
    print(f"    P(over) implied from 1X2 {df.loc[ok, 'p_over_implied'].mean():.4f}"
          f"   market {df.loc[ok, 'p_over_market'].mean():.4f}"
          f"   actual {df.loc[ok, 'won_over'].mean():.4f}")
    print(f"    gap mean {df.loc[ok, 'gap'].mean():+.4f}  sd {df.loc[ok, 'gap'].std():.4f}  "
          f"|gap|>2pts on {100 * (df.loc[ok, 'gap'].abs() > 0.02).mean():.1f}% of matches")
    if df["close_over"].notna().any():
        pm = (1 / df["close_over"]) / (1 / df["close_over"] + 1 / df["close_under"])
        df["close_over_prob"] = pm
        sel = ok & df["close_over_prob"].notna()
        move = df.loc[sel, "close_over_prob"].to_numpy() - df.loc[sel, "p_over_market"].to_numpy()
        print(f"    corr(gap, opening->closing move) = {np.corrcoef(df.loc[sel, 'gap'], move)[0,1]:+.3f}")

    # The raw inversion is biased (a Dixon-Coles fitted to 1X2 does not reproduce the book's
    # O/U). Calibrate it on seasons up to INNER VAL, then score 2023+ untouched.
    from sklearn.linear_model import LogisticRegression
    cut = min(_outer(_P()))
    fit = ok & (df["season"] < cut)
    test = ok & (df["season"] >= cut) & df["close_over_prob"].notna()
    if fit.sum() > 500 and test.sum() > 500:
        lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        lr = LogisticRegression(C=1e4).fit(lg(df.loc[fit, "p_over_implied"].to_numpy()).reshape(-1, 1),
                                          df.loc[fit, "won_over"].to_numpy().astype(int))
        p_cal = lr.predict_proba(lg(df.loc[test, "p_over_implied"].to_numpy()).reshape(-1, 1))[:, 1]
        y = df.loc[test, "won_over"].to_numpy().astype(int)
        pm_t = df.loc[test, "p_over_market"].to_numpy()
        ll = lambda q: float(-np.mean(y * np.log(np.clip(q, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-9, 1))))
        print(f"\n  calibration fitted on seasons < {cut}, scored on {cut}+ ({int(test.sum()):,} matches):")
        print(f"    log loss  market {ll(pm_t):.4f}   calibrated-implied {ll(p_cal):.4f}   "
              f"difference {ll(p_cal) - ll(pm_t):+.4f}  (positive = the inversion adds nothing)")
        df.loc[test, "p_over_cal"] = p_cal

    # Backtest: bet the side the (calibrated or raw) inversion likes, at the price on offer.
    rows = []
    col = "p_over_cal" if "p_over_cal" in df else "p_over_implied"
    for c in (0.0, 0.01, 0.02, 0.03, 0.04):
        for side, mask in (("OVER", ok & (df[col] - df["p_over_market"] > c)),
                           ("UNDER", ok & (df[col] - df["p_over_market"] < -c))):
            n = int(mask.sum())
            if n < 50:
                continue
            if side == "OVER":
                pnl = np.where(df.loc[mask, "won_over"], over_mkt[mask] - 1, -1.0)
                hit = df.loc[mask, "won_over"].mean()
            else:
                pnl = np.where(~df.loc[mask, "won_over"], under_mkt[mask] - 1, -1.0)
                hit = (~df.loc[mask, "won_over"]).mean()
            se = pnl.std(ddof=1) / np.sqrt(n)
            rows.append({"side": side, "threshold": c, "n": n, "hit%": round(100 * float(hit), 1),
                         "flat_roi%": round(100 * float(pnl.mean()), 2), "se%": round(100 * float(se), 2),
                         "t": round(float(pnl.mean() / se), 2) if se else np.nan})
    bt = pd.DataFrame(rows)
    if not bt.empty:
        print(f"\nflat-stake backtest of the {col} gap (opening prices, no model):")
        print(bt.to_string(index=False))
        print("\nsame, by season (threshold 2pts):")
        for c in (0.02,):
            for side, mask in (("OVER", ok & (df["gap"] > c)), ("UNDER", ok & (df["gap"] < -c))):
                if mask.sum() < 30:
                    continue
                sub = df[mask]
                won = sub["won_over"] if side == "OVER" else ~sub["won_over"]
                price = over_mkt[mask] if side == "OVER" else under_mkt[mask]
                pnl = np.where(won, price - 1, -1.0)
                g = pd.DataFrame({"season": sub["season"].to_numpy(), "pnl": pnl}).groupby("season")["pnl"].agg(["size", "mean"])
                print(f"  {side}  " + "  ".join(f"{int(k)}: {100 * r['mean']:+.2f}% (n={int(r['size'])})"
                                                for k, r in g.iterrows()))

    keep = ["match_id", "season", "div", "HomeTeam", "AwayTeam", "p_over_implied", "p_over_market",
            "gap", "close_over_prob", "won_over"]
    df[keep].to_csv(out / "v4_implied_ou.csv", index=False)
    if not bt.empty:
        bt.to_csv(out / "v4_implied_ou_backtest.csv", index=False)
    print(f"\nsaved {out / 'v4_implied_ou.csv'}")


_V5_PRICE_COLS = ["match_id", "y", "odds_H", "odds_D", "odds_A", "ou_over", "ou_under",
                  "close_H", "close_D", "close_A", "close_over", "close_under"]


def stage_v5_fit(args):
    """Production v5 parameters from ALL out-of-fold seasons -> frontend_data/v5_params.json."""
    import pandas as pd
    import goalmodel as G
    P = _P()
    feats, _ = _load_featured()
    oof = pd.read_parquet(OOF)[["match_id", "season", "gh", "ga", "mu_h", "mu_a"]]
    pre = feats.loc[feats["played"].astype(bool) & (feats["season"] < min(_outer(P))), "match_id"]
    params = json.loads(json.dumps(G.DEFAULT_PARAMS))
    params["ratings"] = G.tune_ratings(feats, pre)
    print(f"ratings: half-life {params['ratings']['half_life_days']:.0f} days, prior {params['ratings']['prior_goals']:.0f} goals "
          f"(chosen on seasons < {min(_outer(P))})")
    rt = G.ratings_for(feats, params)
    o = oof.merge(feats[_V5_PRICE_COLS], on="match_id").merge(rt, on="match_id")
    print(f"fitting on {len(o):,} out-of-fold matches, seasons {int(o['season'].min())}-{int(o['season'].max())}:")
    params = G.fit_all(o, params)
    params["fitted_on"] = f"OOF seasons {int(o['season'].min())}-{int(o['season'].max())}"
    G.save_params(params, _out_dir() / "v5_params.json")
    w = params["blend"]
    print(f"\nsaved {_out_dir() / 'v5_params.json'}")
    if w["1x2"] < 0.05:
        print("NOTE: the fitted 1X2 blend puts ~no weight on the model. Out of fold, the opening market already\n"
              "      contains what the xG model knows, so v5 will (correctly) find very few 1X2 edges.")


def stage_v5_eval(args):
    """Scoreboard on the outer seasons: log loss + RPS for every probability source, against the
    opening and the closing line. Per fold, v5 parameters are fitted on OOF seasons before the fold."""
    import numpy as np
    import pandas as pd
    import goalmodel as G
    out = _out_dir()
    feats, _ = _load_featured()
    preds = pd.read_parquet(out / "eval_predictions_outer.parquet")
    oof = pd.read_parquet(OOF)[["match_id", "season", "gh", "ga", "mu_h", "mu_a"]]
    rt = G.ratings_for(feats, G.DEFAULT_PARAMS)
    o = oof.merge(feats[_V5_PRICE_COLS], on="match_id").merge(rt, on="match_id")
    preds = preds.merge(rt, on="match_id", how="left")

    rows, per = [], []
    for f in sorted(preds["fold"].unique()):
        t = preds[preds["fold"] == f].reset_index(drop=True)
        fit = o[o["season"] < f]
        P = G.fit_all(fit, quiet=True)
        y = t["y"].to_numpy(int)
        over = ((t["gh"] + t["ga"]) > 2.5).to_numpy(int)
        mu_h, mu_a = t["pred_gh"].to_numpy(float), t["pred_ga"].to_numpy(float)
        ip = G.market_probs_model(mu_h, mu_a, G.R_MAX, G.R_MAX, 0.0)
        sd = P["diagnostics"]["score_distribution"]
        dc = G.market_probs_model(mu_h, mu_a, sd["r0_h"], sd["r0_a"], sd["rho"])
        rto = G.market_probs_model(t["rt_mu_h"].to_numpy(), t["rt_mu_a"].to_numpy(), G.R_MAX, G.R_MAX, 0.0)
        mf = G.model_frame(mu_h, mu_a, t["rt_mu_h"], t["rt_mu_a"], t["n_eff_h"], t["n_eff_a"], P)
        mo, mc = G.market_probs(t, "odds"), G.market_probs(t, "close")
        B = G.blended_markets(mf, mo, P)
        inv = 1.0 / t[["odds_H", "odds_D", "odds_A"]].to_numpy(float)
        prop = inv / inv.sum(axis=1, keepdims=True)
        io, iu = 1.0 / t["ou_over"].to_numpy(float), 1.0 / t["ou_under"].to_numpy(float)
        srcs = {
            "lgb indep poisson (v4 xG)": (np.column_stack([ip["H"], ip["D"], ip["A"]]), ip["over25"]),
            "lgb + DC + NB": (np.column_stack([dc["H"], dc["D"], dc["A"]]), dc["over25"]),
            "ratings only (poisson)": (np.column_stack([rto["H"], rto["D"], rto["A"]]), rto["over25"]),
            "v5 model (ens+DC+NB+unc)": (np.column_stack([mf["H"], mf["D"], mf["A"]]), mf["over25"]),
            "v5 blend with market": (np.column_stack([B["H"], B["D"], B["A"]]), B["over25"]),
            "lgb classifier (uses mkt)": (t[["prob_H", "prob_D", "prob_A"]].to_numpy(float), t["prob_over25"].to_numpy(float)),
            "market open proportional": (prop, io / (io + iu)),
            "market open Shin": (np.column_stack([mo["H"], mo["D"], mo["A"]]), mo["over25"]),
            "market CLOSE Shin": (np.column_stack([mc["H"], mc["D"], mc["A"]]), mc["over25"]),
        }
        ok = np.isfinite(srcs["market CLOSE Shin"][0]).all(axis=1) & np.isfinite(srcs["market CLOSE Shin"][1])
        ll_open = G.log_loss_rows(srcs["market open Shin"][0][ok], y[ok])
        ll_close = G.log_loss_rows(srcs["market CLOSE Shin"][0][ok], y[ok])
        for name, (P3, po) in srcs.items():
            ll = G.log_loss_rows(P3[ok], y[ok])
            per.append(pd.DataFrame({"fold": f, "source": name, "ll": ll, "rps": G.rps(P3[ok], y[ok]),
                                     "ou_ll": G.binary_log_loss_rows(po[ok], over[ok]),
                                     "d_open": ll - ll_open, "d_close": ll - ll_close}))
        rows.append({"fold": int(f), "n_scored": int(ok.sum()), "n_fold": len(t), **{
            k: P[k] for k in ("rho", "c_unc", "se_floor")}, "w_1x2": P["blend"]["1x2"], "w_ou": P["blend"]["ou"],
            "ens_w_home": P["ens"]["h"]["w"], "ens_w_away": P["ens"]["a"]["w"]})

    allp = pd.concat(per, ignore_index=True)

    def se(x):
        return float(x.std(ddof=1) / np.sqrt(len(x)))

    board = (allp.groupby("source", sort=False)
                 .agg(n=("ll", "size"), log_loss=("ll", "mean"), rps=("rps", "mean"), ou_log_loss=("ou_ll", "mean"),
                      d_ll_vs_open=("d_open", "mean"), se_vs_open=("d_open", se),
                      d_ll_vs_close=("d_close", "mean"), se_vs_close=("d_close", se))
                 .reset_index())
    board.to_csv(out / "v5_scoreboard.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "v5_params_by_fold.csv", index=False)
    line = "=" * 118
    print(f"\n{line}\nv5 SCOREBOARD - outer seasons, rows with a closing price (lower is better; Δ = minus the market)\n{line}")
    print(f"  {'source':<30}{'n':>7}{'log_loss':>10}{'RPS':>9}{'O/U ll':>9}{'Δll open':>11}{'±1.96se':>9}{'Δll close':>11}{'±1.96se':>9}")
    for _, r in board.iterrows():
        print(f"  {r['source']:<30}{int(r['n']):>7}{r['log_loss']:>10.4f}{r['rps']:>9.4f}{r['ou_log_loss']:>9.4f}"
              f"{r['d_ll_vs_open']:>+11.4f}{1.96 * r['se_vs_open']:>9.4f}{r['d_ll_vs_close']:>+11.4f}{1.96 * r['se_vs_close']:>9.4f}")
    print(line)
    print("Read it like this: a source only has an edge if its Δll vs OPEN is negative beyond the ± band.\n"
          "Δll vs CLOSE is the honest ceiling: nothing priced at the open should beat the close.")
    print(f"saved {out / 'v5_scoreboard.csv'} and {out / 'v5_params_by_fold.csv'}")


def stage_production(args):
    P = _P()
    summ = _out_dir() / "distribution_grid_summary.csv"
    if not args.confirm_production:
        import pandas as pd
        print("This trains models on ALL data and overwrites master_* files used by bet.py.")
        if summ.exists():
            s = pd.read_csv(summ).set_index("method")
            d, se = s.loc["lgb_classifier", "ll_minus_market"], s.loc["lgb_classifier", "ll_minus_market_se"]
            print(f"Current evidence: classifier Δlog_loss vs market = {d:+.4f} ± {1.96*se:.4f} (95%).")
        raise SystemExit("Re-run with --confirm-production once you have read the leaderboard.")
    _need_toggles()
    feats, _ = _load_featured()
    fxg, f1, fou = _lists()
    P.train_production_models(feats, fxg, f1, fou)


# ──────────────────────────────────────────────────────────────────────────── #
# stage table
# ──────────────────────────────────────────────────────────────────────────── #

@dataclass
class Stage:
    key: int
    name: str
    what: str
    needs_text: str
    inputs: Callable[[], List[Path]]
    outputs: Callable[[], List[Path]]
    run: Callable
    minutes: str


def _csvs():
    return [Path(p) for p in glob.glob(os.path.join(DATA_DIR, "**", "*.csv"), recursive=True)]


def build_stages() -> List[Stage]:
    P = _P()
    out = Path(P.OUTPUT_DIR)
    return [
        Stage(1, "features", "Load CSVs, build Elo/form/context/parquet features (cached)",
              f"{DATA_DIR}/**/*.csv (HomeTeam, AwayTeam, Date, goals, odds) and {P.PQ_DIR}/teams.parquet + fixtures.parquet",
              lambda: _csvs() + [Path(P.PQ_DIR) / "teams.parquet", Path(P.PQ_DIR) / "fixtures.parquet"],
              lambda: [FEATURED, RATINGS], stage_features, "5-30"),
        Stage(2, "sweep", f"Toggle sweep on INNER VAL seasons {P.INNER_VAL_SEASONS} only -> best_toggles.json",
              "stage 1 output", lambda: [FEATURED, RATINGS],
              lambda: [out / "best_toggles.json"], stage_sweep, "20-90 (use --skip-sweep to skip)"),
        Stage(3, "feature_lists", "Freeze per-tier feature lists with locked toggles; asserts xG has no market columns",
              "stage 1 + best_toggles.json", lambda: [FEATURED, out / "best_toggles.json"],
              lambda: [FEATURE_LISTS], stage_feature_lists, "<1"),
        Stage(4, "oof_goals", "Out-of-fold goal predictions (to fit NB/DC/bivariate params honestly)",
              "stage 1 + stage 3", lambda: [FEATURED, FEATURE_LISTS],
              lambda: [OOF], stage_oof, "5-20"),
        Stage(11, "v5_fit", "v5: fit ratings/ensemble, NB + Dixon-Coles + uncertainty, market blend, SE floor on ALL OOF",
              "stage 1 + stage 4", lambda: [FEATURED, OOF],
              lambda: [out / "v5_params.json"], stage_v5_fit, "<2"),
        Stage(5, "outer_preds", f"Walk-forward predictions on OUTER TEST {P.OUTER_TEST_SEASONS} + reports + calibration",
              "stage 1 + stage 3 (outer seasons must exist in your data)", lambda: [FEATURED, FEATURE_LISTS],
              lambda: [out / "eval_predictions_outer.parquet", out / "report_outcomes_outer.csv"],
              stage_outer, "5-25"),
        Stage(6, "distributions", "Compare 7 methods (Poisson/NB/DC/bivariate/league/classifier/market)",
              "stage 4 + stage 5", lambda: [OOF, out / "eval_predictions_outer.parquet"],
              lambda: [out / "distribution_grid_summary.csv"], stage_distributions, "<2"),
        Stage(12, "v5_eval", "v5 scoreboard: log loss + RPS of every source vs the opening AND closing line",
              "stage 1 + stage 4 + stage 5", lambda: [FEATURED, OOF, out / "eval_predictions_outer.parquet"],
              lambda: [out / "v5_scoreboard.csv"], stage_v5_eval, "<3"),
        Stage(7, "betting", "Betting walk-forward on outer test (v5 xG tier refits its params per season from OOF)",
              "stage 1 + stage 4 + best_toggles.json", lambda: [FEATURED, RATINGS, OOF, out / "best_toggles.json"],
              lambda: [out / "match_telemetry_master.csv"], stage_betting, "10-40"),
        Stage(8, "production", "Train production models on all data (needs --confirm-production)",
              "stage 3 + stage 6 reviewed", lambda: [FEATURED, FEATURE_LISTS, out / "distribution_grid_summary.csv"],
              lambda: [Path("master_1x2_model.txt"), Path("master_features_xg.json")], stage_production, "5-20"),
        # ── v4: the two edge routes. Neither feeds the model tiers; they test whether an
        #    edge exists at all before any of it is wired into live betting. ──
        Stage(9, "clv", "Route A: CLV of the stage-7 picks vs Pinnacle closing, Shin de-margined",
              "stage 1 + stage 7 telemetry", lambda: [FEATURED, out / "match_telemetry_master.csv"],
              lambda: [out / "v4_clv_summary.csv"], stage_clv, "<2"),
        Stage(10, "implied", "Route B: invert 1X2 -> Dixon-Coles goals, price O/U 2.5 from it and backtest the gap",
              "stage 1 + stage 4 (oof goals)", lambda: [FEATURED, OOF],
              lambda: [out / "v4_implied_ou.csv"], stage_implied, "2-5"),
    ]


def stage_status(st: Stage):
    ins, outs = st.inputs(), st.outputs()
    missing = [str(p) for p in ins if not p.exists()]
    if st.key == 1 and not any(p.suffix == ".csv" for p in ins):
        missing = ["no CSV files in data dir"] + missing
    if missing:
        return "BLOCKED", missing
    omin, _ = _mtime(outs)
    _, imax = _mtime(ins)
    if all(p.exists() for p in outs):
        if imax and omin and omin < imax:
            return "STALE", ["an input is newer than this stage's output"]
        return "DONE", []
    return "READY", []


# ──────────────────────────────────────────────────────────────────────────── #
# commands
# ──────────────────────────────────────────────────────────────────────────── #

ICON = {"DONE": "✅", "READY": "▶️ ", "BLOCKED": "⛔", "STALE": "⚠️ "}


def cmd_status(_args):
    P = _P()
    print(f"\nINNER_VAL={P.INNER_VAL_SEASONS}  OUTER_TEST={P.OUTER_TEST_SEASONS}  "
          f"DATA_DIR={DATA_DIR}  PQ_DIR={P.PQ_DIR}  OUTPUT_DIR={P.OUTPUT_DIR}\n")
    for st in build_stages():
        s, why = stage_status(st)
        print(f"{ICON[s]} [{st.key}] {st.name:<14} {s:<8} ~{st.minutes} min")
        print(f"      does : {st.what}")
        print(f"      needs: {st.needs_text}")
        if s in ("BLOCKED", "STALE"):
            for w in why[:4]:
                print(f"      -> {w}")
            if len(why) > 4:
                print(f"      -> ... and {len(why) - 4} more")
    print("\nnext: python run_pipeline.py run --all   (or --stage N)\n")


def cmd_check(_args):
    import platform
    print(f"python {platform.python_version()}  cpus={os.cpu_count()}")
    for mod in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "pyarrow", "joblib", "tqdm"):
        try:
            m = importlib.import_module(mod)
            print(f"  ✅ {mod:<9} {getattr(m, '__version__', '')}")
        except ImportError:
            opt = " (optional)" if mod == "tqdm" else ""
            print(f"  ⛔ {mod:<9} missing -> pip install {'scikit-learn' if mod == 'sklearn' else mod}{opt}")
    P = _P()
    csvs = _csvs()
    print(f"\n{DATA_DIR}: {len(csvs)} CSV files {'✅' if csvs else '⛔'}")
    pq = Path(P.PQ_DIR)
    for need in ("teams.parquet", "fixtures.parquet"):
        print(f"{P.PQ_DIR}/{need}: {'✅' if (pq / need).exists() else '⛔ missing'}")
    if pq.exists():
        others = sorted(x.name for x in pq.glob("*.parquet") if x.name not in ("teams.parquet", "fixtures.parquet"))
        print(f"{P.PQ_DIR}: other parquet files: {', '.join(others) if others else 'none'}")
    if FEATURED.exists():
        feats, _ = _load_featured()
        V = _V()
        ok = feats[V.valid_odds_mask(feats) & feats["played"]]
        cov = ok.groupby("season").size()
        print("\nusable matches (played + valid odds) per season in cached features:")
        for s, n in cov.items():
            print(f"  {int(s)}: {n:,}")
        for label, seasons in (("INNER_VAL", P.INNER_VAL_SEASONS), ("OUTER_TEST", P.OUTER_TEST_SEASONS)):
            miss = [s for s in seasons if s not in cov.index]
            print(f"{label} {seasons}: {'✅ all present' if not miss else '⛔ missing ' + str(miss)}")
    else:
        print("\n(run stage 1 to see per-season coverage)")
    stale = [f for f in STALE_MODEL_FILES + [str(Path(P.OUTPUT_DIR) / 'best_toggles.json')] if Path(f).exists()]
    if stale:
        print(f"\nartifacts from earlier runs exist ({len(stale)}); stage 2/3 will rebuild best_toggles/feature lists. "
              f"Run `clean --yes` to delete model files so bet.py can't pick up old ones.")


def cmd_clean(args):
    P = _P()
    targets = [f for f in STALE_MODEL_FILES if Path(f).exists()]
    bt = Path(P.OUTPUT_DIR) / "best_toggles.json"
    if bt.exists():
        targets.append(str(bt))
    if not targets:
        print("nothing to clean")
        return
    for t in targets:
        print(("deleting " if args.yes else "would delete ") + t)
        if args.yes:
            Path(t).unlink()
    if not args.yes:
        print("re-run with --yes to actually delete")


def cmd_run(args):
    stages = build_stages()
    if args.stage:
        chosen = [s for s in stages if s.key == args.stage]
    elif args.all or args.frm or args.to:
        lo, hi = (args.frm or 1), (args.to or 99)
        chosen = [s for s in stages if lo <= s.key <= hi]
        if not args.confirm_production:
            chosen = [s for s in chosen if s.key != 8]      # never auto-run production
    else:
        raise SystemExit("choose --stage N, --from/--to, or --all")

    for st in chosen:
        s, why = stage_status(st)
        if s == "BLOCKED":
            print(f"\n⛔ stage {st.key} ({st.name}) blocked. Missing:")
            for w in why:
                print(f"     {w}")
            raise SystemExit(1)
        if s == "DONE" and not args.force:
            print(f"✅ stage {st.key} ({st.name}) already DONE - skipping (use --force to redo)")
            continue
        print(f"\n{'=' * 90}\n▶ stage {st.key}: {st.name} — {st.what}\n{'=' * 90}", flush=True)
        t0 = time.time()
        try:
            st.run(args)
        except SystemExit:
            raise
        except Exception:
            traceback.print_exc()
            raise SystemExit(f"stage {st.key} failed")
        print(f"✓ stage {st.key} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print("\ndone. `python run_pipeline.py status` shows what is left.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("check")
    c = sub.add_parser("clean")
    c.add_argument("--yes", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--stage", type=int)
    r.add_argument("--from", dest="frm", type=int)
    r.add_argument("--to", type=int)
    r.add_argument("--all", action="store_true")
    r.add_argument("--force", action="store_true")
    r.add_argument("--skip-sweep", action="store_true")
    r.add_argument("--confirm-production", action="store_true")
    args = ap.parse_args(argv)
    {"status": cmd_status, "check": cmd_check, "clean": cmd_clean, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()