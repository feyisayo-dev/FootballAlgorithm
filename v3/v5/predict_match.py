"""
predict_match.py - the ML's own prediction for ANY two teams, with no odds involved.

    python predict_match.py "PSV Eindhoven" "Ajax"              one match (home team first)
    python predict_match.py "PSV Eindhoven vs Ajax" "Arsenal v Chelsea"   several matches
    python predict_match.py --file fixtures.txt                 one "Home vs Away" per line
    python predict_match.py "PSV Eindhoven" "Ajax" --ai         plus the AI cross-examining the prediction
    python predict_match.py                                     asks you for the teams

It uses ONLY the goal (xG) models. Those are trained without any bookmaker column, so the answer never depends on
what a bookmaker thinks. The classifier is not used: it takes market probabilities as input.
Run it inside a version folder that has the master_xg_*.txt files, master_features_xg.json and leagues_data.
"""
import argparse
import difflib
import json
import os
import re
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # settings.py uses paths relative to this folder

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import poisson

from parquet import (
    load_all_csvs, build_elo_with_streaks, assemble_features, build_contextual_features,
    compute_league_entropy_features, attach_parquet_layer, build_advanced_tactical_features, load_best_toggles,
)
from settings import DATA_DIR, PQ_DIR, OUTPUT_DIR, TEAM_MAP_CACHE_PATH

STALE_DAYS = 14          # warn if a team's newest match in the data is older than this
MIN_RECENT_MATCHES = 10  # warn if a team has fewer matches than this in the last 2 years
MARKET_PREFIXES = ("mkt_", "close_")
MARKET_NAMES = {"has_odds", "league_upset_rate", "div_overround", "match_overround_1x2", "odds_H", "odds_D", "odds_A",
                "ou_over", "ou_under"}
SCORE_CAP = 8            # how many goals each side the printed score table can show


# ── maths ──────────────────────────────────────────────────────────────────── #
def score_grid(xg_h: float, xg_a: float) -> np.ndarray:
    """P(home scores i, away scores j): independent Poisson, tail-sized, renormalised (same as bet.py)."""
    xg_h, xg_a = max(float(xg_h), 1e-6), max(float(xg_a), 1e-6)
    n = max(15, int(poisson.isf(1e-10, xg_h)) + 2, int(poisson.isf(1e-10, xg_a)) + 2)
    k = np.arange(n)
    joint = np.outer(poisson.pmf(k, xg_h), poisson.pmf(k, xg_a))
    return joint / joint.sum()


def summarise(joint: np.ndarray) -> dict:
    n = joint.shape[0]
    i, j = np.indices((n, n))
    total = i + j
    p = lambda mask: float(joint[mask].sum())
    home, draw, away = p(i > j), p(i == j), p(i < j)
    out = {"home": home, "draw": draw, "away": away,
           "1X": home + draw, "X2": away + draw, "12": home + away,
           "over_1.5": p(total > 1.5), "over_2.5": p(total > 2.5), "over_3.5": p(total > 3.5),
           "btts_yes": p((i > 0) & (j > 0)), "home_clean_sheet": p(j == 0), "away_clean_sheet": p(i == 0)}
    out["btts_no"] = 1.0 - out["btts_yes"]
    flat = np.argsort(joint.ravel())[::-1][:5]
    out["top_scores"] = [{"score": f"{a}-{b}", "prob": float(joint[a, b])} for a, b in (divmod(int(x), n) for x in flat)]
    return out


def fair(p: float) -> str:
    return f"{1 / p:.2f}" if p > 1e-6 else "-"


# ── team names ─────────────────────────────────────────────────────────────── #
def _norm(name: str) -> str:
    import unicodedata
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    words = re.sub(r"[^a-z0-9 ]", " ", plain).split()
    return "".join(w for w in words if w not in {"fc", "cf", "sc", "afc", "fk", "sk", "ac"}) or plain


def load_name_cache() -> dict:
    try:
        with open(TEAM_MAP_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def resolve_team(name: str, known: list, cache: dict) -> tuple:
    """Returns (team name as the ML knows it, None) or (None, reason)."""
    mapped = cache.get(name)
    if mapped and str(mapped) != "null" and mapped in known:
        return str(mapped), None
    if name in known:
        return name, None
    by_norm = [k for k in known if _norm(k) == _norm(name)]
    if len(by_norm) == 1:
        return by_norm[0], None
    contains = [k for k in known if _norm(name) and _norm(name) in _norm(k)]
    if len(contains) == 1:
        return contains[0], None
    pool = contains or by_norm or difflib.get_close_matches(name, known, n=5, cutoff=0.6)
    return None, f"'{name}' is not a team the ML knows" + (f". Did you mean: {', '.join(pool[:5])}?" if pool else ".")


# ── the prediction ─────────────────────────────────────────────────────────── #
def predict(pairs: list) -> list:
    """pairs = [(home, away), ...] as typed. Returns one result dict per pair."""
    print("Loading match history ...", flush=True)
    load_best_toggles()
    history = load_all_csvs(DATA_DIR)
    if history.empty:
        sys.exit(f"No match history could be loaded from {DATA_DIR}")
    known = sorted(set(history["HomeTeam"]) | set(history["AwayTeam"]))
    cache = load_name_cache()

    results, rows = [], []
    for raw_home, raw_away in pairs:
        r = {"input": f"{raw_home} vs {raw_away}"}
        home, why_h = resolve_team(raw_home, known, cache)
        away, why_a = resolve_team(raw_away, known, cache)
        if why_h or why_a or home == away:
            r["error"] = why_h or why_a or "home and away are the same team"
        else:
            last = history[history["HomeTeam"] == home].sort_values("date").iloc[-1]
            r.update(home=home, away=away, div=str(last["div"]), warnings=[])
            away_div = str(history[history["HomeTeam"] == away].sort_values("date").iloc[-1]["div"])
            if away_div != r["div"]:
                r["warnings"].append(f"different leagues ({r['div']} vs {away_div}): the model is weak on cross-league games")
            now = pd.Timestamp.now()
            recent = history[history["date"] > now - pd.DateOffset(years=2)]
            for team in (home, away):
                games = history[(history["HomeTeam"] == team) | (history["AwayTeam"] == team)]
                age = (now - games["date"].max()).days
                if age > STALE_DAYS:
                    r["warnings"].append(f"{team}: newest match in the data is {age} days old (refresh the CSVs)")
                n_recent = int(((recent["HomeTeam"] == team) | (recent["AwayTeam"] == team)).sum())
                if n_recent < MIN_RECENT_MATCHES:
                    r["warnings"].append(f"{team}: only {n_recent} matches in the last 2 years, so the estimate is shaky")
            rows.append(r)
        results.append(r)
    if not rows:
        return results

    # one fixture row per pair, shaped like bet.py's live rows but with NO odds at all
    date = pd.Timestamp.today() + pd.Timedelta(hours=15)
    season = date.year if date.month >= 7 else date.year - 1
    live = pd.DataFrame([{
        "HomeTeam": r["home"], "AwayTeam": r["away"], "odds_H": np.nan, "odds_D": np.nan, "odds_A": np.nan,
        "ou_over": np.nan, "ou_under": np.nan, "date": date, "season": season, "div": r["div"],
        "gh": np.nan, "ga": np.nan, "played": False, "result": np.nan, "Referee": "Unknown", "match_id": -1}
        for r in rows])
    live["y"] = pd.Series(dtype="Int8")
    live["y_ou"] = pd.Series(dtype=int)

    team_to_id = dict(zip(history["HomeTeam"], history["home_id"]))
    team_to_id.update(dict(zip(history["AwayTeam"], history["away_id"])))
    live["home_id"] = live["HomeTeam"].map(team_to_id).astype(int)
    live["away_id"] = live["AwayTeam"].map(team_to_id).astype(int)

    print("Computing features ...", flush=True)
    combined = pd.concat([history, live], ignore_index=True)
    combined["match_id"] = np.arange(len(combined))
    first_live_id = len(history)
    elo_df, _ = build_elo_with_streaks(combined)
    feats = assemble_features(combined, elo_df)
    feats = feats.merge(build_contextual_features(combined, elo_df), on="match_id", how="left")
    feats = feats.merge(compute_league_entropy_features(combined), on="match_id", how="left")
    feats = attach_parquet_layer(feats, combined, PQ_DIR)
    feats = build_advanced_tactical_features(feats)
    today = feats[feats["match_id"] >= first_live_id].sort_values("match_id").reset_index(drop=True)
    if len(today) != len(rows):
        sys.exit(f"Internal error: expected {len(rows)} fixture rows, got {len(today)}")

    try:
        xg_home = lgb.Booster(model_file="master_xg_home_model.txt")
        xg_away = lgb.Booster(model_file="master_xg_away_model.txt")
        with open("master_features_xg.json", "r") as f:
            xg_feats = json.load(f)
    except Exception as exc:
        sys.exit(f"Missing xG model files in this folder ({exc}). Copy the master_xg_* files and master_features_xg.json here, "
                 f"or train this version first.")
    leaks = [c for c in xg_feats if c.startswith(MARKET_PREFIXES) or c in MARKET_NAMES]
    if leaks:
        sys.exit(f"STOP: these xG model features come from bookmaker odds, so the prediction would not be odds-free: {leaks}")
    missing = [c for c in xg_feats if c not in today.columns]
    if missing:
        sys.exit(f"The feature builder did not produce these model columns: {missing[:8]} (model and parquet.py out of sync - retrain)")

    xh, xa = xg_home.predict(today[xg_feats]), xg_away.predict(today[xg_feats])
    for r, h, a in zip(rows, xh, xa):
        r["xg_home"], r["xg_away"] = float(h), float(a)
        r["prediction"] = summarise(score_grid(h, a))
    return results


# ── facts for the AI (no odds) ─────────────────────────────────────────────── #
def facts_for(home: str, away: str) -> str:
    import auditor
    h = auditor.load_league_csvs(DATA_DIR)
    hist, hn, an, problem = auditor.match_data(h, home, away)
    if problem:
        return ""
    hr, ar = auditor._team_rows(hist, hn), auditor._team_rows(hist, an)
    lines = [f"MATCH: {hn} (home) vs {an} (away) | {hist['country'].iloc[0]}"]
    for team, rows, at_home in ((hn, hr, True), (an, ar, False)):
        venue = [m for m in rows if m["home"] == at_home]
        lines += [f"--- {team} ---", f"League table: {auditor._table_line(hist, team)}",
                  f"Last 6: {auditor._summary(rows, 6)}",
                  f"Last 5 {'at home' if at_home else 'away'}: {auditor._summary(venue, 5)}",
                  f"Current streak: {auditor._streak(rows)}"]
    meet = hist[((hist["HomeTeam"] == hn) & (hist["AwayTeam"] == an)) | ((hist["HomeTeam"] == an) & (hist["AwayTeam"] == hn))].tail(5)
    lines.append("HEAD TO HEAD (newest first): " + ("; ".join(f"{r.date.date()} {r.HomeTeam} {int(r.gh)}-{int(r.ga)} {r.AwayTeam}"
                                                          for r in meet.iloc[::-1].itertuples()) or "no meetings in the data"))
    return "\n".join(lines)


AI_SYSTEM = """You are a sceptical football analyst. A machine-learning model, trained only on past results and never shown any bookmaker odds, predicted a match. Cross-examine it.
- Use ONLY the FACT SHEET and the MODEL PREDICTION. Do not use remembered results, injuries, managers or league position that are not written there.
- Every point must cite a number or result from the fact sheet. If something is missing, say so.
- You are not asked who will win. You are asked whether the facts support the model.
Return ONLY valid JSON:
{"verdict": "agree" | "partly agree" | "disagree" | "not enough data",
 "case_against_model": ["up to 3 points"], "case_for_model": ["up to 3 points"],
 "watch_out": ["anything the model cannot know from results alone, flagged as unknown"], "summary": "one plain sentence"}"""


def ai_view(r: dict, facts: str):
    import llm
    import auditor
    if not llm.available():
        return {"verdict": "skipped", "summary": "GROQ_API_KEY is not set"}
    p = r["prediction"]
    prompt = (f"MODEL PREDICTION (no odds used): expected goals {r['xg_home']:.2f}-{r['xg_away']:.2f}; home {p['home']:.0%}, "
              f"draw {p['draw']:.0%}, away {p['away']:.0%}; over 2.5 goals {p['over_2.5']:.0%}; both teams score {p['btts_yes']:.0%}; "
              f"most likely score {p['top_scores'][0]['score']}.\n\nFACT SHEET\n{facts}")
    try:
        return llm.ask_json(prompt, system=AI_SYSTEM, model=auditor.JUDGE_1, timeout=60)
    except Exception as exc:
        return {"verdict": "error", "summary": str(exc)[:200]}


# ── printing ───────────────────────────────────────────────────────────────── #
def show(r: dict) -> None:
    line = "=" * 70
    if "error" in r:
        print(f"\n{line}\n {r['input']}\n   !! {r['error']}\n{line}")
        return
    p = r["prediction"]
    pct = lambda x: f"{x * 100:4.1f}%"
    best = max(("home", "draw", "away"), key=lambda k: p[k])
    label = {"home": f"{r['home']} win", "draw": "Draw", "away": f"{r['away']} win"}[best]
    print(f"\n{line}\n {r['home']} (home)  vs  {r['away']} (away)    [{r['div']}]\n{line}")
    print(f" Expected goals : {r['xg_home']:.2f} - {r['xg_away']:.2f}   (total {r['xg_home'] + r['xg_away']:.2f})")
    print(f" Most likely    : {label} ({pct(p[best]).strip()})")
    print(f" Result         : Home {pct(p['home'])} (fair {fair(p['home'])}) | Draw {pct(p['draw'])} ({fair(p['draw'])}) | "
          f"Away {pct(p['away'])} ({fair(p['away'])})")
    print(f" Double chance  : 1X {pct(p['1X'])} ({fair(p['1X'])}) | X2 {pct(p['X2'])} ({fair(p['X2'])}) | 12 {pct(p['12'])} ({fair(p['12'])})")
    print(f" Goals          : Over 1.5 {pct(p['over_1.5'])} | Over 2.5 {pct(p['over_2.5'])} ({fair(p['over_2.5'])}) | Over 3.5 {pct(p['over_3.5'])}")
    print(f" Both to score  : Yes {pct(p['btts_yes'])} ({fair(p['btts_yes'])}) | No {pct(p['btts_no'])} ({fair(p['btts_no'])})")
    print(f" Clean sheet    : {r['home']} {pct(p['home_clean_sheet'])} | {r['away']} {pct(p['away_clean_sheet'])}")
    print(" Likely scores  : " + ", ".join(f"{s['score']} ({s['prob'] * 100:.1f}%)" for s in p["top_scores"]))
    print(" (fair odds = 1/probability: a bookmaker price ABOVE it is value if you trust the model)")
    for w in r.get("warnings", []):
        print(f" WARNING: {w}")
    ai = r.get("ai")
    if ai:
        print(f" AI view        : {str(ai.get('verdict', '')).upper()} - {ai.get('summary', '')}")
        for key, tag in (("case_against_model", "against"), ("case_for_model", "for    "), ("watch_out", "unknown")):
            for point in ai.get(key, []) or []:
                print(f"     {tag}: {point}")


def save(results: list) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, "personal_predictions.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"made_at": str(pd.Timestamp.now()), "results": results}, f, indent=2, default=str)
    done = [r for r in results if "prediction" in r]
    if done:
        log = os.path.join(OUTPUT_DIR, "personal_predictions_log.csv")
        new = not os.path.exists(log)
        with open(log, "a", encoding="utf-8", newline="") as f:
            if new:
                f.write("made_at,home,away,div,xg_home,xg_away,p_home,p_draw,p_away,p_over25,p_btts\n")
            for r in done:
                p = r["prediction"]
                f.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M},{r['home']},{r['away']},{r['div']},{r['xg_home']:.3f},{r['xg_away']:.3f},"
                        f"{p['home']:.4f},{p['draw']:.4f},{p['away']:.4f},{p['over_2.5']:.4f},{p['btts_yes']:.4f}\n")
    print(f"\nSaved: {path}")


# ── command line ───────────────────────────────────────────────────────────── #
def parse_pair(text: str):
    parts = re.split(r"\s+(?:vs\.?|v|-)\s+", text.strip(), flags=re.I)
    return (parts[0].strip(), parts[1].strip()) if len(parts) == 2 and all(parts) else None


def collect_pairs(args) -> list:
    pairs = []
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    pair = parse_pair(line)
                    pairs.append(pair) if pair else print(f"Skipping line (use 'Home vs Away'): {line.strip()}")
    texts = args.teams
    if len(texts) == 2 and not any(parse_pair(t) for t in texts):
        pairs.append((texts[0].strip(), texts[1].strip()))
    else:
        for t in texts:
            pair = parse_pair(t)
            pairs.append(pair) if pair else print(f"Skipping '{t}' (use 'Home vs Away', or give exactly two team names)")
    if not pairs and not texts and not args.file and sys.stdin.isatty():
        print("Enter matches (home team first). Leave the home team empty to run.")
        while True:
            h = input("  Home team: ").strip()
            if not h:
                break
            a = input("  Away team: ").strip()
            if a:
                pairs.append((h, a))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Odds-free ML prediction for any two teams.")
    ap.add_argument("teams", nargs="*", help='"Home" "Away"   or   "Home vs Away" ...')
    ap.add_argument("--file", help="text file, one 'Home vs Away' per line")
    ap.add_argument("--ai", action="store_true", help="also ask the AI to cross-examine each prediction")
    args = ap.parse_args()
    pairs = collect_pairs(args)
    if not pairs:
        sys.exit('No matches given. Example: python predict_match.py "PSV Eindhoven" "Ajax"')
    results = predict(pairs)
    for r in results:
        if args.ai and "prediction" in r:
            print(f"\nAsking the AI about {r['home']} vs {r['away']} ...", flush=True)
            facts = facts_for(r["home"], r["away"])
            r["ai"] = ai_view(r, facts) if facts else {"verdict": "not enough data", "summary": "the CSVs do not hold both teams"}
        show(r)
    save(results)


if __name__ == "__main__":
    main()
