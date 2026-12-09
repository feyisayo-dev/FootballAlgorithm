#!/usr/bin/env python
"""
grader.py — settles the single bets that bet.py left in the ledger, updates the bankroll,
and feeds tomorrow's pain-penalty memory.

  python grader.py pending                      # list open tickets
  python grader.py grade                        # fetch results online (DuckDuckGo + Groq), ask for the rest
  python grader.py grade --results results.csv  # manual results: columns home,away,hg,ag[,date][,status]  (status: void)
  python grader.py grade --no-web               # offline: only --results / prompts
  python grader.py grade --min-sources 1        # accept a single verified source (less safe)
  Needs the GROQ_API_KEY environment variable. Accepted results + their evidence go to grader_audit.json.
  python grader.py grade --no-prompt            # never wait for typed input (for process.py)
  python grader.py report                       # live ROI, hit rate, calibration of picks, max drawdown

Void / postponed matches refund the stake and are NOT counted in the 25-bet ROI memory.
Run from the same folder as bet.py (the version folder).
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from llm import available as llm_available, chat as llm_chat
from settings import DATA_DIR
from staking import Ledger, print_summary, _default_path


# ──────────────────────────────────────────────────────────────────────────── #
def evaluate_pick(pick: str, hg: int, ag: int):
    """True/False if the pick won, None if the pick type is unknown (ticket stays pending)."""
    p = str(pick).upper().replace(" ", "")
    if p in ("H", "HOME"):
        return hg > ag
    if p in ("A", "AWAY"):
        return ag > hg
    if p in ("D", "DRAW"):
        return hg == ag
    if p == "1X":
        return hg >= ag
    if p == "X2":
        return ag >= hg
    if p == "12":
        return hg != ag
    if p in ("OVER25", "O2.5"):
        return hg + ag > 2.5
    if p in ("UNDER25", "U2.5"):
        return hg + ag < 2.5
    return None


def _auto_results(pending):
    """Look finished scores up in the same CSVs the model trains on."""
    try:
        from parquet import load_all_csvs
        raw = load_all_csvs(DATA_DIR)
    except Exception as e:
        print(f"   (auto lookup unavailable: {e})")
        return {}
    raw = raw[raw["gh"].notna() & raw["ga"].notna()]
    found = {}
    for t in pending:
        if not t.get("home") or not t.get("away"):
            continue
        d = pd.Timestamp(t["match_date"])
        m = raw[(raw["HomeTeam"] == t["home"]) & (raw["AwayTeam"] == t["away"]) &
                (raw["date"] >= d - timedelta(days=1)) & (raw["date"] < d + timedelta(days=2))]
        if len(m):
            r = m.iloc[-1]
            found[t["id"]] = (int(r["gh"]), int(r["ga"]), "ok")
    return found



# ──────────────────────────────────────────────────────────────────────────── #
# WEB RESULT LOOKUP  (DuckDuckGo search + Groq extraction, with programmatic checks)
#
# The LLM is only an extractor. A result is accepted ONLY if
#   1. the evidence quote it returns appears verbatim in the search text,
#   2. that quote contains the score it claims,
#   3. for home/away/1X/X2 picks, the home team is named before the away team in the quote
#      (a swapped score would silently flip win/loss), and
#   4. two different searches agree (--min-sources, default 2).
# Anything else stays pending. Every accepted result is logged with its evidence to
# grader_audit.json so you can spot-check it.
# ──────────────────────────────────────────────────────────────────────────── #
AUDIT_PATH = "grader_audit.json"
_ORIENTATION_SENSITIVE = {"H", "HOME", "A", "AWAY", "1X", "X2"}
_POSTPONED_RE = re.compile(r"postpone|abandon|cancel|called off|suspended", re.I)


def _norm(text: str) -> str:
    text = text.lower().replace("–", "-").replace("—", "-").replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _tokens(name: str) -> set:
    return set(re.findall(r"[a-zà-ÿ]{4,}", name.lower()))


def orientation_ok(evidence: str, home: str, away: str):
    """True: home named before away. False: away first. None: cannot tell."""
    ht, at = _tokens(home), _tokens(away)
    ht, at = ht - at, at - ht                      # drop shared words such as "united", "city"
    ev = _norm(evidence)
    ih = [ev.find(t) for t in ht if ev.find(t) >= 0]
    ia = [ev.find(t) for t in at if ev.find(t) >= 0]
    if not ih or not ia:
        return None
    return min(ih) < min(ia)


def parse_llm_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def verify_extraction(ex: dict, blob: str, home: str, away: str):
    """Programmatic checks on one LLM extraction.
    Returns (status, h, a, evidence, reason, home_first) where home_first says the quote shows the
    score as home-away (needed to trust it for home/away/1X/X2 picks)."""
    if not isinstance(ex, dict):
        return None, None, None, "", "no JSON", False
    status = str(ex.get("status", "")).lower()
    evidence = str(ex.get("evidence") or "")
    if status not in ("final", "postponed"):
        return None, None, None, "", f"status={status or 'missing'}", False
    if not evidence or _norm(evidence) not in _norm(blob):
        return None, None, None, "", "evidence quote not found verbatim in search text", False
    if status == "postponed":
        if _POSTPONED_RE.search(evidence):
            return "void", 0, 0, evidence, "ok", True
        return None, None, None, "", "postponed claim without postponement wording in evidence", False
    try:
        h, a = int(ex["home_goals"]), int(ex["away_goals"])
    except (KeyError, TypeError, ValueError):
        return None, None, None, "", "goals missing", False
    ev = _norm(evidence)
    home_first = bool(re.search(rf"(?<!\d){h}\s*[-:]\s*{a}(?!\d)", ev))
    away_first = bool(re.search(rf"(?<!\d){a}\s*[-:]\s*{h}(?!\d)", ev))
    if not (home_first or away_first):
        return None, None, None, "", f"score {h}-{a} not present in evidence", False
    return "final", h, a, evidence, "ok", home_first


def _queries(home, away, date):
    d = pd.Timestamp(date)
    pretty = d.strftime("%d %B %Y")
    return [f"{home} vs {away} final score {pretty}",
            f"{home} {away} result full time {d.strftime('%Y-%m-%d')}"]


def _prompt(home, away, date, blob):
    return (
        "You extract a football match result from search text.\n"
        f"Fixture: {home} (HOME) vs {away} (AWAY), scheduled {pd.Timestamp(date).strftime('%d %B %Y')}.\n"
        "Use ONLY the text below. If it does not clearly state the FINAL score of exactly this fixture "
        "(not a live score, not a different season, not another competition), answer unknown.\n"
        'Return ONLY JSON: {"status": "final" | "postponed" | "not_finished" | "unknown", '
        '"home_goals": <int or null>, "away_goals": <int or null>, '
        '"evidence": "<an exact substring copied from the text that contains the score>"}\n'
        f"home_goals = goals scored by {home}. After 90 minutes plus stoppage only, ignore extra time/penalties.\n\n"
        f"TEXT:\n{blob[:3500]}"
    )


def lookup_result(home, away, date, search_fn, llm_fn, pick, min_sources=2):
    """Returns (status, h, a, notes) or None. status in {'final','void'}. search_fn(query)->str, llm_fn(prompt)->str."""
    notes, accepted = [], []
    for q in _queries(home, away, date):
        try:
            blob = search_fn(q)
            raw = llm_fn(_prompt(home, away, date, blob))
        except Exception as e:
            notes.append({"query": q, "error": str(e)[:200]})
            continue
        status, h, a, evidence, reason, home_first = verify_extraction(parse_llm_json(raw), blob, home, away)
        if status == "final" and h != a and pick.upper().replace(" ", "") in _ORIENTATION_SENSITIVE:
            ori = orientation_ok(evidence, home, away)
            if not home_first:
                status, reason = None, "quote shows the score away-first; cannot trust orientation"
            elif ori is not True:
                status, reason = None, ("score orientation could not be confirmed" if ori is None
                                        else "teams appear in away-first order")
        notes.append({"query": q, "status": status, "score": f"{h}-{a}" if status == "final" else None,
                      "reason": reason, "evidence": evidence[:300]})
        if status:
            accepted.append((status, h, a))
    if len(accepted) >= min_sources and len(set(accepted)) == 1:
        return accepted[0][0], accepted[0][1], accepted[0][2], notes
    return None, None, None, notes          # no verified agreement -> stays pending


def _make_web_tools():
    if not llm_available():
        print("   (web lookup disabled: GROQ_API_KEY is not set - add it to .env or your environment)")
        return None
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
    except Exception as e:
        print(f"   (web lookup unavailable: {e})")
        return None
    search = DuckDuckGoSearchRun()

    def llm_fn(prompt):
        return llm_chat([{"role": "user", "content": prompt}], temperature=0.0)

    def search_fn(q):
        time.sleep(1.0)                      # be gentle with DuckDuckGo
        return search.run(q)
    return search_fn, llm_fn


def _web_results(pending, min_sources):
    tools = _make_web_tools()
    if not tools:
        return {}
    search_fn, llm_fn = tools
    found, audit, cache = {}, [], {}
    for t in pending:
        if not t.get("home") or not t.get("away"):
            continue
        key = (t["home"], t["away"], t["match_date"], t["pick"])
        if key not in cache:
            cache[key] = lookup_result(t["home"], t["away"], t["match_date"], search_fn, llm_fn,
                                       t["pick"], min_sources)
        status, h, a, notes = cache[key]
        audit.append({"checked_at": datetime.now().isoformat(timespec="seconds"), "ticket": t["id"],
                      "match": t["match"], "pick": t["pick"], "accepted": status, "score": f"{h}-{a}" if h is not None else None,
                      "attempts": notes})
        if status == "final":
            found[t["id"]] = (h, a, "ok")
        elif status == "void":
            found[t["id"]] = (0, 0, "void")
    if audit:
        p = Path(AUDIT_PATH)
        old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        p.write_text(json.dumps(old + audit, indent=2), encoding="utf-8")
    return found


def _csv_results(path, pending):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    need = {"home", "away"}
    if not need <= set(df.columns):
        raise SystemExit("results CSV needs columns: home,away,hg,ag[,date][,status]")
    found = {}
    for t in pending:
        m = df[(df["home"] == t.get("home")) & (df["away"] == t.get("away"))]
        if "date" in df.columns and len(m) > 1:
            m = m[pd.to_datetime(m["date"]).dt.strftime("%Y-%m-%d") == str(t["match_date"])[:10]]
        if not len(m):
            continue
        r = m.iloc[-1]
        status = str(r.get("status", "")).strip().lower()
        if status in ("void", "postponed", "abandoned", "cancelled"):
            found[t["id"]] = (0, 0, "void")
        elif pd.notna(r.get("hg")) and pd.notna(r.get("ag")):
            found[t["id"]] = (int(r["hg"]), int(r["ag"]), "ok")
    return found


def _ask(t):
    """Interactive fallback. Returns (hg, ag, status) or None to leave it pending."""
    while True:
        ans = input(f"   {t['match']} [{t['pick']} @ {t['odds']:.2f}, stake {t['stake']:,.0f}]  "
                    f"score (e.g. 2-1), v=void, Enter=leave pending: ").strip().lower()
        if ans == "":
            return None
        if ans == "v":
            return (0, 0, "void")
        try:
            h, a = ans.replace(":", "-").split("-")
            return (int(h), int(a), "ok")
        except ValueError:
            print("   not understood, try again")


# ──────────────────────────────────────────────────────────────────────────── #
def cmd_pending(led):
    if not led.state["pending"]:
        print("no pending tickets")
    for t in led.state["pending"]:
        print(f"  {t['match_date']}  [{t['tier']}] {t['match']:<42} {t['pick']:<8} @ {t['odds']:<5.2f} stake {t['stake']:>9,.2f}")
    print_summary(led)


def cmd_grade(led, args):
    today = datetime.now().date()
    cutoff = today if args.include_today else today - timedelta(days=1)
    pending = [t for t in led.state["pending"] if pd.Timestamp(t["match_date"]).date() <= cutoff]
    if not pending:
        print("nothing to grade (no pending tickets from finished match days)")
        print_summary(led)
        return
    print(f"{len(pending)} ticket(s) to grade")
    results, sources = {}, {}
    if args.results:
        manual = _csv_results(args.results, pending)
        results.update(manual)
        sources.update({k: "manual-csv" for k in manual})
    if not args.no_web:
        todo = [t for t in pending if t["id"] not in results]
        web = _web_results(todo, args.min_sources)
        results.update(web)
        sources.update({k: "web" for k in web})
        print(f"   web lookup verified {len(web)} of {len(todo)} result(s) (evidence in {AUDIT_PATH})")
    if args.auto_csv:
        auto = _auto_results([t for t in pending if t["id"] not in results])
        results.update(auto)
        sources.update({k: "csv-lookup" for k in auto})
        print(f"   CSV lookup found {len(auto)} result(s)")
    for t in pending:
        if t["id"] not in results and sys.stdin.isatty() and not args.no_prompt:
            r = _ask(t)
            if r:
                results[t["id"]] = r
                sources[t["id"]] = "typed"

    day_pnl, graded = {}, 0
    for t in pending:
        r = results.get(t["id"])
        if r is None:
            age = (today - pd.Timestamp(t["match_date"]).date()).days
            note = f"  ⚠️ {age} days old - grade it manually with --results" if age >= 7 else ""
            print(f"   ⏳ still pending: {t['match']}{note}")
            continue
        hg, ag, status = r
        src = sources.get(t["id"])
        if status == "void":
            rec = led.settle(t["id"], "void", "void", source=src)
        else:
            won = evaluate_pick(t["pick"], hg, ag)
            if won is None:
                print(f"   ⚠️  unknown pick type {t['pick']!r} for {t['match']} - left pending")
                continue
            rec = led.settle(t["id"], "win" if won else "loss", f"{hg}-{ag}", source=src)
        graded += 1
        day_pnl[t["tier"]] = day_pnl.get(t["tier"], 0.0) + rec["pnl"]
        icon = {"win": "✅", "loss": "❌", "void": "↩️ "}[rec["outcome"]]
        print(f"   {icon} {t['match']:<40} {t['pick']:<8} {rec['score']:<5} pnl {rec['pnl']:>+10,.2f}")
    if graded:
        led.save()
        print("\nPnL by tier: " + ", ".join(f"{k} {v:+,.2f}" for k, v in day_pnl.items()))
    print_summary(led)
    for s in led.summary():
        if s["mode"] == "PAIN":
            print(f"   🥶 [{s['tier']}] PAIN mode: tomorrow's Kelly is halved and the minimum edge is raised.")
        elif s["mode"] == "HOT":
            print(f"   🔥 [{s['tier']}] HOT mode: stakes x1.25 (see ALLOW_BOOST in staking.py).")


def cmd_report(led):
    log = pd.DataFrame(led.state["settled_log"])
    if log.empty:
        print("no settled bets yet")
        return
    log = log[log["outcome"] != "void"]
    print_summary(led)
    for tier, g in log.groupby("tier"):
        staked, pnl = g["stake"].sum(), g["pnl"].sum()
        won = (g["outcome"] == "win").astype(int)
        bank = led.state["banks"][tier]
        curve = np.concatenate([[bank["start"]], g["bank_after"].to_numpy()])
        peak = np.maximum.accumulate(curve)
        max_dd = float(((peak - curve) / peak).max())
        print(f"[{tier}] bets={len(g)}  staked={staked:,.0f}  pnl={pnl:+,.0f}  ROI={pnl/staked:+.1%}  "
              f"hit={won.mean():.1%} (model said {g['prob'].mean():.1%})  "
              f"brier={np.mean((g['prob'] - won) ** 2):.4f}  max_drawdown={max_dd:.1%}")
        if len(g) < 100:
            print(f"      only {len(g)} bets: ROI and hit-rate gaps are mostly noise until you have a few hundred.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pending", "grade", "report"])
    ap.add_argument("--results")
    ap.add_argument("--no-web", action="store_true", help="skip the online lookup")
    ap.add_argument("--min-sources", type=int, default=2, help="searches that must agree (1 = less safe)")
    ap.add_argument("--include-today", action="store_true", help="also try matches dated today")
    ap.add_argument("--auto-csv", action="store_true", help="also look in leagues_data CSVs (usually has no live results)")
    ap.add_argument("--no-prompt", action="store_true", help="never ask for scores (use inside process.py)")
    ap.add_argument("--path", default=None)
    args = ap.parse_args(argv)
    try:
        led = Ledger.load(args.path or _default_path())
    except FileNotFoundError as e:
        sys.exit(f"\n⛔ {e}")
    {"pending": lambda: cmd_pending(led), "grade": lambda: cmd_grade(led, args),
     "report": lambda: cmd_report(led)}[args.cmd]()


if __name__ == "__main__":
    main()
