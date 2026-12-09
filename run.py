#!/usr/bin/env python
"""
run.py — one launcher for every version folder (v1, v2, v3, ...) of the betting bot.

Put this file in your sporty/ folder, next to the version folders:

    sporty/
      run.py          <- this file
      book_games.py   <- root-level auto-booker (runs after `all` / `process` / `bet`)
      v1/  v2/  v3/   <- each version keeps its OWN code, models, ledger and audit files
      soccer_data/    <- shared (the code reads it as ../soccer_data)

Every command runs the version's script with that version's folder as the working directory,
so relative paths (./leagues_data, ../soccer_data, ./frontend_data ...) behave exactly as if
you had cd'd into the folder yourself.

USAGE
  python run.py                          interactive menu
  python run.py list                     versions found + what each one can do
  python run.py data                     refresh the SHARED data (leagues + SportyBet), only if stale
  python run.py data --status            show the shared files, their slate and when it expires
  python run.py data --force             re-scrape now, even if the file is fresh
  python run.py data --max-age 30        reuse a scrape at most 30 minutes old (default 120)
  python run.py v3 process               full daily pipeline (process.py)
  python run.py all                      process.py for EVERY version, then book_games.py at the end
  python run.py all --no-book            process.py for EVERY version, skipping book_games.py
  python run.py v1,v3                    process.py for just the versions you list, then book_games.py
  python run.py all process --stop-on-error     stop at the first failing version (default: keep going)
  python run.py book                     run root-level book_games.py standalone
  python run.py v3 pipeline status       the staged evaluation pipeline (run_pipeline.py ...)
  python run.py v3 pipeline run --all
  python run.py v3 bet                   just bet.py (features, picks, stakes)
  python run.py v3 grade                 settle yesterday's bets from web results (v3 only)
  python run.py v3 grade --results r.csv
  python run.py v3 pending | report      open tickets / live performance (v3 only)
  python run.py v3 staking init --bankroll 100000 --min-bet 100     one-time ledger setup
  python run.py v3 staking show
  python run.py v2 run some_script.py [args]   run any script in that folder
  python run.py sync v2 v3 [--dry-run] [--yes]  copy what v3 is missing from v2 (never overwrites)
  python run.py history                  last runs (also stored in run_history.jsonl)
"""
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOK_SCRIPT = "book_games.py"
HISTORY = ROOT / "run_history.jsonl"
SKIP = {"__pycache__", ".git", ".venv", "venv", ".idea", ".vscode"}
# These live in shared/ now: one copy for every version, so sync must not duplicate them.
SHARED_ARTEFACTS = {"leagues_data", "live_sportybet_odds.csv", "live_sportybet_odds.meta.json",
                    "old_data", ".last_refresh"}

# One shared data layer for every version (see shared/sporty_data.py).
SHARED = ROOT / "shared"
if SHARED.is_dir() and str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))
try:
    import sporty_data as S
except Exception:                      # shared layer not installed yet - versions use their own folders
    S = None

# command -> (script, fixed leading args)
COMMANDS = {
    "process": ("process.py", []),
    "pipeline": ("run_pipeline.py", []),
    "bet": ("bet.py", []),
    "grade": ("grader.py", ["grade"]),
    "pending": ("grader.py", ["pending"]),
    "report": ("grader.py", ["report"]),
    "staking": ("staking.py", []),
}
CAPABILITY_FILES = ["process.py", "run_pipeline.py", "bet.py", "grader.py", "staking.py"]


# ──────────────────────────────────────────────────────────────────────────── #
def versions():
    found = [p for p in ROOT.iterdir() if p.is_dir() and re.fullmatch(r"v\d+", p.name)]
    return sorted(found, key=lambda p: int(p.name[1:]))


def version_dir(name: str) -> Path:
    d = ROOT / name
    if not d.is_dir():
        have = ", ".join(v.name for v in versions()) or "none"
        sys.exit(f"⛔ no folder '{name}' next to run.py (versions found: {have})")
    return d


def log_run(version, script, args, code, seconds):
    rec = {"time": datetime.now().isoformat(timespec="seconds"), "version": version, "script": script,
           "args": args, "exit": code, "seconds": round(seconds, 1)}
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def run_in(version: str, script: str, args: list, skip_missing: bool = False):
    d = version_dir(version)
    path = d / script
    if not path.exists() and skip_missing:
        print(f"\n⏭  [{version}] has no {script} - skipped")
        return None
    if not path.exists():
        sys.exit(f"⛔ {version} has no {script}. "
                 f"{'That feature only exists in v3.' if script in ('grader.py', 'staking.py') else ''}\n"
                 f"   (run `python run.py list` to see what each version contains)")
    print(f"\n▶ [{version}] {script} {' '.join(args)}\n  cwd = {d}\n")
    t0 = time.time()
    try:
        code = subprocess.run([sys.executable, str(path), *args], cwd=str(d)).returncode
    except KeyboardInterrupt:
        code = 130
    log_run(version, script, args, code, time.time() - t0)
    return code


def run_root(script: str = BOOK_SCRIPT, args: list | None = None, skip_missing: bool = False):
    """Run a root-level script (e.g. book_games.py) next to run.py with cwd = ROOT."""
    args = args or []
    path = ROOT / script
    if not path.exists():
        if skip_missing:
            print(f"\n⏭  [root] {script} not found in {ROOT} - skipped")
            return None
        sys.exit(f"⛔ {script} not found next to run.py ({path})")
    print(f"\n▶ [root] {script} {' '.join(args)}\n  cwd = {ROOT}\n")
    t0 = time.time()
    try:
        code = subprocess.run([sys.executable, str(path), *args], cwd=str(ROOT)).returncode
    except KeyboardInterrupt:
        code = 130
    log_run("root", script, args, code, time.time() - t0)
    return code


# ──────────────────────────────────────────────────────────────────────────── #
def cmd_list():
    vs = versions()
    if not vs:
        print("no v1/v2/v3 folders next to run.py")
        return
    print(f"\n{'version':<9}" + "".join(f"{c.replace('.py',''):<14}" for c in CAPABILITY_FILES) + "ledger")
    for v in vs:
        row = "".join(f"{('yes' if (v / c).exists() else '-'):<14}" for c in CAPABILITY_FILES)
        led = "yes" if (v / "frontend_data" / "live_bankroll_state.json").exists() else "-"
        print(f"{v.name:<9}{row}{led}")
    book_status = "yes" if (ROOT / BOOK_SCRIPT).exists() else "missing"
    print(f"\nroot auto-booker ({BOOK_SCRIPT}): {book_status}")
    print("(grader / staking / ledger = the v3 bankroll + audit system)\n")


def cmd_history(n=15):
    if not HISTORY.exists():
        print("no runs recorded yet")
        return
    for line in HISTORY.read_text(encoding="utf-8").splitlines()[-n:]:
        r = json.loads(line)
        ok = "✅" if r["exit"] == 0 else f"❌({r['exit']})"
        print(f"{r['time']}  {ok}  [{r['version']}] {r['script']} {' '.join(r['args'])}  ({r['seconds']}s)")


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def cmd_sync(src: str, dst: str, dry: bool, yes: bool):
    """Copy every top-level item that exists in SRC but not in DST. Never overwrites or deletes."""
    s, d = version_dir(src), version_dir(dst)
    todo = [p for p in sorted(s.iterdir())
            if p.name not in SKIP and p.name not in SHARED_ARTEFACTS and not (d / p.name).exists()]
    kept = [p.name for p in sorted(s.iterdir()) if p.name not in SKIP and (d / p.name).exists()]
    shared_here = sorted(n for n in SHARED_ARTEFACTS if (s / n).exists())
    if shared_here:
        print(f"shared by every version now (not copied): {', '.join(shared_here)}")
    if kept:
        print(f"already in {dst} (left untouched): {', '.join(kept)}")
    if not todo:
        print("nothing to copy")
        return
    total = 0
    print(f"\nwould copy from {src} to {dst}:")
    for p in todo:
        sz = _size(p)
        total += sz
        print(f"  {p.name + ('/' if p.is_dir() else ''):<34}{sz / 1e6:>10.1f} MB")
    print(f"  {'TOTAL':<34}{total / 1e6:>10.1f} MB")
    if dry:
        print("\n(dry run - nothing copied)")
        return
    if not yes and input("\ncopy these now? [y/N] ").strip().lower() != "y":
        print("cancelled")
        return
    for p in todo:
        if p.is_dir():
            shutil.copytree(p, d / p.name, ignore=shutil.ignore_patterns(*SKIP))
        else:
            shutil.copy2(p, d / p.name)             # copy2 keeps timestamps (the pipeline's DONE/STALE logic uses them)
    print(f"✓ copied {len(todo)} item(s) into {dst}. Timestamps preserved, so `python run.py {dst} pipeline status` "
          f"will still show finished stages as DONE.")


def _version_with(script: str):
    """The newest version folder that contains `script` (used to run a shared step once)."""
    for v in reversed(versions()):
        if (v / script).exists():
            return v.name
    return None


def ensure_shared_data(force: bool = False, max_age=None, quiet: bool = False):
    """Refresh shared/leagues_data and the shared SportyBet scrape, at most once per slate.

    Every version then reads the same files, so `python run.py all` scrapes once instead of
    once per version. The scrape is reused while it belongs to the current SportyBet slate
    (published at 01:00 UTC+1) and is younger than max_age minutes.
    """
    if S is None:
        print("⚠️  shared/sporty_data.py not found - each version will use its own data folder")
        return
    max_age = S.DEFAULT_MAX_AGE_MIN if max_age is None else int(max_age)

    lg = S.leagues_status()
    if force or not lg["fresh"]:
        v = _version_with("league_data.py")
        if v:
            print(f"\n🗂  shared leagues_data: {lg['reason']}")
            run_in(v, "league_data.py", [], skip_missing=True)

    od = S.odds_status(max_age_min=max_age)
    if force or not od["fresh"]:
        v = _version_with("live_Scraper.py")
        if v:
            print(f"\n🎲 shared SportyBet scrape: {od['reason']}")
            run_in(v, "live_Scraper.py", ["--max-age", str(max_age)], skip_missing=True)

    if not quiet:
        print("\n" + S.describe(max_age_min=max_age))


def cmd_data(args: list):
    """python run.py data [--status] [--force] [--max-age MIN]

    Without flags it refreshes only what is stale, then prints the state of both artefacts.
    """
    if S is None:
        sys.exit("⛔ shared/sporty_data.py is missing - cannot manage the shared data layer")
    force = "--force" in args
    status_only = "--status" in args
    max_age = S.DEFAULT_MAX_AGE_MIN
    if "--max-age" in args:
        max_age = int(args[args.index("--max-age") + 1])

    lg = S.leagues_status()
    print("SHARED DATA - one copy for every version")
    print("=" * 52)
    print(f"path     : {ROOT / 'shared'}")
    print(f"leagues  : {lg['csv_files']:,} CSVs, {lg['reason']} -> {'FRESH' if lg['fresh'] else 'STALE'}")
    print(S.describe(max_age_min=max_age))

    if status_only:
        return
    ensure_shared_data(force=force, max_age=max_age, quiet=True)
    lg = S.leagues_status()
    print("\nafter:")
    print(f"  leagues  : {'FRESH' if lg['fresh'] else 'STALE'} - {lg['reason']}")
    print("  " + S.describe(max_age_min=max_age).replace("\n", "\n  "))


def cmd_multi(targets: list, cmd: str, args: list, stop_on_error: bool, auto_book: bool = True):
    """Run the same command for several versions, one after another, then run book_games.py."""
    if cmd == "run":
        if not args:
            sys.exit("usage: python run.py all run <script.py> [args]")
        script, lead, extra = args[0], [], args[1:]
    elif cmd in COMMANDS:
        script, lead = COMMANDS[cmd]
        extra = args
    else:
        sys.exit(f"unknown action '{cmd}'. Options: {', '.join(COMMANDS)}, run")
    for t in targets:
        version_dir(t)                                    # fail early on a typo
    if cmd in ("process", "bet"):
        ensure_shared_data(quiet=True)                     # one scrape serves every version
    results = []
    aborted = False
    for t in targets:
        t0 = time.time()
        code = run_in(t, script, lead + extra, skip_missing=True)
        results.append((t, code, time.time() - t0))
        if code not in (None, 0) and stop_on_error:
            print(f"\n⛔ [{t}] failed - stopping (--stop-on-error)")
            aborted = True
            break

    print("\n" + "=" * 52 + f"\nSUMMARY  ({script} {' '.join(lead + extra)})\n" + "=" * 52)
    for t, code, secs in results:
        status = "⏭  skipped (no such script)" if code is None else ("✅ ok" if code == 0 else f"❌ failed (exit {code})")
        print(f"  {t:<6} {status:<32} {secs / 60:5.1f} min")
    skipped = [t for t in targets if t not in [x[0] for x in results]]
    if skipped:
        print(f"  not run: {', '.join(skipped)}")

    book_code = 0
    if auto_book and not aborted and cmd in ("process", "bet"):
        print("\n" + "=" * 52 + f"\nFINAL STEP: {BOOK_SCRIPT}\n" + "=" * 52)
        res = run_root(BOOK_SCRIPT, skip_missing=True)
        book_code = 0 if res in (None, 0) else res

    any_failed = any(c not in (None, 0) for _, c, _ in results) or (book_code != 0)
    sys.exit(1 if any_failed else 0)


def interactive():
    vs = versions()
    if not vs:
        sys.exit("no v1/v2/v3 folders next to run.py")
    cmd_list()
    names = [v.name for v in vs]
    v = input(f"version [{'/'.join(names)}] (default {names[-1]}): ").strip() or names[-1]
    menu = [
        ("Full daily pipeline (process.py)", "process", []),
        ("Refresh SHARED data (leagues + SportyBet)", "DATA", []),
        ("process.py for ALL versions + book_games.py", "ALL", []),
        ("Book BAM games now (book_games.py)", "BOOK", []),
        ("Settle yesterday's bets (grade)", "grade", []),
        ("Pending tickets", "pending", []),
        ("Live performance report", "report", []),
        ("Pipeline status (evaluation stages)", "pipeline", ["status"]),
        ("Pipeline: run all remaining stages", "pipeline", ["run", "--all"]),
        ("Ledger summary", "staking", ["show"]),
        ("bet.py only", "bet", []),
        ("Run history", "history", []),
    ]
    for i, (label, *_rest) in enumerate(menu, 1):
        print(f"  {i}. {label}")
    pick = input("choose: ").strip()
    if not pick.isdigit() or not 1 <= int(pick) <= len(menu):
        sys.exit("cancelled")
    _, cmd, extra = menu[int(pick) - 1]
    if cmd == "history":
        return cmd_history()
    if cmd == "DATA":
        return cmd_data([])
    if cmd == "BOOK":
        sys.exit(run_root(BOOK_SCRIPT))
    if cmd == "ALL":
        return cmd_multi(names, "process", [], False, auto_book=True)
    script, lead = COMMANDS[cmd]
    sys.exit(run_in(v, script, lead + extra))


def main(argv):
    if not argv:
        return interactive()
    head, rest = argv[0], argv[1:]
    if head in ("-h", "--help", "help"):
        return print(__doc__)
    if head == "list":
        return cmd_list()
    if head == "history":
        return cmd_history()
    if head in ("data", "fetch"):
        return cmd_data(rest)
    if head == "book":
        sys.exit(run_root(BOOK_SCRIPT, rest))
    if head == "sync":
        if len(rest) < 2:
            sys.exit("usage: python run.py sync SRC DST [--dry-run] [--yes]")
        return cmd_sync(rest[0], rest[1], "--dry-run" in rest, "--yes" in rest)
    if head == "all" or re.fullmatch(r"v\d+(,v\d+)+", head):
        targets = [v.name for v in versions()] if head == "all" else head.split(",")
        if not targets:
            sys.exit("no v1/v2/v3 folders next to run.py")
        stop = "--stop-on-error" in rest
        no_book = "--no-book" in rest
        rest = [x for x in rest if x not in ("--stop-on-error", "--no-book")]
        return cmd_multi(targets, rest[0] if rest else "process", rest[1:], stop, auto_book=not no_book)
    if not re.fullmatch(r"v\d+", head):
        sys.exit(f"unknown command '{head}'. Try: python run.py --help")
    if not rest:
        sys.exit(f"usage: python run.py {head} <process|pipeline|bet|grade|pending|report|staking|run> [args]")
    cmd, args = rest[0], rest[1:]
    if cmd == "run":
        if not args:
            sys.exit("usage: python run.py vN run <script.py> [args]")
        sys.exit(run_in(head, args[0], args[1:]))
    if cmd not in COMMANDS:
        sys.exit(f"unknown action '{cmd}'. Options: {', '.join(COMMANDS)}, run")
    script, lead = COMMANDS[cmd]
    sys.exit(run_in(head, script, lead + args))


if __name__ == "__main__":
    main(sys.argv[1:])