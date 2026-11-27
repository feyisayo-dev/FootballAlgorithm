"""
daily.py - run the betting pipeline once a day, whenever the laptop is on and the internet works.

Start it once (install_startup.bat does that for you) and forget it. It loops forever:

  * before RUN_AT it sleeps;
  * after RUN_AT, if today's run has not succeeded yet, it checks the internet;
  * if there is no internet it waits and tries again;
  * when the pipeline succeeds it records the date and sleeps until tomorrow.

So a laptop that was off at 09:00, or online only from 14:00, still gets exactly one run
that day. A second copy of the script refuses to start (it takes a local port as a lock).

    python daily.py                     watch forever (the normal mode)
    python daily.py --check             show the state and the plan, then exit
    python daily.py --once              one attempt only (useful from Task Scheduler)
    python daily.py --dry-run           print what it WOULD run, run nothing

    --version v4        which version(s): v4 (default), v3, all, v1,v3
    --at 09:00          earliest local time to run (default 09:00; SportyBet time = UTC+1)
    --until 23:00       give up for the day after this time (default 23:00)
    --interval 20       minutes between retries while the internet or the pipeline fails
    --max-attempts 4    how many times to try per day before giving up
    --log-dir logs      where daily_YYYY-MM-DD.log and run_state.json live
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK_PORT = 47811                      # binding this port is the "only one instance" lock
PROBE_HOSTS = [("1.1.1.1", 53), ("8.8.8.8", 53), ("9.9.9.9", 53)]
CHECK_HOSTS = ["www.football-data.co.uk", "www.sportybet.com"]


# ──────────────────────────────────────────────────────────────────────────── #
# logging and state
# ──────────────────────────────────────────────────────────────────────────── #
class Log:
    def __init__(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / f"daily_{datetime.now():%Y-%m-%d}.log"
        self.state_path = log_dir / "run_state.json"

    def __call__(self, msg: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def state(self) -> dict:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def save(self, state: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────── #
# environment checks
# ──────────────────────────────────────────────────────────────────────────── #
def internet_ok(timeout: float = 5.0) -> tuple[bool, str]:
    """A TCP probe is enough to know the cable/Wi-Fi is up; DNS proves the resolver works too."""
    for host, port in PROBE_HOSTS:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                break
        except OSError:
            continue
    else:
        return False, "no TCP route (1.1.1.1 / 8.8.8.8 / 9.9.9.9 all refused)"
    for host in CHECK_HOSTS:
        try:
            socket.getaddrinfo(host, 443)
            return True, f"online (DNS ok, {host})"
        except OSError:
            continue
    return False, "TCP is up but DNS fails"


def single_instance() -> bool:
    """Bind a fixed localhost port; if it is taken, another copy of the watcher is running."""
    global _LOCK_SOCKET
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", LOCK_PORT))
        sock.listen(1)
        _LOCK_SOCKET = sock
        return True
    except OSError:
        sock.close()
        return False


_LOCK_SOCKET = None


# ──────────────────────────────────────────────────────────────────────────── #
# the run itself
# ──────────────────────────────────────────────────────────────────────────── #
def run_step(log: Log, args: list, dry_run: bool) -> int:
    cmd = [sys.executable, str(ROOT / "run.py")] + args
    log("    $ " + " ".join(cmd[1:]))
    if dry_run:
        return 0
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT))
        return proc.returncode
    except OSError as exc:
        log(f"    could not start: {exc}")
        return 127


def do_run(log: Log, version: str, dry_run: bool, at: str) -> tuple[bool, str]:
    """One full attempt: refresh shared data, then process the chosen version(s)."""
    log(f"starting the daily run (version={version}, at={at})")
    code = run_step(log, ["data"], dry_run)
    if code != 0:
        return False, f"shared data refresh failed (exit {code})"
    log("shared data ok")

    targets = ["all", "process"] if version == "all" else [version, "process"]
    code = run_step(log, targets, dry_run)
    if code != 0:
        return False, f"pipeline failed (exit {code})"
    return True, "ok"


# ──────────────────────────────────────────────────────────────────────────── #
# scheduling helpers
# ──────────────────────────────────────────────────────────────────────────── #
def parse_hm(text: str) -> tuple[int, int]:
    hh, _, mm = text.partition(":")
    return int(hh), int(mm or 0)


def at_today(hm: str) -> datetime:
    hh, mm = parse_hm(hm)
    return datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)


def sleep_until(target: datetime, log: Log, cap_s: int = 300) -> None:
    """Sleep in short chunks so a lid-close/wake or a clock change is noticed quickly."""
    while True:
        left = (target - datetime.now()).total_seconds()
        if left <= 0:
            return
        chunk = min(left, cap_s)
        time.sleep(chunk)
        if left > cap_s + 1:
            log(f"    waiting {left / 60:.0f} min until {target:%H:%M}")


def plan_text(state: dict) -> str:
    today = datetime.now().date().isoformat()
    done = state.get("last_success_date") == today
    return (f"today={today}  last_success={state.get('last_success_date') or '-'}  "
            f"attempts_today={state.get('attempts_today', 0)}  "
            f"done_today={'yes' if done else 'no'}")


# ──────────────────────────────────────────────────────────────────────────── #
# startup-folder install (the launcher must carry the ABSOLUTE repo path: a copied
# batch file would resolve %~dp0 to the Startup folder and never find daily.py)
# ──────────────────────────────────────────────────────────────────────────── #
def startup_dir() -> Path:
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming"))
    return appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def launcher_text(version: str, at: str, interval: int) -> str:
    return (
        "@echo off\r\n"
        "rem Generated by `python daily.py --install`. Starts the sports-bot watcher hidden.\r\n"
        "rem Delete this file (or run `python daily.py --uninstall`) to stop it starting.\r\n"
        f'cd /d "{ROOT}"\r\n'
        'set "PY=pythonw.exe"\r\n'
        "where pythonw.exe >nul 2>nul || set \"PY=python.exe\"\r\n"
        f'start "sporty-daily" /min %PY% "{ROOT / "daily.py"}" '
        f"--version {version} --at {at} --interval {interval}\r\n"
    )


def install_startup(version: str, at: str, interval: int) -> int:
    target = startup_dir() / "sporty_daily.cmd"
    try:
        startup_dir().mkdir(parents=True, exist_ok=True)
        target.write_text(launcher_text(version, at, interval), encoding="utf-8", newline="")
    except OSError as exc:
        print(f"[X] could not write {target}: {exc}")
        return 1
    print(f"[OK] installed: {target}")
    print(f"   it runs: {ROOT / 'daily.py'} --version {version} --at {at} --interval {interval}")
    print("   and starts at every logon, hidden. Logs: " + str(ROOT / "logs"))
    print("\n   test it now with:   python daily.py --check")
    print("   remove it with:     python daily.py --uninstall")
    return 0


def uninstall_startup() -> int:
    target = startup_dir() / "sporty_daily.cmd"
    if target.exists():
        try:
            target.unlink()
            print(f"[OK] removed {target}")
        except OSError as exc:
            print(f"[X] could not remove {target}: {exc}")
            return 1
    else:
        print(f"nothing installed at {target}")
    print("If a watcher is still running, close pythonw.exe from Task Manager.")
    return 0


# ──────────────────────────────────────────────────────────────────────────── #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the pipeline once a day when the internet is up.")
    ap.add_argument("--version", default="all", help="v4 | v3 | all | v1,v3   (default v4)")
    ap.add_argument("--at", default="09:00", help="earliest local time (default 09:00)")
    ap.add_argument("--until", default="23:00", help="stop trying for the day after this time")
    ap.add_argument("--interval", type=int, default=20, help="retry interval in minutes")
    ap.add_argument("--max-attempts", type=int, default=4, help="attempts per day before giving up")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--once", action="store_true", help="one attempt, then exit")
    ap.add_argument("--check", action="store_true", help="print state and plan, run nothing")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--install", action="store_true", help="start this watcher at every logon (Startup folder)")
    ap.add_argument("--uninstall", action="store_true", help="remove the logon entry again")
    args = ap.parse_args(argv)

    if args.install:
        return install_startup(args.version, args.at, args.interval)
    if args.uninstall:
        return uninstall_startup()

    log = Log(ROOT / args.log_dir)
    state = log.state()
    today = datetime.now().date().isoformat()
    if state.get("date") != today:                       # new day: reset the counters
        state.update(date=today, attempts_today=0, last_error=None)
        log.save(state)

    if args.check:
        ok, why = internet_ok()
        print(f"state      : {plan_text(state)}")
        print(f"internet   : {'yes' if ok else 'NO'} - {why}")
        plan = [f"python run.py data",
                f"python run.py {'all' if args.version == 'all' else args.version} process"]
        print("would run  : " + " ; ".join(plan))
        print(f"window     : {args.at} -> {args.until}, retry every {args.interval} min, "
              f"max {args.max_attempts} attempts")
        print(f"log file   : {log.path}")
        return 0

    if not single_instance():
        print("another daily.py is already watching - exiting")
        return 0

    log(f"watcher started (pid {os.getpid()}); {plan_text(state)}")
    log(f"window {args.at}-{args.until}, every {args.interval} min, max {args.max_attempts} attempts/day")

    while True:
        state = log.state()
        today = datetime.now().date().isoformat()
        if state.get("date") != today:
            state.update(date=today, attempts_today=0, last_error=None)
            log.save(state)

        if state.get("last_success_date") == today:
            target = at_today(args.at) + timedelta(days=1)
            log(f"already done today; sleeping until tomorrow {args.at}")
            if args.once:
                return 0
            sleep_until(target, log)
            continue

        now = datetime.now()
        if now < at_today(args.at):
            if args.once:
                log(f"not yet {args.at}; --once exits")
                return 0
            sleep_until(at_today(args.at), log)
            continue

        if now > at_today(args.until):
            log(f"past {args.until}; giving up for today (run it by hand if you still want it)")
            if args.once:
                return 1
            sleep_until(at_today(args.at) + timedelta(days=1), log)
            continue

        if state.get("attempts_today", 0) >= args.max_attempts:
            log(f"already {state['attempts_today']} attempts today; waiting for tomorrow")
            if args.once:
                return 1
            sleep_until(at_today(args.at) + timedelta(days=1), log)
            continue

        online, why = internet_ok()
        if not online:
            log(f"offline - {why}; retry in {args.interval} min")
            if args.once:
                return 1
            sleep_until(datetime.now() + timedelta(minutes=args.interval), log)
            continue

        log(f"online - {why}")
        state["attempts_today"] = state.get("attempts_today", 0) + 1
        state["last_attempt"] = datetime.now().isoformat(timespec="seconds")
        log.save(state)

        ok, why = do_run(log, args.version, args.dry_run, args.at)
        state = log.state()
        if ok:
            state.update(last_success_date=today, last_result="ok", last_error=None,
                         finished_at=datetime.now().isoformat(timespec="seconds"))
            log.save(state)
            log(f"run finished OK; next run tomorrow after {args.at}")
            if args.once:
                return 0
            sleep_until(at_today(args.at) + timedelta(days=1), log)
            continue

        state.update(last_result="failed", last_error=why,
                     last_failure=datetime.now().isoformat(timespec="seconds"))
        log.save(state)
        log(f"run failed: {why}; retry in {args.interval} min "
            f"(attempt {state['attempts_today']}/{args.max_attempts})")
        if args.once:
            return 1
        sleep_until(datetime.now() + timedelta(minutes=args.interval), log)


if __name__ == "__main__":
    raise SystemExit(main())
