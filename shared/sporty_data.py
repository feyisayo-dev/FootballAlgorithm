"""
sporty_data.py - the shared data layer for every version (v1, v2, v3, v4 ...).

Two artefacts are shared once instead of being copied into each version folder:

    shared/leagues_data/                  football-data.co.uk CSVs
    shared/live_sportybet_odds.csv        the live SportyBet scrape
    shared/live_sportybet_odds.meta.json  when it was scraped, and for which slate
    shared/old_data/                      archived scrapes

WHEN THE SCRAPE EXPIRES

SportyBet publishes a new set of fixtures at 01:00 in its own time zone, which is UTC+1
(Nigeria, no daylight saving). So the "slate" a moment belongs to is

    slate = (time in UTC+1 - 1 hour).date()

At 00:30 the slate is still yesterday's; at 01:00 it flips to today's. One scrape per
slate is enough for the *fixture list*. Prices still move during the day, so `max_age_min`
forces a re-scrape inside the same slate: run.py uses 120 minutes for betting runs so the
prices you bet on are at most two hours old. Pass 0 to allow a whole slate on one scrape.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

SLATE_UTC_OFFSET_H = 1          # SportyBet time = UTC+1
SLATE_ROLL_HOUR = 1             # a new slate is published at 01:00 UTC+1
DEFAULT_MAX_AGE_MIN = 120       # re-scrape inside the same slate after this long
LEAGUE_REFRESH_HOURS = 20       # football-data.co.uk CSVs: one refresh a day is plenty

SHARED_DIR = Path(os.getenv("SPORTY_SHARED_DIR") or (Path(__file__).resolve().parent))
LEAGUES_DIR = SHARED_DIR / "leagues_data"
ODDS_CSV = SHARED_DIR / "live_sportybet_odds.csv"
ODDS_META = SHARED_DIR / "live_sportybet_odds.meta.json"
ARCHIVE_DIR = SHARED_DIR / "old_data"
LEAGUE_STAMP = LEAGUES_DIR / ".last_refresh"


# ──────────────────────────────────────────────────────────────────────────── #
# clocks and slates
# ──────────────────────────────────────────────────────────────────────────── #
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def sportybet_tz() -> timezone:
    return timezone(timedelta(hours=SLATE_UTC_OFFSET_H))


def to_sportybet(ts: datetime) -> datetime:
    return ts.astimezone(sportybet_tz())


def slate_of(ts: datetime | None = None) -> str:
    """The SportyBet fixture slate a timestamp belongs to, e.g. '2026-11-25'."""
    ts = ts or now_utc()
    shifted = to_sportybet(ts) - timedelta(hours=SLATE_ROLL_HOUR)
    return shifted.date().isoformat()


def slate_start(slate: str) -> datetime:
    """The UTC instant at which a slate was published (01:00 UTC+1 that day)."""
    day = datetime.fromisoformat(slate).date()
    local = datetime(day.year, day.month, day.day, SLATE_ROLL_HOUR, tzinfo=sportybet_tz())
    return local.astimezone(timezone.utc)


def next_roll(ts: datetime | None = None) -> datetime:
    """When the current slate expires (the next 01:00 UTC+1)."""
    ts = ts or now_utc()
    local = to_sportybet(ts)
    roll = local.replace(hour=SLATE_ROLL_HOUR, minute=0, second=0, microsecond=0)
    if local >= roll:
        roll += timedelta(days=1)
    return roll.astimezone(timezone.utc)


# ──────────────────────────────────────────────────────────────────────────── #
# the scrape's metadata sidecar
# ──────────────────────────────────────────────────────────────────────────── #
def read_meta(csv_path: Path | None = None) -> dict:
    meta_path = ODDS_META if csv_path is None else Path(csv_path).with_suffix(".meta.json")
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_meta(rows: int, source: str = "live_Scraper.py", csv_path: Path | None = None,
               scraped_at: datetime | None = None) -> dict:
    ts = scraped_at or now_utc()
    meta = {
        "scraped_at_utc": ts.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "slate": slate_of(ts),
        "slate_expires_utc": next_roll(ts).isoformat(timespec="seconds"),
        "rows": int(rows),
        "source": source,
    }
    meta_path = ODDS_META if csv_path is None else Path(csv_path).with_suffix(".meta.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _scraped_at(csv_path: Path) -> datetime | None:
    meta = read_meta(csv_path)
    raw = meta.get("scraped_at_utc")
    if raw:
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            pass
    try:                                   # no meta: fall back to the file's own timestamp
        return datetime.fromtimestamp(csv_path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return None


def _row_count(csv_path: Path) -> int:
    try:
        with open(csv_path, encoding="utf-8-sig", errors="replace") as fh:
            return max(sum(1 for _ in fh) - 1, 0)     # minus the header
    except OSError:
        return 0


def odds_status(csv_path: Path | None = None, max_age_min: int = DEFAULT_MAX_AGE_MIN) -> dict:
    """Everything needed to decide whether the shared scrape can be reused."""
    csv_path = Path(csv_path or ODDS_CSV)
    now = now_utc()
    info = {"path": str(csv_path), "now_utc": now.isoformat(timespec="seconds"),
            "slate": slate_of(now), "exists": csv_path.exists(), "rows": 0,
            "age_min": None, "scraped_at_utc": None, "file_slate": None,
            "max_age_min": int(max_age_min)}

    if not csv_path.exists():
        info.update(fresh=False, reason="missing")
        return info
    info["rows"] = _row_count(csv_path)
    ts = _scraped_at(csv_path)
    if ts is None:
        info.update(fresh=False, reason="no timestamp")
        return info
    info["scraped_at_utc"] = ts.astimezone(timezone.utc).isoformat(timespec="seconds")
    info["file_slate"] = slate_of(ts)
    info["age_min"] = round((now - ts).total_seconds() / 60, 1)

    if info["rows"] <= 0:
        info.update(fresh=False, reason="empty file")
    elif info["file_slate"] != info["slate"]:
        info.update(fresh=False,
                    reason=f"new slate published: file is {info['file_slate']}, now {info['slate']}")
    elif max_age_min and info["age_min"] > max_age_min:
        info.update(fresh=False, reason=f"prices are {info['age_min']:.0f} min old (limit {max_age_min})")
    else:
        info.update(fresh=True, reason="same slate, within the age limit")
    return info


def leagues_status(data_dir: Path | None = None, min_interval_h: float = LEAGUE_REFRESH_HOURS) -> dict:
    """football-data.co.uk CSVs only change after matches, so one refresh a day is enough."""
    data_dir = Path(data_dir or LEAGUES_DIR)
    now = now_utc()
    files = list(data_dir.rglob("*.csv")) if data_dir.exists() else []
    info = {"path": str(data_dir), "csv_files": len(files), "age_h": None, "fresh": False}

    if not files:
        info["reason"] = "no CSVs yet"
        return info
    stamps = [Path(LEAGUE_STAMP).stat().st_mtime] if Path(LEAGUE_STAMP).exists() else []
    newest = max([f.stat().st_mtime for f in files] + stamps)
    age_h = (now.timestamp() - newest) / 3600
    info["age_h"] = round(age_h, 1)
    if age_h <= min_interval_h:
        info.update(fresh=True, reason=f"refreshed {age_h:.1f}h ago")
    else:
        info.update(fresh=False, reason=f"last refresh {age_h:.1f}h ago (limit {min_interval_h}h)")
    return info


def mark_leagues_refreshed(data_dir: Path | None = None) -> None:
    data_dir = Path(data_dir or LEAGUES_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    Path(LEAGUE_STAMP).write_text(now_utc().isoformat(timespec="seconds"), encoding="utf-8")


def archive_scrape(csv_path: Path | None = None) -> Path | None:
    """Move the previous scrape into shared/old_data before overwriting it."""
    csv_path = Path(csv_path or ODDS_CSV)
    if not csv_path.exists():
        return None
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = ARCHIVE_DIR / f"live_sportybet_{stamp}.csv"
    csv_path.replace(dest)
    return dest


def describe(csv_path: Path | None = None, max_age_min: int = DEFAULT_MAX_AGE_MIN) -> str:
    s = odds_status(csv_path, max_age_min)
    lines = [f"SportyBet scrape : {s['path']}",
             f"  slate now       : {s['slate']}  (rolls at 01:00 UTC+1, next {next_roll().isoformat(timespec='minutes')})",
             f"  file slate      : {s['file_slate'] or '-'}   scraped {s['scraped_at_utc'] or '-'}"
             f"   rows {s['rows']:,}   age {s['age_min'] if s['age_min'] is not None else '-'} min",
             f"  verdict         : {'FRESH' if s['fresh'] else 'STALE'} - {s['reason']}"]
    return "\n".join(lines)
