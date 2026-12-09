import json
import logging
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from leagues import LEAGUE_TO_DIV
from llm import ask_json, available as llm_available
from settings import LIVE_CSV_PATH

USE_LLM_LEAGUE_CODE = False
_llm_league_cache = {}

UPCOMING_API_URL = "https://www.sportybet.com/api/ng/factsCenter/pcUpcomingEvents"
LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_FILE = LOG_DIR / "scrape_debug_log.txt"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json",
    "Origin": "https://www.sportybet.com",
    "Referer": "https://www.sportybet.com/ng/sport/football/today/",
    "clientid": "web",
    "operid": "2",
    "platform": "web",
}

CSV_COLUMNS = [
    "home", "away", "league", "Div",
    "OddHome", "OddDraw", "OddAway",
    "OddOver", "OddUnder", "Line",
    "Odd1X", "Odd12", "OddX2",
]


def setup_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("SportyScraper")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Full DEBUG trace to file
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Clean INFO+ progress to console (pass --verbose for full DEBUG in terminal too)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if "--verbose" in sys.argv else logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


log = setup_logger()


def _guess_league_code_with_llm(raw_name: str) -> str:
    if raw_name in _llm_league_cache:
        cached = _llm_league_cache[raw_name]
        log.debug(f"   [LLM LEAGUE CACHE] '{raw_name}' -> '{cached}'")
        return cached

    code = "OTHER"
    if llm_available():
        try:
            log.debug(f"   [LLM LEAGUE QUERY] Classifying '{raw_name}'...")
            known = ", ".join(f'"{name}" -> "{div}"' for name, div in LEAGUE_TO_DIV.items())
            prompt = f"""
            You map football league names to the short codes used by football-data.co.uk.
            Known mappings: {known}

            League name to classify: "{raw_name}"

            If this league is clearly the same competition as one of the known mappings
            (even if worded differently), return its code. Otherwise return "OTHER".
            Return ONLY a valid JSON object. Do not include markdown tags.
            Format: {{"league_code": "E0"}}
            """
            resp = ask_json(prompt)
            guessed = str(resp.get("league_code", "OTHER")).strip()
            code = guessed or "OTHER"
            log.debug(f"   [LLM LEAGUE RESULT] '{raw_name}' -> '{code}' (raw={resp})")
        except Exception as exc:
            log.warning(f"   [LLM LEAGUE ERROR] Failed classifying '{raw_name}': {exc}")
            log.debug(traceback.format_exc())
            code = "OTHER"
    else:
        log.debug(f"   [LLM UNAVAILABLE] Defaulting '{raw_name}' -> 'OTHER'")

    _llm_league_cache[raw_name] = code
    return code


def clean_league_code(raw_name: str) -> str:
    cleaned = raw_name.strip().lower()
    for pattern, code in LEAGUE_TO_DIV.items():
        if pattern in cleaned:
            log.debug(f"   [LEAGUE EXACT] '{raw_name}' matched '{pattern}' -> '{code}'")
            return code

    if USE_LLM_LEAGUE_CODE:
        return _guess_league_code_with_llm(raw_name)

    return "OTHER"


def _extract_odds(markets: list, match_label: str) -> dict:
    """Extracts 1X2 (market 1), O/U 2.5 (market 18), and Double Chance (market 10) from event markets."""
    parsed = {
        "OddHome": None, "OddDraw": None, "OddAway": None,
        "OddOver": None, "OddUnder": None, "Line": "2.5",
        "Odd1X": None, "Odd12": None, "OddX2": None,
    }

    seen_market_ids = []
    for m in markets or []:
        m_id = str(m.get("id", ""))
        status = m.get("status")
        specifier = str(m.get("specifier") or "")
        seen_market_ids.append(f"{m_id}(st={status},spec={specifier})")

        # status == 0 means active market; skip suspended/deactivated markets
        if status not in (0, None):
            continue

        outcomes = m.get("outcomes") or []

        if m_id == "1":  # 1X2
            for o in outcomes:
                if o.get("isActive", 1) == 0:
                    continue
                oid = str(o.get("id", ""))
                try:
                    val = float(o["odds"])
                except (KeyError, ValueError, TypeError):
                    continue
                if oid == "1":
                    parsed["OddHome"] = val
                elif oid == "2":
                    parsed["OddDraw"] = val
                elif oid == "3":
                    parsed["OddAway"] = val

        elif m_id == "18" and specifier == "total=2.5":  # Over/Under 2.5 Goals
            for o in outcomes:
                if o.get("isActive", 1) == 0:
                    continue
                oid = str(o.get("id", ""))
                try:
                    val = float(o["odds"])
                except (KeyError, ValueError, TypeError):
                    continue
                if oid == "12":
                    parsed["OddOver"] = val
                elif oid == "13":
                    parsed["OddUnder"] = val

        elif m_id == "10":  # Double Chance
            for o in outcomes:
                if o.get("isActive", 1) == 0:
                    continue
                oid = str(o.get("id", ""))
                try:
                    val = float(o["odds"])
                except (KeyError, ValueError, TypeError):
                    continue
                if oid == "9":
                    parsed["Odd1X"] = val
                elif oid == "10":
                    parsed["Odd12"] = val
                elif oid == "11":
                    parsed["OddX2"] = val

    log.debug(f"      Markets raw for '{match_label}': {seen_market_ids}")
    return parsed


def scrape_sportybet_football(today_only: bool = True) -> pd.DataFrame:
    run_start = time.time()
    log.info("=================================================================")
    log.info(f"SPORTYBET API SCRAPER STARTED AT {datetime.now():%Y-%m-%d %H:%M:%S}")
    log.info(f"Flags: today_only={today_only} | USE_LLM_LEAGUE_CODE={USE_LLM_LEAGUE_CODE}")
    log.info("=================================================================")

    matches_data = []
    page_num = 1
    page_size = 100

    stats = Counter()
    div_counts = Counter()

    while True:
        params = {
            "sportId": "sr:sport:1",
            "marketId": "1,18,10",
            "pageSize": page_size,
            "pageNum": page_num,
            "_t": int(time.time() * 1000),
        }
        if today_only:
            params["todayGames"] = "true"

        log.debug(f"GET {UPCOMING_API_URL} | params={json.dumps(params)}")
        t0 = time.time()
        try:
            resp = requests.get(UPCOMING_API_URL, params=params, headers=HEADERS, timeout=20)
            elapsed = time.time() - t0
            log.debug(f"Page {page_num} HTTP {resp.status_code} in {elapsed:.2f}s ({len(resp.text)} chars)")
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            log.error(f"API request failed on page {page_num}: {exc}")
            log.debug(traceback.format_exc())
            break

        biz_code = payload.get("bizCode")
        if biz_code != 10000:
            log.error(f"Unexpected bizCode={biz_code} on page {page_num}: {payload.get('message')}")
            log.debug(f"Raw error payload: {resp.text[:1000]}")
            break

        data = payload.get("data") or {}
        tournaments = data.get("tournaments") or []
        total_num = int(data.get("totalNum") or 0)

        if not tournaments:
            log.info(f"Page {page_num}: 0 tournaments returned. Stopping pagination.")
            break

        log.info(f"Page {page_num}: {len(tournaments)} tournaments returned (API totalNum={total_num})")

        for tourney in tournaments:
            t_name = (tourney.get("name") or "").strip()
            cat_name = (tourney.get("categoryName") or "").strip()
            raw_league = f"{cat_name} {t_name}".strip() if cat_name else t_name
            events = tourney.get("events") or []
            stats["tournaments_seen"] += 1
            stats["raw_events_seen"] += len(events)

            lower_league = raw_league.lower()
            blocked_tags = ("u21", "under 21", "u-21", "u19", "women", "reserves")
            matched_block = next((tag for tag in blocked_tags if tag in lower_league), None)
            if matched_block:
                stats["skipped_blocked_league_events"] += len(events)
                log.debug(f"⏭️  SKIPPED LEAGUE [{raw_league}] ({len(events)} events) — matched filter '{matched_block}'")
                continue

            div_code = clean_league_code(raw_league)
            log.debug(f"🏆 LEAGUE [{raw_league}] -> Div='{div_code}' ({len(events)} events)")

            for ev in events:
                home = (ev.get("homeTeamName") or "").strip()
                away = (ev.get("awayTeamName") or "").strip()
                eid = ev.get("eventId", "?")
                m_status = ev.get("matchStatus", "?")

                if not home or not away:
                    stats["skipped_missing_teams"] += 1
                    log.debug(f"   ⚠️ Skipped event {eid}: missing home/away name")
                    continue

                match_label = f"{home} vs {away}"
                odds = _extract_odds(ev.get("markets") or [], match_label)

                # Require at least 3-Way (1X2) odds to match old scraper behavior
                if odds["OddHome"] is None or odds["OddDraw"] is None or odds["OddAway"] is None:
                    stats["skipped_no_1x2"] += 1
                    log.debug(
                        f"   ⏭️  SKIPPED MATCH '{match_label}' ({eid}, status={m_status}): "
                        f"missing 1X2 odds (1={odds['OddHome']}, X={odds['OddDraw']}, 2={odds['OddAway']})"
                    )
                    continue

                if odds["OddOver"] is None or odds["OddUnder"] is None:
                    stats["missing_ou_2_5"] += 1
                if odds["Odd1X"] is None or odds["Odd12"] is None or odds["OddX2"] is None:
                    stats["missing_dc"] += 1

                div_counts[div_code] += 1
                stats["captured_before_dedup"] += 1
                log.debug(
                    f"   ✅ CAPTURED '{match_label}' [{div_code}] | "
                    f"1X2=({odds['OddHome']}, {odds['OddDraw']}, {odds['OddAway']}) | "
                    f"O/U2.5=({odds['OddOver']}, {odds['OddUnder']}) | "
                    f"DC=({odds['Odd1X']}, {odds['Odd12']}, {odds['OddX2']})"
                )

                matches_data.append({
                    "home": home,
                    "away": away,
                    "league": raw_league,
                    "Div": div_code,
                    **odds,
                })

        if page_num * page_size >= total_num:
            break
        page_num += 1

    if not matches_data:
        log.warning("Scrape finished with 0 valid matches.")
        return pd.DataFrame(columns=CSV_COLUMNS)

    df = pd.DataFrame(matches_data)[CSV_COLUMNS]
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["home", "away"]).reset_index(drop=True)
    dups_dropped = before_dedup - len(df)

    total_elapsed = time.time() - run_start
    log.info("-----------------------------------------------------------------")
    log.info(f"SCRAPE SUMMARY (completed in {total_elapsed:.2f}s)")
    log.info(f"  Raw API tournaments seen        : {stats['tournaments_seen']}")
    log.info(f"  Raw API events seen             : {stats['raw_events_seen']}")
    log.info(f"  Skipped (U21/U19/Women/Reserves): {stats['skipped_blocked_league_events']}")
    log.info(f"  Skipped (missing 1X2 odds)      : {stats['skipped_no_1x2']}")
    log.info(f"  Duplicates dropped              : {dups_dropped}")
    log.info(f"  FINAL SAVED MATCHES             : {len(df)}")
    log.info(f"  Matches missing O/U 2.5 odds    : {stats['missing_ou_2_5']}")
    log.info(f"  Matches missing Double Chance   : {stats['missing_dc']}")
    log.info(f"  Division breakdown              : {dict(div_counts.most_common())}")
    log.info(f"  Full debug log file             : {LOG_FILE}")
    log.info("-----------------------------------------------------------------")
    return df


if __name__ == "__main__":
    import sporty_data as S

    if "--probe" in sys.argv:
        parsed = scrape_sportybet_football()
        log.info(f"probe: parsed {len(parsed)} matches (shared file untouched)")
        raise SystemExit(0 if len(parsed) else 1)

    max_age = S.DEFAULT_MAX_AGE_MIN
    if "--max-age" in sys.argv:
        max_age = int(sys.argv[sys.argv.index("--max-age") + 1])
    force = "--force" in sys.argv

    status = S.odds_status(LIVE_CSV_PATH, max_age)
    if status["fresh"] and not force:
        log.info(f"↩️  Reusing the shared scrape ({status['reason']})")
        log.info(S.describe(LIVE_CSV_PATH, max_age))
        raise SystemExit(0)

    log.info(f"🔄 Scraping: {status['reason']}")
    live_fixtures = scrape_sportybet_football()

    if live_fixtures.empty:
        log.error("❌ Scrape returned nothing - keeping the previous shared file untouched.")
        raise SystemExit(1)

    archived = S.archive_scrape(LIVE_CSV_PATH)
    if archived:
        log.info(f"📦 Archived previous scrape to {archived}")

    live_fixtures.to_csv(LIVE_CSV_PATH, index=False)
    meta = S.write_meta(rows=len(live_fixtures), source="live_Scraper.py")
    log.info(f"💾 Saved {len(live_fixtures)} matches to {LIVE_CSV_PATH}")
    log.info(f"   slate {meta['slate']}  expires {meta['slate_expires_utc']}  "
             f"(shared by every version)")