import json
import logging
import re
import sys
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import requests

UPCOMING_URL = "https://www.sportybet.com/api/ng/factsCenter/pcUpcomingEvents"
LIVE_URL = "https://www.sportybet.com/api/ng/factsCenter/liveOrPrematchEvents"
BOOK_URL = "https://www.sportybet.com/api/ng/orders/share"
LOG_FILE = "booking_debug_log.txt"

# Minimum number of versions that must flag a match as BAM for it to enter the Combined Master Acca
MIN_CONSENSUS_VERSIONS = 2

PICK_MAP = {
    "1":         {"marketId": "1",  "outcomeId": "1",  "specifier": None},
    "X":         {"marketId": "1",  "outcomeId": "2",  "specifier": None},
    "2":         {"marketId": "1",  "outcomeId": "3",  "specifier": None},
    "1X":        {"marketId": "10", "outcomeId": "9",  "specifier": None},
    "12":        {"marketId": "10", "outcomeId": "10", "specifier": None},
    "X2":        {"marketId": "10", "outcomeId": "11", "specifier": None},
    "Over 2.5":  {"marketId": "18", "outcomeId": "12", "specifier": "total=2.5"},
    "Under 2.5": {"marketId": "18", "outcomeId": "13", "specifier": "total=2.5"},
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Content-Type": "application/json",
    "Origin": "https://www.sportybet.com",
    "Referer": "https://www.sportybet.com/ng/sport/football/today/",
    "clientid": "web",
    "operid": "2",
    "platform": "web",
}


def setup_logger(log_path=LOG_FILE):
    logger = logging.getLogger("SportyBooker")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


log = setup_logger()


def load_reverse_team_cache(root_path: Path) -> dict[str, list[str]]:
    """
    Loads all team_mapping_cache.json files (prioritizing v4 first) and builds
    a reverse map: canonical_elo_name (lowercased) -> [original_sportybet_names].
    """
    reverse_map = defaultdict(list)
    cache_files = sorted(root_path.glob("**/team_mapping_cache.json"))
    cache_files.sort(key=lambda p: 0 if "v3" in p.parts else 1)

    if not cache_files:
        log.warning("No team_mapping_cache.json files found anywhere under root.")
        return reverse_map

    for cache_path in cache_files:
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            added = 0
            for sporty_name, elo_name in data.items():
                if not sporty_name or not elo_name:
                    continue
                key = str(elo_name).strip().lower()
                val = str(sporty_name).strip()
                if val not in reverse_map[key]:
                    reverse_map[key].append(val)
                    added += 1
            log.info(f"Loaded {added} reverse team mappings from {cache_path}")
        except Exception as exc:
            log.error(f"Failed reading {cache_path}: {exc}")

    log.info(f"Total unique Elo teams in reverse cache: {len(reverse_map)}")
    return reverse_map


def fetch_online_events():
    """Fetches all upcoming and live in-play matches from SportyBet."""
    events_by_lower = {}
    seen_ids = set()

    log.info("=== STEP 1: FETCHING ALL UPCOMING & LIVE EVENTS FROM SPORTYBET ===")

    page_num = 1
    page_size = 100
    while True:
        params = {
            "sportId": "sr:sport:1",
            "marketId": "1,18,10",
            "pageSize": page_size,
            "pageNum": page_num,
        }
        log.debug(f"GET {UPCOMING_URL} | params={json.dumps(params)}")
        try:
            resp = requests.get(UPCOMING_URL, params=params, headers=HEADERS, timeout=20)
            payload = resp.json()
        except Exception as exc:
            log.error(f"Upcoming fetch failed on page {page_num}: {exc}")
            log.debug(traceback.format_exc())
            break

        if payload.get("bizCode") != 10000:
            log.error(f"Unexpected bizCode={payload.get('bizCode')} on upcoming page {page_num}")
            break

        data = payload.get("data", {})
        tournaments = data.get("tournaments", [])
        total_num = data.get("totalNum", 0)
        log.info(f"Upcoming Page {page_num}: {len(tournaments)} tournaments (totalNum={total_num})")

        if not tournaments:
            break

        for tourney in tournaments:
            for ev in tourney.get("events", []):
                eid = str(ev.get("eventId") or "")
                home = (ev.get("homeTeamName") or "").strip()
                away = (ev.get("awayTeamName") or "").strip()
                if home and away and eid and eid not in seen_ids:
                    seen_ids.add(eid)
                    raw_match = f"{home} vs {away}"
                    events_by_lower[raw_match.lower()] = {
                        "raw_match": raw_match,
                        "home": home,
                        "away": away,
                        "eventId": eid,
                        "source": "upcoming",
                        "status": ev.get("matchStatus"),
                    }

        if page_num * page_size >= total_num:
            break
        page_num += 1

    try:
        live_params = {"sportId": "sr:sport:1", "marketId": "1,18,10"}
        resp = requests.get(LIVE_URL, params=live_params, headers=HEADERS, timeout=20)
        payload = resp.json()
        if payload.get("bizCode") == 10000:
            live_added = 0
            for tourney in payload.get("data", {}).get("tournaments", []):
                for ev in tourney.get("events", []):
                    eid = str(ev.get("eventId") or "")
                    home = (ev.get("homeTeamName") or "").strip()
                    away = (ev.get("awayTeamName") or "").strip()
                    if home and away and eid and eid not in seen_ids:
                        seen_ids.add(eid)
                        raw_match = f"{home} vs {away}"
                        events_by_lower[raw_match.lower()] = {
                            "raw_match": raw_match,
                            "home": home,
                            "away": away,
                            "eventId": eid,
                            "source": "live_inplay",
                            "status": ev.get("matchStatus"),
                        }
                        live_added += 1
            log.info(f"Live In-Play scan added {live_added} additional match(es).")
    except Exception as exc:
        log.warning(f"Live in-play endpoint check failed (non-fatal): {exc}")

    log.info(f"Total unique online matches indexed: {len(events_by_lower)}")
    return events_by_lower


def resolve_match(match_name: str, online_by_lower: dict, reverse_cache: dict, context_label: str):
    """
    Resolves 'EloHome vs EloAway' strictly using reverse lookup from
    team_mapping_cache.json (plus direct exact match if unchanged).
    """
    parts = re.split(r"\s+vs\s+|\s+v\s+", match_name.strip(), flags=re.I)
    if len(parts) != 2:
        log.warning(f"[{context_label}] Could not split match name '{match_name}' into Home/Away.")
        return None

    q_home, q_away = parts[0].strip(), parts[1].strip()

    home_candidates = list(dict.fromkeys(reverse_cache.get(q_home.lower(), []) + [q_home]))
    away_candidates = list(dict.fromkeys(reverse_cache.get(q_away.lower(), []) + [q_away]))

    log.debug(
        f"[{context_label}] Cache candidates for '{match_name}': "
        f"home={home_candidates} | away={away_candidates}"
    )

    for h_cand in home_candidates:
        for a_cand in away_candidates:
            probe = f"{h_cand} vs {a_cand}".lower()
            if probe in online_by_lower:
                ev = online_by_lower[probe]
                via = "CACHE EXACT" if (h_cand != q_home or a_cand != q_away) else "DIRECT EXACT"
                log.info(f"[{context_label}] {via}: '{match_name}' -> '{ev['raw_match']}' ({ev['eventId']})")
                return ev

    log.warning(
        f"[{context_label}] NOT FOUND ONLINE: '{match_name}' "
        f"(checked home={home_candidates} x away={away_candidates})"
    )
    return None


def book_selections(selections, label):
    if not selections:
        log.warning(f"[{label}] No valid selections to send to booking API.")
        return None, None, None

    payload = {"selections": selections}
    log.info(f"[{label}] Sending POST {BOOK_URL} with {len(selections)} selection(s)...")
    log.debug(f"[{label}] Request JSON:\n{json.dumps(payload, indent=2)}")

    try:
        resp = requests.post(BOOK_URL, json=payload, headers=HEADERS, timeout=20)
        log.debug(f"[{label}] Response HTTP {resp.status_code}")
        log.debug(f"[{label}] Raw Response Body:\n{resp.text}")
        data = resp.json()
    except Exception as exc:
        log.error(f"[{label}] Booking request exception: {exc}")
        log.debug(traceback.format_exc())
        return None, None, None

    if data.get("bizCode") == 10000 and data.get("data", {}).get("shareCode"):
        code = data["data"]["shareCode"]
        url = data["data"]["shareURL"]
        unavailable = data["data"].get("unavailableOutcomes", [])
        if unavailable:
            log.warning(f"[{label}] Booked with unavailable outcomes omitted by server: {json.dumps(unavailable)}")
        log.info(f"[{label}] SUCCESS -> Code: {code} | URL: {url}")
        return code, url, data

    log.error(f"[{label}] BOOKING FAILED -> bizCode={data.get('bizCode')} | message={data.get('message')}")
    return None, None, data


def extract_version_label(path: Path, root_dir: Path) -> str:
    rel_parts = path.resolve().relative_to(root_dir.resolve()).parts
    if len(rel_parts) >= 2:
        return rel_parts[0]
    return "root"


def run_pipeline(root_dir="."):
    root_path = Path(root_dir)
    start_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.info("=================================================================")
    log.info(f"SPORTYBET BAM AUTO-BOOKER RUN STARTED AT {start_ts}")
    log.info(f"Working directory: {root_path.resolve()}")
    log.info(f"Combined consensus threshold: >= {MIN_CONSENSUS_VERSIONS} version(s)")
    log.info("=================================================================")

    reverse_cache = load_reverse_team_cache(root_path)
    online_by_lower = fetch_online_events()
    if not online_by_lower:
        log.critical("Aborting: 0 events fetched from SportyBet API.")
        return

    log.info("=== STEP 2: SCANNING VERSION TICKET FILES ===")
    ticket_files = sorted(root_path.glob("**/live_acca_tickets.json"))
    log.info(f"Found {len(ticket_files)} ticket file(s): {[str(p) for p in ticket_files]}")

    if not ticket_files:
        log.critical("Aborting: No live_acca_tickets.json files found.")
        return

    # Tracks every online BAM match across versions:
    # eventId -> {"versions": set(), "picks_by_version": dict(), "best_selection": dict, "best_leg": dict, "best_version": str}
    combined_bam_pool = {}

    summary = {
        "run_timestamp": start_ts,
        "online_events_indexed": len(online_by_lower),
        "min_consensus_versions": MIN_CONSENSUS_VERSIONS,
        "versions": {},
        "combined": None,
    }

    for path in ticket_files:
        version_label = extract_version_label(path, root_path)
        log.info(f"--- Processing Version: [{version_label}] ({path}) ---")

        try:
            with open(path, "r", encoding="utf-8") as f:
                tickets = json.load(f)
        except Exception as exc:
            log.error(f"[{version_label}] Failed to read/parse {path}: {exc}")
            log.debug(traceback.format_exc())
            continue

        version_selections = []
        version_legs = []

        for ticket in tickets:
            t_num = ticket.get("ticket_num", "?")
            all_legs = ticket.get("legs", [])
            bam_legs = [
                leg for leg in all_legs
                if str(leg.get("llm_audit", {}).get("status", "")).strip().lower() == "bam"
            ]
            log.info(f"[{version_label} | Ticket #{t_num}] {len(bam_legs)}/{len(all_legs)} legs are BAM.")

            ticket_selections = []
            for leg in bam_legs:
                match_name = str(leg.get("match", "")).strip()
                pick = str(leg.get("pick", "")).strip()

                matched_ev = resolve_match(match_name, online_by_lower, reverse_cache, f"{version_label}|T{t_num}")
                if not matched_ev:
                    continue

                market_info = PICK_MAP.get(pick)
                if not market_info:
                    log.warning(f"[{version_label}|T{t_num}] Unsupported pick '{pick}' for '{match_name}'")
                    continue

                sel = {
                    "eventId": matched_ev["eventId"],
                    "marketId": market_info["marketId"],
                    "specifier": market_info["specifier"],
                    "outcomeId": market_info["outcomeId"],
                }
                ticket_selections.append(sel)
                eid = sel["eventId"]

                if eid not in {s["eventId"] for s in version_selections}:
                    version_selections.append(sel)
                    version_legs.append({**leg, "online_match": matched_ev["raw_match"]})

                new_edge = float(leg.get("edge", 0) or 0)
                if eid not in combined_bam_pool:
                    combined_bam_pool[eid] = {
                        "versions": {version_label},
                        "picks_by_version": {version_label: pick},
                        "best_selection": sel,
                        "best_leg": {**leg, "online_match": matched_ev["raw_match"]},
                        "best_version": version_label,
                    }
                else:
                    entry = combined_bam_pool[eid]
                    entry["versions"].add(version_label)
                    entry["picks_by_version"][version_label] = pick
                    old_edge = float(entry["best_leg"].get("edge", 0) or 0)
                    if new_edge > old_edge:
                        log.info(
                            f"[MASTER POOL] Upgraded '{matched_ev['raw_match']}' pick to [{version_label}] "
                            f"({pick}, edge={new_edge:.4f} > {old_edge:.4f})"
                        )
                        entry["best_selection"] = sel
                        entry["best_leg"] = {**leg, "online_match": matched_ev["raw_match"]}
                        entry["best_version"] = version_label

            if ticket_selections:
                t_code, t_url, _ = book_selections(ticket_selections, f"{version_label}|Ticket#{t_num}")
                if t_code:
                    ticket["bam_booking_code"] = t_code
                    ticket["bam_share_url"] = t_url

        with open(path, "w", encoding="utf-8") as f:
            json.dump(tickets, f, indent=2)

        if version_selections:
            v_code, v_url, _ = book_selections(version_selections, f"{version_label}|ALL_BAM")
            summary["versions"][version_label] = {
                "booking_code": v_code,
                "share_url": v_url,
                "legs_count": len(version_selections),
                "matches": [f"{l['online_match']} ({l['pick']})" for l in version_legs],
            }
        else:
            log.warning(f"[{version_label}] No online BAM games available to book.")

    log.info("=== STEP 3: BOOKING COMBINED MASTER BAM ACCA (MULTI-VERSION CONSENSUS ONLY) ===")
    consensus_items = [
        item for item in combined_bam_pool.values()
        if len(item["versions"]) >= MIN_CONSENSUS_VERSIONS
    ]

    for eid, item in combined_bam_pool.items():
        v_list = sorted(item["versions"])
        status_tag = "INCLUDED" if len(v_list) >= MIN_CONSENSUS_VERSIONS else "EXCLUDED (single-version only)"
        log.info(
            f"[CONSENSUS CHECK] {status_tag}: '{item['best_leg']['online_match']}' "
            f"-> versions={v_list} | picks={item['picks_by_version']}"
        )

    master_selections = [item["best_selection"] for item in consensus_items]
    if master_selections:
        m_code, m_url, _ = book_selections(master_selections, "MASTER_CONSENSUS_BAM")
        summary["combined"] = {
            "booking_code": m_code,
            "share_url": m_url,
            "legs_count": len(master_selections),
            "legs": [
                {
                    "match": item["best_leg"]["online_match"],
                    "ticket_match": item["best_leg"]["match"],
                    "pick": item["best_leg"]["pick"],
                    "odds": item["best_leg"]["odds"],
                    "prob": item["best_leg"]["prob"],
                    "edge": item["best_leg"]["edge"],
                    "selected_from": item["best_version"],
                    "agreed_versions": sorted(item["versions"]),
                    "picks_by_version": item["picks_by_version"],
                }
                for item in consensus_items
            ],
        }
    else:
        log.warning(
            f"[MASTER_CONSENSUS_BAM] 0 online BAM legs appeared in >= {MIN_CONSENSUS_VERSIONS} versions."
        )

    Path("bam_booking_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Saved summary to bam_booking_summary.json")
    log.info(f"Full execution log saved to {Path(LOG_FILE).resolve()}")


if __name__ == "__main__":
    run_pipeline()