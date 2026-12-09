import concurrent.futures
import difflib
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

from llm import ask_json, available as llm_available
from settings import ELO_PATH, LIVE_CSV_PATH, TEAM_MAP_CACHE_PATH

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_FILE = LOG_DIR / "team_mapping_debug.log"
CHUNK_TIMEOUT_SEC = 60


def setup_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("TeamMapper")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    class FlushingStreamHandler(logging.StreamHandler):
        def emit(self, record):
            super().emit(record)
            self.flush()

    ch = FlushingStreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


log = setup_logger()


def _import_sibling_caches(cache: dict, elo_valid_set: set, local_cache_path: str) -> int:
    """Pulls valid mappings from sibling version caches (v1, v2, v3, v4, shared) before calling Groq."""
    local_resolved = Path(local_cache_path).resolve()
    project_root = Path(__file__).resolve().parent.parent
    sibling_files = sorted(project_root.glob("*/team_mapping_cache.json"))

    imported = 0
    for sib_path in sibling_files:
        if sib_path.resolve() == local_resolved or not sib_path.is_file():
            continue
        try:
            with open(sib_path, "r", encoding="utf-8") as f:
                sib_data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        for scraped_name, elo_name in sib_data.items():
            if scraped_name in cache:
                continue
            # Accept None or a canonical name that exists in THIS version's Elo file
            if elo_name is None or elo_name in elo_valid_set:
                cache[scraped_name] = elo_name
                imported += 1

    if imported:
        with open(local_cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=4)
        log.info(f"♻️ Imported {imported} pre-mapped team(s) from sibling version caches.")
    return imported


def _shortlist_elo_candidates(chunk: list[str], elo_teams: list[str], top_k: int = 12) -> list[str]:
    shortlist = set()
    elo_lower_map = {t.lower(): t for t in elo_teams}
    elo_keys = list(elo_lower_map.keys())

    for team in chunk:
        q = team.lower().strip()
        for k, orig in elo_lower_map.items():
            if q in k or k in q:
                shortlist.add(orig)
        for match_k in difflib.get_close_matches(q, elo_keys, n=top_k, cutoff=0.45):
            shortlist.add(elo_lower_map[match_k])

    return sorted(shortlist) if shortlist else elo_teams


def _call_llm_with_timeout(prompt: str, max_tokens: int, timeout_sec: int):
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(ask_json, prompt, max_tokens=max_tokens)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def map_live_to_elo():
    log.info("=================================================================")
    log.info("STARTING LIVE-TO-ELO TEAM MAPPING")
    log.info(f"ELO_PATH={ELO_PATH} | LIVE_CSV_PATH={LIVE_CSV_PATH}")
    log.info(f"TEAM_MAP_CACHE_PATH={TEAM_MAP_CACHE_PATH}")
    log.info("=================================================================")

    if not os.path.exists(ELO_PATH) or not os.path.exists(LIVE_CSV_PATH):
        log.error("❌ Missing ELO JSON or live CSV file.")
        return

    with open(ELO_PATH, "r", encoding="utf-8") as f:
        elo_teams = list(json.load(f).keys())
    elo_valid_set = set(elo_teams)
    log.info(f"Loaded {len(elo_teams)} canonical Elo teams.")

    live_df = pd.read_csv(LIVE_CSV_PATH, encoding="latin-1")
    scraped_teams = sorted(
        set(live_df["home"].dropna().astype(str).str.strip())
        | set(live_df["away"].dropna().astype(str).str.strip())
    )
    log.info(f"Extracted {len(scraped_teams)} unique teams from {len(live_df)} live rows.")

    cache = {}
    if os.path.exists(TEAM_MAP_CACHE_PATH):
        try:
            with open(TEAM_MAP_CACHE_PATH, "r", encoding="utf-8") as f:
                cache = json.load(f)
            log.info(f"Loaded {len(cache)} existing entries from {TEAM_MAP_CACHE_PATH}.")
        except (OSError, json.JSONDecodeError) as exc:
            log.warning(f"Cache file unreadable ({exc}); starting fresh.")

    if cache and os.path.getmtime(ELO_PATH) > os.path.getmtime(TEAM_MAP_CACHE_PATH):
        retry = [t for t, v in cache.items() if v is None]
        if retry:
            log.info(f"Elo list is newer than cache: retrying {len(retry)} previously null team(s).")
        cache = {t: v for t, v in cache.items() if v is not None}

    # Reuse mappings already solved by v1/v2/v3/v4 so Groq isn't called 4x for the same scrape
    _import_sibling_caches(cache, elo_valid_set, TEAM_MAP_CACHE_PATH)

    unmapped = [t for t in scraped_teams if t not in cache and t not in elo_valid_set]
    log.info(f"Found {len(scraped_teams)} live teams. {len(unmapped)} require LLM alignment.")

    if not unmapped:
        log.info("✅ All teams already mapped or present in Elo list. Nothing to do.")
        return

    if not llm_available():
        log.error("❌ llm_available() returned False — check API keys / Groq config.")
        return

    chunk_size = 20
    total_chunks = (len(unmapped) + chunk_size - 1) // chunk_size
    total_mapped = 0

    for idx in range(0, len(unmapped), chunk_size):
        chunk_num = (idx // chunk_size) + 1
        chunk = unmapped[idx:idx + chunk_size]
        candidate_elo = _shortlist_elo_candidates(chunk, elo_teams)

        prompt = f"""
Match each scraped team name to its canonical name in the valid Elo list.
If a team is clearly not in the database (e.g. amateur/lower regional league), map it to null.

Valid Elo Teams:
{', '.join(candidate_elo)}

Scraped Teams:
{', '.join(chunk)}

Return ONLY a JSON object: {{"scraped_name": "valid_name" or null}}. No explanations.
"""
        est_tokens = len(prompt) // 4
        log.info(
            f"🔄 Chunk {chunk_num}/{total_chunks} | teams={len(chunk)} | "
            f"candidate_elo={len(candidate_elo)}/{len(elo_teams)} | ~{est_tokens} input tokens"
        )
        log.debug(f"   Chunk teams: {chunk}")

        t0 = time.time()
        try:
            new_mappings = _call_llm_with_timeout(prompt, max_tokens=1500, timeout_sec=CHUNK_TIMEOUT_SEC)
            elapsed = time.time() - t0
            log.info(f"   ⏱️ LLM responded in {elapsed:.2f}s with {len(new_mappings)} keys.")
            log.debug(f"   Raw LLM mapping response: {json.dumps(new_mappings)}")

            cleaned_mappings = {}
            for team in chunk:
                val = new_mappings.get(team)
                if val is not None and val not in elo_valid_set:
                    log.warning(f"   ⚠️ Hallucinated Elo name '{val}' for '{team}' -> setting to None")
                    val = None
                cleaned_mappings[team] = val

            cache.update(cleaned_mappings)
            with open(TEAM_MAP_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=4)

            total_mapped += len(cleaned_mappings)
            log.info(f"✅ Saved {len(cleaned_mappings)} mappings to cache (total cached: {len(cache)}).")

        except concurrent.futures.TimeoutError:
            log.error(f"⏰ TIMEOUT after {CHUNK_TIMEOUT_SEC}s on Chunk {chunk_num}/{total_chunks}!")
        except Exception as e:
            elapsed = time.time() - t0
            log.error(f"⚠️ Error mapping chunk {chunk_num}/{total_chunks} after {elapsed:.2f}s: {e}")
            log.debug(traceback.format_exc())

        if idx + chunk_size < len(unmapped):
            log.info("⏳ Sleeping 15s between chunks...")
            time.sleep(15)

    log.info(f"🎉 Finished mapping! Total teams processed: {total_mapped} | Log: {LOG_FILE}")


if __name__ == "__main__":
    map_live_to_elo()