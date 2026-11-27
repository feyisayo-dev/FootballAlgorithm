import json
import os
import time

import pandas as pd

from llm import ask_json, available as llm_available
from settings import ELO_PATH, LIVE_CSV_PATH, TEAM_MAP_CACHE_PATH


def map_live_to_elo():
    if not os.path.exists(ELO_PATH) or not os.path.exists(LIVE_CSV_PATH):
        return print("❌ Missing ELO JSON or live CSV file.")

    with open(ELO_PATH, "r") as f:
        elo_teams = list(json.load(f).keys())

    live_df = pd.read_csv(LIVE_CSV_PATH, encoding="latin-1")
    scraped_teams = sorted(set(live_df["home"].dropna().astype(str)) | set(live_df["away"].dropna().astype(str)))

    cache = {}
    if os.path.exists(TEAM_MAP_CACHE_PATH):
        try:
            with open(TEAM_MAP_CACHE_PATH, "r") as f:
                cache = json.load(f)
        except (OSError, json.JSONDecodeError):
            pass

    # The Elo list was rebuilt after these answers were cached: teams that had no match then may have one now.
    if cache and os.path.getmtime(ELO_PATH) > os.path.getmtime(TEAM_MAP_CACHE_PATH):
        retry = [t for t, v in cache.items() if v is None]
        if retry:
            print(f"Elo list is newer than the team cache: retrying {len(retry)} team(s) that had no match before.")
        cache = {t: v for t, v in cache.items() if v is not None}

    unmapped = [t for t in scraped_teams if t not in cache and t not in elo_teams]
    print(f"Found {len(scraped_teams)} live teams. {len(unmapped)} require LLM alignment.")

    if not unmapped or not llm_available():
        return

    chunk_size = 40  # keeps the JSON answer well under the 800-token cap below
    total_mapped = 0

    for i in range(0, len(unmapped), chunk_size):
        chunk = unmapped[i:i + chunk_size]
        print(f"\n🔄 Processing chunk {i//chunk_size + 1}/{(len(unmapped)//chunk_size) + 1} ({len(chunk)} teams)...")

        prompt = f"""
Match each scraped team name to its canonical name in the valid Elo list.
If a team is clearly not in the database (e.g. amateur/lower regional league), map it to null.

Valid Elo Teams:
{', '.join(elo_teams)}

Scraped Teams:
{', '.join(chunk)}

Return ONLY a JSON object: {{"scraped_name": "valid_name" or null}}. No explanations.
"""
        try:
            new_mappings = ask_json(prompt, max_tokens=800)   # explicit cap: Groq rejects oversized requests

            cache.update(new_mappings)
            with open(TEAM_MAP_CACHE_PATH, "w") as f:
                json.dump(cache, f, indent=4)

            total_mapped += len(new_mappings)
            print(f"✅ Saved {len(new_mappings)} mappings to cache.")

        except Exception as e:
            print(f"⚠️ Error mapping chunk: {e}")

        if i + chunk_size < len(unmapped):
            print("⏳ Sleeping 45 seconds to reset Groq's Output-Tokens-Per-Minute bucket...")
            time.sleep(45)

    print(f"\n🎉 Finished mapping! Total teams added to cache: {total_mapped}")

if __name__ == "__main__":
    map_live_to_elo()
