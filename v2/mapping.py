import os
from env_loader import load_env_file
load_env_file()

import json
import time
import pandas as pd
from langchain_groq import ChatGroq

ELO_PATH = "./frontend_data/latest_team_elo.json"
LIVE_CSV_PATH = "live_sportybet_odds.csv"
CACHE_PATH = "team_mapping_cache.json"
    
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or ""
LLM_MODEL = "qwen/qwen3.8-27b"

def map_live_to_elo():
    if not os.path.exists(ELO_PATH) or not os.path.exists(LIVE_CSV_PATH):
        return print("❌ Missing ELO JSON or live CSV file.")

    with open(ELO_PATH, "r") as f:
        elo_teams = list(json.load(f).keys())

    live_df = pd.read_csv(LIVE_CSV_PATH, encoding="latin-1")
    scraped_teams = sorted(set(live_df["home"].dropna().astype(str)) | set(live_df["away"].dropna().astype(str)))

    cache = {}
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r") as f:
                cache = json.load(f)
        except Exception:
            pass

    unmapped = [t for t in scraped_teams if t not in cache and t not in elo_teams]
    print(f"Found {len(scraped_teams)} live teams. {len(unmapped)} require LLM alignment.")

    if not unmapped or not GROQ_API_KEY:
        return

    # ⚠️ CRITICAL FIX: Explicitly cap max_tokens to 800 so Groq doesn't reject the request
    llm = ChatGroq(model_name=LLM_MODEL, temperature=0.0, max_tokens=800, api_key=GROQ_API_KEY)

    chunk_size = 40  # Reduced to guarantee the JSON output stays well under 800 tokens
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
            response = llm.invoke(prompt).content
            clean_json = response.replace("```json", "").replace("```", "").strip()
            new_mappings = json.loads(clean_json)

            cache.update(new_mappings)
            with open(CACHE_PATH, "w") as f:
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