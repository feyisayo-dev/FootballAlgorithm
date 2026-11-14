import asyncio
import os
from env_loader import load_env_file
load_env_file()

import json
import warnings
import logging
import shutil                  # <-- Add this
from datetime import datetime  # <-- Add this

import pandas as pd
from playwright.async_api import async_playwright

# Silence LangChain deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("langchain_core").setLevel(logging.ERROR)

from langchain_groq import ChatGroq

GROQ_API_KEY = os.getenv("GROQ_API_KEY") or ""
LLM_MODEL = "qwen/qwen3.8-27b"
USE_LLM_LEAGUE_CODE = True

_llm = None
_llm_league_cache = {}

LEAGUE_TO_DIV = {
    "england premier league": "E0",
    "england championship": "E1",
    "england league 1": "E2",
    "england league 2": "E3",
    "spain laliga": "SP1",
    "spain laliga 2": "SP2",
    "italy serie a": "I1",
    "italy serie b": "I2",
    "germany bundesliga": "D1",
    "germany 2. bundesliga": "D2",
    "france ligue 1": "F1",
    "france ligue 2": "F2",
    "netherlands eredivisie": "N1",
    "belgium Pro League": "B1",
    "Portugal Liga Portugal": "P1",
    "Turkiye Super Lig": "T1",
    "scotland premiership": "SC0",
    "Norway Eliteserien" : "NOR"
}

def _get_llm():
    global _llm
    if _llm is None and GROQ_API_KEY:
        _llm = ChatGroq(model=LLM_MODEL, temperature=0.0, api_key=GROQ_API_KEY)
    return _llm

def _guess_league_code_with_llm(raw_name: str) -> str:
    if raw_name in _llm_league_cache:
        return _llm_league_cache[raw_name]

    code = "OTHER"
    llm = _get_llm()
    if llm is not None:
        try:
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
            response = llm.invoke(prompt)
            content = response.content.strip().replace("```json", "").replace("```", "")
            data = json.loads(content)
            guessed = str(data.get("league_code", "OTHER")).strip()
            code = guessed if guessed else "OTHER"
        except Exception:
            code = "OTHER"

    _llm_league_cache[raw_name] = code
    return code

def clean_league_code(raw_name: str) -> str:
    cleaned = raw_name.strip().lower()
    for pattern, code in LEAGUE_TO_DIV.items():
        if pattern in cleaned:
            return code

    if USE_LLM_LEAGUE_CODE:
        return _guess_league_code_with_llm(raw_name)

    return "OTHER"

async def scrape_sportybet_football():
    print("🚀 Launching Headless Scraper for SportyBet (Async Mode)...")
    matches_data = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36"
        )
        page = await context.new_page()

        print("🌐 Loading SportyBet Football Today...")
        try:
            await page.goto("https://www.sportybet.com/ng/sport/football/", timeout=60000, wait_until="networkidle")
        except Exception as e:
            print(f"⚠️ Page load timeout or error: {e}")
            await browser.close()
            return pd.DataFrame()

        page_num = 1

        while True:
            print(f"📄 Scraping Page {page_num}...")
            try:
                await page.wait_for_selector(".match-league", timeout=15000)
            except Exception:
                print("⚠️ No match containers found on this page.")
                break

            await asyncio.sleep(2)
            current_page_matches = {}

            # Grab all league blocks as robust locators rather than static handles
            league_blocks = page.locator(".match-league")
            block_count = await league_blocks.count()

            for i in range(block_count):
                block = league_blocks.nth(i)
                
                try:
                    raw_league = await block.locator(".league-title .text").inner_text()
                except Exception:
                    continue

                # 🛑 FILTER OUT U21 AND WOMEN'S LEAGUES
                lower_league = raw_league.lower()
                if "u21" in lower_league or "under 21" in lower_league or "u-21" in lower_league or "women" in lower_league:
                    continue
                
                div_code = clean_league_code(raw_league)

                # --- STEP 1: ENSURE 3-WAY IS ACTIVE FOR THIS SPECIFIC LEAGUE ---
                tab_3way = block.locator('.market-item', has_text="3 Way & O/U").first
                if await tab_3way.count() > 0:
                    is_active = await tab_3way.evaluate('el => el.classList.contains("active")')
                    if not is_active:
                        await tab_3way.click(timeout=5000)
                        await asyncio.sleep(1.5)

                match_rows = block.locator(".match-row")
                row_count = await match_rows.count()

                for r in range(row_count):
                    row = match_rows.nth(r)
                    try:
                        home_team = await row.locator(".home-team").inner_text()
                        away_team = await row.locator(".away-team").inner_text()
                        if not home_team or not away_team:
                            continue

                        home = home_team.strip()
                        away = away_team.strip()
                        match_id = f"{home}_{away}"

                        odds_text = await row.locator(".m-outcome-odds").all_inner_texts()
                        if len(odds_text) >= 5:
                            current_page_matches[match_id] = {
                                "home": home, "away": away, "league": raw_league.strip(), "Div": div_code,
                                "OddHome": float(odds_text[0].strip()), "OddDraw": float(odds_text[1].strip()),
                                "OddAway": float(odds_text[2].strip()), "OddOver": float(odds_text[3].strip()),
                                "OddUnder": float(odds_text[4].strip()), "Line": "2.5",
                                "Odd1X": None, "Odd12": None, "OddX2": None
                            }
                    except Exception:
                        continue

                # --- STEP 2: SWITCH TO DOUBLE CHANCE FOR THIS SPECIFIC LEAGUE ---
                tab_dc = block.locator('.market-item', has_text="Double Chance").first
                if await tab_dc.count() > 0:
                    try:
                        await tab_dc.click(timeout=5000)
                        await asyncio.sleep(2) # Give the grid time to update the numbers
                    except Exception:
                        continue # If click fails, skip DC scraping for this league

                # Re-evaluate the rows now that the DOM has updated
                for r in range(row_count):
                    row = match_rows.nth(r)
                    try:
                        home_team = await row.locator(".home-team").inner_text()
                        away_team = await row.locator(".away-team").inner_text()
                        match_id = f"{home_team.strip()}_{away_team.strip()}"
                        
                        if match_id in current_page_matches:
                            odds_text = await row.locator(".m-outcome-odds").all_inner_texts()
                            # Verify we actually have Double Chance odds (3 columns) and not 3-Way (5 columns)
                            if len(odds_text) == 3:
                                current_page_matches[match_id]["Odd1X"] = float(odds_text[0].strip())
                                current_page_matches[match_id]["Odd12"] = float(odds_text[1].strip())
                                current_page_matches[match_id]["OddX2"] = float(odds_text[2].strip())
                    except Exception:
                        continue

            matches_data.extend(list(current_page_matches.values()))

            # --- PAGINATION ---
            next_btn = page.locator(".icon-next")
            if await next_btn.count() == 0:
                break

            btn_class = await next_btn.get_attribute("class")
            if btn_class and "icon-disabled" in btn_class:
                print("🛑 Reached the last page.")
                break

            await next_btn.click()
            page_num += 1
            await asyncio.sleep(3)

        await browser.close()

    df = pd.DataFrame(matches_data)
    if not df.empty:
        df = df.drop_duplicates(subset=["home", "away"]).reset_index(drop=True)

    print(f"✅ Scraping complete. Captured {len(df)} valid matches with 3-Way & Double Chance odds.")
    return df

if __name__ == "__main__":
    live_fixtures = asyncio.run(scrape_sportybet_football())
    
    if not live_fixtures.empty:
        filename = "live_sportybet_odds.csv"
        backup_folder = "old_data"
        
        # If an older odds file exists, move it to the backup folder with a timestamp
        if os.path.exists(filename):
            os.makedirs(backup_folder, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = os.path.join(backup_folder, f"live_sportybet_{timestamp}.csv")
            
            shutil.move(filename, backup_path)
            print(f"📦 Archived previous data to {backup_path}")
            
        # Save the freshly scraped data
        live_fixtures.to_csv(filename, index=False)
        print(f"💾 Saved new live odds to {filename}")