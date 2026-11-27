import asyncio
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from playwright.async_api import async_playwright

from leagues import LEAGUE_TO_DIV
from llm import ask_json, available as llm_available
from settings import LIVE_CSV_PATH

USE_LLM_LEAGUE_CODE = True

_llm_league_cache = {}


def _guess_league_code_with_llm(raw_name: str) -> str:
    if raw_name in _llm_league_cache:
        return _llm_league_cache[raw_name]

    code = "OTHER"
    if llm_available():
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
            guessed = str(ask_json(prompt).get("league_code", "OTHER")).strip()
            code = guessed or "OTHER"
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

SPORTYBET_URL = "https://www.sportybet.com/ng/sport/football/today/"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
NAV_ATTEMPTS = 3
NAV_TIMEOUT_MS = 45000
SELECTOR_TIMEOUT_MS = 45000
BLOCKED_RESOURCES = {"image", "media", "font"}
BLOCKED_HOSTS = ("google-analytics", "googletagmanager", "doubleclick", "facebook.net",
                 "hotjar", "sentry.io", "newrelic", "clarity.ms", "criteo")
HEADLESS = "--headful" not in sys.argv      # `--headful` shows the browser, for debugging


async def _block_heavy(route):
    """Drop images, fonts, media and trackers.

    SportyBet polls odds continuously, so its network NEVER goes idle - that is exactly why
    wait_until="networkidle" timed out after 60s. Waiting for the DOM and the first league
    block is both correct and much faster, and blocking the heavy sub-resources makes the
    first render arrive in seconds."""
    try:
        request = route.request
        if request.resource_type in BLOCKED_RESOURCES or any(h in request.url for h in BLOCKED_HOSTS):
            await route.abort()
        else:
            await route.continue_()
    except Exception:
        try:
            await route.continue_()
        except Exception:
            pass


async def _open_today(page, log=print):
    """Load the fixture list with retries. Waits for DOM + the first league block, not idle."""
    last_error = None
    for attempt in range(1, NAV_ATTEMPTS + 1):
        try:
            await page.goto(SPORTYBET_URL, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
            try:
                await page.wait_for_selector(".match-league", timeout=SELECTOR_TIMEOUT_MS)
            except Exception:                       # the list may need a second render pass
                await page.reload(wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
                await page.wait_for_selector(".match-league", timeout=SELECTOR_TIMEOUT_MS)
            await page.wait_for_timeout(1500)       # let the odds grid fill in
            return True
        except Exception as exc:
            last_error = exc
            pause = 5 * attempt
            log(f"⚠️  load attempt {attempt}/{NAV_ATTEMPTS} failed: {str(exc)[:140]}")
            if attempt < NAV_ATTEMPTS:
                log(f"    retrying in {pause}s")
                await asyncio.sleep(pause)
    log(f"⚠️  could not load {SPORTYBET_URL} after {NAV_ATTEMPTS} attempts: {last_error}")
    return False


async def _save_failure_screenshot(page):
    """A picture of what the browser actually saw makes the next failure diagnosable."""
    try:
        folder = Path(__file__).resolve().parent / "logs"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"scrape_fail_{datetime.now():%Y%m%d_%H%M%S}.png"
        await page.screenshot(path=str(path))
        print(f"🖼  screenshot for diagnosis: {path}")
    except Exception:
        pass


async def scrape_sportybet_football():
    print("🚀 Launching Headless Scraper for SportyBet (Async Mode)...")
    matches_data = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=HEADLESS,
                                          args=["--disable-blink-features=AutomationControlled"])
        context = await browser.new_context(user_agent=USER_AGENT, locale="en-NG",
                                            viewport={"width": 1366, "height": 900})
        await context.route("**/*", _block_heavy)
        await context.add_init_script(
            "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")
        page = await context.new_page()

        print("🌐 Loading SportyBet Football Today...")
        if not await _open_today(page):
            await _save_failure_screenshot(page)
            await browser.close()
            print("❌ Could not reach SportyBet. Keeping the previous shared file.")
            return pd.DataFrame()

        page_num = 1

        while True:
            print(f"📄 Scraping Page {page_num}...")
            try:
                await page.wait_for_selector(".match-league", timeout=SELECTOR_TIMEOUT_MS)
            except Exception:
                print("⚠️  No match containers found on this page.")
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
    import sys

    import sporty_data as S

    if "--probe" in sys.argv:
        parsed = asyncio.run(scrape_sportybet_football())
        print(f"probe: parsed {len(parsed)} matches (shared file untouched)")
        raise SystemExit(0 if len(parsed) else 1)

    # The scrape lives in shared/ and is shared by every version. It is reused when it is
    # from the current SportyBet slate (published at 01:00 UTC+1) and younger than
    # --max-age minutes (default 120, because prices move inside a slate).
    max_age = S.DEFAULT_MAX_AGE_MIN
    if "--max-age" in sys.argv:
        max_age = int(sys.argv[sys.argv.index("--max-age") + 1])
    force = "--force" in sys.argv

    status = S.odds_status(LIVE_CSV_PATH, max_age)
    if status["fresh"] and not force:
        print(f"↩️  Reusing the shared scrape ({status['reason']})")
        print(S.describe(LIVE_CSV_PATH, max_age))
        raise SystemExit(0)

    print(f"🔄 Scraping: {status['reason']}")
    live_fixtures = asyncio.run(scrape_sportybet_football())

    if live_fixtures.empty:
        print("❌ Scrape returned nothing - keeping the previous shared file untouched.")
        raise SystemExit(1)

    archived = S.archive_scrape(LIVE_CSV_PATH)
    if archived:
        print(f"📦 Archived previous scrape to {archived}")

    live_fixtures.to_csv(LIVE_CSV_PATH, index=False)
    meta = S.write_meta(rows=len(live_fixtures), source="live_Scraper.py")
    print(f"💾 Saved {len(live_fixtures)} matches to {LIVE_CSV_PATH}")
    print(f"   slate {meta['slate']}  expires {meta['slate_expires_utc']}  "
          f"(shared by every version)")