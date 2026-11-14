import asyncio
from playwright.async_api import async_playwright

async def save_sporty_session():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context()
        page = await context.new_page()
        
        await page.goto("https://www.sportybet.com/ng/sport/football/")
        print("Log in manually in the opened browser window...")
        
        # Wait until login avatar or balance element appears (e.g., 60 seconds)
        await page.wait_for_timeout(45000)
        
        # Save session tokens/cookies
        await context.storage_state(path="sporty_session.json")
        print("Session saved to 'sporty_session.json'.")
        await browser.close()

if __name__ == "__main__":
    asyncio.run(save_sporty_session())