"""
probe_booking.py - learn how SportyBet's own "Book Bet" button works, so a booker can be written from facts.

    python run.py v3 run probe_booking.py

What it does
  1. Opens a VISIBLE Chromium window on SportyBet's public football page (no login, nothing is placed).
  2. Records the network calls the page makes (URL path, method, status, a short body preview, and the
     JSON the page sends when you book). Headers and cookies are NEVER saved.
  3. You click ONE outcome, open the bet slip and press "Book Bet" yourself, then press Enter here.
  4. It saves probe_output/network_log.json, betslip_elements.json and betslip.png.

Do NOT log in while the probe runs. Send me probe_output/network_log.json (open it first if you like: it is
plain text) and I will write the booker against the real request.
"""
import asyncio
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

START_URL = "https://www.sportybet.com/ng/sport/football/today/"
OUT = Path("probe_output")
MAX_EVENTS = 500
SENSITIVE = re.compile(r"token|cookie|auth|password|pin|phone|mobile|email|session|secret|otp|account", re.I)


def redact(obj):
    """Drop the value of any key that looks sensitive, recursively."""
    if isinstance(obj, dict):
        return {k: ("<redacted>" if SENSITIVE.search(str(k)) else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj[:50]]
    return obj


def looks_relevant(url: str, resource_type: str) -> bool:
    host = urlsplit(url).netloc
    return "sportybet" in host and resource_type in ("xhr", "fetch")


def shape(value, depth=0, max_depth=16):
    """A compact description of a JSON value's structure (keys and types, no data).
    Deep enough for a match list: tournaments > events > markets > outcomes."""
    if isinstance(value, dict):
        return {k: shape(v, depth + 1, max_depth) for k, v in list(value.items())[:30]} if depth < max_depth else "{...}"
    if isinstance(value, list):
        return [shape(value[0], depth + 1, max_depth), f"... {len(value)} items"] if value and depth < max_depth else f"[{len(value)} items]"
    return type(value).__name__


def summarise(method: str, url: str, status: int, content_type: str, post_data, body_text: str) -> dict:
    parts = urlsplit(url)
    entry = {"method": method, "path": parts.path, "query_keys": sorted({q.split("=")[0] for q in parts.query.split("&") if q}),
             "status": status, "content_type": content_type}
    if post_data:
        try:
            entry["request_json"] = redact(json.loads(post_data))
        except (ValueError, TypeError):
            entry["request_text_preview"] = str(post_data)[:300]
    try:
        body = json.loads(body_text)
        entry["response_shape"] = shape(body)
        entry["response_preview"] = json.dumps(redact(body))[:700]
    except (ValueError, TypeError):
        entry["response_preview"] = (body_text or "")[:300]
    return entry


async def main():
    from playwright.async_api import async_playwright     # imported here so the helpers above can be tested without it
    OUT.mkdir(exist_ok=True)
    log = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                                       "(KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36")
        page = await context.new_page()

        async def on_response(resp):
            req = resp.request
            if len(log) >= MAX_EVENTS or not looks_relevant(req.url, req.resource_type):
                return
            try:
                body = await resp.text()
            except Exception:
                body = ""
            log.append(summarise(req.method, req.url, resp.status, resp.headers.get("content-type", ""), req.post_data, body))

        page.on("response", on_response)
        await page.goto(START_URL, timeout=60000, wait_until="networkidle")
        print("\nThe SportyBet page is open. Do NOT log in.\n"
              "  1. Click ONE odds button (any match).\n"
              "  2. Open the bet slip (bottom/right) and press 'Book Bet'.\n"
              "  3. Wait until a booking code appears.\n"
              "  4. Come back here and press Enter.\n")
        await asyncio.get_running_loop().run_in_executor(None, input, "Press Enter when the code is showing... ")

        await page.screenshot(path=str(OUT / "betslip.png"))
        elements = await page.evaluate("""() => [...document.querySelectorAll('[class*="betslip"], [class*="bet-slip"], [class*="share"], [class*="booking"], button')]
            .map(e => ({tag: e.tagName, cls: (e.className || '').toString().slice(0, 120), text: (e.innerText || '').trim().slice(0, 60)}))
            .filter(e => /book|share|code|slip|bet/i.test(e.cls + ' ' + e.text)).slice(0, 80)""")
        (OUT / "betslip_elements.json").write_text(json.dumps(elements, indent=2), encoding="utf-8")
        await browser.close()

    (OUT / "network_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    bookings = [e for e in log if e["method"] == "POST" or re.search(r"book|share|code|order", e["path"], re.I)]
    print(f"\nSaved {len(log)} network calls to {OUT / 'network_log.json'}")
    print(f"{len(bookings)} of them look booking-related:")
    for e in bookings[:8]:
        print(f"   {e['method']:<5} {e['path']}  (status {e['status']})")
    print("\nSend me probe_output/network_log.json and betslip_elements.json.")


if __name__ == "__main__":
    asyncio.run(main())
