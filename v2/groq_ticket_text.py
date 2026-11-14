#!/usr/bin/env python3
"""
Turn validated accumulator legs into WhatsApp-ready text.

Flow:
  1. Load the audited legs and keep only the approved ones ("bam" / "keep" / "risky").
  2. Groq LLM builds the ticket groupings (Safe, Sure 2, Sure 4, Maximized, Mini Accas).
  3. Python re-checks the LLM's work (real leg IDs, real odds). If it is wrong,
     the LLM is told exactly what was wrong and tries again.
  4. Groq LLM turns the verified tickets into a fun WhatsApp message.
"""

import os
from env_loader import load_env_file
load_env_file()

import re
import json
import time
from math import prod
from pathlib import Path

import requests

# ============================================================================ #
# 🎛️ CONFIGURATION
# ============================================================================ #
INPUT_JSON_PATH = Path("frontend_data/live_acca_tickets.json")
OUTPUT_TXT_PATH = Path("frontend_data/whatsapp_tickets.txt")

# SECURITY: never hardcode keys. Export GROQ_API_KEY in your shell or .env file.
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or ""
LLM_MODEL = "qwen/qwen3.8-27b"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Audit verdicts that count as approved. 
ALLOWED_AUDIT = {"bam", "keep", "risky"}

MAX_BUILD_ATTEMPTS = 3
HTTP_RETRIES = 3

LEAGUE_TO_DIV = {
    "england premier league": "E0", "england championship": "E1",
    "england league 1": "E2", "england league 2": "E3",
    "spain laliga": "SP1", "spain laliga 2": "SP2",
    "italy serie a": "I1", "italy serie b": "I2",
    "germany bundesliga": "D1", "germany 2. bundesliga": "D2",
    "france ligue 1": "F1", "france ligue 2": "F2",
    "netherlands eredivisie": "N1", "belgium pro league": "B1",
    "portugal liga portugal": "P1", "turkiye super lig": "T1",
    "scotland premiership": "SC0", "norway eliteserien": "NOR",
}
DIV_TO_LEAGUE = {v: k.title() for k, v in LEAGUE_TO_DIV.items()}

PICK_LABEL = {
    "HOME": "Home Win (1)", "AWAY": "Away Win (2)",
    "H": "Home Win (1)", "A": "Away Win (2)",
    "1X": "Home or Draw (1X)", "X2": "Draw or Away (X2)",
    "OVER25": "Over 2.5 Goals",
}

# What the LLM is asked to build. Python only uses the odds_range to double-check.
TICKET_SPECS = {
    "safe": {
        "title": "🛡️ The Safe Acca",
        "required": True,
        "odds_range": None,
        "rule": "Include EVERY leg with status 'BAM'. Exclude 'RISKY' legs.",
    },
    "mini_safe_1": {
        "title": "🔹 Mini Acca 1 (Low Risk)",
        "required": False,
        "odds_range": None,
        "rule": "Pick exactly 2 or 3 'BAM' legs. Do NOT reuse legs from other mini accas if possible. Prefer highest probability.",
    },
    "mini_safe_2": {
        "title": "🔹 Mini Acca 2 (Low Risk)",
        "required": False,
        "odds_range": None,
        "rule": "Pick exactly 2 or 3 'BAM' legs. Do NOT reuse legs from other mini accas if possible.",
    },
    "mini_safe_3": {
        "title": "🔹 Mini Acca 3 (Low Risk)",
        "required": False,
        "odds_range": None,
        "rule": "Pick exactly 2 or 3 'BAM' legs. Do NOT reuse legs from other mini accas if possible.",
    },
    "sure_2": {
        "title": "🎯 Sure 2 Odds",
        "required": False,
        "odds_range": (1.8, 2.6),
        "rule": ("Pick the combination of 2 to 4 'BAM' legs whose combined odds (the product of the leg odds) "
                 "lands closest to 2.00, and between 1.80 and 2.60. Prefer the legs with the highest probability."),
    },
    "sure_4": {
        "title": "🔥 Sure 4 Odds",
        "required": False,
        "odds_range": (3.5, 5.0),
        "rule": ("Pick the combination of 2 to 6 'BAM' legs whose combined odds (the product of the leg odds) "
                 "lands closest to 4.00, and between 3.50 and 5.00. Prefer the legs with the highest probability."),
    },
    "maximized": {
        "title": "🚀 Maximized Returns (Straight Wins)",
        "required": False,
        "odds_range": None,
        "rule": ("Use every 'BAM' leg, but replace each Double Chance with the straight result: "
                 "1X becomes 'Home Win (1)', X2 becomes 'Away Win (2)'. Other picks (e.g. Over 2.5) stay as they are. "
                 "Return these in 'straight_picks' as {leg_id: text}. Do NOT state odds for this ticket, "
                 "we do not have straight-win odds."),
    },
    "risky": {
        "title": "⚠️ The Risky Acca",
        "required": False,
        "odds_range": None,
        "rule": ("Include ONLY legs with status 'RISKY'. If there are no 'RISKY' legs available, return an empty leg_ids list for this ticket."),
    }
}

# ============================================================================ #
# 🛠️ HELPERS
# ============================================================================ #
def format_percent(value) -> str:
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "N/A"


def groq_chat(messages: list, temperature: float = 0.2) -> str:
    """Single Groq chat call with simple 429 backoff. Strips Qwen <think> blocks."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")

    for attempt in range(HTTP_RETRIES):
        resp = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json={"model": LLM_MODEL, "messages": messages, "temperature": temperature},
            timeout=90,
        )
        if resp.status_code == 429 and attempt < HTTP_RETRIES - 1:
            time.sleep(2 * (2 ** attempt))
            continue
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    raise RuntimeError("Groq request failed after retries")


def extract_json_object(text: str) -> dict:
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def load_approved_legs(acca_data: list) -> list:
    """Collect approved legs across all tickets, deduplicated by match + pick."""
    seen, legs = set(), []
    for ticket in acca_data:
        for leg in ticket.get("legs", []):
            audit = leg.get("llm_audit") or {}
            verdict = str(audit.get("verdict") or audit.get("status") or "").lower()
            if verdict not in ALLOWED_AUDIT:
                continue
            key = (leg["match"], leg["pick"])
            if key in seen:
                continue
            seen.add(key)
            code = leg.get("league", "UNK")
            legs.append({
                "match": leg["match"],
                "pick": leg["pick"],
                "pick_label": PICK_LABEL.get(leg["pick"], leg["pick"]),
                "odds": round(float(leg["odds"]), 2),
                "prob": float(leg["prob"]),
                "league": "" if code == "OTHER" else DIV_TO_LEAGUE.get(code, code),
                "audit_status": verdict, # Track the status specifically
            })
    for n, leg in enumerate(legs, 1):
        leg["id"] = f"L{n}"
    return legs


# ============================================================================ #
# 🧠 STEP A: LLM BUILDS THE TICKETS  (Python only verifies)
# ============================================================================ #
def build_tickets_prompt(legs: list) -> str:
    # 1. Expose the audit status (BAM or RISKY) on every single leg line
    leg_lines = [
        f'{l["id"]}: {l["match"]} | {l["pick_label"]} | odds {l["odds"]:.2f} | model probability {format_percent(l["prob"])} | status: {l.get("audit_status", "bam").upper()}'
        for l in legs
    ]
    spec_lines = [f'- key "{k}" ({s["title"]}): {s["rule"]}' for k, s in TICKET_SPECS.items()]
    
    return (
        "You are building betting accumulator tickets from a list of pre-approved legs.\n"
        "Notice that each leg has a status: either 'BAM' (highly safe) or 'RISKY' (volatile H2H).\n"
        "Combined odds of an accumulator = the PRODUCT of its leg odds. Multiply carefully.\n"
        "Never use two legs from the same match in one ticket. Use ONLY the leg IDs listed below. "
        "Never invent legs, odds or matches.\n"
        "If a ticket cannot be built from the available legs, return an empty leg_ids list for it.\n\n"
        "AVAILABLE LEGS:\n" + "\n".join(leg_lines) + "\n\n"
        "TICKETS TO BUILD:\n" + "\n".join(spec_lines) + "\n\n"
        "Return ONLY a JSON object, no markdown, in exactly this shape:\n"
        '{"tickets": [{"key": "safe", "leg_ids": ["L1","L2"], "working": "2.07 x 1.99 = 4.12", '
        '"combined_odds": 4.12}, ... , '
        '{"key": "maximized", "leg_ids": [...], "straight_picks": {"L1": "Away Win (2)"}}]}'
    )

def validate_tickets(raw: dict, legs_by_id: dict):
    """Re-checks the LLM's output. Returns (tickets, problems)."""
    problems, tickets = [], []
    by_key = {t.get("key"): t for t in raw.get("tickets", []) if isinstance(t, dict)}

    for key, spec in TICKET_SPECS.items():
        t = by_key.get(key)
        ids = (t or {}).get("leg_ids") or []
        if not ids:
            if spec["required"]:
                problems.append(f'"{key}" is missing but required.')
            continue

        unknown = [i for i in ids if i not in legs_by_id]
        if unknown:
            problems.append(f'"{key}" used unknown leg IDs {unknown}. Use only the IDs provided.')
            continue
        if len(set(ids)) != len(ids):
            problems.append(f'"{key}" repeats a leg ID.')
            continue
        chosen = [legs_by_id[i] for i in ids]
        if len({l["match"] for l in chosen}) < len(chosen):
            problems.append(f'"{key}" has two legs from the same match.')
            continue
            
        # STRICT VERIFICATION: Ensure status rules are followed
        if key in ("safe", "sure_2", "sure_4", "maximized", "mini_safe_1", "mini_safe_2", "mini_safe_3"):
            risky_used = [l["id"] for l in chosen if l.get("audit_status") == "risky"]
            if risky_used:
                 problems.append(f'"{key}" must ONLY use BAM legs, but you included RISKY legs: {risky_used}.')
                 continue
                 
        if key == "risky":
            bam_used = [l["id"] for l in chosen if l.get("audit_status") != "risky"]
            if bam_used:
                 problems.append(f'"{key}" must ONLY use RISKY legs, but you included non-risky legs: {bam_used}.')
                 continue

        if key in ("safe", "maximized"):
             bam_only_ids = {i for i, l in legs_by_id.items() if l.get("audit_status") != "risky"}
             if set(ids) != bam_only_ids:
                problems.append(f'"{key}" must include ALL BAM legs ({sorted(bam_only_ids)}), you gave {ids}.')
                continue

        real_odds = round(prod(l["odds"] for l in chosen), 2)
        if key != "maximized":
            claimed = t.get("combined_odds")
            try:
                if claimed is not None and abs(float(claimed) - real_odds) / real_odds > 0.02:
                    problems.append(f'"{key}": you claimed odds {claimed}, but the real product is {real_odds}.')
            except (TypeError, ValueError):
                pass
            if spec["odds_range"]:
                lo, hi = spec["odds_range"]
                if not (lo <= real_odds <= hi):
                    problems.append(f'"{key}": real combined odds are {real_odds}, outside the required {lo}-{hi}. '
                                    f"Choose a different combination.")

        tickets.append({
            "key": key,
            "title": spec["title"],
            "legs": chosen,
            "odds": None if key == "maximized" else real_odds,   # always the verified number
            "straight_picks": (t.get("straight_picks") or {}) if key == "maximized" else {},
        })
    return tickets, problems


def build_tickets_with_llm(legs: list) -> list:
    legs_by_id = {l["id"]: l for l in legs}
    messages = [
        {"role": "system", "content": "You are a careful assistant that builds accumulator tickets and returns strict JSON."},
        {"role": "user", "content": build_tickets_prompt(legs)},
    ]
    tickets = []
    for attempt in range(1, MAX_BUILD_ATTEMPTS + 1):
        reply = groq_chat(messages, temperature=0.0)
        try:
            tickets, problems = validate_tickets(extract_json_object(reply), legs_by_id)
        except Exception as e:
            tickets, problems = [], [f"Your reply was not valid JSON ({e})."]

        if not problems:
            return tickets
        print(f"\n   ⚠️ Attempt {attempt}: {len(problems)} issue(s) found: " + " | ".join(problems))
        if attempt < MAX_BUILD_ATTEMPTS:
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": "Your answer had these problems:\n" + "\n".join(problems)
                 + "\nFix them and return the full JSON again."},
            ]
    # Out of attempts: keep whatever passed validation (odds are always the verified values).
    return tickets


# ============================================================================ #
# ✍️ STEP B: LLM WRITES THE WHATSAPP MESSAGE
# ============================================================================ #
def ticket_to_payload(t: dict) -> dict:
    picks = []
    for l in t["legs"]:
        league = f'[{l["league"]}] ' if l["league"] else ""
        if t["key"] == "maximized":
            pick = t["straight_picks"].get(l["id"], l["pick_label"])
            picks.append(f'{league}{l["match"]}: {pick} (model confidence {format_percent(l["prob"])})')
        else:
            picks.append(f'{league}{l["match"]}: {l["pick_label"]} @ {l["odds"]:.2f} ({format_percent(l["prob"])})')
    return {
        "title": t["title"],
        "total_odds": t["odds"] if t["odds"] is not None else "n/a (check your betslip)",
        "picks": picks,
    }


def fallback_plain_text(tickets: list) -> str:
    lines = []
    for t in tickets:
        p = ticket_to_payload(t)
        lines.append(p["title"])
        if t["odds"] is not None:
            lines.append(f"Total Odds: {t['odds']:.2f}")
        lines += [f" - {x}" for x in p["picks"]]
        lines.append("")
    lines.append("No bet is guaranteed. Bet responsibly.")
    return "\n".join(lines).strip()


def write_whatsapp_message(tickets: list) -> str:
    payload = {"tickets": [ticket_to_payload(t) for t in tickets]}
    prompt = (
        "You are sending a WhatsApp message to friends with today's betting picks. "
        "The tickets below are already built and their odds are verified.\n\n"
        "Write a fun, natural, copy-paste-friendly WhatsApp message. Rules:\n"
        "- Keep every match name, pick, probability and total odds EXACTLY as given. Never change a number or selection.\n"
        "- Give each ticket its own clearly separated section with its title.\n"
        "- For the Maximized ticket, do not mention any odds.\n"
        "- Use emojis, but don't overdo it. No markdown headers; WhatsApp-style *bold* is fine.\n"
        "- Do not promise or imply guaranteed wins.\n"
        "- End with one short line: no bet is guaranteed, bet responsibly.\n\n"
        f"DATA:\n{json.dumps(payload, indent=2, ensure_ascii=False)}"
    )
    return groq_chat([
        {"role": "system", "content": "You write clean, fun plain-English sports messages for friends."},
        {"role": "user", "content": prompt},
    ], temperature=0.4)


# ============================================================================ #
# 🚀 MAIN PIPELINE
# ============================================================================ #
def main():
    t0 = time.time()
    print("\n==================================================================")
    print(" 📱 INITIALIZING WHATSAPP TEXT GENERATOR")
    print("==================================================================")

    # Step 1 ---------------------------------------------------------------- #
    s = time.time()
    print("\n🔄 [Step 1/4] Loading tickets and filtering for approved legs...", end=" ", flush=True)
    if not INPUT_JSON_PATH.exists():
        return print(f"\n❌ Error: '{INPUT_JSON_PATH}' not found.")
    try:
        with open(INPUT_JSON_PATH, "r", encoding="utf-8") as f:
            acca_data = json.load(f)
    except json.JSONDecodeError:
        return print("\n❌ Error: Invalid JSON format.")

    legs = load_approved_legs(acca_data)
    if not legs:
        return print("\n❌ No approved legs found in the ticket data today.")
    print(f"✅ {len(legs)} approved leg(s) in {time.time() - s:.2f}s")

    # Step 2 ---------------------------------------------------------------- #
    s = time.time()
    print(f"\n🧠 [Step 2/4] {LLM_MODEL} is building the ticket groupings...", end=" ", flush=True)
    try:
        tickets = build_tickets_with_llm(legs)
        print(f"✅ Done in {time.time() - s:.2f}s")
    except Exception as e:
        return print(f"\n❌ Ticket building failed: {e}")
    if not tickets:
        return print("\n❌ The LLM produced no valid tickets.")

    # Step 3 ---------------------------------------------------------------- #
    s = time.time()
    print("\n✍️ [Step 3/4] Writing the WhatsApp message...", end=" ", flush=True)
    try:
        final_text = write_whatsapp_message(tickets)
        print(f"✅ Done in {time.time() - s:.2f}s")
    except Exception as e:
        print(f"\n⚠️ Writing failed ({e}). Using plain-text fallback...", end=" ", flush=True)
        final_text = fallback_plain_text(tickets)
        print("✅")

    # Step 4 ---------------------------------------------------------------- #
    print(f"\n💾 [Step 4/4] Saving to '{OUTPUT_TXT_PATH}'...", end=" ", flush=True)
    OUTPUT_TXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_TXT_PATH.write_text(final_text, encoding="utf-8")
    print("✅")

    print("\n==================================================================")
    print(" ✨ PREVIEW OF GENERATED TEXT ✨")
    print("==================================================================")
    print(final_text)
    print("==================================================================")
    print(f"\n✅ Pipeline fully executed in {time.time() - t0:.2f} seconds.")


if __name__ == "__main__":
    main()