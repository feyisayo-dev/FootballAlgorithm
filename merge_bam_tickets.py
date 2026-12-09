import json
from pathlib import Path

import numpy as np

BASE_DIR = Path(r"C:\Users\PC\Downloads\sporty_cleaned_isolated\sporty_cleaned\sporty_cleaned")
MERGED_DIR = BASE_DIR / "merged_output"
UNIQUE_LEGS_FILE = MERGED_DIR / "unique_bam_legs.json"
COMBINED_TICKETS_FILE = MERGED_DIR / "combined_bam_tickets.json"

MAX_LEGS_PER_TICKET = 9  # matches your combined_bam_tickets.json structure


def build_combined_tickets(unique_legs: list[dict], max_legs: int = MAX_LEGS_PER_TICKET) -> list[dict]:
    """Group all unique BAM legs into clean tickets with no duplicate match in the same ticket."""
    remaining = list(unique_legs)
    tickets = []
    ticket_num = 1

    while remaining:
        chosen = []
        used_matches = set()
        leftover = []

        for leg in remaining:
            match_key = str(leg.get("match", "")).strip().lower()
            if len(chosen) < max_legs and match_key not in used_matches:
                chosen.append(leg)
                used_matches.add(match_key)
            else:
                leftover.append(leg)

        combined_odds = round(float(np.prod([float(l["odds"]) for l in chosen])), 4)
        combined_prob = round(float(np.prod([float(l["prob"]) for l in chosen])), 4)
        combined_edge = round((combined_prob * combined_odds) - 1.0, 4)

        tickets.append({
            "ticket_num": ticket_num,
            "size": len(chosen),
            "combined_odds": combined_odds,
            "combined_prob": combined_prob,
            "combined_edge": combined_edge,
            "legs": chosen,
        })

        remaining = leftover
        ticket_num += 1

    return tickets


def main():
    MERGED_DIR.mkdir(parents=True, exist_ok=True)

    version_dirs = sorted(
        [d for d in BASE_DIR.iterdir() if d.is_dir() and d.name.lower().startswith("v")],
        key=lambda p: (len(p.name), p.name.lower()),
    )

    games: dict[tuple, dict] = {}
    scanned_versions = []

    for v_dir in version_dirs:
        ticket_file = v_dir / "frontend_data" / "live_acca_tickets.json"
        if not ticket_file.exists():
            continue

        scanned_versions.append(v_dir.name)
        with open(ticket_file, "r", encoding="utf-8") as f:
            tickets = json.load(f)

        for ticket in tickets:
            for leg in ticket.get("legs", []):
                audit = leg.get("llm_audit") or {}
                if str(audit.get("status", "")).strip().lower() not in {"banker", "bam", "switch"}:
                    continue

                key = (
                    str(leg.get("league", "")).strip().upper(),
                    str(leg.get("match", "")).strip().lower(),
                    str(leg.get("pick", "")).strip().upper(),
                )

                if key not in games:
                    entry = dict(leg)
                    entry["found_in_versions"] = [v_dir.name]
                    games[key] = entry
                else:
                    if v_dir.name not in games[key]["found_in_versions"]:
                        games[key]["found_in_versions"].append(v_dir.name)
                    if float(leg.get("edge", 0.0)) > float(games[key].get("edge", 0.0)):
                        versions = games[key]["found_in_versions"]
                        updated = dict(leg)
                        updated["found_in_versions"] = versions
                        games[key] = updated

    # Keep ALL BAM legs across all versions, sorted by version count then edge
    all_bam_legs = sorted(
        games.values(),
        key=lambda x: (len(x["found_in_versions"]), float(x.get("edge", 0.0))),
        reverse=True,
    )

    combined_tickets = build_combined_tickets(all_bam_legs, max_legs=MAX_LEGS_PER_TICKET)

    with open(UNIQUE_LEGS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_bam_legs, f, indent=2, ensure_ascii=False)

    with open(COMBINED_TICKETS_FILE, "w", encoding="utf-8") as f:
        json.dump(combined_tickets, f, indent=2, ensure_ascii=False)

    print(f"Scanned versions: {scanned_versions}")
    print(f"Total unique BAM legs across all versions: {len(all_bam_legs)}")
    print(f"Generated combined tickets: {len(combined_tickets)}")
    print(f"Saved outputs to: {MERGED_DIR}\n")

    for g in all_bam_legs:
        print(
            f"[{len(g['found_in_versions'])}x {g['found_in_versions']}] "
            f"{g['league']} | {g['match']} -> {g['pick']} @ {g['odds']:.2f} "
            f"(prob={g['prob']:.2f}, edge={g['edge']:.2%})"
        )


if __name__ == "__main__":
    main()