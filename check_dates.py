"""Shows the newest match dates the AUDITOR can see (it reads leagues_data directly).
Run inside a version folder (needs the latest auditor.py there):

    python check_dates.py                       newest match per country and league
    python check_dates.py "PSV Eindhoven"       also that team's last 5 matches
"""
import sys
import pandas as pd
from settings import DATA_DIR
import auditor

h = auditor.load_league_csvs(DATA_DIR)
print(f"data folder: {DATA_DIR}")
if h.empty:
    sys.exit("no readable matches found")
print(f"{len(h):,} matches, newest {h['date'].max():%d/%m/%Y}\n")

now = pd.Timestamp.now()
g = h.groupby(["country", "div"])["date"].max().sort_values().reset_index()
print(f"{'country':<14}{'league':<8}{'newest match':<14}days old")
for r in g.itertuples():
    flag = "  <-- STALE" if (now - r.date).days > auditor.MAX_STALE_DAYS else ""
    print(f"{r.country:<14}{r.div:<8}{r.date:%d/%m/%Y}    {(now - r.date).days}{flag}")

for team in sys.argv[1:]:
    name = auditor._find_team(h, team)
    print(f"\n{team}: " + (f"not found in the CSVs" if not name else f"(CSV spelling: {name})"))
    if name:
        rows = auditor._team_rows(h, name)
        for m in rows[-5:][::-1]:
            print(f"  {m['date']:%d/%m/%Y}  {m['res']} {m['gf']}-{m['ga']} {'v' if m['home'] else '@'} {m['opp']}")
