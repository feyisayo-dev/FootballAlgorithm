"""Run inside a version folder:  python check_data.py   (or: python check_data.py N1 "PSV Eindhoven")
Shows which CSVs your version really reads, and any other copies nearby."""
import sys
from pathlib import Path
import pandas as pd
from settings import DATA_DIR

div = sys.argv[1] if len(sys.argv) > 1 else "N1"
team = sys.argv[2] if len(sys.argv) > 2 else "PSV Eindhoven"
used = Path(DATA_DIR).resolve()
print(f"This version reads: {used}\n")

here = Path.cwd().resolve()
paths = set(used.rglob(f"*{div}*.csv")) | set(here.parent.rglob(f"*{div}*.csv"))
if not paths:
    print(f"No *{div}*.csv files found.")
for p in sorted(paths):
    tag = "READ  " if used in p.resolve().parents else "unused"
    try:
        d = pd.read_csv(p, encoding="latin-1", on_bad_lines="skip", low_memory=False)
        d.columns = [str(c).replace("ï»¿", "").strip() for c in d.columns]
        text = d["Date"].dropna().astype(str)
        date = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
        for fmt in ("%d/%m/%y", "%Y-%m-%d"):
            date = date.fillna(pd.to_datetime(text, format=fmt, errors="coerce"))
        mine = int(((d.get("HomeTeam") == team) | (d.get("AwayTeam") == team)).sum())
        span = f"{date.min():%d/%m/%Y} to {date.max():%d/%m/%Y}" if date.notna().any() else "NO READABLE DATES"
        print(f"[{tag}] {p}\n         rows {len(d)} | {team}: {mine} | {span} | unreadable dates {int(date.isna().sum())}"
              f" | sample Date: {text.iloc[0] if len(text) else '-'}")
    except Exception as exc:
        print(f"[{tag}] {p}\n         could not read: {exc!r}")
