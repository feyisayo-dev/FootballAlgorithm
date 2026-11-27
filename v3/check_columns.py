"""
check_columns.py - which odds columns exist in each season's CSVs, and how complete are they?

Run from the version folder (or: python run.py v3 run check_columns.py).

It answers two questions:
  1. Will the pipeline's valid-odds filter keep most matches of each season?
     (it needs 1X2 odds AND over/under 2.5 odds)
  2. Are CLOSING odds available? (not loaded yet; needed for closing-line-value in v4)

Numbers are the % of rows with a value, across all that season's files.
"""
import re
from pathlib import Path

import pandas as pd

from settings import DATA_DIR

GROUPS = {
    "1X2 odds (used)": ["PSH", "B365H", "AvgH", "MaxH"],
    "O/U 2.5 odds (used)": ["P>2.5", "PS>2.5", "Max>2.5", "Avg>2.5", "B365>2.5"],
    "1X2 CLOSING (not loaded yet)": ["PSCH", "B365CH", "AvgCH", "MaxCH"],
    "O/U CLOSING (not loaded yet)": ["PC>2.5", "AvgC>2.5", "MaxC>2.5", "B365C>2.5"],
}
WANTED = {c for cols in GROUPS.values() for c in cols} | {"HomeTeam", "AwayTeam", "FTHG", "FTAG"}


def start_year(code: str) -> int:
    """'9394' -> 1993, '2425' -> 2024 (so seasons sort in time order, not as text)."""
    y = int(code[:2])
    return 1900 + y if y >= 80 else 2000 + y


def season_code(path: Path):
    m = re.match(r"^(\d{4})_", path.name)
    return m.group(1) if m else None


def main():
    print(f"DATA_DIR: {DATA_DIR}")
    totals = {}      # season -> {"rows": n, "files": k, col: non-null count}
    for path in sorted(Path(DATA_DIR).rglob("*.csv")):
        code = season_code(path)
        if not code:
            continue
        try:
            df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False,
                             usecols=lambda c: c.strip().strip("\ufeff") in WANTED)
        except Exception:
            continue
        df.columns = [c.strip().strip("\ufeff") for c in df.columns]
        if not {"HomeTeam", "AwayTeam"} <= set(df.columns):
            continue
        t = totals.setdefault(code, {"rows": 0, "files": 0})
        t["rows"] += len(df)
        t["files"] += 1
        for col in df.columns:
            if col in WANTED and col not in ("HomeTeam", "AwayTeam"):
                t[col] = t.get(col, 0) + int(pd.to_numeric(df[col], errors="coerce").notna().sum())

    if not totals:
        print("no season CSVs (files named like 2425_E0.csv) found")
        return
    cols = [c for cols in GROUPS.values() for c in cols] + ["FTHG"]
    present = [c for c in cols if any(c in t for t in totals.values())]
    rows = []
    for code in sorted(totals, key=start_year):
        t = totals[code]
        rows.append({"season": code, "files": t["files"], "rows": t["rows"],
                     **{c: round(100.0 * t.get(c, 0) / t["rows"]) if c in t and t["rows"] else 0 for c in present}})
    table = pd.DataFrame(rows).set_index("season")
    print("\n% of rows with a value (0 = column missing or empty):\n")
    print(table.tail(8).to_string())
    print("\nreading it:")
    print("  - FTHG should be ~100 for finished seasons; the newest season is lower because matches are still to be played.")
    print("  - the valid-odds filter keeps a match only if it has 1X2 odds AND an O/U 2.5 price (any column of each group).")
    closing = [c for c in GROUPS["1X2 CLOSING (not loaded yet)"] + GROUPS["O/U CLOSING (not loaded yet)"] if c in present]
    print(f"  - closing-odds columns present: {closing if closing else 'none'}")


if __name__ == "__main__":
    main()
