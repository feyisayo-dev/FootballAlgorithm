
from pathlib import Path
import pandas as pd
from settings import DATA_DIR

print("DATA_DIR:", DATA_DIR)

for path in Path(DATA_DIR).rglob("*"):
    if path.suffix.lower() != ".csv":
        continue

    try:
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)

        if not {"HomeTeam", "AwayTeam", "Date"}.issubset(df.columns):
            print(f"SKIPPED SCHEMA: {path.name} | {list(df.columns[:10])}")
            continue

        dates = pd.to_datetime(
            df["Date"], dayfirst=True, errors="coerce"
        )

        if dates.notna().any():
            recent = dates[dates.dt.year >= 2025]

            if not recent.empty:
                print(f"\n{path.name}")
                print("Rows:", len(df))
                print("Date range:", dates.min(), "to", dates.max())
                print("2025+ rows:", len(recent))

                print("Score columns:",
                      [c for c in ["FTHG", "FTAG", "HG", "AG"]
                       if c in df.columns])

                print("Odds columns:",
                      [c for c in ["PSH", "PSD", "PSA",
                                   "B365H", "B365D", "B365A",
                                   "AvgH", "AvgD", "AvgA",
                                   "MaxH", "MaxD", "MaxA"]
                       if c in df.columns])

    except Exception as e:
        print("FAILED:", path.name, repr(e))
