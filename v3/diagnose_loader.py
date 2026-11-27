"""
diagnose_loader.py - find out why a season has few usable matches.

    python run.py v3 run diagnose_loader.py

PART A  reads the recent season files directly: how many rows, do the dates parse, are 1X2 and
        over/under odds filled?  (flags the worst files)
PART B  runs the real loader (load_all_csvs) on your whole data folder and shows, per season, how
        many rows survive each step, plus any recent file that contributes NO rows to the loaded data.

Send me the output if anything is flagged.
"""
import re
import warnings
from pathlib import Path

import pandas as pd

from settings import DATA_DIR

warnings.filterwarnings("ignore")
FIRST_SEASON = 2021                      # report seasons from here on
X12 = ["PSH", "B365H", "AvgH", "MaxH"]
OU = ["P>2.5", "PS>2.5", "Max>2.5", "Avg>2.5", "B365>2.5", "BbMx>2.5", "BbAv>2.5"]


def start_year(code: str) -> int:
    y = int(code[:2])
    return 1900 + y if y >= 80 else 2000 + y


def pct(series_or_df) -> int:
    return round(100.0 * float(series_or_df.mean())) if len(series_or_df) else 0


def part_a():
    from parquet import _parse_match_dates
    print("PART A - recent season files, read directly\n")
    rows = []
    for path in sorted(Path(DATA_DIR).rglob("*.csv")):
        m = re.match(r"^(\d{4})_", path.name)
        if not m or start_year(m.group(1)) < FIRST_SEASON:
            continue
        try:
            df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
        except Exception as e:
            rows.append({"file": path.name, "problem": f"cannot read: {e!r}"[:70]})
            continue
        df.columns = [c.strip().strip("\ufeff") for c in df.columns]
        if "HomeTeam" not in df.columns or "Date" not in df.columns:
            rows.append({"file": path.name, "problem": "no HomeTeam/Date columns"})
            continue
        dates = _parse_match_dates(df["Date"])
        def any_filled(cols):
            have = [c for c in cols if c in df.columns]
            return pct(df[have].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)) if have else 0
        rows.append({"file": path.name, "season": start_year(m.group(1)), "rows": len(df),
                     "dates_ok%": pct(dates.notna()), "played%": pct(pd.to_numeric(df.get("FTHG"), errors="coerce").notna()),
                     "1X2%": any_filled(X12), "O/U%": any_filled(OU),
                     "date_example": str(df["Date"].dropna().iloc[0]) if df["Date"].notna().any() else "-"})
    t = pd.DataFrame(rows)
    if t.empty:
        print("no season files found")
        return []
    ok = t[t.get("rows").notna()] if "rows" in t else t
    summary = ok.groupby("season").agg(files=("file", "count"), rows=("rows", "sum"), dates_ok=("dates_ok%", "mean"),
                                       played=("played%", "mean"), x12=("1X2%", "mean"), ou=("O/U%", "mean")).round(0)
    print(summary.rename(columns={"dates_ok": "dates_ok%", "played": "played%", "x12": "1X2%", "ou": "O/U%"}).to_string())
    flagged = ok[(ok["dates_ok%"] < 100) | (ok["1X2%"] < 80) | (ok["O/U%"] < 80)]
    if "problem" in t:
        print("\nfiles that could not be read at all:\n" + t[t["problem"].notna()][["file", "problem"]].to_string(index=False))
    if len(flagged):
        print(f"\nfiles with a problem ({len(flagged)}; worst 10):")
        print(flagged.sort_values(["dates_ok%", "O/U%", "1X2%"]).head(10).to_string(index=False))
    else:
        print("\nno file-level problems found in dates / 1X2 odds / O/U odds")
    return ok["file"].tolist()


def part_b(expected_files):
    import parquet as P
    import validation as V
    print("\n\nPART B - the real loader on the whole data folder\n")
    raw = P.load_all_csvs(DATA_DIR)
    played = raw["played"].astype(bool)
    def priced(cols):
        return raw[cols].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1)
    t = pd.DataFrame({"season": raw["season"], "rows": 1, "played": played.astype(int),
                      "1X2": (played & priced(["odds_H", "odds_D", "odds_A"])).astype(int),
                      "O/U": (played & priced(["ou_over", "ou_under"])).astype(int),
                      "usable": (played & V.valid_odds_mask(raw)).astype(int)}).groupby("season").sum()
    print(t[t.index >= FIRST_SEASON].to_string())
    loaded = set(raw["_source"].unique())
    missing = [f for f in expected_files if f not in loaded]
    if missing:
        print(f"\n{len(missing)} recent file(s) were readable in part A but contribute NO rows to the loaded data:")
        print("  " + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else ""))
        print("  -> reason is usually duplicate matches already in another file, or the date/team columns.")
    else:
        print("\nevery recent file contributes rows to the loaded data")


def main():
    print(f"DATA_DIR: {DATA_DIR}\n")
    part_b(part_a())


if __name__ == "__main__":
    main()
