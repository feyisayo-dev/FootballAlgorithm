"""
euro.py - Champions League / Europa League / Conference League results for v5.

football-data.co.uk only has domestic leagues, so without this the model never sees a European
match: rest days ignore midweek games, and teams from different leagues are compared only
through Elo that never crossed a league boundary. With results loaded here:

  * Elo is updated by European matches too, and a LEAGUE-STRENGTH offset per domestic league is
    learned online from the cross-league results (parquet.build_elo_with_streaks).
  * h_/a_rest_days include European games, h_/a_euro_hangover means "played in Europe in the
    last 4 days", and h_/a_euro_last30 counts European games in the last 30 days.

Data lives in ONE place shared by every version:  ../shared/european_data/
    euro_results.csv     date,comp,season,home,away,hg,ag   (names as the SOURCE writes them)
    euro_team_map.json   source name -> football-data.co.uk name, or null for a club outside our leagues

Commands
    python euro.py fetch --from 2018 --to 2025 [--comps CL]   football-data.org v4 API; key in FOOTBALL_DATA_ORG_KEY
    python euro.py import results.csv --comp EL              any CSV with date / home / away / home goals / away goals
    python euro.py map                                        auto-match names, then edit the JSON for the rest
    python euro.py status

Sources (check them yourself; none of this was reachable from the build machine):
  * football-data.org: free tier includes the Champions League ("CL"); other competitions may need a paid tier.
  * openfootball (GitHub): plain-text match files. Convert to CSV and use `import`.
  * API-Football: broader coverage, limited free requests. Export to CSV and use `import`.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHARED = Path(os.getenv("SPORTY_SHARED_DIR") or (HERE.parent / "shared"))
EURO_DIR = Path(os.getenv("SPORTY_EURO_DIR") or (SHARED / "european_data" if SHARED.is_dir() else HERE / "european_data"))
RESULTS = EURO_DIR / "euro_results.csv"
TEAM_MAP = EURO_DIR / "euro_team_map.json"
COLUMNS = ["date", "comp", "season", "home", "away", "hg", "ag"]
HANGOVER_DAYS = 4

_STOP = {"fc", "cf", "sc", "afc", "fk", "sk", "ac", "ssc", "as", "sv", "vfb", "vfl", "tsg", "bv", "rc", "rcd",
         "cd", "ud", "sd", "ogc", "losc", "psv", "club", "de", "calcio", "1", "04", "05", "1899", "1900", "1909", "1913"}
# names that no string similarity will ever match (source name -> football-data.co.uk name)
ALIASES = {
    "fc bayern munchen": "Bayern Munich", "bayern munchen": "Bayern Munich", "fc internazionale milano": "Inter",
    "internazionale": "Inter", "ac milan": "Milan", "paris saint germain": "Paris SG", "paris sg": "Paris SG",
    "manchester united": "Man United", "manchester city": "Man City", "tottenham hotspur": "Tottenham",
    "wolverhampton wanderers": "Wolves", "newcastle united": "Newcastle", "west ham united": "West Ham",
    "borussia monchengladbach": "M'gladbach", "bayer 04 leverkusen": "Leverkusen", "bayer leverkusen": "Leverkusen",
    "eintracht frankfurt": "Ein Frankfurt", "club atletico de madrid": "Ath Madrid", "atletico madrid": "Ath Madrid",
    "athletic club": "Ath Bilbao", "real sociedad de futbol": "Sociedad", "real sociedad": "Sociedad",
    "real betis balompie": "Betis", "olympique de marseille": "Marseille", "olympique lyonnais": "Lyon",
    "stade rennais": "Rennes", "sporting clube de portugal": "Sp Lisbon", "sporting cp": "Sp Lisbon",
    "sport lisboa e benfica": "Benfica", "fc porto": "Porto", "sporting braga": "Sp Braga", "sc braga": "Sp Braga",
    "psv eindhoven": "PSV Eindhoven", "afc ajax": "Ajax", "feyenoord rotterdam": "Feyenoord", "az alkmaar": "AZ Alkmaar",
    "club brugge kv": "Club Brugge", "rsc anderlecht": "Anderlecht", "krc genk": "Genk", "galatasaray sk": "Galatasaray",
    "fenerbahce sk": "Fenerbahce", "besiktas jk": "Besiktas", "celtic fc": "Celtic", "rangers fc": "Rangers",
    "ss lazio": "Lazio", "as roma": "Roma", "ssc napoli": "Napoli", "juventus fc": "Juventus", "atalanta bc": "Atalanta",
    "rb leipzig": "RB Leipzig", "1 fc union berlin": "Union Berlin", "vfb stuttgart": "Stuttgart",
}


def _norm(name: str) -> str:
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", plain).split())


def _key(name: str) -> str:
    return "".join(w for w in _norm(name).split() if w not in _STOP) or _norm(name).replace(" ", "")


# ──────────────────────────────────────────────────────────────────────────── #
# storage
# ──────────────────────────────────────────────────────────────────────────── #

def _season_of(d: pd.Series) -> pd.Series:
    return np.where(d.dt.month >= 7, d.dt.year, d.dt.year - 1).astype(int)


def read_results() -> pd.DataFrame:
    if not RESULTS.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(RESULTS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home", "away", "hg", "ag"])
    df["hg"], df["ag"] = df["hg"].astype(int), df["ag"].astype(int)
    return df[COLUMNS]


def write_results(new: pd.DataFrame) -> int:
    EURO_DIR.mkdir(parents=True, exist_ok=True)
    old = read_results()
    allr = pd.concat([old, new[COLUMNS]], ignore_index=True)
    allr["date"] = pd.to_datetime(allr["date"])
    allr = (allr.sort_values("date")
                .drop_duplicates(subset=["date", "home", "away"], keep="last")
                .reset_index(drop=True))
    allr.assign(date=allr["date"].dt.strftime("%Y-%m-%d %H:%M")).to_csv(RESULTS, index=False)
    return len(allr) - len(old)


def read_map() -> dict:
    if TEAM_MAP.exists():
        return json.loads(TEAM_MAP.read_text(encoding="utf-8"))
    return {}


# ──────────────────────────────────────────────────────────────────────────── #
# sources
# ──────────────────────────────────────────────────────────────────────────── #

def fetch_football_data_org(seasons, comps=("CL",), key: str | None = None) -> pd.DataFrame:
    """football-data.org v4: GET /v4/competitions/{code}/matches?season=YYYY with X-Auth-Token.
    Uses the 90-minute score (regularTime) for matches that went to extra time or penalties."""
    key = key or os.getenv("FOOTBALL_DATA_ORG_KEY", "")
    if not key:
        raise SystemExit("Set FOOTBALL_DATA_ORG_KEY in .env (free key from football-data.org).")
    rows = []
    for comp in comps:
        for s in seasons:
            url = f"https://api.football-data.org/v4/competitions/{comp}/matches?season={int(s)}&status=FINISHED"
            req = urllib.request.Request(url, headers={"X-Auth-Token": key})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.loads(r.read().decode("utf-8"))
            except Exception as e:
                print(f"  {comp} {s}: failed ({e}) - your tier may not include this competition/season")
                time.sleep(6.5)
                continue
            n = 0
            for m in data.get("matches", []):
                sc = m.get("score", {}) or {}
                ft = sc.get("regularTime") if sc.get("duration") not in (None, "REGULAR") and sc.get("regularTime") else sc.get("fullTime")
                if not ft or ft.get("home") is None or ft.get("away") is None:
                    continue
                rows.append({"date": m["utcDate"], "comp": comp, "season": int(s),
                             "home": (m.get("homeTeam") or {}).get("name"), "away": (m.get("awayTeam") or {}).get("name"),
                             "hg": int(ft["home"]), "ag": int(ft["away"])})
                n += 1
            print(f"  {comp} {s}: {n} finished matches")
            time.sleep(6.5)                     # free tier: 10 requests per minute
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df):
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(None)
    return df


def import_csv(path: str, comp: str, date_col=None, home_col=None, away_col=None, hg_col=None, ag_col=None) -> pd.DataFrame:
    """Any CSV. Column names are guessed (Date/date, HomeTeam/home/Team 1, FTHG/hg/home_goals, ...)
    unless given. A single 'score' / 'FT' column like '2-1' also works."""
    raw = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in raw.columns}

    def pick(given, *cands):
        if given:
            return given
        for c in cands:
            if c in cols:
                return cols[c]
        return None

    dc = pick(date_col, "date", "datetime", "utcdate", "kickoff")
    hc = pick(home_col, "hometeam", "home", "team 1", "team1", "home_team")
    ac = pick(away_col, "awayteam", "away", "team 2", "team2", "away_team")
    gh = pick(hg_col, "fthg", "hg", "home_goals", "home_score")
    ga = pick(ag_col, "ftag", "ag", "away_goals", "away_score")
    if not (dc and hc and ac):
        raise SystemExit(f"could not find date/home/away columns in {list(raw.columns)}; pass --date-col etc.")
    out = pd.DataFrame({"date": pd.to_datetime(raw[dc], errors="coerce", dayfirst=True),
                        "home": raw[hc].astype(str).str.strip(), "away": raw[ac].astype(str).str.strip()})
    if gh and ga:
        out["hg"], out["ag"] = pd.to_numeric(raw[gh], errors="coerce"), pd.to_numeric(raw[ga], errors="coerce")
    else:
        sc = pick(None, "score", "ft", "result", "full_time")
        if not sc:
            raise SystemExit("no goal columns and no score column found")
        g = raw[sc].astype(str).str.extract(r"(\d+)\s*[-:]\s*(\d+)")
        out["hg"], out["ag"] = pd.to_numeric(g[0], errors="coerce"), pd.to_numeric(g[1], errors="coerce")
    out = out.dropna(subset=["date", "hg", "ag"])
    out["comp"] = comp
    out["season"] = _season_of(out["date"])
    return out[COLUMNS]


# ──────────────────────────────────────────────────────────────────────────── #
# names
# ──────────────────────────────────────────────────────────────────────────── #

def auto_map(source_names, known: list, existing: dict | None = None) -> dict:
    """source name -> known domestic name (or None). Existing entries are kept (your edits win)."""
    m = dict(existing or {})
    by_key = {}
    for k in known:
        by_key.setdefault(_key(k), []).append(k)
    alias_ok = {a: v for a, v in ALIASES.items() if v in set(known)}
    for name in sorted(set(source_names)):
        if name in m:
            continue
        n = _norm(name)
        if n in alias_ok:
            m[name] = alias_ok[n]
            continue
        if name in known:
            m[name] = name
            continue
        hit = by_key.get(_key(name), [])
        if len(hit) == 1:
            m[name] = hit[0]
            continue
        close = difflib.get_close_matches(_key(name), list(by_key), n=2, cutoff=0.88)
        m[name] = by_key[close[0]][0] if len(close) == 1 and len(by_key[close[0]]) == 1 else None
    return m


# ──────────────────────────────────────────────────────────────────────────── #
# what the pipeline calls
# ──────────────────────────────────────────────────────────────────────────── #

def load_for(raw: pd.DataFrame, quiet: bool = False) -> pd.DataFrame:
    """European results ready for the pipeline, with team ids from `raw` (the domestic frame).

    Mapped clubs get their domestic home_id/away_id; clubs outside our leagues get stable ids above
    the domestic range and a league of 'XEU'. Returns columns date, comp, home_id, away_id, gh, ga,
    home_name, away_name (domestic name or the source name). Empty frame if there is no data."""
    res = read_results()
    if res.empty:
        return pd.DataFrame(columns=["date", "comp", "home_id", "away_id", "gh", "ga", "home_name", "away_name"])
    name_to_id = dict(zip(raw["HomeTeam"].astype(str), raw["home_id"]))
    name_to_id.update(dict(zip(raw["AwayTeam"].astype(str), raw["away_id"])))
    mp = read_map()
    unmapped = sorted({n for n in pd.concat([res["home"], res["away"]]) if n not in mp})
    if unmapped:
        mp = auto_map(unmapped, sorted(name_to_id), mp)
    base = int(max(name_to_id.values())) + 1_000_000
    foreign = {}

    def ident(src):
        dom = mp.get(src)
        if dom and dom in name_to_id:
            return int(name_to_id[dom]), dom
        if src not in foreign:
            foreign[src] = base + len(foreign)
        return foreign[src], src

    h = res["home"].map(ident)
    a = res["away"].map(ident)
    out = pd.DataFrame({"date": res["date"], "comp": res["comp"],
                        "home_id": [x[0] for x in h], "away_id": [x[0] for x in a],
                        "gh": res["hg"].astype(float), "ga": res["ag"].astype(float),
                        "home_name": [x[1] for x in h], "away_name": [x[1] for x in a]})
    # nothing from the future of the domestic frame (a live run must not see later European results)
    out = out[out["date"] <= raw["date"].max() + pd.Timedelta(days=1)].sort_values("date").reset_index(drop=True)
    if not quiet:
        mapped = sum(1 for n in set(res["home"]) | set(res["away"]) if mp.get(n) in name_to_id)
        print(f"      European results: {len(out):,} matches, {mapped} clubs mapped to our leagues, "
              f"{len(foreign)} clubs outside them")
    return out


def apply_context(feats: pd.DataFrame, euro: pd.DataFrame) -> pd.DataFrame:
    """Overwrite h_/a_rest_days and h_/a_euro_hangover with versions that count European games,
    and add h_/a_euro_last30. Only European matches STRICTLY before kickoff are used."""
    if euro is None or euro.empty:
        for s in ("h", "a"):
            feats[f"{s}_euro_last30"] = np.float32(0)
        return feats
    long = pd.concat([euro[["date", "home_id"]].rename(columns={"home_id": "team_id"}),
                      euro[["date", "away_id"]].rename(columns={"away_id": "team_id"})], ignore_index=True)
    by_team = {t: np.sort(g["date"].to_numpy("datetime64[ns]")) for t, g in long.groupby("team_id")}
    feats = feats.copy()
    dates = pd.to_datetime(feats["date"]).to_numpy("datetime64[ns]")
    for side, col in (("h", "home_id"), ("a", "away_id")):
        ids = feats[col].to_numpy()
        since = np.full(len(feats), np.inf)
        last30 = np.zeros(len(feats), dtype=np.float32)
        for t in np.intersect1d(np.unique(ids), np.fromiter(by_team.keys(), dtype=ids.dtype)):
            rows = np.where(ids == t)[0]
            ed = by_team[t]
            pos = np.searchsorted(ed, dates[rows], side="left")       # European games strictly before
            has = pos > 0
            prev = ed[np.maximum(pos - 1, 0)]
            gap = (dates[rows] - prev) / np.timedelta64(1, "D")
            since[rows[has]] = gap[has]
            lo = np.searchsorted(ed, dates[rows] - np.timedelta64(30, "D"), side="left")
            last30[rows] = (pos - lo).astype(np.float32)
        rest_col = f"{side}_rest_days"
        if rest_col in feats:
            euro_rest = np.clip(since, 2, 21)
            feats[rest_col] = np.minimum(feats[rest_col].to_numpy(float), euro_rest).astype(np.float32)
        feats[f"{side}_euro_hangover"] = (since <= HANGOVER_DAYS).astype(np.float32)
        feats[f"{side}_euro_last30"] = last30
    for s in ("h", "a"):
        w = f"{s}_winter_fatigue"
        if w in feats and f"{s}_is_winter" in feats:
            feats[w] = ((feats[f"{s}_is_winter"] == 1) & (feats[f"{s}_rest_days"] <= 3)).astype(np.float32)
    return feats


# ──────────────────────────────────────────────────────────────────────────── #
# CLI
# ──────────────────────────────────────────────────────────────────────────── #

def _known_names() -> list:
    sys.path.insert(0, str(HERE))
    os.chdir(HERE)
    from settings import DATA_DIR
    from parquet import load_all_csvs
    raw = load_all_csvs(DATA_DIR)
    return sorted(set(raw["HomeTeam"].astype(str)) | set(raw["AwayTeam"].astype(str)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--from", dest="frm", type=int, required=True)
    f.add_argument("--to", type=int, required=True)
    f.add_argument("--comps", nargs="+", default=["CL"])
    i = sub.add_parser("import")
    i.add_argument("path")
    i.add_argument("--comp", required=True, help="CL, EL or ECL")
    for c in ("date", "home", "away", "hg", "ag"):
        i.add_argument(f"--{c}-col")
    sub.add_parser("map")
    sub.add_parser("status")
    a = ap.parse_args(argv)

    if a.cmd in ("fetch", "import"):
        sys.path.insert(0, str(HERE))
        try:
            from settings import load_env_file  # noqa: F401  (loads .env so the API key is visible)
        except Exception:
            pass
        df = (fetch_football_data_org(range(a.frm, a.to + 1), a.comps) if a.cmd == "fetch"
              else import_csv(a.path, a.comp, a.date_col, a.home_col, a.away_col, a.hg_col, a.ag_col))
        added = write_results(df)
        print(f"{added} new matches -> {RESULTS}. Next: python euro.py map")
    elif a.cmd == "map":
        res = read_results()
        if res.empty:
            raise SystemExit(f"no results in {RESULTS} yet")
        known = _known_names()
        mp = auto_map(pd.concat([res["home"], res["away"]]), known, read_map())
        EURO_DIR.mkdir(parents=True, exist_ok=True)
        TEAM_MAP.write_text(json.dumps(dict(sorted(mp.items())), indent=2, ensure_ascii=False), encoding="utf-8")
        missing = sorted(k for k, v in mp.items() if not v)
        print(f"{len(mp) - len(missing)} clubs mapped, {len(missing)} not mapped -> {TEAM_MAP}")
        if missing:
            print("Not mapped (fine for clubs outside our leagues; fix any that ARE in them by editing the JSON):")
            for n in missing:
                guess = difflib.get_close_matches(n, known, n=3, cutoff=0.5)
                print(f"   {n:<35} {'maybe: ' + ', '.join(guess) if guess else ''}")
    else:
        res = read_results()
        print(f"{RESULTS}: {len(res):,} matches")
        if len(res):
            print(res.groupby(["comp", "season"]).size().unstack(0).fillna(0).astype(int).to_string())
        mp = read_map()
        print(f"{TEAM_MAP}: {sum(1 for v in mp.values() if v)} mapped / {len(mp)} names")


if __name__ == "__main__":
    main()
