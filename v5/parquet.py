import io
import json
import os
import time
import itertools
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import joblib

from settings import OUTPUT_DIR, PQ_DIR

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────── #
# PROGRESS HELPERS
# ──────────────────────────────────────────────────────────────────────────── #

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

def _pbar(iterable, desc="", total=None, **kw):
    if _tqdm is not None:
        return _tqdm(iterable, desc=desc, total=total, **kw)
    return _plain_pbar(iterable, desc, total)

def _plain_pbar(iterable, desc, total):
    total = total if total is not None else (len(iterable) if hasattr(iterable, "__len__") else None)
    step = max(1, total // 10) if total else 5000
    t0 = time.time()
    for n, item in enumerate(iterable, 1):
        yield item
        if n % step == 0 or n == total:
            pct = f"{n / total:.0%} " if total else ""
            print(f"   {desc}: {pct}({n:,}/{total:,}) {time.time() - t0:.0f}s" if total
                  else f"   {desc}: {n:,} done {time.time() - t0:.0f}s", flush=True)

def _lgb_progress(label: str, every: int = 100, quiet: bool = False):
    def _cb(env):
        if quiet:
            return
        it = env.iteration + 1
        if it % every == 0:
            print(f"      {label}: round {it}/{env.end_iteration}", flush=True)
    _cb.order = 30
    return _cb

def _with_lgb_threads(params: dict) -> dict:
    n = os.environ.get("LGB_NUM_THREADS")
    if n:
        params = dict(params)
        params["num_threads"] = max(1, int(n))
    return params

# ──────────────────────────────────────────────────────────────────────────── #
# CONFIG
# ──────────────────────────────────────────────────────────────────────────── #

USE_H2H = False

# ── EXPERIMENTAL TACTICS (initial defaults; overwritten by the sweep) ──
ENABLE_STYLE_CLASH = True
ENABLE_FORTRESS = False
ENABLE_DESPERATION = False
ENABLE_EURO_HANGOVER = False

# staking constants + pain-penalty logic live in staking.py (shared with bet.py / grader.py)
from staking import BANKROLL_START, MIN_BET, KELLY_FRACTION, MAX_BET_FRAC

TRAIN_START = 2014
TEST_START = 2018
TEST_END = 2026

# Selection vs. evaluation split (the sweep may only ever see INNER_VAL_SEASONS)
INNER_VAL_SEASONS  = [2021, 2022]
OUTER_TEST_SEASONS = [2023, 2024, 2025]   # untouched until the final report

# ── Toggle-sweep config ──
SWEEP_FAST = True                # fast approximate training during sweep
SWEEP_MIN_BETS = 10              # combos with fewer bets fall back to baseline
SWEEP_FINALIZE_TOP_N = 2         # re-run top-N in full mode to confirm
SWEEP_WORKERS = None             # None = auto (min(n_combos, cpu_count)); 1 = sequential

XG_THRESH = {
    "MIN_PROB_OU": 0.70,
    "MIN_PROB_HOME": 0.70,
    "MIN_PROB_AWAY": 0.70,
    "MAX_EDGE": 999.0,
    "MIN_EDGE_OU": 0.03,
    "MIN_EDGE_1X2": 0.12,
    "MAX_ODDS": 2.80,
}

CLF_THRESH = {
    "MIN_PROB_OU": 0.60,
    "MIN_PROB_DC": 0.70,
    "MIN_PROB_HOME": 0.45,
    "MIN_PROB_AWAY": 0.45,
    "MAX_EDGE": 999.0,
    "MIN_EDGE_OU": 0.03,
    "MIN_EDGE_DC": 0.03,
    "MIN_EDGE_1X2": 0.02,
    "MAX_ODDS": 3.50,
}

# ── v5 xG tier (goalmodel.py). False = the v4 independent-Poisson tier with XG_THRESH. ──
USE_V5_MATHS = True
V5_THRESH = {
    "MIN_EDGE": 0.02,     # expected value at the offered price, on the BLENDED probability
    "Z_SE": 1.0,          # ... and it must exceed this many standard errors of itself
    "MAX_ODDS": 3.50,
    "MIN_PROB": 0.25,
}
V5_MARKETS = ("H", "A", "1X", "X2", "OVER25")
OOF_PATH = Path("./pipeline_state/oof_goal_predictions.parquet")
V5_PARAMS_PATH = Path(OUTPUT_DIR) / "v5_params.json"

IMPACT_WEIGHTS = {
    "games_rating": 1.0, "goals_total": 0.35, "goals_assists": 0.25, "passes_key": 0.04,
    "dribbles_success": 0.03, "duels_won": 0.01, "tackles_interceptions": 0.02,
    "fouls_committed": -0.02, "cards_yellow": -0.10, "cards_red": -0.60,
}

WEB_CHECK_ENABLED = False
USE_LLM = False

# ──────────────────────────────────────────────────────────────────────────── #
# MUTABLE TOGGLE CONFIG (A/B testable at runtime)
# ──────────────────────────────────────────────────────────────────────────── #

_ACTIVE_TOGGLES = {
    "STYLE_CLASH":   ENABLE_STYLE_CLASH,
    "FORTRESS":      ENABLE_FORTRESS,
    "DESPERATION":   ENABLE_DESPERATION,
    "EURO_HANGOVER": ENABLE_EURO_HANGOVER,
}
_TOGGLE_KEYS = list(_ACTIVE_TOGGLES.keys())

def _set_toggles(cfg: dict):
    """Apply a subset of toggles. Safe to call multiple times."""
    for k, v in cfg.items():
        if k in _ACTIVE_TOGGLES:
            _ACTIVE_TOGGLES[k] = bool(v)

def load_best_toggles(path=None) -> dict:
    """bet.py calls this on startup to pick up the sweep's winning config."""
    path = Path(path) if path else Path(OUTPUT_DIR) / "best_toggles.json"
    if not path.exists():
        print(f"⚠️  {path} not found — using module defaults: {_ACTIVE_TOGGLES}")
        return dict(_ACTIVE_TOGGLES)
    with open(path) as f:
        cfg = json.load(f)
    _set_toggles(cfg)
    print(f"✅ Loaded best toggles: {_ACTIVE_TOGGLES}")
    return dict(_ACTIVE_TOGGLES)

# ──────────────────────────────────────────────────────────────────────────── #
# 1. CSV LOADING
# ──────────────────────────────────────────────────────────────────────────── #

_DATE_FORMATS = ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d.%m.%Y", "%d-%m-%Y", "%Y/%m/%d")


def _parse_match_dates(dates: pd.Series) -> pd.Series:
    """Try each known layout in order (first success wins), then a day-first fallback.
    The first three layouts and their order are exactly what the loader always used."""
    s = dates.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in _DATE_FORMATS:
        todo = out.isna()
        if not todo.any():
            break
        out[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    todo = out.isna()
    if todo.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out[todo] = pd.to_datetime(s[todo], dayfirst=True, errors="coerce")
    return out


def _read_csv_text(path: str) -> pd.DataFrame:
    """Football-data files are a mix of UTF-8 (many with a BOM) and Windows-1252. Decode each file properly.
    Reading a BOM as Latin-1 turns the first header 'Div' into 'ï»¿Div', which silently lost the Div column."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-8-sig")          # also strips a BOM when there is one
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return pd.read_csv(io.StringIO(text), on_bad_lines="skip", low_memory=False)


def load_all_csvs(data_dir: str) -> pd.DataFrame:
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory '{data_dir}' not found.")

    frames, skipped_schema, failed = [], [], []
    csv_paths = [(os.path.join(root, fn), fn) for root, _, fnames in os.walk(data_dir)
                 for fn in fnames if fn.endswith(".csv")]
    for path, fn in _pbar(csv_paths, desc="Reading CSVs"):
        try:
            df = _read_csv_text(path)
            df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
            df.columns = [c.replace("\ufeff", "").replace("ï»¿", "").strip() for c in df.columns]
            if "HomeTeam" not in df.columns or "AwayTeam" not in df.columns:
                skipped_schema.append(fn)
                continue
            df = df.dropna(subset=["HomeTeam", "AwayTeam"])
            if df.empty:
                failed.append((fn, "no rows left after dropping missing team names"))
                continue
            df["_source"] = fn
            frames.append(df)
        except Exception as e:
            failed.append((fn, repr(e)[:100]))
            continue

    if skipped_schema:
        print(f"      skipped {len(skipped_schema)} file(s) without HomeTeam/AwayTeam columns (e.g. {skipped_schema[0]})")
    if failed:
        print(f"      WARNING: {len(failed)} file(s) could not be used: " + "; ".join(f"{n}: {e}" for n, e in failed[:3]))
    raw = pd.concat(frames, ignore_index=True, sort=False)

    raw["date"] = _parse_match_dates(raw["Date"])

    if "Time" in raw.columns:
        t = pd.to_timedelta(raw["Time"].astype(str).str.strip() + ":00", errors="coerce")
        raw["date"] = raw["date"] + t.fillna(pd.Timedelta(hours=15))
    else:
        raw["date"] = raw["date"] + pd.Timedelta(hours=15)

    bad_dates = raw["date"].isna()
    if bad_dates.any():
        by_file = raw.loc[bad_dates, "_source"].value_counts()
        print(f"      WARNING: {int(bad_dates.sum())} row(s) dropped because the Date could not be parsed. Files: "
              + ", ".join(f"{k} ({v})" for k, v in by_file.head(5).items())
              + f" | example value: {raw.loc[bad_dates, 'Date'].iloc[0]!r}")
    raw = raw[raw["date"].notna()].copy()
    raw["season"] = np.where(raw["date"].dt.month >= 7, raw["date"].dt.year, raw["date"].dt.year - 1).astype(int)
    raw = raw[raw["season"] >= TRAIN_START].copy()
    # division: the Div column, else the league code in the file name (2425_E0.csv -> E0), else UNK
    name_div = raw["_source"].str.extract(r"^\d{4}_([A-Za-z0-9]+)\.csv$")[0]
    div = raw["Div"] if "Div" in raw.columns else pd.Series(np.nan, index=raw.index)
    raw["div"] = div.fillna(name_div).fillna("UNK").astype(str).str.strip()

    raw["gh"] = pd.to_numeric(raw.get("FTHG", raw.get("HG")), errors="coerce")
    raw["ga"] = pd.to_numeric(raw.get("FTAG", raw.get("AG")), errors="coerce")
    raw["played"] = raw["gh"].notna() & raw["ga"].notna()

    raw["result"] = np.where(raw["gh"] > raw["ga"], "H", np.where(raw["gh"] < raw["ga"], "A", "D"))
    raw.loc[~raw["played"], "result"] = np.nan
    raw["y"] = raw["result"].map({"H": 0, "D": 1, "A": 2}).astype("Int8")
    raw["y_ou"] = ((raw["gh"] + raw["ga"]) > 2).astype(int)

    referee = raw["Referee"] if "Referee" in raw.columns else pd.Series("Unknown", index=raw.index)
    raw["Referee"] = referee.fillna("Unknown").astype(str).str.strip().str.title()

    teams = sorted(set(raw["HomeTeam"].astype(str)) | set(raw["AwayTeam"].astype(str)))
    tmap = {t: i for i, t in enumerate(teams)}
    raw["home_id"] = raw["HomeTeam"].astype(str).map(tmap).astype(int)
    raw["away_id"] = raw["AwayTeam"].astype(str).map(tmap).astype(int)

    for src, dst in [("HS", "pm_hs"), ("AS", "pm_as"), ("HST", "pm_hst"), ("AST", "pm_ast"),
                      ("HC", "pm_hc"), ("AC", "pm_ac"), ("HF", "pm_hf"), ("AF", "pm_af"),
                      ("HY", "pm_hy"), ("AY", "pm_ay"), ("HR", "pm_hr"), ("AR", "pm_ar")]:
        raw[dst] = pd.to_numeric(raw.get(src), errors="coerce").astype("float32")

    for h, d, a, prefix in [("PSH", "PSD", "PSA", "pin"), ("B365H", "B365D", "B365A", "b365"),
                             ("AvgH", "AvgD", "AvgA", "avg"), ("MaxH", "MaxD", "MaxA", "max")]:
        for col, sfx in [(h, "_H"), (d, "_D"), (a, "_A")]:
            raw[f"open_{prefix}{sfx}"] = pd.to_numeric(raw.get(col), errors="coerce")

    def get_col(col_name):
        return pd.to_numeric(raw.get(col_name, pd.Series(dtype=float, index=raw.index)), errors="coerce")

    pin_o = get_col("PS>2.5").fillna(get_col("P>2.5"))
    max_o = get_col("BbMx>2.5").fillna(get_col("Max>2.5"))
    avg_o = get_col("BbAv>2.5").fillna(get_col("Avg>2.5"))
    raw["ou_over"] = pin_o.fillna(max_o).fillna(avg_o)

    pin_u = get_col("PS<2.5").fillna(get_col("P<2.5"))
    max_u = get_col("BbMx<2.5").fillna(get_col("Max<2.5"))
    avg_u = get_col("BbAv<2.5").fillna(get_col("Avg<2.5"))
    raw["ou_under"] = pin_u.fillna(max_u).fillna(avg_u)

    for side in ("_H", "_D", "_A"):
        raw[f"odds{side}"] = (raw[f"open_pin{side}"].fillna(raw[f"open_max{side}"])
                              .fillna(raw[f"open_avg{side}"])
                              .fillna(raw[f"open_b365{side}"]))

    # ── CLOSING PRICES (v4: needed for CLV and for the sharp-line benchmark) ──
    # Never used as model features (see feature_cols) - they are only known after kickoff.
    for side, pin, mx, av, b3 in (("_H", "PSCH", "MaxCH", "AvgCH", "B365CH"),
                                  ("_D", "PSCD", "MaxCD", "AvgCD", "B365CD"),
                                  ("_A", "PSCA", "MaxCA", "AvgCA", "B365CA")):
        raw[f"close{side}"] = (get_col(pin).fillna(get_col(mx)).fillna(get_col(av)).fillna(get_col(b3)))

    raw["close_over"] = get_col("PC>2.5").fillna(get_col("MaxC>2.5")).fillna(get_col("AvgC>2.5"))
    raw["close_under"] = get_col("PC<2.5").fillna(get_col("MaxC<2.5")).fillna(get_col("AvgC<2.5"))

    key = raw["div"] + "|" + raw["date"].dt.strftime("%Y-%m-%d") + "|" + raw["HomeTeam"].astype(str) + "|" + raw["AwayTeam"].astype(str)
    dup = key.duplicated(keep="first")
    if dup.any():
        by_file = raw.loc[dup, "_source"].value_counts()
        print(f"      removed {int(dup.sum()):,} duplicate match rows (same division/date/teams). Most from: "
              + ", ".join(f"{k} ({v})" for k, v in by_file.head(4).items()))
    raw = raw[~dup].copy()

    raw = raw.sort_values(["date", "div"]).reset_index(drop=True)
    raw["match_id"] = np.arange(len(raw))
    return raw

# ──────────────────────────────────────────────────────────────────────────── #
# 2. CSV-BASED FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────────────────────── #

# ── v5 Elo ──
ELO_MARGIN = True        # scale K by goal margin: 1 (0-1 goals), 1.5 (2), (11+N)/8 (N>=3)
ELO_LEAGUE_HA = True     # home advantage per league, learned online, instead of one global 65
ELO_HA_K = 0.75          # learning rate of the per-league home advantage
ELO_LS_K = 4.0           # learning rate of the league-strength offset (European matches only)
ELO_STATE: dict = {}     # home_adv / league_strength / team_league after the last build (read by predict_match)


def _margin_mult(gd: float) -> float:
    gd = abs(gd)
    return 1.0 if gd <= 1 else (1.5 if gd == 2 else (11.0 + gd) / 8.0)


def build_elo_with_streaks(df: pd.DataFrame, k_base: float = 25.0, home_adv: float = 65.0,
                            start: float = 1500.0, euro: pd.DataFrame = None) -> Tuple[pd.DataFrame, Dict[int, float]]:
    """Pre-match Elo for every row of df (domestic matches, played or not).

    v5: goal-margin K, per-league home advantage, and - when `euro` (from euro.load_for) is given -
    European matches update team ratings and a per-league STRENGTH offset. A team's league is the
    division of its latest played domestic match. Rows where a team plays outside its own league
    (European fixtures, cross-league predictions) get that offset in elo_home/elo_away/elo_diff;
    for ordinary domestic rows the offset is zero, so domestic features are unchanged by it.
    All updates use only matches strictly earlier in the event stream."""
    ordered = df.sort_values("date", kind="mergesort")
    n_dom = len(ordered)
    home = ordered["home_id"].to_numpy()
    away = ordered["away_id"].to_numpy()
    y = ordered["y"].to_numpy()
    div = ordered["div"].astype(str).to_numpy()
    gd = (pd.to_numeric(ordered["gh"], errors="coerce") - pd.to_numeric(ordered["ga"], errors="coerce")).to_numpy()
    dates = pd.to_datetime(ordered["date"]).to_numpy("datetime64[ns]")

    has_euro = euro is not None and len(euro) > 0
    if has_euro:
        e_dates = pd.to_datetime(euro["date"]).to_numpy("datetime64[ns]")
        e_h, e_a = euro["home_id"].to_numpy(), euro["away_id"].to_numpy()
        e_gd = (euro["gh"] - euro["ga"]).to_numpy(float)
        # merged event order: by time; on a tie the European match comes first (it was midweek)
        all_dates = np.concatenate([e_dates, dates])
        kind = np.concatenate([np.ones(len(euro), np.int8), np.zeros(n_dom, np.int8)])
        pos = np.concatenate([np.arange(len(euro)), np.arange(n_dom)])
        order = np.lexsort((1 - kind, all_dates))
        events = [(int(kind[o]), int(pos[o])) for o in order]
    else:
        events = [(0, i) for i in range(n_dom)]

    ratings: Dict[int, float] = {}
    loss_streaks: Dict[int, int] = {}
    ha: Dict[str, float] = {}
    ls: Dict[str, float] = {}
    team_league: Dict[int, str] = {}
    elo_h = np.empty(n_dom, dtype=np.float32)
    elo_a = np.empty(n_dom, dtype=np.float32)

    def update(h_id, a_id, s_h, e_h, mult):
        rh, ra = ratings.get(h_id, start), ratings.get(a_id, start)
        k_h = k_base * mult * (1.0 + 0.20 * min(loss_streaks.get(h_id, 0), 4))
        k_a = k_base * mult * (1.0 + 0.20 * min(loss_streaks.get(a_id, 0), 4))
        ratings[h_id] = rh + k_h * (s_h - e_h)
        ratings[a_id] = ra + k_a * ((1.0 - s_h) - (1.0 - e_h))
        loss_streaks[h_id] = 0 if s_h == 1.0 else loss_streaks.get(h_id, 0) + 1
        loss_streaks[a_id] = 0 if s_h == 0.0 else loss_streaks.get(a_id, 0) + 1

    for kind_i, i in _pbar(events, desc="Elo ratings", total=len(events), mininterval=1.0):
        if kind_i == 1:                                  # European match: updates only
            h_id, a_id = int(e_h[i]), int(e_a[i])
            lh, la = team_league.get(h_id, "XEU"), team_league.get(a_id, "XEU")
            rh, ra = ratings.get(h_id, start), ratings.get(a_id, start)
            ha_e = float(np.mean(list(ha.values()))) if ha else home_adv
            exp_h = 1.0 / (1.0 + 10.0 ** (-((rh + ls.get(lh, 0.0) + ha_e) - (ra + ls.get(la, 0.0))) / 400.0))
            s_h = 1.0 if e_gd[i] > 0 else (0.5 if e_gd[i] == 0 else 0.0)
            update(h_id, a_id, s_h, exp_h, _margin_mult(e_gd[i]) if ELO_MARGIN else 1.0)
            if lh != la:
                ls[lh] = ls.get(lh, 0.0) + ELO_LS_K * (s_h - exp_h)
                ls[la] = ls.get(la, 0.0) - ELO_LS_K * (s_h - exp_h)
            continue

        h_id, a_id, dv = int(home[i]), int(away[i]), div[i]
        played = not pd.isna(y[i])
        if played:                                       # a played domestic match defines the team's league
            team_league[h_id] = dv
            team_league[a_id] = dv
        rh, ra = ratings.get(h_id, start), ratings.get(a_id, start)
        off_h = ls.get(team_league.get(h_id, dv), 0.0) - ls.get(dv, 0.0)
        off_a = ls.get(team_league.get(a_id, dv), 0.0) - ls.get(dv, 0.0)
        elo_h[i], elo_a[i] = rh + off_h, ra + off_a
        if not played:
            continue
        h_adv = ha.setdefault(dv, home_adv) if ELO_LEAGUE_HA else home_adv
        exp_h = 1.0 / (1.0 + 10.0 ** (-((rh + h_adv) - ra) / 400.0))
        s_h = 1.0 if y[i] == 0 else (0.5 if y[i] == 1 else 0.0)
        mult = _margin_mult(gd[i]) if (ELO_MARGIN and np.isfinite(gd[i])) else 1.0
        update(h_id, a_id, s_h, exp_h, mult)
        if ELO_LEAGUE_HA:
            ha[dv] = h_adv + ELO_HA_K * (s_h - exp_h)

    ELO_STATE.clear()
    ELO_STATE.update(home_adv=dict(ha), league_strength=dict(ls), team_league=dict(team_league),
                     n_euro=int(len(euro)) if has_euro else 0)
    elo_df = pd.DataFrame({
        "match_id": ordered["match_id"].to_numpy(), "elo_home": elo_h, "elo_away": elo_a,
        "elo_diff": (elo_h - elo_a).astype(np.float32),
    })
    return elo_df, ratings


def build_feature_matrix(raw: pd.DataFrame, pq_dir: str = None, euro: pd.DataFrame = None, quiet: bool = False):
    """The ONE feature builder used by stage 1, bet.py and predict_match.py (they used to repeat it).
    euro=None loads European results from euro.py's shared folder (empty -> no European context)."""
    import euro as _euro
    if euro is None:
        euro = _euro.load_for(raw, quiet=quiet)
    elo_df, final_ratings = build_elo_with_streaks(raw, euro=euro)
    feats = assemble_features(raw, elo_df)
    feats = feats.merge(build_contextual_features(raw, elo_df), on="match_id", how="left")
    feats = feats.merge(compute_league_entropy_features(raw), on="match_id", how="left")
    feats = attach_parquet_layer(feats, raw, pq_dir or PQ_DIR)
    feats = build_advanced_tactical_features(feats)
    feats = _euro.apply_context(feats, euro)
    return feats, final_ratings

def build_form(df: pd.DataFrame, windows: Tuple[int, ...] = (5, 10)) -> pd.DataFrame:
    played = df[df["played"]].copy()

    def side(is_home: bool):
        me = "home" if is_home else "away"
        return pd.DataFrame({
            "match_id": played["match_id"].to_numpy(), "date": played["date"].to_numpy(),
            "team_id": played[f"{me}_id"].to_numpy(),
            "gf": played["gh" if is_home else "ga"].to_numpy(), "ga": played["ga" if is_home else "gh"].to_numpy(),
            "sf": played[f"pm_{'hs' if is_home else 'as'}"].to_numpy(), "sa": played[f"pm_{'as' if is_home else 'hs'}"].to_numpy(),
            "stf": played[f"pm_{'hst' if is_home else 'ast'}"].to_numpy(), "sta": played[f"pm_{'ast' if is_home else 'hst'}"].to_numpy(),
            "is_home": np.uint8(1 if is_home else 0),
        })

    long = pd.concat([side(True), side(False)], ignore_index=True)
    long["gd"] = long["gf"] - long["ga"]
    long["pts"] = np.where(long["gd"] > 0, 3.0, np.where(long["gd"] == 0, 1.0, 0.0))
    long["won"] = (long["gd"] > 0).astype(float)
    long["xg_proxy"] = (long["stf"].fillna(0) * 0.28) + ((long["sf"].fillna(0) - long["stf"].fillna(0)).clip(lower=0) * 0.03)
    long["xga_proxy"] = (long["sta"].fillna(0) * 0.28) + ((long["sa"].fillna(0) - long["sta"].fillna(0)).clip(lower=0) * 0.03)
    long = long.sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)

    roll_cols = ["gf", "ga", "gd", "pts", "won", "sf", "sa", "stf", "sta", "xg_proxy", "xga_proxy"]
    g = long.groupby("team_id", sort=False)
    lagged = g[roll_cols].shift(1).astype(np.float32)
    pieces = [pd.DataFrame({"match_id": long["match_id"], "is_home": long["is_home"]})]
    for w in windows:
        r = lagged.groupby(long["team_id"]).rolling(w, min_periods=3).mean().reset_index(level=0, drop=True).sort_index()
        r.columns = [f"{c}_r{w}" for c in roll_cols]
        pieces.append(r.astype(np.float32))

    form = pd.concat(pieces, axis=1)
    home_form = form[form["is_home"] == 1].drop(columns=["is_home"]).rename(columns={c: f"h_{c}" for c in form.columns if c != "match_id"})
    away_form = form[form["is_home"] == 0].drop(columns=["is_home"]).rename(columns={c: f"a_{c}" for c in form.columns if c != "match_id"})

    merged = df[["match_id"]].merge(home_form, on="match_id", how="left").merge(away_form, on="match_id", how="left")
    for c in roll_cols:
        for w in windows:
            hcol, acol = f"h_{c}_r{w}", f"a_{c}_r{w}"
            if hcol in merged.columns and acol in merged.columns:
                merged[f"d_{c}_r{w}"] = (merged[hcol] - merged[acol]).astype(np.float32)
    return merged

def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    odds = df[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
    valid_1x2 = np.isfinite(odds).all(axis=1)
    valid_mask = valid_1x2.copy()
    if valid_1x2.any():
        valid_mask[valid_1x2] = (odds[valid_1x2] > 1.0).all(axis=1)

    # v5: Shin de-margining (removes more margin from longshots) instead of dividing by the sum
    from goalmodel import shin as _shin
    raw_prob = np.full_like(odds, np.nan)
    if valid_mask.any():
        raw_prob[valid_mask] = _shin(odds[valid_mask])

    mkt_overround = np.where(valid_mask, (1.0 / np.where(valid_mask[:, None], odds, 1.0)).sum(axis=1) - 1.0, np.nan)

    out = pd.DataFrame({
        "match_id": df["match_id"].to_numpy(), "mkt_H": raw_prob[:, 0].astype(np.float32),
        "mkt_D": raw_prob[:, 1].astype(np.float32), "mkt_A": raw_prob[:, 2].astype(np.float32),
        "has_odds": valid_mask.astype(np.uint8), "mkt_overround": mkt_overround.astype(np.float32),
    })
    out["mkt_fav_margin"] = (out["mkt_H"] - out["mkt_A"]).astype(np.float32)

    ou_over, ou_under = df["ou_over"].to_numpy(dtype=np.float64), df["ou_under"].to_numpy(dtype=np.float64)
    valid_ou = np.isfinite(ou_over) & np.isfinite(ou_under)
    if valid_ou.any():
        valid_ou[valid_ou] = (ou_over[valid_ou] > 1.0) & (ou_under[valid_ou] > 1.0)

    mkt_over = np.full(len(df), np.nan, dtype=np.float32)
    if valid_ou.any():
        mkt_over[valid_ou] = _shin(np.column_stack([ou_over[valid_ou], ou_under[valid_ou]]))[:, 0].astype(np.float32)

    out["mkt_OU_over"], out["mkt_OU_under"] = mkt_over, 1.0 - mkt_over
    return out

def build_referee_form(df: pd.DataFrame) -> pd.DataFrame:
    df_ref = df[["match_id", "date", "Referee", "gh", "ga", "pm_hf", "pm_af", "pm_hy", "pm_ay", "pm_hr", "pm_ar", "y"]].copy()
    df_ref["total_goals"] = df_ref["gh"] + df_ref["ga"]
    df_ref["total_fouls"] = df_ref["pm_hf"].fillna(0) + df_ref["pm_af"].fillna(0)
    df_ref["total_cards"] = df_ref["pm_hy"].fillna(0) + df_ref["pm_ay"].fillna(0) + df_ref["pm_hr"].fillna(0) + df_ref["pm_ar"].fillna(0)
    df_ref["home_win"] = (df_ref["y"] == 0).fillna(False).astype(int)

    df_ref = df_ref.sort_values(["date", "match_id"])
    grouped = df_ref.groupby("Referee")
    df_ref["ref_avg_goals"] = grouped["total_goals"].transform(lambda x: x.shift().expanding().mean()).fillna(2.6)
    df_ref["ref_avg_fouls"] = grouped["total_fouls"].transform(lambda x: x.shift().expanding().mean()).fillna(22.0)
    df_ref["ref_avg_cards"] = grouped["total_cards"].transform(lambda x: x.shift().expanding().mean()).fillna(3.5)
    df_ref["ref_hw_pct"] = grouped["home_win"].transform(lambda x: x.shift().expanding().mean()).fillna(0.45)
    return df_ref[["match_id", "ref_avg_goals", "ref_avg_fouls", "ref_avg_cards", "ref_hw_pct"]]

def build_h2h_features(df: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    p = df[df["played"]].sort_values("date").copy()
    lo = np.minimum(p["home_id"].to_numpy(), p["away_id"].to_numpy())
    hi = np.maximum(p["home_id"].to_numpy(), p["away_id"].to_numpy())
    p["pair"] = lo * 1_000_000 + hi

    p["h2h_gd_low"] = np.where(p["home_id"] < p["away_id"], p["gh"] - p["ga"], p["ga"] - p["gh"])
    p["h2h_tot"] = p["gh"] + p["ga"]
    p["h2h_draw"] = (p["result"] == "D").astype(np.float32)

    g = p.groupby("pair", sort=False)
    p["h2h_n"]          = g.cumcount()
    p["h2h_gd_r"]       = g["h2h_gd_low"].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
    p["h2h_goals_r"]    = g["h2h_tot"].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
    p["h2h_draw_rate"]  = g["h2h_draw"].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())

    for c in ("h2h_gd_r", "h2h_goals_r", "h2h_draw_rate"):
        p[c] = p[c].astype(np.float32)

    return p[["match_id", "h2h_n", "h2h_gd_r", "h2h_goals_r", "h2h_draw_rate"]]

def assemble_features(df: pd.DataFrame, elo_df: pd.DataFrame) -> pd.DataFrame:
    form = build_form(df)
    mkt = build_market_features(df)
    ref = build_referee_form(df)

    feats = df[["match_id", "date", "season", "div", "home_id", "away_id", "HomeTeam", "AwayTeam",
                "Referee", "gh", "ga", "y", "y_ou", "played", "odds_H", "odds_D", "odds_A",
                "ou_over", "ou_under",
                "close_H", "close_D", "close_A", "close_over", "close_under",   # v4: CLV / sharp line
                "result"]].copy()
    feats = (feats.merge(elo_df, on="match_id", how="left")
                  .merge(form, on="match_id", how="left")
                  .merge(mkt, on="match_id", how="left")
                  .merge(ref, on="match_id", how="left"))
    feats["div_code"] = feats["div"].astype("category")

    feats["total_match_goals"] = feats["gh"] + feats["ga"]
    # leak-safe: sort by time, expanding mean of strictly earlier timestamps only
    _tmp = feats[["match_id", "div", "date", "total_match_goals"]].sort_values(["date", "match_id"])
    _lag = _tmp.groupby("div")["total_match_goals"].transform(lambda x: x.shift().expanding().mean())
    _lag = _lag.groupby([_tmp["div"], _tmp["date"]]).transform("first")
    feats["league_avg_goals"] = (
        feats[["match_id"]].merge(
            pd.DataFrame({"match_id": _tmp["match_id"].to_numpy(), "v": _lag.to_numpy()}),
            on="match_id", how="left")["v"].fillna(2.6).astype(np.float32).to_numpy()
    )
    feats = feats.drop(columns=["total_match_goals"])
    if USE_H2H:
        feats = feats.merge(build_h2h_features(df), on="match_id", how="left")
    return feats

# ──────────────────────────────────────────────────────────────────────────── #
# 2b. CONTEXTUAL FEATURES
# ──────────────────────────────────────────────────────────────────────────── #

def build_contextual_features(df: pd.DataFrame, elo_df: pd.DataFrame) -> pd.DataFrame:
    base = df[["match_id", "date", "season", "div", "home_id", "away_id", "gh", "ga"]].merge(elo_df, on="match_id")

    def side_history(is_home: bool):
        pfx, opp_pfx = ("home_", "away_") if is_home else ("away_", "home_")
        side = base[["match_id", "date", "season", "div", f"{pfx}id", f"{opp_pfx}id",
                     f"elo_{pfx.strip('_')}", f"elo_{opp_pfx.strip('_')}"]].copy()
        side.columns = ["match_id", "date", "season", "div", "team_id", "opp_id", "elo", "opp_elo"]
        side["is_home"] = 1 if is_home else 0
        side["gf"] = base["gh"] if is_home else base["ga"]
        side["ga"] = base["ga"] if is_home else base["gh"]
        side["pts"] = np.where(side["gf"] > side["ga"], 3.0, np.where(side["gf"] == side["ga"], 1.0, 0.0))
        return side

    long_hist = pd.concat([side_history(True), side_history(False)]).sort_values(["team_id", "date"])
    long_hist["all_time_matches"] = long_hist.groupby("team_id").cumcount().astype(np.float32)
    long_hist["season_matches"] = long_hist.groupby(["team_id", "season"]).cumcount()
    long_hist["rest_days"] = long_hist.groupby("team_id")["date"].diff().dt.days.fillna(14).clip(lower=2, upper=21).astype(np.float32)
    long_hist["is_winter"] = long_hist["date"].dt.month.isin([12, 1]).astype(np.float32)

    long_hist["prev_div"] = long_hist.groupby("team_id")["div"].shift(1)
    long_hist["euro_hangover"] = ((long_hist["prev_div"] != long_hist["div"]) & (long_hist["prev_div"].notna()) & (long_hist["rest_days"] <= 4)).astype(np.float32)

    long_hist["rolling_pts_20"] = long_hist.groupby("team_id")["pts"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).sum())
    long_hist["home_pts"] = np.where(long_hist["is_home"] == 1, long_hist["pts"], 0.0)
    long_hist["rolling_home_pts_20"] = long_hist.groupby("team_id")["home_pts"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).sum())
    long_hist["fortress_ratio"] = (long_hist["rolling_home_pts_20"] / long_hist["rolling_pts_20"].clip(lower=1.0)).astype(np.float32)

    long_hist["season_pts"] = long_hist.groupby(["team_id", "season"])["pts"].transform(lambda s: s.shift(1).expanding().sum()).fillna(0)
    league_standings = long_hist.groupby(["div", "season", "date"])
    long_hist["league_min_pts"] = league_standings["season_pts"].transform("min")
    long_hist["league_p25_pts"] = league_standings["season_pts"].transform(lambda x: x.quantile(0.25))

    long_hist["desperation_scrapper"] = (
        (long_hist["season_matches"] >= 30) &
        (long_hist["season_pts"] <= long_hist["league_p25_pts"]) &
        (long_hist["season_pts"] >= long_hist["league_min_pts"] + 3.0)
    ).astype(np.float32)

    league_elo = long_hist.groupby(["div", "date"])["elo"].mean().reset_index(name="league_mean_elo")
    long_hist = long_hist.merge(league_elo, on=["div", "date"], how="left")
    long_hist["opp_elo_vs_mean"] = (long_hist["opp_elo"] - long_hist["league_mean_elo"]).astype(np.float32)

    drop_cols = ["date", "season", "div", "team_id", "opp_id", "elo", "opp_elo", "league_mean_elo",
                 "is_home", "gf", "ga", "pts", "prev_div", "home_pts", "rolling_pts_20",
                 "rolling_home_pts_20", "season_pts", "league_min_pts", "league_p25_pts"]

    home_ctx = long_hist[long_hist["is_home"] == 1].drop(columns=drop_cols)
    home_ctx.columns = ["match_id"] + [f"h_{c}" for c in home_ctx.columns if c != "match_id"]
    away_ctx = long_hist[long_hist["is_home"] == 0].drop(columns=drop_cols)
    away_ctx.columns = ["match_id"] + [f"a_{c}" for c in away_ctx.columns if c != "match_id"]

    ctx_df = base[["match_id"]].merge(home_ctx, on="match_id").merge(away_ctx, on="match_id")

    ctx_df["d_experience"] = (ctx_df["h_all_time_matches"] - ctx_df["a_all_time_matches"]).astype(np.float32)
    ctx_df["h_early_season_trap"] = ((ctx_df["h_season_matches"] < 6) & (ctx_df["h_opp_elo_vs_mean"] < -75)).astype(np.float32)
    ctx_df["a_early_season_trap"] = ((ctx_df["a_season_matches"] < 6) & (ctx_df["a_opp_elo_vs_mean"] < -75)).astype(np.float32)
    ctx_df["h_winter_fatigue"] = ((ctx_df["h_is_winter"] == 1) & (ctx_df["h_rest_days"] <= 3)).astype(np.float32)
    ctx_df["a_winter_fatigue"] = ((ctx_df["a_is_winter"] == 1) & (ctx_df["a_rest_days"] <= 3)).astype(np.float32)
    return ctx_df

# ──────────────────────────────────────────────────────────────────────────── #
# 2c. LEAGUE ENTROPY / VARIANCE PRICING
# ──────────────────────────────────────────────────────────────────────────── #

def compute_league_entropy_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """League-wide rolling features. Each value only uses matches from STRICTLY earlier
    timestamps: the first row of every (div, date) group is taken, so same-day results
    never leak into other same-day fixtures."""
    df = raw_df.sort_values(["date", "match_id"]).copy()
    fav_lost = ((df["odds_H"] < df["odds_A"]) & (df["gh"] <= df["ga"])) | \
               ((df["odds_A"] < df["odds_H"]) & (df["ga"] <= df["gh"]))
    df["fav_upset"] = fav_lost.astype(float).where(df["gh"].notna() & df["ga"].notna())  # unplayed -> NaN, not 0
    df["tot_goals"] = df["gh"] + df["ga"]

    g = df.groupby("div")
    upset = g["fav_upset"].transform(lambda s: s.shift(1).rolling(60, min_periods=20).mean())
    mean_g = g["tot_goals"].transform(lambda s: s.shift(1).rolling(60, min_periods=20).mean())
    var_g = g["tot_goals"].transform(lambda s: s.shift(1).rolling(60, min_periods=20).var())
    disp = var_g / mean_g.clip(lower=0.5)

    key = [df["div"], df["date"]]
    df["league_upset_rate"] = upset.groupby(key).transform("first").fillna(0.40).astype(np.float32)
    df["league_dispersion"] = disp.groupby(key).transform("first").fillna(1.0).astype(np.float32)
    # renamed from div_overround: it is a per-MATCH bookmaker margin, not a league statistic
    df["match_overround_1x2"] = (
        ((1.0 / df["odds_H"]) + (1.0 / df["odds_D"]) + (1.0 / df["odds_A"]) - 1.0)
        .clip(lower=0.01, upper=0.25)
    ).astype(np.float32)
    return df[["match_id", "league_upset_rate", "league_dispersion", "match_overround_1x2"]]

# ──────────────────────────────────────────────────────────────────────────── #
# 2d. PARQUET LAYER
# ──────────────────────────────────────────────────────────────────────────── #

def build_crosswalk(csv_df: pd.DataFrame, pq_dir: str) -> pd.DataFrame:
    teams = pd.read_parquet(Path(pq_dir) / "teams.parquet")
    fixtures = pd.read_parquet(Path(pq_dir) / "fixtures.parquet")

    name_map = teams.dropna(subset=["fd_name"]).set_index("fd_name")["id"].to_dict()
    fx = fixtures.copy()
    fx["date_only"] = pd.to_datetime(fx["date_utc"]).dt.date

    csv = csv_df.copy()
    csv["date_only"] = csv["date"].dt.date
    csv["home_pq_id"] = csv["HomeTeam"].astype(str).map(name_map)
    csv["away_pq_id"] = csv["AwayTeam"].astype(str).map(name_map)

    merged = csv.dropna(subset=["home_pq_id", "away_pq_id"]).merge(
        fx[["id", "date_only", "home_team_id", "away_team_id", "goals_home", "goals_away"]],
        left_on=["date_only", "home_pq_id", "away_pq_id"],
        right_on=["date_only", "home_team_id", "away_team_id"], how="inner",
    )
    merged = merged[(merged["gh"] == merged["goals_home"]) & (merged["ga"] == merged["goals_away"])]
    merged = merged.drop_duplicates(subset=["match_id"])

    coverage = len(merged) / len(csv_df) if len(csv_df) else 0.0
    print(f"crosswalk: {len(merged):,}/{len(csv_df):,} matches resolved ({coverage:.1%} coverage)")
    Path(OUTPUT_DIR).mkdir(exist_ok=True, parents=True)
    with open(Path(OUTPUT_DIR) / "crosswalk_coverage.json", "w") as f:
        json.dump({"matched": len(merged), "total": len(csv_df), "coverage_pct": round(coverage * 100, 2)}, f, indent=2)
    if coverage < 0.70:
        print("WARNING: coverage under 70% — most lineup/tactical features will be 0-filled noise for the uncovered rows.")

    return merged[["match_id", "id"]].rename(columns={"id": "fixture_id"})

def build_player_lineup_features(pq_dir: str, window: int = 10) -> pd.DataFrame:
    fps_path, fp_path, fx_path = (Path(pq_dir) / n for n in
                                   ("fixture_players_stats_flat.parquet", "fixture_players.parquet", "fixtures.parquet"))
    if not (fps_path.exists() and fp_path.exists() and fx_path.exists()):
        print("parquet player files missing — skipping lineup-strength layer entirely.")
        return pd.DataFrame()

    import pyarrow.parquet as pq

    want = ["fixture_id", "player_id", "games_minutes"] + list(IMPACT_WEIGHTS)
    have = set(pq.read_schema(fps_path).names)
    fps = pd.read_parquet(fps_path, columns=[c for c in dict.fromkeys(want) if c in have])
    print(f"      player stats rows: {len(fps):,}", flush=True)

    impact = np.zeros(len(fps), dtype=np.float32)
    for col, w in IMPACT_WEIGHTS.items():
        if col in fps.columns:
            impact += pd.to_numeric(fps[col], errors="coerce").fillna(0).to_numpy(np.float32) * np.float32(w)
    mins = pd.to_numeric(fps["games_minutes"], errors="coerce").fillna(0).clip(lower=1).to_numpy(np.float32)
    slim = fps[["fixture_id", "player_id"]].copy()
    slim["impact_p90"] = impact * np.clip(np.float32(90.0) / mins, None, 3.0)
    del fps, impact, mins

    fp = pd.read_parquet(fp_path, columns=["fixture_id", "player_id", "team_id", "is_starter"])
    fixtures = pd.read_parquet(fx_path)[["id", "date_utc"]].rename(columns={"id": "fixture_id"})

    print("      merging + sorting players by date ...", flush=True)
    df = slim.merge(fp, on=["fixture_id", "player_id"], how="left")
    del slim, fp
    df = df.merge(fixtures, on="fixture_id", how="left")
    df = df.sort_values(["player_id", "date_utc"]).reset_index(drop=True)

    print("      rolling player ratings ...", flush=True)
    shifted = df.groupby("player_id")["impact_p90"].shift(1)
    roll = shifted.groupby(df["player_id"]).rolling(window, min_periods=2).mean().reset_index(level=0, drop=True).sort_index()
    df["player_rating_roll"] = roll.astype(np.float32)
    df["player_rating_roll"] = df.groupby("player_id")["player_rating_roll"].ffill()
    del shifted, roll

    starters = df.loc[df["is_starter"] == 1, ["fixture_id", "team_id", "player_rating_roll"]]
    del df

    print("      building starting-XI strength ...", flush=True)
    keys = ["fixture_id", "team_id"]
    xi = starters.groupby(keys)["player_rating_roll"].mean().rename("xi_strength").reset_index()
    top3 = (starters.sort_values("player_rating_roll", ascending=False, na_position="last")
                    .groupby(keys).head(3).groupby(keys)["player_rating_roll"].mean().rename("xi_top3").reset_index())
    xi = xi.merge(top3, on=keys, how="left")
    del starters, top3

    xi = xi.sort_values(["team_id", "fixture_id"])
    xi["team_baseline"] = xi.groupby("team_id")["xi_strength"].transform(lambda s: s.shift(1).expanding(min_periods=3).mean())
    xi["lineup_strength_delta"] = (xi["xi_strength"] - xi["team_baseline"]).astype(np.float32)
    xi["has_lineup_data"] = 1.0
    return xi

def build_leakfree_tactical_features(pq_dir: str, window: int = 5) -> pd.DataFrame:
    ms_path, fx_path = Path(pq_dir) / "match_stats.parquet", Path(pq_dir) / "fixtures.parquet"
    if not (ms_path.exists() and fx_path.exists()):
        print("parquet match_stats files missing — skipping tactical-pressure layer entirely.")
        return pd.DataFrame()

    ms = pd.read_parquet(ms_path)
    fx = pd.read_parquet(fx_path)[["id", "date_utc", "home_team_id", "away_team_id"]].rename(columns={"id": "fixture_id"})
    ms = ms.merge(fx, on="fixture_id", how="inner")

    tactical_metrics = ["shots_total", "shots_inside_box", "shots_on_goal", "blocked_shots", "corners", "possession", "pass_accuracy"]

    def make_long(is_home: bool):
        pfx, opp_pfx = ("home_", "away_") if is_home else ("away_", "home_")
        side = pd.DataFrame({
            "fixture_id": ms["fixture_id"], "date_utc": ms["date_utc"],
            "team_id": ms[f"{pfx}team_id"], "is_home": 1 if is_home else 0,
        })
        for m in tactical_metrics:
            side[f"t_{m}"] = pd.to_numeric(ms.get(f"{pfx}{m}"), errors="coerce")
            side[f"t_opp_{m}"] = pd.to_numeric(ms.get(f"{opp_pfx}{m}"), errors="coerce")
        return side

    long_stats = pd.concat([make_long(True), make_long(False)], ignore_index=True).sort_values(["team_id", "date_utc"]).reset_index(drop=True)

    cols_to_roll = [f"t_{m}" for m in tactical_metrics] + [f"t_opp_{m}" for m in tactical_metrics]
    g = long_stats.groupby("team_id")
    lagged = g[cols_to_roll].shift(1)
    rolled = lagged.groupby(long_stats["team_id"]).rolling(window, min_periods=2).mean().reset_index(level=0, drop=True)
    rolled.columns = [f"{c}_r{window}" for c in cols_to_roll]

    out = pd.concat([long_stats[["fixture_id", "team_id", "is_home"]], rolled.astype(np.float32)], axis=1)
    out["has_tactics_data"] = 1.0
    return out

def attach_parquet_layer(feats: pd.DataFrame, raw: pd.DataFrame, pq_dir: str = PQ_DIR) -> pd.DataFrame:
    if not os.path.exists(pq_dir):
        print(f"'{pq_dir}' not found — parquet layer skipped, training on CSV features only.")
        return feats

    crosswalk = build_crosswalk(raw, pq_dir)
    feats = feats.merge(crosswalk, on="match_id", how="left")

    lineups = build_player_lineup_features(pq_dir)
    tactics = build_leakfree_tactical_features(pq_dir)

    fx = pd.read_parquet(Path(pq_dir) / "fixtures.parquet")[["id", "home_team_id", "away_team_id"]].rename(columns={"id": "fixture_id"})
    feats = feats.merge(fx, on="fixture_id", how="left")

    if not lineups.empty:
        h_line = lineups.rename(columns={c: f"h_{c}" for c in lineups.columns if c not in ("fixture_id", "team_id")})
        a_line = lineups.rename(columns={c: f"a_{c}" for c in lineups.columns if c not in ("fixture_id", "team_id")})
        feats = feats.merge(h_line, left_on=["fixture_id", "home_team_id"], right_on=["fixture_id", "team_id"], how="left")
        feats = feats.merge(a_line, left_on=["fixture_id", "away_team_id"], right_on=["fixture_id", "team_id"], how="left", suffixes=("", "_away_drop"))
        for c in ["h_lineup_strength_delta", "a_lineup_strength_delta", "h_xi_strength", "a_xi_strength",
                  "h_xi_top3", "a_xi_top3", "h_has_lineup_data", "a_has_lineup_data"]:
            if c in feats.columns:
                feats[c] = feats[c].fillna(0)
        feats["d_lineup_strength"] = (feats["h_lineup_strength_delta"] - feats["a_lineup_strength_delta"]).astype(np.float32)
    else:
        feats["h_has_lineup_data"] = 0.0
        feats["a_has_lineup_data"] = 0.0

    if not tactics.empty:
        h_tac = tactics[tactics["is_home"] == 1].drop(columns=["is_home"])
        a_tac = tactics[tactics["is_home"] == 0].drop(columns=["is_home"])
        h_tac = h_tac.rename(columns={c: f"h_{c}" for c in h_tac.columns if c not in ("fixture_id", "team_id")})
        a_tac = a_tac.rename(columns={c: f"a_{c}" for c in a_tac.columns if c not in ("fixture_id", "team_id")})
        feats = feats.merge(h_tac, left_on=["fixture_id", "home_team_id"], right_on=["fixture_id", "team_id"], how="left")
        feats = feats.merge(a_tac, left_on=["fixture_id", "away_team_id"], right_on=["fixture_id", "team_id"], how="left", suffixes=("", "_tac_drop"))
        tac_cols = [c for c in feats.columns if c.startswith("h_t_") or c.startswith("a_t_") or c in ("h_has_tactics_data", "a_has_tactics_data")]
        for c in tac_cols:
            feats[c] = feats[c].fillna(0)
    else:
        feats["h_has_tactics_data"] = 0.0
        feats["a_has_tactics_data"] = 0.0

    drop_cols = [c for c in feats.columns if "_drop" in c or c in ("team_id", "home_team_id", "away_team_id", "fixture_id", "id")]
    feats = feats.drop(columns=drop_cols, errors="ignore")
    return feats

# ──────────────────────────────────────────────────────────────────────────── #
# 2e. ADVANCED TACTICAL PRESSURE & LINEUP-SHOCK ENGINEERING
# ──────────────────────────────────────────────────────────────────────────── #

def build_advanced_tactical_features(feats: pd.DataFrame) -> pd.DataFrame:
    def col(name):
        return feats[name] if name in feats.columns else pd.Series(0.0, index=feats.index, dtype=np.float32)

    for side in ("h", "a"):
        shots_box = col(f"{side}_t_shots_inside_box_r5")
        corners = col(f"{side}_t_corners_r5")
        blocked = col(f"{side}_t_blocked_shots_r5")
        possession = col(f"{side}_t_possession_r5")
        opp_shots_box = col(f"{side}_t_opp_shots_inside_box_r5")
        opp_corners = col(f"{side}_t_opp_corners_r5")
        gf = col(f"{side}_gf_r5")
        ga = col(f"{side}_ga_r5")
        xi_top3 = col(f"{side}_xi_top3")
        xi_strength = col(f"{side}_xi_strength")

        tap = (shots_box + corners + blocked).astype(np.float32)
        feats[f"{side}_TAP_r5"] = tap
        feats[f"{side}_attack_underperf_delta"] = (gf - (tap * 0.15)).astype(np.float32)
        feats[f"{side}_defense_bailout_ratio"] = ((opp_shots_box + opp_corners) / ga.clip(lower=1)).astype(np.float32)
        feats[f"{side}_poss_adj_lethality"] = (tap / possession.clip(lower=1)).astype(np.float32)
        feats[f"{side}_top_heavy_dependency"] = (xi_top3 - xi_strength).astype(np.float32)

    feats["d_TAP_r5"] = (feats["h_TAP_r5"] - feats["a_TAP_r5"]).astype(np.float32)
    feats["d_attack_underperf_delta"] = (feats["h_attack_underperf_delta"] - feats["a_attack_underperf_delta"]).astype(np.float32)

    # ── STYLE CLASH (Counter-Attack Vulnerability) ──
    feats["h_style_clash"] = ((feats["h_t_possession_r5"].fillna(50) - feats["a_t_possession_r5"].fillna(50)) * feats["a_poss_adj_lethality"].fillna(0)).astype(np.float32)
    feats["a_style_clash"] = ((feats["a_t_possession_r5"].fillna(50) - feats["h_t_possession_r5"].fillna(50)) * feats["h_poss_adj_lethality"].fillna(0)).astype(np.float32)
    feats["d_style_clash"] = (feats["h_style_clash"] - feats["a_style_clash"]).astype(np.float32)

    return feats

# ──────────────────────────────────────────────────────────────────────────── #
# 2f. FEATURE COLUMN SELECTION (reads _ACTIVE_TOGGLES at call time)
# ──────────────────────────────────────────────────────────────────────────── #

def feature_cols(df: pd.DataFrame, tier: str) -> List[str]:
    banned = {"match_id", "y", "y_ou", "gh", "ga", "played", "odds_H", "odds_D", "odds_A",
              "ou_over", "ou_under", "season", "home_id", "away_id", "result", "div_code",
              "fixture_id", "home_team_id", "away_team_id", "team_id", "id", "player_id",
              "close_H", "close_D", "close_A", "close_over", "close_under"}   # known only at kickoff

    if not _ACTIVE_TOGGLES["STYLE_CLASH"]:
        banned.update(["h_style_clash", "a_style_clash", "d_style_clash"])
    if not _ACTIVE_TOGGLES["FORTRESS"]:
        banned.update(["h_fortress_ratio", "a_fortress_ratio"])
    if not _ACTIVE_TOGGLES["DESPERATION"]:
        banned.update(["h_desperation_scrapper", "a_desperation_scrapper"])
    if not _ACTIVE_TOGGLES["EURO_HANGOVER"]:
        banned.update(["h_euro_hangover", "a_euro_hangover"])

    market_only = {
        "mkt_H", "mkt_D", "mkt_A", "has_odds", "mkt_overround", "mkt_fav_margin",
        "mkt_OU_over", "mkt_OU_under",
        "match_overround_1x2",   # per-match bookmaker margin
        "div_overround",         # legacy name, catch either way
        "league_upset_rate",     # built from historical bookmaker favourites
    }   # league_dispersion stays: it is goal-derived, not odds-derived
    cols = []
    for c in df.columns:
        if c in banned or c.startswith("pm_") or c.startswith("h_t_") or c.startswith("a_t_") \
           or c in ("HomeTeam", "AwayTeam", "Referee", "div", "date"):
            continue
        if tier == "XG" and c in market_only:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or c == "div_code":
            cols.append(c)
    return cols

# ──────────────────────────────────────────────────────────────────────────── #
# 3. TIER 2 — BLIND POISSON xG ENGINE
# ──────────────────────────────────────────────────────────────────────────── #

# v5: recent matches count more. Weight = 0.5 ** (age / half-life), age measured from the newest
# training match, so the weights never look past the training window. None switches it off.
TIME_DECAY_HALF_LIFE_DAYS = 730.0


def time_decay_weights(dates: pd.Series, half_life_days: float = None) -> np.ndarray:
    hl = TIME_DECAY_HALF_LIFE_DAYS if half_life_days is None else half_life_days
    d = pd.to_datetime(dates)
    if not hl or len(d) == 0:
        return np.ones(len(d))
    age = (d.max() - d).dt.total_seconds().to_numpy() / 86400.0
    return np.power(0.5, age / float(hl))


def train_poisson_xg(train: pd.DataFrame, test: pd.DataFrame, features: List[str],
                     rounds: int = 800, quiet: bool = False):
    params = _with_lgb_threads({
        "objective": "poisson", "metric": "poisson", "learning_rate": 0.05, "num_leaves": 31,
        "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "verbosity": -1, "seed": 42,
    })
    w = time_decay_weights(train["date"])
    if not quiet:
        print("    training xG home model ...", flush=True)
    m_h = lgb.train(params, lgb.Dataset(train[features], label=train["gh"], weight=w), num_boost_round=rounds,
                    callbacks=[_lgb_progress("xG home", quiet=quiet)])
    if not quiet:
        print("    training xG away model ...", flush=True)
    m_a = lgb.train(params, lgb.Dataset(train[features], label=train["ga"], weight=w), num_boost_round=rounds,
                    callbacks=[_lgb_progress("xG away", quiet=quiet)])
    return m_h.predict(test[features]), m_a.predict(test[features]), m_h, m_a

def bivariate_poisson_probs(xg_h: float, xg_a: float, max_g: int = None):
    """Independent-Poisson H/D/A/Over2.5 probabilities on a tail-sized, renormalised grid.
    (Name kept for compatibility; max_g is ignored.)"""
    xg_h = max(float(xg_h), 1e-6)
    xg_a = max(float(xg_a), 1e-6)
    n = max(15, int(poisson.isf(1e-10, xg_h)) + 2, int(poisson.isf(1e-10, xg_a)) + 2)
    idx = np.arange(n)
    joint = np.outer(poisson.pmf(idx, xg_h), poisson.pmf(idx, xg_a))
    s = joint.sum()
    if not np.isfinite(s) or s <= 0:
        return 1 / 3.0, 1 / 3.0, 1 / 3.0, 0.5
    joint /= s
    p_home = float(joint[np.tril_indices(n, k=-1)].sum())
    p_away = float(joint[np.triu_indices(n, k=1)].sum())
    p_draw = float(np.diag(joint).sum())
    p_over = float(joint[(idx[:, None] + idx[None, :]) >= 3].sum())
    return p_home, p_draw, p_away, p_over

# ──────────────────────────────────────────────────────────────────────────── #
# 4. TIER 1 — CALIBRATED CLASSIFIER
# ──────────────────────────────────────────────────────────────────────────── #

# Calibration layer: VECTOR SCALING (one scale + two class biases on the log-probabilities).
#
# The previous layer fitted three independent one-vs-rest logistic regressions on the raw
# probability with C=1e-2 and then renormalised. Measured walk-forward on the three outer
# folds (see ablation.py) that step COST the 1X2 classifier 0.037 log loss: 1.0340 with it
# vs 0.9969 without, against a market at 0.9939. The draw's slope collapsed to 0.18, the
# probability spread shrank threefold (0.163 -> 0.053), and the renormalisation undid what
# the fits had learned -- on its own validation window it made log loss worse in-sample
# (0.9877 -> 1.0285), which a real calibration can never do.
#
# Vector scaling is a proper multiclass calibration: p' = softmax(a * log p + b). It is
# stored as a small dict so bet.py needs no sklearn object, and the fit is float-exact.
CALIB_EPS = 1e-9
CALIB_L2 = 1e-6
CALIB_IDENTITY = {"kind": "identity"}


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def fit_vector_scaling_1x2(probs: np.ndarray, y: np.ndarray) -> dict:
    """Fit p' = softmax(a * log p + b) on (out-of-sample) probabilities. Returns a plain dict."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), CALIB_EPS, 1.0)
    logp = np.log(probs / probs.sum(axis=1, keepdims=True))
    y = np.asarray(y, dtype=int)
    n = len(y)

    def nll(w):
        z = w[0] * logp + np.array([0.0, w[1], w[2]])
        return -_log_softmax(z)[np.arange(n), y].mean() + CALIB_L2 * (w[1] ** 2 + w[2] ** 2)

    w = minimize(nll, x0=[1.0, 0.0, 0.0], method="L-BFGS-B").x
    return {"kind": "vector3", "a": float(w[0]), "b": [0.0, float(w[1]), float(w[2])]}


def apply_vector_scaling_1x2(probs: np.ndarray, calib) -> np.ndarray:
    """Apply a calibration dict (identity-safe) to (n, 3) probabilities."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), CALIB_EPS, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    if not calib or calib.get("kind") in (None, "identity"):
        return probs
    if calib.get("kind") != "vector3":
        raise ValueError(f"unknown 1X2 calibration kind: {calib.get('kind')!r}")
    z = calib["a"] * np.log(probs) + np.asarray(calib["b"], dtype=np.float64)
    return np.exp(_log_softmax(z))


def train_and_predict_calibrated(train: pd.DataFrame, test: pd.DataFrame, features: List[str],
                                  target: str, calibrate: bool = True,
                                  rounds: int = 2000, early_stop: int = 100,
                                  quiet: bool = False, val_frac: float = 0.15) -> np.ndarray:
    # Chronological split: the last val_frac of the training window (by date) is used for
    # early stopping + calibration. Features, labels and sample weights are all sliced from
    # the SAME date-sorted frame, so weights can never be misaligned.
    train = train.sort_values(["date", "match_id"], kind="mergesort")
    if target == "y":
        mkt = train[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(dtype=np.float64)
        w = np.nan_to_num(1.0 / np.clip(np.nanmax(mkt, axis=1), 0.2, 1.0), nan=1.0)
    else:
        mkt_over = train["mkt_OU_over"].to_numpy(dtype=np.float64)
        w = np.nan_to_num(1.0 / np.clip(mkt_over, 0.2, 1.0), nan=1.0)
    w = w * time_decay_weights(train["date"])

    X, y = train[features], train[target].to_numpy()
    if calibrate and len(train) > 1000:
        cut = int(len(train) * (1.0 - val_frac))
        X_tr, X_val = X.iloc[:cut], X.iloc[cut:]
        y_tr, y_val = y[:cut], y[cut:]
        w_tr, w_val = w[:cut], w[cut:]
    else:
        X_tr, X_val, y_tr, y_val = X, None, y, None
        w_tr, w_val = w, None

    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    dvalid = lgb.Dataset(X_val, label=y_val, weight=w_val, reference=dtrain) if X_val is not None else None

    if target == "y":
        params = _with_lgb_threads({
            "objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "learning_rate": 0.05,
            "num_leaves": 48, "min_data_in_leaf": 150, "feature_fraction": 0.7, "bagging_fraction": 0.85,
            "verbosity": -1, "seed": 42,
        })
    else:
        params = _with_lgb_threads({
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05, "num_leaves": 31,
            "min_data_in_leaf": 100, "feature_fraction": 0.7, "bagging_fraction": 0.8, "verbosity": -1, "seed": 42,
        })

    if not quiet:
        print(f"    training {'1X2' if target == 'y' else 'O/U'} model ...", flush=True)
    _cbs = [lgb.log_evaluation(0), _lgb_progress("1X2" if target == "y" else "O/U", quiet=quiet)]
    if dvalid is not None:
        _cbs.insert(0, lgb.early_stopping(early_stop, verbose=False))
    booster = lgb.train(params, dtrain, num_boost_round=rounds,
                         valid_sets=[dvalid] if dvalid is not None else None, callbacks=_cbs)

    proba_raw = booster.predict(test[features], num_iteration=booster.best_iteration)
    if target != "y":
        proba_raw = np.column_stack((1 - proba_raw, proba_raw))

    if calibrate and X_val is not None:
        val_preds = booster.predict(X_val, num_iteration=booster.best_iteration)
        if target == "y":
            return apply_vector_scaling_1x2(proba_raw, fit_vector_scaling_1x2(val_preds, y_val))
        # O/U 2.5: a Platt layer measured 0.0002 log loss WORSE than raw on the outer folds
        # (ablation.py), so the binary tier is left uncalibrated on purpose.
    return proba_raw

# ──────────────────────────────────────────────────────────────────────────── #
# 5. OPTIONAL WEB / LLM VERIFICATION
# ──────────────────────────────────────────────────────────────────────────── #

def check_team_news(team: str) -> str:
    if not WEB_CHECK_ENABLED:
        return "NOT_CHECKED"
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        return DuckDuckGoSearchRun().run(f"{team} injury news suspension latest squad update")[:500]
    except Exception as e:
        return f"CHECK_FAILED: {e}"

def llm_audit(context: str) -> Tuple[str, str]:
    from llm import ask, available
    if not USE_LLM or not available():
        return "NOT_CHECKED", "LLM audit disabled"
    try:
        text = ask(f"You are a betting risk auditor. Reply 'AGREE' or 'FLAG' then one sentence.\n\n{context}")
        return ("FLAG" if "FLAG" in text.upper() else "AGREE"), text[:500]
    except Exception as e:
        return "CHECK_FAILED", str(e)

# ──────────────────────────────────────────────────────────────────────────── #
# 6. UNIFIED WALK-FORWARD TELEMETRY SIMULATION
# ──────────────────────────────────────────────────────────────────────────── #

from staking import dynamic_adjust as _dynamic_adjust, league_trust as _league_trust

_V5_KEY = {"H": "H", "A": "A", "1X": "1X", "X2": "X2", "OVER25": "over25"}


def _v5_prepare(df_all: pd.DataFrame, quiet: bool = False):
    """Ratings for every match + the out-of-fold table joined with prices. None if v5 is off or no OOF."""
    if not USE_V5_MATHS:
        return None
    if not OOF_PATH.exists():
        print(f"⚠️  v5 maths needs {OOF_PATH} (stage 4). Falling back to the v4 xG tier for this run.")
        return None
    import goalmodel as G
    rt = G.ratings_for(df_all, G.DEFAULT_PARAMS)       # defaults: never tuned on the seasons being tested
    cols = ["match_id", "y", "odds_H", "odds_D", "odds_A", "ou_over", "ou_under",
            "close_H", "close_D", "close_A", "close_over", "close_under"]
    oof = (pd.read_parquet(OOF_PATH)[["match_id", "season", "gh", "ga", "mu_h", "mu_a"]]
           .merge(df_all[cols], on="match_id", how="inner").merge(rt, on="match_id", how="inner"))
    return {"rt": rt.set_index("match_id"), "oof": oof}


def _v5_season(v5, season: int, test: pd.DataFrame, xg_h, xg_a, quiet: bool = False):
    """Fit v5 params on OOF rows of seasons < season, then price the test fixtures."""
    import goalmodel as G
    fit = v5["oof"][v5["oof"]["season"] < season]
    if len(fit) < 3000:
        if not quiet:
            print(f"    v5: only {len(fit):,} out-of-fold rows before {season}; using v4 maths this season")
        return None
    P = G.fit_all(fit, quiet=quiet)
    rt = v5["rt"].reindex(test["match_id"].to_numpy())
    mf = G.model_frame(xg_h, xg_a, rt["rt_mu_h"].to_numpy(), rt["rt_mu_a"].to_numpy(),
                       rt["n_eff_h"].to_numpy(), rt["n_eff_a"].to_numpy(), P)
    B = G.blended_markets(mf, G.market_probs(test, "odds"), P)
    return {"P": P, "mf": mf, "B": B}


def _v5_pick(B: dict, i: int, prices: dict, edge_bump: float = 0.0):
    """Best market for row i by edge t-statistic, among those clearing every v5 gate.
    Returns (pick, odds, prob, edge, se_edge, t, reason)."""
    import goalmodel as G
    best, why = None, "No market cleared edge > max(min edge, z*SE)"
    for code in V5_MARKETS:
        o = prices.get(code)
        if o is None or not np.isfinite(o) or o <= 1.0:
            continue
        k = _V5_KEY[code]
        p, se = float(B[k][i]), float(B["se_" + k][i])
        edge, se_e, t = (float(x) for x in G.edge_stats(p, se, o))
        if o > V5_THRESH["MAX_ODDS"] or p < V5_THRESH["MIN_PROB"]:
            continue
        if edge <= V5_THRESH["MIN_EDGE"] + edge_bump or edge <= V5_THRESH["Z_SE"] * se_e:
            continue
        if best is None or t > best[5]:
            best = (code, o, p, edge, se_e, t, "Approved by v5 blended edge / SE filter")
    return best if best else ("NONE", 0.0, 0.0, 0.0, 0.0, 0.0, why)


def _won(pick: str, gh: int, ga: int) -> int:
    return int({"OVER25": gh + ga > 2, "UNDER25": gh + ga < 3, "H": gh > ga, "A": ga > gh,
                "1X": gh >= ga, "X2": ga >= gh}[pick])


def run_unified_simulation(df: pd.DataFrame, final_ratings: Dict[int, float],
                            output_subdir=None,
                            fast_mode: bool = False,
                            seasons_override=None,
                            quiet: bool = False,
                            write_diagnostics: bool = True):
    out_dir = Path(output_subdir) if output_subdir else Path(OUTPUT_DIR)
    out_dir.mkdir(exist_ok=True, parents=True)

    id_to_name: Dict[int, str] = {}
    id_to_name.update(dict(zip(df["away_id"], df["AwayTeam"])))
    id_to_name.update(dict(zip(df["home_id"], df["HomeTeam"])))

    v5 = _v5_prepare(df, quiet=quiet)       # ratings need EVERY match, so before the odds filter

    odds_cols = ["odds_H", "odds_D", "odds_A", "ou_over", "ou_under"]
    valid_mask = (
        df[odds_cols]
        .apply(pd.to_numeric, errors="coerce")
        .gt(1.0)
        .all(axis=1)
    )
    df = df[valid_mask].copy()

    features_xg  = [f for f in feature_cols(df, "XG")  if df[f].nunique() > 1 and not df[f].isna().all()]
    features_1x2 = [f for f in feature_cols(df, "1X2") if df[f].nunique() > 1 and not df[f].isna().all()]
    features_ou  = [f for f in feature_cols(df, "OU")  if df[f].nunique() > 1 and not df[f].isna().all()]

    all_feature_names = sorted(set(features_xg) | set(features_1x2) | set(features_ou))
    all_feature_names = [f for f in all_feature_names if f != "div_code"]

    seasons = sorted(df[df["played"]]["season"].unique())
    if seasons_override:
        test_seasons = [s for s in seasons_override if TEST_START <= s <= TEST_END]
    else:
        test_seasons = [s for s in seasons if TEST_START <= s <= TEST_END]

    if not test_seasons:
        if not quiet:
            print(f"⚠️  No test seasons available (requested={seasons_override}). Returning empty tel_df.")
        return pd.DataFrame(), features_xg, features_1x2, features_ou

    poisson_rounds = 250 if fast_mode else 800
    clf_rounds     = 500 if fast_mode else 2000
    clf_early      = 40  if fast_mode else 100

    bank_xg, bank_clf = BANKROLL_START, BANKROLL_START
    history_xg, history_clf = [], []
    league_mem_xg, league_mem_clf = {}, {}
    diagnostics = []
    telemetry = []

    if not quiet:
        print(f"walk-forward simulation, seasons {test_seasons[0]}-{test_seasons[-1]} "
              f"(fast={fast_mode}, xg_rounds={poisson_rounds}, clf_rounds={clf_rounds}) ...")

    for s in test_seasons:
        train = df[(df["season"] < s) & df["played"]].copy()
        test = df[(df["season"] == s) & df["played"]].copy()
        if len(train) < 500 or test.empty:
            continue

        if not quiet:
            print(f"  season {s}/{s+1}: train={len(train):,} rows ({train['season'].min()}-{s-1}), test={len(test):,} fixtures")

        xg_h_arr, xg_a_arr, _, _ = train_poisson_xg(
            train, test, features_xg, rounds=poisson_rounds, quiet=quiet)
        proba_1x2 = train_and_predict_calibrated(train, test, features_1x2, target="y",
                                                  calibrate=True, rounds=clf_rounds, early_stop=clf_early,
                                                  quiet=quiet)
        proba_ou = train_and_predict_calibrated(train, test, features_ou, target="y_ou",
                                                 calibrate=True, rounds=clf_rounds, early_stop=clf_early,
                                                 quiet=quiet)

        test = test.reset_index(drop=True)
        v5s = _v5_season(v5, s, test, xg_h_arr, xg_a_arr, quiet=quiet) if v5 is not None else None

        if quiet:
            iter_range = range(len(test))
        else:
            iter_range = _pbar(range(len(test)), desc=f"  season {s} matches",
                               total=len(test), leave=False, mininterval=1.0)

        for i in iter_range:
            row = test.iloc[i]
            gh, ga = int(row["gh"]), int(row["ga"])
            tot = gh + ga
            div = row["div"]

            o_h, o_d, o_a = float(row["odds_H"]), float(row["odds_D"]), float(row["odds_A"])
            o_over, o_under = float(row["ou_over"]), float(row["ou_under"])
            odds_1x = 1.0 / ((1.0 / o_h) + (1.0 / o_d))
            odds_x2 = 1.0 / ((1.0 / o_d) + (1.0 / o_a))
            mkt_ph, mkt_pa = 1.0 / o_h, 1.0 / o_a
            mkt_over, mkt_under = 1.0 / o_over, 1.0 / o_under
            mkt_p_over = mkt_over / (mkt_over + mkt_under)

            xg_h_val, xg_a_val = float(xg_h_arr[i]), float(xg_a_arr[i])
            if v5s is not None:       # v5: NB + Dixon-Coles grid on the ratings/LightGBM ensemble mean
                xg_h_val, xg_a_val = float(v5s["mf"]["mu_h"][i]), float(v5s["mf"]["mu_a"][i])
                p_ph, p_pd, p_pa, p_p_over = (float(v5s["mf"][k][i]) for k in ("H", "D", "A", "over25"))
            else:
                p_ph, p_pd, p_pa, p_p_over = bivariate_poisson_probs(xg_h_val, xg_a_val)
            edge_h_xg = (p_ph / mkt_ph) - 1.0
            edge_a_xg = (p_pa / mkt_pa) - 1.0
            edge_over_xg = (p_p_over / mkt_p_over) - 1.0

            kelly_xg, edges_xg = _dynamic_adjust(KELLY_FRACTION, {"OU": XG_THRESH["MIN_EDGE_OU"], "1X2": XG_THRESH["MIN_EDGE_1X2"]}, history_xg)
            trust_xg = _league_trust(league_mem_xg, div)
            kelly_xg *= trust_xg

            xg_status, xg_skip = "SKIPPED_THRESHOLD", "No edge satisfied criteria"
            xg_pick, xg_odds, xg_prob, xg_edge, xg_stake, xg_pnl, xg_won = "NONE", 0.0, 0.0, 0.0, 0.0, 0.0, 0
            xg_se, xg_t, xg_shrink = 0.0, 0.0, 1.0

            if v5s is not None:
                bump = edges_xg["OU"] - XG_THRESH["MIN_EDGE_OU"]        # pain-mode bump, 0 normally
                prices = {"H": o_h, "A": o_a, "1X": odds_1x, "X2": odds_x2, "OVER25": o_over}
                xg_pick, xg_odds, xg_prob, xg_edge, xg_se, xg_t, xg_skip = _v5_pick(v5s["B"], i, prices, bump)
                if xg_pick != "NONE":
                    import goalmodel as _G
                    xg_shrink = float(_G.kelly_shrink(xg_t))
            elif edges_xg["OU"] < edge_over_xg < XG_THRESH["MAX_EDGE"] and p_p_over > XG_THRESH["MIN_PROB_OU"] and o_over <= XG_THRESH["MAX_ODDS"]:
                xg_pick, xg_odds, xg_prob, xg_edge = "OVER25", o_over, p_p_over, edge_over_xg
            elif edges_xg["1X2"] < edge_h_xg < XG_THRESH["MAX_EDGE"] and p_ph > XG_THRESH["MIN_PROB_HOME"] and o_h <= XG_THRESH["MAX_ODDS"]:
                xg_pick, xg_odds, xg_prob, xg_edge = "H", o_h, p_ph, edge_h_xg
            elif edges_xg["1X2"] < edge_a_xg < XG_THRESH["MAX_EDGE"] and p_pa > XG_THRESH["MIN_PROB_AWAY"] and o_a <= XG_THRESH["MAX_ODDS"]:
                xg_pick, xg_odds, xg_prob, xg_edge = "A", o_a, p_pa, edge_a_xg
            else:
                if edge_over_xg >= XG_THRESH["MAX_EDGE"] or edge_h_xg >= XG_THRESH["MAX_EDGE"] or edge_a_xg >= XG_THRESH["MAX_EDGE"]:
                    xg_skip = "Toxic edge: exceeds MAX_EDGE ceiling"
                elif not (o_h <= XG_THRESH["MAX_ODDS"] or o_a <= XG_THRESH["MAX_ODDS"] or o_over <= XG_THRESH["MAX_ODDS"]):
                    xg_skip = "Odds out of bounds for all candidate markets"
                elif p_p_over <= XG_THRESH["MIN_PROB_OU"] and p_ph <= XG_THRESH["MIN_PROB_HOME"] and p_pa <= XG_THRESH["MIN_PROB_AWAY"]:
                    xg_skip = "No market cleared its minimum probability floor"

            if xg_pick != "NONE":
                xg_status = "EXECUTED"
                if v5s is None:
                    xg_skip = "Approved by xG quantitative edge filter"
                b = xg_odds - 1.0
                k = (xg_prob * b - (1.0 - xg_prob)) / b if b > 0 else 0.0
                xg_stake = max(bank_xg * min(k * kelly_xg * xg_shrink, MAX_BET_FRAC), MIN_BET) if k > 0 else 0.0
                if xg_stake > 0:
                    xg_won = _won(xg_pick, gh, ga)
                    xg_pnl = xg_stake * (xg_odds - 1.0) if xg_won else -xg_stake
                    bank_xg += xg_pnl
                    league_mem_xg.setdefault(div, {"staked": 0.0, "pnl": 0.0})
                    league_mem_xg[div]["staked"] += xg_stake
                    league_mem_xg[div]["pnl"] += xg_pnl
                    history_xg.append({"stake": xg_stake, "pnl": xg_pnl})
                else:
                    xg_status, xg_skip = "SKIPPED_THRESHOLD", "Kelly stake sizing came out non-positive"

            c_ph, c_pd, c_pa = proba_1x2[i]
            c_p_over, c_p_under = proba_ou[i]

            edge_over_c = (c_p_over / mkt_p_over) - 1.0
            prob_1x, prob_x2 = c_ph + c_pd, c_pa + c_pd
            mkt_1x, mkt_x2 = 1.0 / odds_1x, 1.0 / odds_x2
            edge_1x = (prob_1x / mkt_1x) - 1.0 if mkt_1x > 0 else -1.0
            edge_x2 = (prob_x2 / mkt_x2) - 1.0 if mkt_x2 > 0 else -1.0
            edge_h_c = c_ph / mkt_ph - 1.0
            edge_a_c = c_pa / mkt_pa - 1.0

            kelly_c, edges_c = _dynamic_adjust(KELLY_FRACTION, {"OU": CLF_THRESH["MIN_EDGE_OU"], "DC": CLF_THRESH["MIN_EDGE_DC"], "1X2": CLF_THRESH["MIN_EDGE_1X2"]}, history_clf)
            trust_c = _league_trust(league_mem_clf, div)
            kelly_c *= trust_c

            clf_status, clf_skip = "SKIPPED_THRESHOLD", "No edge satisfied criteria"
            clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "NONE", 0.0, 0.0, 0.0, "NONE"
            clf_stake, clf_pnl, clf_won = 0.0, 0.0, 0

            if edges_c["OU"] < edge_over_c < CLF_THRESH["MAX_EDGE"] and c_p_over > CLF_THRESH["MIN_PROB_OU"] and o_over <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "OVER25", o_over, c_p_over, edge_over_c, "OU"
            elif edges_c["DC"] < edge_1x < CLF_THRESH["MAX_EDGE"] and prob_1x > CLF_THRESH["MIN_PROB_DC"] and odds_1x <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "1X", odds_1x, prob_1x, edge_1x, "DC"
            elif edges_c["DC"] < edge_x2 < CLF_THRESH["MAX_EDGE"] and prob_x2 > CLF_THRESH["MIN_PROB_DC"] and odds_x2 <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "X2", odds_x2, prob_x2, edge_x2, "DC"
            elif edges_c["1X2"] < edge_h_c < CLF_THRESH["MAX_EDGE"] and c_ph > CLF_THRESH["MIN_PROB_HOME"] and o_h <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "H", o_h, c_ph, edge_h_c, "1X2"
            elif edges_c["1X2"] < edge_a_c < CLF_THRESH["MAX_EDGE"] and c_pa > CLF_THRESH["MIN_PROB_AWAY"] and o_a <= CLF_THRESH["MAX_ODDS"]:
                clf_pick, clf_odds, clf_prob, clf_edge, clf_market = "A", o_a, c_pa, edge_a_c, "1X2"
            else:
                clf_skip = "No market (OU/DC/1X2) cleared its probability floor + edge band"

            if clf_pick != "NONE":
                clf_status, clf_skip = "EXECUTED", f"Approved by classifier edge filter ({clf_market})"
                b = clf_odds - 1.0
                k = (clf_prob * b - (1.0 - clf_prob)) / b if b > 0 else 0.0
                clf_stake = max(bank_clf * min(k * kelly_c, MAX_BET_FRAC), MIN_BET) if k > 0 else 0.0
                if clf_stake > 0:
                    if clf_pick == "OVER25": clf_won = int(tot > 2)
                    elif clf_pick == "1X": clf_won = int(gh >= ga)
                    elif clf_pick == "X2": clf_won = int(ga >= gh)
                    elif clf_pick == "H": clf_won = int(gh > ga)
                    elif clf_pick == "A": clf_won = int(ga > gh)
                    clf_pnl = clf_stake * (clf_odds - 1.0) if clf_won else -clf_stake
                    bank_clf += clf_pnl
                    league_mem_clf.setdefault(div, {"staked": 0.0, "pnl": 0.0})
                    league_mem_clf[div]["staked"] += clf_stake
                    league_mem_clf[div]["pnl"] += clf_pnl
                    history_clf.append({"stake": clf_stake, "pnl": clf_pnl})
                else:
                    clf_status, clf_skip = "SKIPPED_THRESHOLD", "Kelly stake sizing came out non-positive"

            web_home_note, web_away_note = "NOT_CHECKED", "NOT_CHECKED"
            llm_verdict, llm_reasoning = "NOT_CHECKED", "LLM audit disabled"
            if xg_pick != "NONE" or clf_pick != "NONE":
                if WEB_CHECK_ENABLED:
                    web_home_note = check_team_news(str(row["HomeTeam"]))
                    web_away_note = check_team_news(str(row["AwayTeam"]))
                if USE_LLM:
                    ctx = (f"{row['HomeTeam']} vs {row['AwayTeam']} | xG model: {xg_h_val:.2f}-{xg_a_val:.2f} pick={xg_pick} | "
                           f"Classifier pick={clf_pick} edge={clf_edge:.3f} | News home: {web_home_note} | News away: {web_away_note}")
                    llm_verdict, llm_reasoning = llm_audit(ctx)

            telemetry.append({
                "date": row["date"].strftime("%Y-%m-%d"), "season": s, "div": div,
                "home": row["HomeTeam"], "away": row["AwayTeam"], "ft_score": f"{gh}-{ga}",
                "referee": row["Referee"],
                "ref_avg_goals": round(float(row["ref_avg_goals"]), 2), "ref_avg_fouls": round(float(row["ref_avg_fouls"]), 2),
                "ref_avg_cards": round(float(row["ref_avg_cards"]), 2), "ref_home_win_pct": round(float(row["ref_hw_pct"]), 3),
                "odds_H": o_h, "odds_D": o_d, "odds_A": o_a, "odds_over25": o_over, "odds_under25": o_under,
                "odds_1X": round(odds_1x, 2), "odds_X2": round(odds_x2, 2),
                "mkt_prob_H": round(mkt_ph, 3), "mkt_prob_A": round(mkt_pa, 3), "mkt_prob_over25": round(mkt_p_over, 3),
                "xg_proj_home": round(xg_h_val, 2), "xg_proj_away": round(xg_a_val, 2), "xg_proj_total": round(xg_h_val + xg_a_val, 2),
                "xg_prob_H": round(p_ph, 3), "xg_prob_D": round(p_pd, 3), "xg_prob_A": round(p_pa, 3), "xg_prob_over25": round(p_p_over, 3),
                "xg_edge_H": round(edge_h_xg * 100, 2), "xg_edge_A": round(edge_a_xg * 100, 2), "xg_edge_over25": round(edge_over_xg * 100, 2),
                "xg_maths": "v5" if v5s is not None else "v4",
                "v5_blend_H": round(float(v5s["B"]["H"][i]), 4) if v5s is not None else np.nan,
                "v5_blend_D": round(float(v5s["B"]["D"][i]), 4) if v5s is not None else np.nan,
                "v5_blend_A": round(float(v5s["B"]["A"][i]), 4) if v5s is not None else np.nan,
                "v5_blend_over25": round(float(v5s["B"]["over25"][i]), 4) if v5s is not None else np.nan,
                "v5_se_H": round(float(v5s["B"]["se_H"][i]), 4) if v5s is not None else np.nan,
                "v5_w_1x2": v5s["P"]["blend"]["1x2"] if v5s is not None else np.nan,
                "v5_w_ou": v5s["P"]["blend"]["ou"] if v5s is not None else np.nan,
                "xg_target_se_pct": round(xg_se * 100, 2), "xg_target_t": round(xg_t, 2),
                "xg_decision_status": xg_status, "xg_skip_reason": xg_skip,
                "xg_target_pick": xg_pick, "xg_target_odds": xg_odds, "xg_target_edge_pct": round(xg_edge * 100, 2),
                "xg_stake": round(xg_stake, 2), "xg_won": xg_won, "xg_pnl": round(xg_pnl, 2), "xg_bankroll_after": round(bank_xg, 2),
                "clf_prob_H": round(float(c_ph), 3), "clf_prob_D": round(float(c_pd), 3), "clf_prob_A": round(float(c_pa), 3),
                "clf_prob_over25": round(float(c_p_over), 3), "clf_prob_1X": round(prob_1x, 3), "clf_prob_X2": round(prob_x2, 3),
                "clf_decision_status": clf_status, "clf_skip_reason": clf_skip,
                "clf_target_market": clf_market, "clf_target_pick": clf_pick, "clf_target_odds": clf_odds,
                "clf_target_edge_pct": round(clf_edge * 100, 2), "clf_stake": round(clf_stake, 2), "clf_won": clf_won,
                "clf_pnl": round(clf_pnl, 2), "clf_bankroll_after": round(bank_clf, 2),
                "web_note_home": web_home_note, "web_note_away": web_away_note,
                "llm_verdict": llm_verdict, "llm_reasoning": llm_reasoning,
                "hit_o15": int(tot > 1.5), "hit_u35": int(tot < 3.5), "hit_1X": int(gh >= ga), "hit_X2": int(ga >= gh),
                "h_has_lineup_data": row.get("h_has_lineup_data", 0), "a_has_lineup_data": row.get("a_has_lineup_data", 0),
            })

            if write_diagnostics:
                def _clean(v):
                    if v is None:
                        return None
                    try:
                        if pd.isna(v):
                            return None
                    except (TypeError, ValueError):
                        pass
                    if isinstance(v, (np.integer,)):
                        return int(v)
                    if isinstance(v, (np.floating, float)):
                        return round(float(v), 5)
                    return v

                feature_snapshot = {f: _clean(row.get(f, np.nan)) for f in all_feature_names}

                diagnostics.append({
                    "match": {"date": row["date"].strftime("%Y-%m-%d"), "season": int(s), "league": div,
                              "home": row["HomeTeam"], "away": row["AwayTeam"], "ft_score": f"{gh}-{ga}",
                              "referee": row["Referee"]},
                    "market": {"odds_H": o_h, "odds_D": o_d, "odds_A": o_a, "odds_over25": o_over, "odds_under25": o_under,
                              "odds_1X": round(odds_1x, 3), "odds_X2": round(odds_x2, 3),
                              "implied_prob_H": round(mkt_ph, 4), "implied_prob_A": round(mkt_pa, 4),
                              "implied_prob_over25": round(mkt_p_over, 4)},
                    "xg_tier": {
                        "projection": {"xg_home": round(xg_h_val, 3), "xg_away": round(xg_a_val, 3)},
                        "model_probabilities": {"H": round(p_ph, 4), "D": round(p_pd, 4), "A": round(p_pa, 4), "over25": round(p_p_over, 4)},
                        "edges_vs_market": {"H": round(edge_h_xg, 4), "A": round(edge_a_xg, 4), "over25": round(edge_over_xg, 4)},
                        "thresholds_applied": {"min_edge_ou": round(edges_xg["OU"], 4), "min_edge_1x2": round(edges_xg["1X2"], 4),
                                                "max_edge_ceiling": XG_THRESH["MAX_EDGE"], "max_odds": XG_THRESH["MAX_ODDS"],
                                                "min_prob_ou": XG_THRESH["MIN_PROB_OU"], "min_prob_home": XG_THRESH["MIN_PROB_HOME"],
                                                "min_prob_away": XG_THRESH["MIN_PROB_AWAY"]},
                        "staking": {"base_kelly_fraction": KELLY_FRACTION, "drawdown_adjusted_kelly": round(kelly_xg, 4),
                                    "league_trust_multiplier": round(trust_xg, 4), "recent_bet_history_len": len(history_xg)},
                        "decision": {"status": xg_status, "reason": xg_skip, "pick": xg_pick, "odds": xg_odds,
                                     "model_prob": round(xg_prob, 4) if xg_prob else 0.0, "edge_pct": round(xg_edge * 100, 2),
                                     "stake": round(xg_stake, 2), "won": bool(xg_won) if xg_pick != "NONE" else None,
                                     "pnl": round(xg_pnl, 2), "bankroll_after": round(bank_xg, 2)},
                    },
                    "classifier_tier": {
                        "model_probabilities": {"H": round(float(c_ph), 4), "D": round(float(c_pd), 4), "A": round(float(c_pa), 4),
                                                 "over25": round(float(c_p_over), 4), "1X": round(prob_1x, 4), "X2": round(prob_x2, 4)},
                        "edges_vs_market": {"H": round(edge_h_c, 4), "A": round(edge_a_c, 4), "over25": round(edge_over_c, 4),
                                            "1X": round(edge_1x, 4), "X2": round(edge_x2, 4)},
                        "thresholds_applied": {"min_edge_ou": round(edges_c["OU"], 4), "min_edge_dc": round(edges_c["DC"], 4),
                                                "min_edge_1x2": round(edges_c["1X2"], 4), "max_edge_ceiling": CLF_THRESH["MAX_EDGE"],
                                                "max_odds": CLF_THRESH["MAX_ODDS"], "min_prob_ou": CLF_THRESH["MIN_PROB_OU"],
                                                "min_prob_dc": CLF_THRESH["MIN_PROB_DC"], "min_prob_home": CLF_THRESH["MIN_PROB_HOME"],
                                                "min_prob_away": CLF_THRESH["MIN_PROB_AWAY"]},
                        "staking": {"base_kelly_fraction": KELLY_FRACTION, "drawdown_adjusted_kelly": round(kelly_c, 4),
                                    "league_trust_multiplier": round(trust_c, 4), "recent_bet_history_len": len(history_clf)},
                        "decision": {"status": clf_status, "reason": clf_skip, "market": clf_market, "pick": clf_pick,
                                     "odds": clf_odds, "model_prob": round(clf_prob, 4) if clf_prob else 0.0,
                                     "edge_pct": round(clf_edge * 100, 2), "stake": round(clf_stake, 2),
                                     "won": bool(clf_won) if clf_pick != "NONE" else None, "pnl": round(clf_pnl, 2),
                                     "bankroll_after": round(bank_clf, 2)},
                    },
                    "referee_baseline": {"avg_goals": round(float(row["ref_avg_goals"]), 2), "avg_fouls": round(float(row["ref_avg_fouls"]), 2),
                                         "avg_cards": round(float(row["ref_avg_cards"]), 2), "home_win_pct": round(float(row["ref_hw_pct"]), 3)},
                    "features": feature_snapshot,
                })

    tel_df = pd.DataFrame(telemetry)

    if write_diagnostics:
        tel_df.to_csv(out_dir / "match_telemetry_master.csv", index=False)
        tel_df.to_json(out_dir / "match_telemetry_master.json", orient="records", indent=2)
        with open(out_dir / "match_diagnostics_full.json", "w") as f:
            json.dump(diagnostics, f, indent=2)
        print(f"full math trace for {len(diagnostics):,} matches (bet + skipped) written to "
              f"{out_dir}/match_diagnostics_full.json")

    if not quiet:
        print("\n" + "=" * 90)
        print("WALK-FORWARD BACKTEST COMPLETE")
        print(f"   Matches evaluated: {len(tel_df):,}")
        if len(tel_df):
            xg_bets = tel_df[tel_df["xg_decision_status"] == "EXECUTED"]
            clf_bets = tel_df[tel_df["clf_decision_status"] == "EXECUTED"]
            if len(xg_bets):
                print(f"   xG tier:  {len(xg_bets):,} bets, hit rate {xg_bets['xg_won'].mean():.1%}, "
                      f"ROI {(xg_bets['xg_pnl'].sum() / xg_bets['xg_stake'].sum()) * 100:+.2f}%")
            if len(clf_bets):
                print(f"   CLF tier: {len(clf_bets):,} bets, hit rate {clf_bets['clf_won'].mean():.1%}, "
                      f"ROI {(clf_bets['clf_pnl'].sum() / clf_bets['clf_stake'].sum()) * 100:+.2f}%")
        print("=" * 90)

    if not quiet:
        named_elo = {id_to_name[tid]: round(r, 1) for tid, r in final_ratings.items() if tid in id_to_name}
        with open(out_dir / "latest_team_elo.json", "w") as f:
            json.dump(named_elo, f, indent=2)

    return tel_df, features_xg, features_1x2, features_ou

# ──────────────────────────────────────────────────────────────────────────── #
# 6b. TOGGLE A/B SWEEP
# ──────────────────────────────────────────────────────────────────────────── #

def _combo_name(cfg: dict) -> str:
    on = [k for k in _TOGGLE_KEYS if cfg[k]]
    return "+".join(on) if on else "BASELINE"

_SWEEP_CTX = {}

def _sweep_pool_config(n_jobs, n_tasks: int) -> Tuple[int, int]:
    cpus = os.cpu_count() or 4
    if n_jobs is None:
        # Leave cores for LightGBM inside each worker; also limits RAM copies of featured_data.
        workers = min(n_tasks, max(1, cpus // 2))
    else:
        workers = max(1, min(int(n_jobs), n_tasks, cpus))
    lgb_threads = max(1, cpus // workers)
    return workers, lgb_threads

def _init_sweep_worker(shared_path: str, lgb_threads: int):
    ctx = joblib.load(shared_path)
    _SWEEP_CTX["data"] = ctx["data"]
    _SWEEP_CTX["ratings"] = ctx["ratings"]
    n = str(int(lgb_threads))
    os.environ["LGB_NUM_THREADS"] = n
    os.environ["OMP_NUM_THREADS"] = n
    os.environ["MKL_NUM_THREADS"] = n
    os.environ["OPENBLAS_NUM_THREADS"] = n

def _empty_combo_metrics(error: str = None) -> dict:
    m = {
        "total_bets": 0, "combined_roi_pct": 0.0,
        "bank_sum_final": 2 * BANKROLL_START, "bank_sum_delta": 0.0,
    }
    if error is not None:
        m["error"] = error
    return m

def _evaluate_combo(cfg: dict, featured_data, final_ratings,
                    output_subdir: str, fast: bool, seasons_override) -> dict:
    name = _combo_name(cfg)
    _set_toggles(cfg)
    try:
        tel, _, _, _ = run_unified_simulation(
            featured_data, final_ratings,
            output_subdir=output_subdir,
            fast_mode=fast,
            seasons_override=seasons_override,
            quiet=True,
            write_diagnostics=False,
        )
        m = _summarize_telemetry(tel)
    except Exception as e:
        traceback.print_exc()
        m = _empty_combo_metrics(str(e))
    m["combo"] = name
    for k in _TOGGLE_KEYS:
        m[k] = int(cfg[k])
    return m

def _evaluate_combo_job(payload: dict) -> dict:
    cfg = dict(zip(_TOGGLE_KEYS, payload["combo"]))
    return _evaluate_combo(
        cfg,
        _SWEEP_CTX["data"],
        _SWEEP_CTX["ratings"],
        payload["output_subdir"],
        payload["fast"],
        payload["seasons_override"],
    )

def _print_combo_result(label: str, m: dict):
    print(f"  {label} {m.get('combo', '?'):<45} "
          f"bets={m.get('total_bets', 0):>4}  "
          f"roi={m.get('combined_roi_pct', 0):+7.2f}%  "
          f"final_bank=${m.get('bank_sum_final', 0):>10,.0f}  "
          f"(Δ${m.get('bank_sum_delta', 0):+,.0f})", flush=True)
    if m.get("error"):
        print(f"     error: {m['error']}", flush=True)

def _run_combo_jobs(jobs: List[dict], featured_data, final_ratings,
                    sweep_dir: Path, n_workers) -> List[dict]:
    workers, lgb_threads = _sweep_pool_config(n_workers, max(1, len(jobs)))
    if workers <= 1 or len(jobs) <= 1:
        results = []
        for i, job in enumerate(jobs, 1):
            cfg = dict(zip(_TOGGLE_KEYS, job["combo"]))
            print(f"\n[{i}/{len(jobs)}] {_combo_name(cfg)}", flush=True)
            m = _evaluate_combo(
                cfg, featured_data, final_ratings,
                job["output_subdir"], job["fast"], job["seasons_override"],
            )
            _print_combo_result("→", m)
            results.append(m)
        return results
    shared_path = sweep_dir / "_shared_sweep_ctx.joblib"
    print(f"  parallel: {workers} workers × {lgb_threads} LightGBM threads "
          f"(cpu_count={os.cpu_count()})", flush=True)
    joblib.dump({"data": featured_data, "ratings": final_ratings}, shared_path)

    results = []
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_sweep_worker,
            initargs=(str(shared_path), lgb_threads),
        ) as pool:
            futs = {pool.submit(_evaluate_combo_job, job): job for job in jobs}
            done = 0
            for fut in as_completed(futs):
                done += 1
                try:
                    m = fut.result()
                except Exception as e:
                    traceback.print_exc()
                    cfg = dict(zip(_TOGGLE_KEYS, futs[fut]["combo"]))
                    m = _empty_combo_metrics(str(e))
                    m["combo"] = _combo_name(cfg)
                    for k in _TOGGLE_KEYS:
                        m[k] = int(cfg[k])
                print(f"\n[{done}/{len(jobs)}] done", flush=True)
                _print_combo_result("→", m)
                results.append(m)
    finally:
        try:
            shared_path.unlink(missing_ok=True)
        except OSError:
            pass
    return results

def _summarize_telemetry(tel: pd.DataFrame) -> dict:
    if tel is None or not len(tel):
        return {
            "xg_bets": 0, "xg_stake": 0.0, "xg_pnl": 0.0, "xg_roi_pct": 0.0, "xg_hit_rate": 0.0,
            "clf_bets": 0, "clf_stake": 0.0, "clf_pnl": 0.0, "clf_roi_pct": 0.0, "clf_hit_rate": 0.0,
            "total_bets": 0, "total_stake": 0.0, "total_pnl": 0.0, "combined_roi_pct": 0.0,
            "xg_bank_final": BANKROLL_START, "clf_bank_final": BANKROLL_START,
            "bank_sum_final": 2 * BANKROLL_START, "bank_sum_delta": 0.0,
        }

    xg = tel[tel["xg_decision_status"] == "EXECUTED"]
    clf = tel[tel["clf_decision_status"] == "EXECUTED"]

    xg_stake, clf_stake = float(xg["xg_stake"].sum()), float(clf["clf_stake"].sum())
    xg_pnl, clf_pnl = float(xg["xg_pnl"].sum()), float(clf["clf_pnl"].sum())
    total_stake = xg_stake + clf_stake
    total_pnl = xg_pnl + clf_pnl

    xg_bank_final = float(tel["xg_bankroll_after"].iloc[-1])
    clf_bank_final = float(tel["clf_bankroll_after"].iloc[-1])
    bank_sum_final = xg_bank_final + clf_bank_final

    return {
        "xg_bets": int(len(xg)),
        "xg_stake": xg_stake,
        "xg_pnl": xg_pnl,
        "xg_roi_pct": 100 * xg_pnl / xg_stake if xg_stake > 0 else 0.0,
        "xg_hit_rate": float(xg["xg_won"].mean()) if len(xg) else 0.0,
        "clf_bets": int(len(clf)),
        "clf_stake": clf_stake,
        "clf_pnl": clf_pnl,
        "clf_roi_pct": 100 * clf_pnl / clf_stake if clf_stake > 0 else 0.0,
        "clf_hit_rate": float(clf["clf_won"].mean()) if len(clf) else 0.0,
        "total_bets": int(len(xg) + len(clf)),
        "total_stake": total_stake,
        "total_pnl": total_pnl,
        "combined_roi_pct": 100 * total_pnl / total_stake if total_stake > 0 else 0.0,
        "xg_bank_final": xg_bank_final,
        "clf_bank_final": clf_bank_final,
        "bank_sum_final": bank_sum_final,
        "bank_sum_delta": bank_sum_final - 2 * BANKROLL_START,
    }

def run_toggle_sweep(featured_data, final_ratings,
                     fast: bool = True,
                     seasons_override=None,
                     min_bets: int = SWEEP_MIN_BETS,
                     finalize_top_n: int = SWEEP_FINALIZE_TOP_N,
                     n_workers=None):
    """
    Stage 1: fast sweep of all 16 toggle combos (process-parallel).
    Stage 2: re-run top-N combos in full mode to confirm (SAME seasons as stage 1).
    Winner: highest bank_sum_final (tiebreak on combined_roi_pct).
    Persists winner to OUTPUT_DIR/best_toggles.json.
    """
    if n_workers is None:
        n_workers = SWEEP_WORKERS
    if not seasons_override:
        raise ValueError("run_toggle_sweep needs seasons_override (use INNER_VAL_SEASONS); "
                         "None would let the sweep see the outer test seasons.")
    combos = list(itertools.product([False, True], repeat=len(_TOGGLE_KEYS)))
    sweep_dir = Path(OUTPUT_DIR) / "toggle_sweep"
    sweep_dir.mkdir(exist_ok=True, parents=True)

    print(f"\n{'='*90}\nTOGGLE SWEEP — {len(combos)} combos, fast={fast}, "
          f"seasons={seasons_override or 'all test seasons'}\n{'='*90}")

    stage1_jobs = [{
        "combo": combo,
        "fast": fast,
        "seasons_override": seasons_override,
        "output_subdir": str(sweep_dir / _combo_name(dict(zip(_TOGGLE_KEYS, combo)))),
    } for combo in combos]

    results = _run_combo_jobs(stage1_jobs, featured_data, final_ratings, sweep_dir, n_workers)

    df = pd.DataFrame(results)
    df.to_csv(sweep_dir / "sweep_results_fast.csv", index=False)
    with open(sweep_dir / "sweep_results_fast.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # ── Stage 2: confirm top-N in full mode ──
    if finalize_top_n > 0:
        eligible = df[df["total_bets"] >= min_bets]
        if eligible.empty:
            eligible = df
        top_n = eligible.sort_values("bank_sum_final", ascending=False).head(finalize_top_n)

        print(f"\n{'='*90}\nStage 2: re-running top {len(top_n)} combos in FULL mode\n{'='*90}")

        stage2_jobs = [{
            "combo": tuple(bool(row[k]) for k in _TOGGLE_KEYS),
            "fast": False,
            "seasons_override": seasons_override,   # was None -> leaked outer seasons into selection
            "output_subdir": str(sweep_dir / f"FULL_{row['combo']}"),
        } for _, row in top_n.iterrows()]

        full_results = _run_combo_jobs(
            stage2_jobs, featured_data, final_ratings, sweep_dir, n_workers)

        df = pd.DataFrame(full_results)
        df.to_csv(sweep_dir / "sweep_results_full.csv", index=False)
        with open(sweep_dir / "sweep_results_full.json", "w") as f:
            json.dump(full_results, f, indent=2, default=str)

    # ── Pick winner ──
    eligible = df[df["total_bets"] >= min_bets].copy()
    if eligible.empty:
        print(f"\n⚠️  No combo hit min_bets={min_bets}. Falling back to baseline.")
        winner = df[df["combo"] == "BASELINE"].iloc[0] if "BASELINE" in df["combo"].values else df.iloc[0]
    else:
        winner = eligible.sort_values(
            ["bank_sum_final", "combined_roi_pct"],
            ascending=[False, False],
        ).iloc[0]

    best_cfg = {k: bool(winner[k]) for k in _TOGGLE_KEYS}

    # ── Pretty leaderboard ──
    print(f"\n{'='*90}\nLEADERBOARD (sorted by final bankroll)\n{'='*90}")
    show = df.sort_values("bank_sum_final", ascending=False).head(10)
    for _, r in show.iterrows():
        flag = " 🏆" if r["combo"] == winner["combo"] else ""
        print(f"  {r['combo']:<45} bets={r['total_bets']:>4}  "
              f"roi={r['combined_roi_pct']:+6.2f}%  "
              f"final=${r['bank_sum_final']:>9,.0f}{flag}")

    print(f"\n🏆 WINNER: {winner['combo']}")
    print(f"   Config: {best_cfg}")
    print(f"   Final bankroll: ${winner['bank_sum_final']:,.0f} "
          f"(Δ${winner['bank_sum_delta']:+,.0f})")
    print(f"   Total bets: {winner['total_bets']},  "
          f"ROI: {winner['combined_roi_pct']:+.2f}%")
    print(f"{'='*90}\n")

    with open(Path(OUTPUT_DIR) / "best_toggles.json", "w") as f:
        json.dump(best_cfg, f, indent=2)

    return best_cfg, df

# ──────────────────────────────────────────────────────────────────────────── #
# 7. PRODUCTION MODELS
# ──────────────────────────────────────────────────────────────────────────── #

def train_production_models(df: pd.DataFrame, features_xg: List[str], features_1x2: List[str], features_ou: List[str]):
    print("\n" + "!" * 90)
    print("! TRAINING PRODUCTION MODELS ON ALL AVAILABLE DATA.")
    print("!" * 90)

    full = df[df["played"]].copy().sort_values("date").reset_index(drop=True)
    cut = int(len(full) * 0.90)
    train_full, val_full = full.iloc[:cut], full.iloc[cut:]

    m_h, m_a = train_poisson_xg(train_full, train_full, features_xg)[2:4]
    m_h.save_model("master_xg_home_model.txt")
    m_a.save_model("master_xg_away_model.txt")

    def _fit_final(target, features, params):
        mkt = train_full[["mkt_H", "mkt_D", "mkt_A"]].to_numpy(dtype=np.float64) if target == "y" else None
        if target == "y":
            w = np.nan_to_num(1.0 / np.clip(np.nanmax(mkt, axis=1), 0.2, 1.0), nan=1.0)
        else:
            w = np.nan_to_num(1.0 / np.clip(train_full["mkt_OU_over"].to_numpy(dtype=np.float64), 0.2, 1.0), nan=1.0)
        w = w * time_decay_weights(train_full["date"])
        dtrain = lgb.Dataset(train_full[features], label=train_full[target], weight=w)
        dval = lgb.Dataset(val_full[features], label=val_full[target], reference=dtrain)
        print(f"    training production {target} model ...", flush=True)
        return lgb.train(params, dtrain, num_boost_round=2000, valid_sets=[dval],
                          callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0),
                                     _lgb_progress(f"production {target}")])

    master_1x2 = _fit_final("y", features_1x2, {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
                                                 "learning_rate": 0.05, "num_leaves": 48, "min_data_in_leaf": 150,
                                                 "feature_fraction": 0.7, "bagging_fraction": 0.85, "verbosity": -1, "seed": 42})
    master_1x2.save_model("master_1x2_model.txt")

    master_ou = _fit_final("y_ou", features_ou, {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
                                                  "num_leaves": 31, "min_data_in_leaf": 100, "feature_fraction": 0.7,
                                                  "bagging_fraction": 0.8, "verbosity": -1, "seed": 42})
    master_ou.save_model("master_ou_model.txt")

    print("⚖️ Fitting calibration layer on chronological holdout (vector scaling on the log-probabilities)...")
    val_preds_1x2 = master_1x2.predict(val_full[features_1x2], num_iteration=master_1x2.best_iteration)
    calib_1x2 = fit_vector_scaling_1x2(val_preds_1x2, val_full["y"].to_numpy())
    joblib.dump(calib_1x2, "master_1x2_calibrators.pkl")

    # O/U is deliberately uncalibrated: a Platt layer measured worse than raw (see ablation.py).
    joblib.dump(dict(CALIB_IDENTITY), "master_ou_calibrator.pkl")
    print(f"✅ Saved calibration: 1X2 vector scaling (scale {calib_1x2['a']:.3f}), O/U identity")

    with open("master_features_xg.json", "w") as f: json.dump(features_xg, f)
    with open("master_features_1x2.json", "w") as f: json.dump(features_1x2, f)
    with open("master_features_ou.json", "w") as f: json.dump(features_ou, f)
    print(f"production models saved (best_iteration chosen via chronological last-10% holdout, {len(train_full):,} train / {len(val_full):,} val rows)")


# ──────────────────────────────────────────────────────────────────────────── #
# 8. ENTRYPOINT
# ──────────────────────────────────────────────────────────────────────────── #

if __name__ == "__main__":
    # The pipeline now runs as separate, resumable stages. See run_pipeline.py.
    #   python run_pipeline.py status
    #   python run_pipeline.py run --all
    import sys
    from run_pipeline import main as _main
    _main(sys.argv[1:] or ["status"])