"""
Data ingestion with integrity gates.

The v1 pipeline merged four tables and asserted nothing. That is how a
duplicate fixture row turns into a 0.15-nat "edge" over Pinnacle: the fixture
appears twice in the team-long frame, and shift(1) pulls a match's own result
into its own rolling window. Every merge in this module is now checked.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import HF_RESOLVE, Config
from .utils import LOGGER

TABLE_COLUMNS: Dict[str, List[str]] = {
    "fixtures": [
        "id", "date_utc", "league_id", "home_team_id", "away_team_id",
        "goals_home", "goals_away", "status_norm", "is_played", "calendar_year",
    ],
    "match_stats": [
        "fixture_id",
        "home_shots_total", "away_shots_total",
        "home_shots_on_goal", "away_shots_on_goal",
        "home_shots_inside_box", "away_shots_inside_box",
        "home_shots_outside_box", "away_shots_outside_box",
        "home_blocked_shots", "away_blocked_shots",
        "home_corners", "away_corners",
        "home_yellow_cards", "away_yellow_cards",
        "home_red_cards", "away_red_cards",
        "home_xg", "away_xg",
        "home_possession", "away_possession",
        "home_pass_accuracy", "away_pass_accuracy",
        "home_goals_ht", "away_goals_ht",
        "xg_covered", "known_at",
    ],
    "odds": ["fixture_id", "home_win", "draw", "away_win", "bookmaker", "known_at"],
    "leagues": ["id", "name", "country"],
    "fixture_lineups": ["fixture_id", "team_id", "coach_name", "formation"],
    "fixture_players": ["fixture_id", "team_id", "player_id", "is_starter", "rating", "minutes"],
}

#: Columns that must never be prefixed as post-match even though they start
#: with home_/away_. These are pre-match identifiers.
PREMATCH_ID_COLS = {"home_team_id", "away_team_id"}


class IntegrityError(RuntimeError):
    """Raised when a merge violates the one-row-per-fixture contract."""


def assert_unique(df: pd.DataFrame, key: str, label: str, strict: bool = True) -> pd.DataFrame:
    """
    The single most important check in this codebase.

    A duplicated fixture_id after a left merge means the right-hand table had
    more than one row per fixture. Downstream that becomes self-referential
    rolling features and an implausible edge over the closing line.
    """
    dup_mask = df[key].duplicated(keep=False)
    n_dup = int(dup_mask.sum())
    if n_dup == 0:
        return df

    sample = df.loc[dup_mask, key].value_counts().head(5).to_dict()
    msg = (f"{label}: {n_dup:,} duplicated rows on '{key}' "
           f"({df[key].nunique():,} unique of {len(df):,}). Worst: {sample}")
    if strict:
        raise IntegrityError(msg)
    LOGGER.error(msg + " -- deduplicating on first occurrence")
    return df.drop_duplicates(subset=[key], keep="first").copy()


class HFDataLoader:
    """Column-pushdown parquet reader with a local cache and integrity gates."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def _cache(self, table: str):
        return None if self.cfg.cache_dir is None else self.cfg.cache_dir / f"{table}.parquet"

    def load_table(self, table: str, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        cols = list(columns) if columns is not None else TABLE_COLUMNS.get(table)
        cache = self._cache(table)
        if cache is not None and cache.exists():
            LOGGER.info("cache hit  : %s", cache)
            return pd.read_parquet(cache, columns=cols)
        url = f"{HF_RESOLVE}/{table}.parquet"
        LOGGER.info("fetching   : %s", url)
        df = pd.read_parquet(url, columns=cols)
        if cache is not None:
            df.to_parquet(cache, index=False)
        return df

    # -- diagnostics -------------------------------------------------------- #

    def schema_report(self, tables: Sequence[str] = ("fixtures", "match_stats", "odds")) -> pd.DataFrame:
        rows = []
        for t in tables:
            df = self.load_table(t)
            key = "id" if t == "fixtures" else "fixture_id"
            rows.append({"table": t, "column": "__ROWS__", "dtype": "",
                         "null_pct": 0.0, "unique_on_key": int(df[key].nunique()),
                         "n_rows": len(df),
                         "rows_per_key": round(len(df) / max(df[key].nunique(), 1), 4)})
            for c in df.columns:
                rows.append({"table": t, "column": c, "dtype": str(df[c].dtype),
                             "null_pct": round(float(df[c].isna().mean() * 100), 2),
                             "unique_on_key": np.nan, "n_rows": len(df),
                             "rows_per_key": np.nan})
        return pd.DataFrame(rows)

    # -- assembly ----------------------------------------------------------- #

    def _season_year(self, dates: pd.Series, calendar_year: pd.Series) -> pd.Series:
        if self.cfg.season_mode == "calendar":
            return calendar_year.astype("int16")
        cut = self.cfg.european_cutover_month
        return pd.Series(
            np.where(dates.dt.month >= cut, dates.dt.year, dates.dt.year - 1),
            index=dates.index,
        ).astype("int16")

    def build_match_frame(self) -> pd.DataFrame:
        cfg = self.cfg
        strict = cfg.strict_integrity

        fx = self.load_table("fixtures").rename(columns={"id": "fixture_id"}).copy()
        fx["date_utc"] = pd.to_datetime(fx["date_utc"], errors="coerce")
        fx = fx[fx["date_utc"].notna()].copy()
        fx = assert_unique(fx, "fixture_id", "fixtures", strict)

        # Timestamp granularity: date-only rows make within-day ordering
        # arbitrary, which silently defeats the known_at leak guard.
        midnight = (fx["date_utc"].dt.hour == 0) & (fx["date_utc"].dt.minute == 0)
        frac = float(midnight.mean())
        if frac > 0.01:
            LOGGER.warning(
                "%.1f%% of fixtures have a midnight (date-only) timestamp; "
                "same-day ordering for those teams is not recoverable", frac * 100
            )
        fx["date_only_ts"] = midnight.astype(np.uint8)
        if cfg.drop_midnight_timestamps:
            fx = fx[~midnight].copy()
            LOGGER.warning("dropped %.1f%% date-only fixtures", frac * 100)

        fx["season_year"] = self._season_year(fx["date_utc"], fx["calendar_year"])
        lo = cfg.walk_start_year - cfg.history_lookback_years
        fx = fx[fx["season_year"].between(lo, cfg.execution_year)].copy()
        LOGGER.info("fixtures   : %s rows, seasons [%d, %d]", f"{len(fx):,}", lo, cfg.execution_year)

        # ---- match_stats: POST-MATCH, lagged consumption only --------------
        ms = self.load_table("match_stats")
        ms = assert_unique(ms, "fixture_id", "match_stats", strict)
        ms["known_at"] = pd.to_datetime(ms["known_at"], errors="coerce")
        ms = ms.rename(columns={"known_at": "stats_known_at"})
        df = fx.merge(ms, on="fixture_id", how="left")
        df = assert_unique(df, "fixture_id", "after match_stats merge", strict)

        # ---- odds: many rows per fixture by design, collapse to one --------
        od = self.load_table("odds")
        od["known_at"] = pd.to_datetime(od["known_at"], errors="coerce")
        n_books = od.groupby("fixture_id").size()
        LOGGER.info("odds       : %s rows / %s fixtures (mean %.2f books)",
                    f"{len(od):,}", f"{od['fixture_id'].nunique():,}", float(n_books.mean()))
        od["_pin"] = od["bookmaker"].astype(str).str.lower().str.contains("pinnacle")
        od = (od.sort_values(["fixture_id", "_pin", "known_at"], ascending=[True, False, True])
                .drop_duplicates("fixture_id", keep="first")
                .drop(columns=["_pin"])
                .rename(columns={"home_win": "odds_H", "draw": "odds_D", "away_win": "odds_A",
                                 "known_at": "odds_known_at", "bookmaker": "odds_bookmaker"}))
        od = assert_unique(od, "fixture_id", "odds (collapsed)", strict)
        df = df.merge(od, on="fixture_id", how="left")
        df = assert_unique(df, "fixture_id", "after odds merge", strict)

        lg = self.load_table("leagues").rename(
            columns={"id": "league_id", "name": "league_name", "country": "league_country"})
        lg = assert_unique(lg, "league_id", "leagues", strict)
        df = df.merge(lg, on="league_id", how="left")
        df = assert_unique(df, "fixture_id", "after leagues merge", strict)

        # ---- post-match firewall -------------------------------------------
        post = [c for c in df.columns
                if c not in PREMATCH_ID_COLS
                and (c.startswith(("home_", "away_"))
                     or c in {"goals_home", "goals_away", "xg_covered"})]
        df = df.rename(columns={c: f"pm_{c}" for c in post}).copy()

        df = df.sort_values(["date_utc", "fixture_id"]).reset_index(drop=True)
        LOGGER.info("assembled  : %s fixtures | odds %s | xG %s",
                    f"{len(df):,}",
                    f"{int(df['odds_H'].notna().sum()):,}",
                    f"{int(df['pm_home_xg'].notna().sum()):,}")
        return df

    # -- optional lineup tables --------------------------------------------- #

    def load_lineups(self, fixture_ids: np.ndarray) -> pd.DataFrame:
        """
        fixture_lineups: one row per team per fixture (formation, coach).

        CAVEAT, stated once and it matters: this table has no known_at. Starting
        XIs are published ~60 min before kickoff in reality, but the dataset
        gives no timestamp to prove the historical record reflects what was
        knowable pre-match. Any lift from these features is an upper bound
        until you paper-trade it forward.
        """
        lu = self.load_table("fixture_lineups")
        lu = lu[lu["fixture_id"].isin(fixture_ids)].copy()
        lu = lu.drop_duplicates(subset=["fixture_id", "team_id"], keep="first")
        LOGGER.info("lineups    : %s team-fixture rows", f"{len(lu):,}")
        return lu

    def load_players(self, fixture_ids: np.ndarray) -> pd.DataFrame:
        """fixture_players: ~10M rows. Filtered to the working fixture set."""
        fp = self.load_table("fixture_players")
        fp = fp[fp["fixture_id"].isin(fixture_ids)].copy()
        fp["rating"] = pd.to_numeric(fp["rating"], errors="coerce").astype(np.float32)
        LOGGER.info("players    : %s appearance rows", f"{len(fp):,}")
        return fp
