"""
Strictly causal pre-match feature construction.

Every feature is one of:
  * a lagged team-level rolling aggregate (shift(1) within team, then roll)
  * a sequential Elo read before the match is scored
  * a market field derived from the closing line
  * a lineup/squad field (opt-in; see the caveat in ioload.load_lineups)

Nothing reads the current fixture's own pm_* columns. `feature_columns`
hard-rejects the pm_ prefix so a post-match column cannot reach a model by
accident.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CLASS_HOME, CLASS_DRAW, CLASS_AWAY, CLASS_NAMES, UNLABELLED, Config
from .utils import LOGGER, devig_proportional, devig_shin, result_from_goals

FORM_BASE_COLS: List[str] = [
    "goals_for", "goals_against", "goal_diff", "points",
    "xg_for", "xg_against", "xg_diff",
    "shots_for", "shots_against", "sot_for", "sot_against",
    "sib_for", "sib_against", "corners_for", "corners_against",
    "possession", "pass_accuracy", "reds_for", "reds_against",
    "ht_goals_for", "ht_goals_against", "won", "drew", "lost",
]

BANNED_EXACT = {
    "fixture_id", "y", "date_utc", "season_year", "calendar_year",
    "home_team_id", "away_team_id", "is_played", "status_norm",
    "odds_H", "odds_D", "odds_A", "odds_known_at", "odds_bookmaker",
    "stats_known_at", "league_name", "league_country",
    "n_train_rows", "best_iteration", "sample_weight",
}


class FeatureEngineer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------ #
    # Target
    # ------------------------------------------------------------------ #

    def attach_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        1X2 label. Unplayed fixtures in the execution year are retained with
        y = -1 -- that is the forward card you actually price. Every training
        call filters y >= 0.
        """
        cfg = self.cfg
        out = df.copy()

        played = out["is_played"].fillna(False).astype(bool)
        if cfg.status_whitelist:
            played &= out["status_norm"].isin(cfg.status_whitelist)
        played &= out["pm_goals_home"].notna() & out["pm_goals_away"].notna()

        forward = (~played) & (out["season_year"] >= cfg.execution_year)
        out = out[played | forward].copy()
        played = played.reindex(out.index).to_numpy()

        y = np.full(len(out), UNLABELLED, dtype=np.int8)
        res = result_from_goals(out["pm_goals_home"].to_numpy(),
                                out["pm_goals_away"].to_numpy())
        y[played] = res[played]
        out["y"] = y
        LOGGER.info("target     : %s labelled | %s forward",
                    f"{int((y >= 0).sum()):,}", f"{int((y < 0).sum()):,}")
        return out

    # ------------------------------------------------------------------ #
    # Team-long view
    # ------------------------------------------------------------------ #

    @staticmethod
    def _to_team_long(df: pd.DataFrame) -> pd.DataFrame:
        def side(is_home: bool) -> pd.DataFrame:
            me, opp = ("home", "away") if is_home else ("away", "home")
            b = pd.DataFrame({
                "fixture_id": df["fixture_id"].to_numpy(),
                "date_utc": df["date_utc"].to_numpy(),
                "stats_known_at": df["stats_known_at"].to_numpy(),
                "team_id": df[f"{me}_team_id"].to_numpy(),
                "is_home": np.uint8(1 if is_home else 0),
                "goals_for": df[f"pm_goals_{me}"].to_numpy(),
                "goals_against": df[f"pm_goals_{opp}"].to_numpy(),
                "xg_for": df[f"pm_{me}_xg"].to_numpy(),
                "xg_against": df[f"pm_{opp}_xg"].to_numpy(),
                "shots_for": df[f"pm_{me}_shots_total"].to_numpy(),
                "shots_against": df[f"pm_{opp}_shots_total"].to_numpy(),
                "sot_for": df[f"pm_{me}_shots_on_goal"].to_numpy(),
                "sot_against": df[f"pm_{opp}_shots_on_goal"].to_numpy(),
                "sib_for": df[f"pm_{me}_shots_inside_box"].to_numpy(),
                "sib_against": df[f"pm_{opp}_shots_inside_box"].to_numpy(),
                "corners_for": df[f"pm_{me}_corners"].to_numpy(),
                "corners_against": df[f"pm_{opp}_corners"].to_numpy(),
                "possession": df[f"pm_{me}_possession"].to_numpy(),
                "pass_accuracy": df[f"pm_{me}_pass_accuracy"].to_numpy(),
                "reds_for": df[f"pm_{me}_red_cards"].to_numpy(),
                "reds_against": df[f"pm_{opp}_red_cards"].to_numpy(),
                "ht_goals_for": df[f"pm_{me}_goals_ht"].to_numpy(),
                "ht_goals_against": df[f"pm_{opp}_goals_ht"].to_numpy(),
            })
            return b

        long = pd.concat([side(True), side(False)], ignore_index=True)
        long["goal_diff"] = long["goals_for"] - long["goals_against"]
        long["xg_diff"] = long["xg_for"] - long["xg_against"]
        long["won"] = (long["goal_diff"] > 0).astype(np.float32)
        long["drew"] = (long["goal_diff"] == 0).astype(np.float32)
        long["lost"] = (long["goal_diff"] < 0).astype(np.float32)
        long["points"] = long["won"] * 3.0 + long["drew"]
        # Unplayed fixtures contribute nothing to anyone's form.
        unplayed = long["goals_for"].isna().to_numpy()
        long.loc[unplayed, ["won", "drew", "lost", "points", "goal_diff"]] = np.nan
        return long

    def _rolling_form(self, long: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        long = long.sort_values(["team_id", "date_utc", "fixture_id"]).reset_index(drop=True)
        keys = long["team_id"]

        lagged = long.groupby(keys, sort=False)[FORM_BASE_COLS].shift(1).astype(np.float32)
        lagged["team_id"] = long["team_id"].to_numpy()

        pieces = []
        for w in cfg.rolling_windows:
            r = (lagged.groupby("team_id", sort=False)[FORM_BASE_COLS]
                 .rolling(w, min_periods=cfg.rolling_min_periods).mean()
                 .reset_index(level=0, drop=True).sort_index())
            r.columns = [f"{c}_r{w}" for c in FORM_BASE_COLS]
            pieces.append(r.astype(np.float32))
        form = pd.concat(pieces, axis=1)

        prev_date = long.groupby(keys, sort=False)["date_utc"].shift(1)
        prev_known = long.groupby(keys, sort=False)["stats_known_at"].shift(1)
        form["rest_days"] = ((long["date_utc"] - prev_date).dt.total_seconds() / 86400.0).astype(np.float32)
        form["matches_prior"] = long.groupby(keys, sort=False).cumcount().astype(np.float32)

        guard = prev_known.notna() & (
            prev_known > long["date_utc"] - pd.Timedelta(hours=cfg.leak_guard_hours))
        n_guard = int(guard.sum())
        if n_guard:
            LOGGER.warning("known_at guard nulled form on %s team-matches", f"{n_guard:,}")
            cols = form.columns.difference(["matches_prior"])
            form.loc[guard.to_numpy(), cols] = np.nan

        form["fixture_id"] = long["fixture_id"].to_numpy()
        form["is_home"] = long["is_home"].to_numpy()
        return form

    # ------------------------------------------------------------------ #
    # Elo
    # ------------------------------------------------------------------ #

    def _elo(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        o = df.sort_values(["date_utc", "fixture_id"])
        home = o["home_team_id"].to_numpy()
        away = o["away_team_id"].to_numpy()
        y = o["y"].to_numpy()

        ratings: Dict[int, float] = {}
        n = len(o)
        pre_h = np.empty(n, dtype=np.float32)
        pre_a = np.empty(n, dtype=np.float32)
        exp_h = np.empty(n, dtype=np.float32)
        start, k, hadv = cfg.elo_start, cfg.elo_k, cfg.elo_home_adv

        for i in range(n):
            rh = ratings.get(home[i], start)
            ra = ratings.get(away[i], start)
            pre_h[i], pre_a[i] = rh, ra
            e = 1.0 / (1.0 + 10.0 ** (-((rh + hadv) - ra) / 400.0))
            exp_h[i] = e
            if y[i] < 0:
                continue  # unplayed: read, never update
            s = 1.0 if y[i] == CLASS_HOME else (0.5 if y[i] == CLASS_DRAW else 0.0)
            d = k * (s - e)
            ratings[home[i]] = rh + d
            ratings[away[i]] = ra - d

        return pd.DataFrame({
            "fixture_id": o["fixture_id"].to_numpy(),
            "elo_home": pre_h, "elo_away": pre_a,
            "elo_diff": (pre_h - pre_a).astype(np.float32),
            "elo_exp_home": exp_h,
        })

    # ------------------------------------------------------------------ #
    # Market
    # ------------------------------------------------------------------ #

    @staticmethod
    def market_features(df: pd.DataFrame) -> pd.DataFrame:
        odds = df[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
        valid = np.isfinite(odds).all(axis=1) & (odds > 1.0).all(axis=1)

        out = pd.DataFrame(index=df.index)
        out["has_odds"] = valid.astype(np.uint8)
        prop = np.full_like(odds, np.nan)
        shin = np.full_like(odds, np.nan)
        if valid.any():
            prop[valid] = devig_proportional(odds[valid])
            shin[valid] = devig_shin(odds[valid])

        for i, c in enumerate(CLASS_NAMES):
            out[f"mkt_prop_{c}"] = prop[:, i].astype(np.float32)
            out[f"mkt_shin_{c}"] = shin[:, i].astype(np.float32)
            lo = np.full(len(odds), np.nan)
            lo[valid] = np.log(odds[valid, i])
            out[f"mkt_logodds_{c}"] = lo.astype(np.float32)

        ov = np.full(len(odds), np.nan)
        ov[valid] = (1.0 / odds[valid]).sum(axis=1) - 1.0
        out["mkt_overround"] = ov.astype(np.float32)
        out["mkt_fav_margin"] = (out["mkt_shin_H"] - out["mkt_shin_A"]).astype(np.float32)
        out["mkt_entropy"] = (-(shin * np.log(np.clip(shin, 1e-9, 1)))).sum(axis=1).astype(np.float32)
        out["mkt_max_prob"] = np.nanmax(shin, axis=1).astype(np.float32)
        return out

    # ------------------------------------------------------------------ #
    # Lineups (opt-in)
    # ------------------------------------------------------------------ #

    def lineup_features(self, df: pd.DataFrame, lineups: pd.DataFrame,
                        players: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Squad-level pre-match signal.

        Emits, per side:
          formation        starting shape (categorical)
          coach_matches    lagged count of matches under the current coach
          coach_change     1 if the coach differs from the team's previous match
          xi_rating        mean lagged form-rating of the named starters
          xi_continuity    Jaccard overlap of the XI with the previous XI

        `xi_rating` uses each player's rolling rating from PRIOR matches only --
        fixture_players.rating is a post-match number and is lagged per player
        before aggregation.
        """
        base = df[["fixture_id", "date_utc", "home_team_id", "away_team_id"]].copy()

        lu = lineups.sort_values(["team_id", "fixture_id"]).copy()
        lu = lu.merge(df[["fixture_id", "date_utc"]], on="fixture_id", how="inner")
        lu = lu.sort_values(["team_id", "date_utc", "fixture_id"]).reset_index(drop=True)

        g = lu.groupby("team_id", sort=False)
        prev_coach = g["coach_name"].shift(1)
        lu["coach_change"] = (lu["coach_name"].notna() & prev_coach.notna()
                              & (lu["coach_name"] != prev_coach)).astype(np.float32)
        lu["coach_matches"] = (
            g.cumcount() - g["coach_change"].transform(
                lambda s: s.cumsum().groupby(s.cumsum()).transform("min").fillna(0))
        ).astype(np.float32)

        team_feats = lu[["fixture_id", "team_id", "formation",
                         "coach_change", "coach_matches"]].copy()

        # ---- starting XI quality + continuity ----------------------------
        if players is not None and len(players):
            fp = players[players["is_starter"].fillna(False).astype(bool)].copy()
            fp = fp.merge(df[["fixture_id", "date_utc"]], on="fixture_id", how="inner")
            fp = fp.sort_values(["player_id", "date_utc", "fixture_id"]).reset_index(drop=True)

            # Lag the rating per player, then roll: never the current match.
            lag = fp.groupby("player_id", sort=False)["rating"].shift(1)
            fp["rating_r10"] = (lag.groupby(fp["player_id"]).rolling(10, min_periods=3)
                                .mean().reset_index(level=0, drop=True).sort_index()
                                .astype(np.float32))
            xi = (fp.groupby(["fixture_id", "team_id"], observed=True)
                    .agg(xi_rating=("rating_r10", "mean"),
                         xi_size=("player_id", "size"))
                    .reset_index())

            sets = (fp.groupby(["team_id", "fixture_id"], observed=True)["player_id"]
                      .apply(frozenset).reset_index(name="xi"))
            sets = sets.merge(df[["fixture_id", "date_utc"]], on="fixture_id", how="inner")
            sets = sets.sort_values(["team_id", "date_utc", "fixture_id"])
            prev_xi = sets.groupby("team_id", sort=False)["xi"].shift(1)
            cont = [
                (len(a & b) / len(a | b)) if isinstance(a, frozenset) and isinstance(b, frozenset)
                and len(a | b) else np.nan
                for a, b in zip(sets["xi"], prev_xi)
            ]
            sets["xi_continuity"] = np.array(cont, dtype=np.float32)

            team_feats = team_feats.merge(xi, on=["fixture_id", "team_id"], how="left")
            team_feats = team_feats.merge(
                sets[["fixture_id", "team_id", "xi_continuity"]],
                on=["fixture_id", "team_id"], how="left")

        cols = [c for c in team_feats.columns if c not in {"fixture_id", "team_id"}]
        h = base.merge(team_feats, left_on=["fixture_id", "home_team_id"],
                       right_on=["fixture_id", "team_id"], how="left")
        a = base.merge(team_feats, left_on=["fixture_id", "away_team_id"],
                       right_on=["fixture_id", "team_id"], how="left")

        out = pd.DataFrame({"fixture_id": base["fixture_id"].to_numpy()})
        for c in cols:
            out[f"h_{c}"] = h[c].to_numpy()
            out[f"a_{c}"] = a[c].to_numpy()
        for c in cols:
            if pd.api.types.is_numeric_dtype(out[f"h_{c}"]) and pd.api.types.is_numeric_dtype(out[f"a_{c}"]):
                out[f"d_{c}"] = (out[f"h_{c}"] - out[f"a_{c}"]).astype(np.float32)
        for side in ("h", "a"):
            col = f"{side}_formation"
            if col in out.columns:
                out[col] = out[col].astype("category")
        return out

    # ------------------------------------------------------------------ #
    # Build
    # ------------------------------------------------------------------ #

    def build(self, raw: pd.DataFrame, loader=None) -> pd.DataFrame:
        cfg = self.cfg
        df = self.attach_target(raw)

        if cfg.min_league_fixtures > 0:
            counts = df["league_id"].value_counts()
            keep = counts[counts >= cfg.min_league_fixtures].index
            before = len(df)
            df = df[df["league_id"].isin(keep)].copy()
            LOGGER.info("league gate: %d leagues kept, %s fixtures dropped",
                        len(keep), f"{before - len(df):,}")

        feats = df.copy()
        feats["fixture_id"] = feats["fixture_id"].astype("int64")

        if cfg.use_form:
            LOGGER.info("form       : building on %s fixtures", f"{len(df):,}")
            form = self._rolling_form(self._to_team_long(df))
            form_cols = [c for c in form.columns if c not in {"fixture_id", "is_home"}]
            hf = form.loc[form["is_home"] == 1, ["fixture_id"] + form_cols].rename(
                columns={c: f"h_{c}" for c in form_cols})
            af = form.loc[form["is_home"] == 0, ["fixture_id"] + form_cols].rename(
                columns={c: f"a_{c}" for c in form_cols})
            for blk in (hf, af):
                blk["fixture_id"] = blk["fixture_id"].astype("int64")
            feats = feats.merge(hf, on="fixture_id", how="left")
            feats = feats.merge(af, on="fixture_id", how="left")
            diffs = {f"d_{c}": (feats[f"h_{c}"] - feats[f"a_{c}"]).astype(np.float32)
                     for c in form_cols}
            feats = pd.concat([feats, pd.DataFrame(diffs, index=feats.index)], axis=1)

        if cfg.use_elo:
            LOGGER.info("elo        : sequential pass")
            feats = feats.merge(self._elo(feats), on="fixture_id", how="left")

        if cfg.use_market:
            feats = pd.concat([feats, self.market_features(feats)], axis=1)

        feats = feats.copy()  # de-fragment after the wide concat/merge chain

        if cfg.use_lineups and loader is not None:
            LOGGER.info("lineups    : joining squad features")
            ids = feats["fixture_id"].to_numpy()
            lu = loader.load_lineups(ids)
            pl = loader.load_players(ids)
            feats = feats.merge(self.lineup_features(feats, lu, pl),
                                on="fixture_id", how="left")

        feats["month"] = feats["date_utc"].dt.month.astype(np.int8)
        feats["dow"] = feats["date_utc"].dt.dayofweek.astype(np.int8)
        feats["league_id"] = feats["league_id"].astype("category")

        if cfg.require_odds:
            before = len(feats)
            feats = feats[feats["odds_H"].notna()].copy()
            LOGGER.info("odds gate  : %s dropped", f"{before - len(feats):,}")

        feats = feats.sort_values(["date_utc", "fixture_id"]).reset_index(drop=True)
        LOGGER.info("features   : %s rows x %d cols", f"{len(feats):,}", feats.shape[1])
        return feats

    # ------------------------------------------------------------------ #
    # Selection
    # ------------------------------------------------------------------ #

    @staticmethod
    def feature_columns(df: pd.DataFrame, include_oof: bool = False,
                        drop_prefixes: Tuple[str, ...] = ()) -> List[str]:
        cols: List[str] = []
        for c in df.columns:
            if c.startswith("pm_") or c in BANNED_EXACT:
                continue
            if not include_oof and c.startswith(("prob_", "logit_", "diverge_")):
                continue
            if drop_prefixes and c.startswith(drop_prefixes):
                continue
            if pd.api.types.is_datetime64_any_dtype(df[c]):
                continue
            if pd.api.types.is_numeric_dtype(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype):
                cols.append(c)
        return cols
