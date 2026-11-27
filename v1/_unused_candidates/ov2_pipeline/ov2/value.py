"""
Edge, staking, and honest backtesting.

The backtest here reports a bootstrap confidence interval on ROI. That is not
decoration. With 2,000 bets at 5% ROI, the 95% CI typically spans roughly
-2% to +12%: the point estimate is not distinguishable from zero, and a
pipeline that prints "ROI 5.2%" without the interval is lying by omission.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import CLASS_NAMES, Config
from .utils import LOGGER, bootstrap_ci


class ValueEngine:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    # ------------------------------------------------------------------ #

    def attach(self, df: pd.DataFrame, prob_prefix: str = "prob_") -> pd.DataFrame:
        cfg = self.cfg
        out = df.copy()
        probs = out[[f"{prob_prefix}{c}" for c in CLASS_NAMES]].to_numpy(dtype=np.float64)
        odds = out[[f"odds_{c}" for c in CLASS_NAMES]].to_numpy(dtype=np.float64)

        ev = probs * odds - 1.0
        for i, c in enumerate(CLASS_NAMES):
            out[f"edge_{c}"] = ev[:, i].astype(np.float32)

        finite = np.where(np.isfinite(ev), ev, -np.inf)
        pick = finite.argmax(axis=1)
        rows = np.arange(len(out))

        out["best_selection"] = [CLASS_NAMES[i] for i in pick]
        out["best_pick_idx"] = pick.astype(np.int8)
        out["best_edge"] = ev[rows, pick].astype(np.float32)
        out["best_odds"] = odds[rows, pick].astype(np.float32)
        out["best_prob"] = probs[rows, pick].astype(np.float32)

        b = out["best_odds"].to_numpy(dtype=np.float64) - 1.0
        p = out["best_prob"].to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            kelly = (p * b - (1.0 - p)) / b
        stake = np.clip(np.nan_to_num(kelly, nan=0.0), 0.0, None) * cfg.kelly_fraction
        stake = np.minimum(stake, cfg.max_stake_frac)
        stake = np.where(out["best_edge"].to_numpy() >= cfg.min_edge, stake, 0.0)
        out["stake_frac"] = stake.astype(np.float32)
        out["is_bet"] = (out["stake_frac"] > 0).astype(np.uint8)

        rate = float(out["is_bet"].mean())
        LOGGER.info("value      : %s / %s selections clear edge >= %.3f (%.1f%%)",
                    f"{int(out['is_bet'].sum()):,}", f"{len(out):,}", cfg.min_edge, rate * 100)
        if rate > 0.25:
            LOGGER.error(
                "IMPLAUSIBLE bet rate %.1f%%: a sharp book is not mispricing one game in "
                "four. This means the probabilities are over-dispersed relative to the "
                "line -- check calibration (reliability.csv) before reading any ROI.", rate * 100)
        return out

    # ------------------------------------------------------------------ #

    def backtest(self, ov: pd.DataFrame, prob_prefix: str = "prob_") -> pd.DataFrame:
        """
        Per-season ROI with bootstrap CI.

        Upper bound, not a forecast. It assumes you get filled at the recorded
        closing price on 100% of selections. You will not: the prices that
        survive to closing at a beatable number are the ones the market has
        already decided are wrong in your direction.
        """
        cfg = self.cfg
        scored = self.attach(ov, prob_prefix=prob_prefix)
        bets = scored[scored["is_bet"] == 1].copy()
        if bets.empty:
            LOGGER.warning("backtest: zero qualifying bets")
            return pd.DataFrame()

        won = bets["y"].to_numpy() == bets["best_pick_idx"].to_numpy()
        bets["pnl_flat"] = np.where(won, bets["best_odds"] - 1.0, -1.0)
        bets["pnl_kelly"] = np.where(won, bets["stake_frac"] * (bets["best_odds"] - 1.0),
                                     -bets["stake_frac"])

        rows = []
        for season, g in bets.groupby("season_year"):
            pnl = g["pnl_flat"].to_numpy()
            lo, hi = bootstrap_ci(pnl, cfg.bootstrap_iters)
            rows.append({
                "season_year": int(season), "n_bets": len(g),
                "hit_rate": float(won[g.index - bets.index[0]].mean()) if False else float((pnl > 0).mean()),
                "avg_odds": float(g["best_odds"].mean()),
                "avg_edge": float(g["best_edge"].mean()),
                "roi_flat": float(pnl.mean()),
                "roi_ci_lo": lo, "roi_ci_hi": hi,
                "significant": bool(lo > 0),
                "bank_growth_kelly": float(g["pnl_kelly"].sum()),
            })

        allp = bets["pnl_flat"].to_numpy()
        lo, hi = bootstrap_ci(allp, cfg.bootstrap_iters)
        rows.append({"season_year": -1, "n_bets": len(bets),
                     "hit_rate": float((allp > 0).mean()),
                     "avg_odds": float(bets["best_odds"].mean()),
                     "avg_edge": float(bets["best_edge"].mean()),
                     "roi_flat": float(allp.mean()),
                     "roi_ci_lo": lo, "roi_ci_hi": hi,
                     "significant": bool(lo > 0),
                     "bank_growth_kelly": float(bets["pnl_kelly"].sum())})

        rep = pd.DataFrame(rows)
        rep.to_csv(cfg.out_dir / "backtest.csv", index=False)

        tot = rep[rep["season_year"] == -1].iloc[0]
        LOGGER.info("=" * 82)
        LOGGER.info("BACKTEST  n=%s  ROI %+.2f%%  95%% CI [%+.2f%%, %+.2f%%]  avg odds %.2f",
                    f"{int(tot['n_bets']):,}", tot["roi_flat"] * 100,
                    tot["roi_ci_lo"] * 100, tot["roi_ci_hi"] * 100, tot["avg_odds"])
        if not tot["significant"]:
            LOGGER.warning("ROI is NOT distinguishable from zero at 95%%. "
                           "Do not stake money on this.")
        LOGGER.info("closing-line fills assumed; treat as an upper bound")
        LOGGER.info("=" * 82)
        return rep

    # ------------------------------------------------------------------ #

    def clv(self, bets: pd.DataFrame, closing: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Closing line value: did the price move toward your bet after you placed
        it? CLV is the only backtest statistic that predicts forward profit.

        This dataset stores ONE price per fixture (odds.known_at ~= kickoff, so
        it is already the closing line). CLV is therefore not computable here.
        Supply `closing` with columns [fixture_id, close_H, close_D, close_A]
        from a second capture -- taken at your actual bet time versus at
        kickoff -- and this returns real CLV. Until then, every ROI number in
        this package is unfalsifiable.
        """
        if closing is None:
            LOGGER.error(
                "CLV not computable: this dataset has one price per fixture and it is "
                "already the closing line. You are structurally late by construction. "
                "Capture opening/bet-time prices before trusting any ROI here.")
            return pd.DataFrame()

        m = bets.merge(closing, on="fixture_id", how="inner")
        close_cols = {"H": "close_H", "D": "close_D", "A": "close_A"}
        taken = m["best_odds"].to_numpy(dtype=np.float64)
        close = np.array([m[close_cols[s]].iloc[i] for i, s in enumerate(m["best_selection"])],
                         dtype=np.float64)
        m["clv"] = (taken / close) - 1.0
        m["beat_close"] = (m["clv"] > 0).astype(np.uint8)
        LOGGER.info("CLV: mean %+.3f%% | beat close on %.1f%% of bets",
                    float(m["clv"].mean() * 100), float(m["beat_close"].mean() * 100))
        return m
