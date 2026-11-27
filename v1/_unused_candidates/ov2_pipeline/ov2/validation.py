"""
Walk-forward OOF generation.

Two changes that matter versus the accuracy-first version:

1. Early stopping can optimise expected log bankroll growth instead of
   logloss. Logloss rewards sharpening probabilities on 1.15 favourites you
   would never back. Growth rewards being right where the price pays.

2. Every fold refits the Dixon-Coles league models and the calibrator on the
   training window only, so the score-model features and the calibration map
   are as out-of-sample as the booster itself.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover
    raise ImportError("pip install lightgbm") from exc

from .calibration import fit_calibrator, reliability_table
from .config import CLASS_HOME, CLASS_DRAW, CLASS_AWAY, Config
from .dixon_coles import DixonColesFeatureBuilder
from .features import FeatureEngineer
from .utils import (LOGGER, expected_log_growth, multiclass_brier,
                    multiclass_logloss, sample_weights)


def make_growth_eval(odds: np.ndarray, cfg: Config):
    """
    LightGBM custom eval returning mean log bankroll growth (higher better).

    This is what turns the model from an accuracy machine into a staking
    machine: early stopping now halts where money stops accruing, not where
    average surprise stops falling.
    """
    def _eval(preds: np.ndarray, dataset: "lgb.Dataset"):
        y = dataset.get_label().astype(int)
        p = preds.reshape(len(y), 3) if preds.ndim == 1 else preds
        g, _ = expected_log_growth(y, p, odds, cfg.min_edge,
                                   cfg.kelly_fraction, cfg.max_stake_frac)
        return "growth", float(g), True
    return _eval


class WalkForwardValidator:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.fold_metrics: List[Dict] = []
        self.reliability: List[pd.DataFrame] = []

    # ------------------------------------------------------------------ #

    def _train_window(self, feats: pd.DataFrame, year: int) -> pd.DataFrame:
        cfg = self.cfg
        lab = feats[feats["y"] >= 0]
        if cfg.walk_mode == "rolling":
            lo = year - cfg.rolling_train_years
            return lab[(lab["season_year"] >= lo) & (lab["season_year"] < year)].copy()
        return lab[lab["season_year"] < year].copy()

    @staticmethod
    def _split_tail(df: pd.DataFrame, n_years: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        seasons = np.sort(df["season_year"].unique())
        if len(seasons) > n_years:
            cut = seasons[-n_years]
            return df[df["season_year"] < cut].copy(), df[df["season_year"] >= cut].copy()
        k = int(len(df) * 0.85)
        return df.iloc[:k].copy(), df.iloc[k:].copy()

    def _odds_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)

    def _weights(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        cfg = self.cfg
        mkt = df[["mkt_shin_H", "mkt_shin_D", "mkt_shin_A"]].to_numpy(dtype=np.float64) \
            if "mkt_shin_H" in df.columns else None
        return sample_weights(cfg.sample_weight_mode, mkt, self._odds_matrix(df),
                              cfg.bettable_odds)

    # ------------------------------------------------------------------ #

    def _fit_fold(self, train: pd.DataFrame, features: List[str]):
        cfg = self.cfg
        tr, va = self._split_tail(train, cfg.valid_tail_years)

        dtrain = lgb.Dataset(tr[features], label=tr["y"], weight=self._weights(tr))
        dvalid = lgb.Dataset(va[features], label=va["y"], reference=dtrain)

        params = dict(cfg.base_params)
        callbacks = [lgb.log_evaluation(0)]
        if cfg.early_stopping_metric == "growth":
            params["metric"] = "None"
            feval = make_growth_eval(self._odds_matrix(va), cfg)
            callbacks.insert(0, lgb.early_stopping(cfg.base_early_stopping,
                                                   first_metric_only=True, verbose=False))
        else:
            params["metric"] = "multi_logloss"
            feval = None
            callbacks.insert(0, lgb.early_stopping(cfg.base_early_stopping, verbose=False))

        booster = lgb.train(params, dtrain, num_boost_round=cfg.base_num_rounds,
                            valid_sets=[dvalid], feval=feval, callbacks=callbacks)
        best = booster.best_iteration or cfg.base_num_rounds

        cal = None
        if cfg.calibrate:
            va_p = booster.predict(va[features], num_iteration=best)
            cal = fit_calibrator(cfg.calibration_method, va_p, va["y"].to_numpy())
        return booster, best, cal

    # ------------------------------------------------------------------ #

    def run(self, feats: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        blocks: List[pd.DataFrame] = []

        for year in range(cfg.walk_start_year, cfg.walk_end_year + 1):
            train = self._train_window(feats, year)
            test = feats[(feats["season_year"] == year) & (feats["y"] >= 0)].copy()
            if len(train) < 3000 or test.empty:
                LOGGER.warning("skip %d (train=%s test=%s)", year,
                               f"{len(train):,}", f"{len(test):,}")
                continue

            # Dixon-Coles refit per fold on training data only.
            if cfg.use_dixon_coles:
                dc = DixonColesFeatureBuilder(cfg.dc_half_life_days,
                                              cfg.dc_min_league_matches,
                                              cfg.dc_max_goals, cfg.dc_maxiter).fit(train)
                train = pd.concat([train.drop(columns=DixonColesFeatureBuilder.FEATURES,
                                              errors="ignore"),
                                   dc.transform(train)], axis=1)
                test = pd.concat([test.drop(columns=DixonColesFeatureBuilder.FEATURES,
                                            errors="ignore"),
                                  dc.transform(test)], axis=1)

            features = FeatureEngineer.feature_columns(train, include_oof=False)
            booster, best, cal = self._fit_fold(train, features)

            raw = booster.predict(test[features], num_iteration=best)
            proba = cal.transform(raw) if cal is not None else raw

            blocks.append(pd.DataFrame({
                "fixture_id": test["fixture_id"].to_numpy(),
                "season_year": test["season_year"].to_numpy(),
                "date_utc": test["date_utc"].to_numpy(),
                "league_id": test["league_id"].astype("int32").to_numpy(),
                "home_team_id": test["home_team_id"].to_numpy(),
                "away_team_id": test["away_team_id"].to_numpy(),
                "y": test["y"].to_numpy(),
                "prob_H": proba[:, CLASS_HOME].astype(np.float32),
                "prob_D": proba[:, CLASS_DRAW].astype(np.float32),
                "prob_A": proba[:, CLASS_AWAY].astype(np.float32),
                "raw_H": raw[:, CLASS_HOME].astype(np.float32),
                "raw_D": raw[:, CLASS_DRAW].astype(np.float32),
                "raw_A": raw[:, CLASS_AWAY].astype(np.float32),
                "odds_H": test["odds_H"].to_numpy(),
                "odds_D": test["odds_D"].to_numpy(),
                "odds_A": test["odds_A"].to_numpy(),
                "n_train_rows": np.int32(len(train)),
                "n_train_seasons": np.int16(year - int(train["season_year"].min())),
                "best_iteration": np.int32(best),
            }))

            m = self._score(year, test, proba)
            self.fold_metrics.append(m)
            rel = reliability_table(test["y"].to_numpy(), proba)
            rel["season_year"] = year
            self.reliability.append(rel)

            LOGGER.info(
                "fold %d | n=%-7s | ll=%.5f | mkt=%.5f | d=%+.5f | acc=%.3f "
                "| mkt_acc=%.3f | growth=%+.6f | bets=%s | it=%d",
                year, f"{len(test):,}", m["model_logloss"], m["market_logloss"],
                m["logloss_delta"], m["accuracy"], m["market_accuracy"],
                m["log_growth"], f"{m['n_bets']:,}", best)

            del booster, train, test

        if not blocks:
            raise RuntimeError("no folds produced output")

        ov = pd.concat(blocks, ignore_index=True)
        ov.to_parquet(cfg.ov_file, index=False)
        pd.concat(self.reliability, ignore_index=True).to_csv(
            cfg.out_dir / "reliability.csv", index=False)
        LOGGER.info("wrote %s (%s rows)", cfg.ov_file, f"{len(ov):,}")
        self._report()
        return ov

    # ------------------------------------------------------------------ #

    def _score(self, year: int, test: pd.DataFrame, proba: np.ndarray) -> Dict:
        cfg = self.cfg
        y = test["y"].to_numpy()
        mkt = test[["mkt_shin_H", "mkt_shin_D", "mkt_shin_A"]].to_numpy(dtype=np.float64)
        odds = self._odds_matrix(test)
        ok = np.isfinite(mkt).all(axis=1)

        growth, n_bets = expected_log_growth(y, proba, odds, cfg.min_edge,
                                             cfg.kelly_fraction, cfg.max_stake_frac)
        return {
            "season_year": year,
            "n_test": int(len(test)),
            "model_logloss": multiclass_logloss(y, proba),
            "market_logloss": float(multiclass_logloss(y[ok], mkt[ok])) if ok.any() else np.nan,
            "logloss_delta": float(multiclass_logloss(y[ok], proba[ok])
                                   - multiclass_logloss(y[ok], mkt[ok])) if ok.any() else np.nan,
            "brier": multiclass_brier(y, proba),
            "accuracy": float((proba.argmax(1) == y).mean()),
            "market_accuracy": float((mkt[ok].argmax(1) == y[ok]).mean()) if ok.any() else np.nan,
            "log_growth": growth,
            "n_bets": n_bets,
            "bet_rate": float(n_bets / max(len(test), 1)),
        }

    def _report(self) -> None:
        df = pd.DataFrame(self.fold_metrics)
        df.to_csv(self.cfg.out_dir / "walkforward_metrics.csv", index=False)
        beat = int((df["logloss_delta"] < 0).sum())
        mean_d = float(df["logloss_delta"].mean())

        LOGGER.info("=" * 82)
        LOGGER.info("beat closing line in %d/%d folds | mean delta %+.5f",
                    beat, len(df), mean_d)
        LOGGER.info("mean log growth %+.6f | mean bet rate %.1f%%",
                    float(df["log_growth"].mean()), float(df["bet_rate"].mean() * 100))

        # The sanity gate. A stable large negative delta is a leak, not an edge.
        if mean_d < -0.03:
            LOGGER.error(
                "IMPLAUSIBLE: mean logloss %.4f better than Pinnacle closing. "
                "Published models MATCH the closing line; they do not beat it by "
                "this margin. Run `python -m ov2.cli diagnose` before trusting "
                "anything downstream.", -mean_d)
        elif mean_d >= 0:
            LOGGER.warning("no edge: model does not beat the de-vigged closing line")
        LOGGER.info("=" * 82)
