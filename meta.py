"""
Stacking layer + execution-year inference.

Distribution shift, stated plainly: under `walk_mode='expanding'` the OOF
probabilities come from base models trained on 1..9 seasons, while the
execution-year probabilities come from a model trained on all of them.
`n_train_seasons` is carried as a feature and `meta_start_year` drops the
thinnest folds, which narrows the gap. Setting `walk_mode='rolling'` removes
it entirely by giving every base model identical history depth -- prefer that
unless you have a reason not to.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ImportError as exc:  # pragma: no cover
    raise ImportError("pip install lightgbm") from exc

from .calibration import fit_calibrator
from .config import CLASS_HOME, CLASS_DRAW, CLASS_AWAY, CLASS_NAMES, Config
from .dixon_coles import DixonColesFeatureBuilder
from .features import FeatureEngineer
from .utils import (LOGGER, expected_log_growth, multiclass_logloss,
                    safe_logit, sample_weights)
from .validation import WalkForwardValidator, make_growth_eval
from .value import ValueEngine


class OV_MetaModel:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.booster: Optional[lgb.Booster] = None
        self.features: List[str] = []
        self.calibrator = None

    # ------------------------------------------------------------------ #

    @staticmethod
    def attach_oof_features(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        p = out[["prob_H", "prob_D", "prob_A"]].to_numpy(dtype=np.float64)
        for i, c in enumerate(CLASS_NAMES):
            out[f"logit_{c}"] = safe_logit(p[:, i]).astype(np.float32)
        out["prob_max"] = p.max(axis=1).astype(np.float32)
        out["prob_entropy"] = (-(p * np.log(np.clip(p, 1e-9, 1))).sum(axis=1)).astype(np.float32)
        out["prob_HA_spread"] = (p[:, 0] - p[:, 2]).astype(np.float32)
        # Divergence from the market is the whole point of stacking: the meta
        # learns when the base model's disagreement with the line is signal.
        for i, c in enumerate(CLASS_NAMES):
            mk = f"mkt_shin_{c}"
            if mk in out.columns:
                out[f"diverge_{c}"] = (out[f"prob_{c}"] - out[mk]).astype(np.float32)
        return out

    def build_training_frame(self, feats: pd.DataFrame, ov: pd.DataFrame) -> pd.DataFrame:
        cols = ["fixture_id", "prob_H", "prob_D", "prob_A", "n_train_seasons"]
        m = feats.merge(ov[cols], on="fixture_id", how="inner")
        m = m[(m["season_year"] >= self.cfg.meta_start_year) & (m["y"] >= 0)].copy()
        m = self.attach_oof_features(m)
        LOGGER.info("meta frame : %s rows", f"{len(m):,}")
        return m

    # ------------------------------------------------------------------ #

    def fit(self, frame: pd.DataFrame) -> "OV_MetaModel":
        cfg = self.cfg
        self.features = FeatureEngineer.feature_columns(frame, include_oof=True)

        seasons = np.sort(frame["season_year"].unique())
        cut = seasons[-1]
        tr = frame[frame["season_year"] < cut]
        va = frame[frame["season_year"] == cut]
        LOGGER.info("meta split : train<%d (%s) valid==%d (%s) | %d features",
                    cut, f"{len(tr):,}", cut, f"{len(va):,}", len(self.features))

        mkt_tr = tr[["mkt_shin_H", "mkt_shin_D", "mkt_shin_A"]].to_numpy(dtype=np.float64)
        odds_tr = tr[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
        w = sample_weights(cfg.sample_weight_mode, mkt_tr, odds_tr, cfg.bettable_odds)

        dtrain = lgb.Dataset(tr[self.features], label=tr["y"], weight=w)
        dvalid = lgb.Dataset(va[self.features], label=va["y"], reference=dtrain)

        params = dict(cfg.meta_params)
        odds_va = va[["odds_H", "odds_D", "odds_A"]].to_numpy(dtype=np.float64)
        if cfg.early_stopping_metric == "growth":
            params["metric"] = "None"
            feval = make_growth_eval(odds_va, cfg)
            cbs = [lgb.early_stopping(cfg.meta_early_stopping, first_metric_only=True,
                                      verbose=False), lgb.log_evaluation(0)]
        else:
            params["metric"] = "multi_logloss"
            feval = None
            cbs = [lgb.early_stopping(cfg.meta_early_stopping, verbose=False),
                   lgb.log_evaluation(0)]

        self.booster = lgb.train(params, dtrain, num_boost_round=cfg.meta_num_rounds,
                                 valid_sets=[dvalid], feval=feval, callbacks=cbs)
        self.booster.save_model(str(cfg.meta_model))

        best = self.booster.best_iteration
        va_p = self.booster.predict(va[self.features], num_iteration=best)
        if cfg.calibrate:
            self.calibrator = fit_calibrator(cfg.calibration_method, va_p, va["y"].to_numpy())
            if self.calibrator is not None:
                va_p = self.calibrator.transform(va_p)

        y = va["y"].to_numpy()
        base_p = va[["prob_H", "prob_D", "prob_A"]].to_numpy(dtype=np.float64)
        b_ll, m_ll = multiclass_logloss(y, base_p), multiclass_logloss(y, va_p)
        b_g, b_n = expected_log_growth(y, base_p, odds_va, cfg.min_edge,
                                       cfg.kelly_fraction, cfg.max_stake_frac)
        m_g, m_n = expected_log_growth(y, va_p, odds_va, cfg.min_edge,
                                       cfg.kelly_fraction, cfg.max_stake_frac)
        LOGGER.info("holdout %d | ll %.5f -> %.5f (%+.5f) | growth %+.6f -> %+.6f "
                    "| bets %s -> %s", cut, b_ll, m_ll, m_ll - b_ll, b_g, m_g,
                    f"{b_n:,}", f"{m_n:,}")
        if m_g <= b_g:
            LOGGER.warning("stacking did not improve bankroll growth over the base model")

        pd.DataFrame({"feature": self.booster.feature_name(),
                      "gain": self.booster.feature_importance("gain")}) \
            .sort_values("gain", ascending=False) \
            .to_csv(cfg.out_dir / "meta_feature_importance.csv", index=False)
        return self

    def load(self) -> "OV_MetaModel":
        self.booster = lgb.Booster(model_file=str(self.cfg.meta_model))
        self.features = list(self.booster.feature_name())
        return self

    # ------------------------------------------------------------------ #

    def _train_execution_base(self, feats: pd.DataFrame):
        cfg = self.cfg
        wf = WalkForwardValidator(cfg)
        train = wf._train_window(feats, cfg.execution_year)
        if cfg.use_dixon_coles:
            dc = DixonColesFeatureBuilder(cfg.dc_half_life_days, cfg.dc_min_league_matches,
                                          cfg.dc_max_goals, cfg.dc_maxiter).fit(train)
        else:
            dc = None
        if dc is not None:
            train = pd.concat([train.drop(columns=DixonColesFeatureBuilder.FEATURES,
                                          errors="ignore"), dc.transform(train)], axis=1)
        features = FeatureEngineer.feature_columns(train, include_oof=False)
        booster, best, cal = wf._fit_fold(train, features)
        booster.save_model(str(cfg.out_dir / "base_model_execution.txt"))
        LOGGER.info("execution base: %s rows, %d iters", f"{len(train):,}", best)
        return booster, best, cal, features, dc

    def predict_execution_year(self, feats: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        if self.booster is None:
            self.load()

        window = feats[feats["season_year"] == cfg.execution_year]
        forward = window[window["y"] < 0]
        target = (forward if len(forward) else window).copy()
        LOGGER.info("%d slice : %s fixtures (%s unplayed forward card)",
                    cfg.execution_year, f"{len(window):,}", f"{len(forward):,}")
        if target.empty:
            raise RuntimeError(f"no fixtures for season_year == {cfg.execution_year}")

        base, best, cal, base_features, dc = self._train_execution_base(feats)
        if dc is not None:
            target = pd.concat([target.drop(columns=DixonColesFeatureBuilder.FEATURES,
                                            errors="ignore"), dc.transform(target)], axis=1)

        raw = base.predict(target[base_features], num_iteration=best)
        proba = cal.transform(raw) if cal is not None else raw
        target["prob_H"] = proba[:, CLASS_HOME].astype(np.float32)
        target["prob_D"] = proba[:, CLASS_DRAW].astype(np.float32)
        target["prob_A"] = proba[:, CLASS_AWAY].astype(np.float32)
        target["n_train_seasons"] = np.int16(
            cfg.rolling_train_years if cfg.walk_mode == "rolling"
            else cfg.execution_year - int(feats["season_year"].min()))
        target = self.attach_oof_features(target)

        missing = [f for f in self.features if f not in target.columns]
        for c in missing:
            target[c] = np.nan
        if missing:
            LOGGER.warning("meta features missing at inference, filled NaN: %s", missing[:10])

        meta_p = self.booster.predict(target[self.features],
                                      num_iteration=self.booster.best_iteration)
        if self.calibrator is not None:
            meta_p = self.calibrator.transform(meta_p)

        out = pd.DataFrame({
            "fixture_id": target["fixture_id"].to_numpy(),
            "date_utc": target["date_utc"].to_numpy(),
            "league_id": target["league_id"].astype("int32").to_numpy(),
            "home_team_id": target["home_team_id"].to_numpy(),
            "away_team_id": target["away_team_id"].to_numpy(),
            "base_prob_H": target["prob_H"].to_numpy(),
            "base_prob_D": target["prob_D"].to_numpy(),
            "base_prob_A": target["prob_A"].to_numpy(),
            "meta_prob_H": meta_p[:, CLASS_HOME].astype(np.float32),
            "meta_prob_D": meta_p[:, CLASS_DRAW].astype(np.float32),
            "meta_prob_A": meta_p[:, CLASS_AWAY].astype(np.float32),
            "odds_H": target["odds_H"].to_numpy(),
            "odds_D": target["odds_D"].to_numpy(),
            "odds_A": target["odds_A"].to_numpy(),
        })
        out = ValueEngine(cfg).attach(out, prob_prefix="meta_prob_")
        out.to_parquet(cfg.predictions, index=False)
        LOGGER.info("wrote %s (%s rows)", cfg.predictions, f"{len(out):,}")
        return out
