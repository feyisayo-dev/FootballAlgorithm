"""Command-line entrypoint."""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .config import Config
from .features import FeatureEngineer
from .ioload import HFDataLoader
from .utils import LOGGER, configure_logging


def build_feature_store(cfg: Config, force: bool = False) -> pd.DataFrame:
    if cfg.feature_store.exists() and not force:
        LOGGER.info("feature store hit: %s", cfg.feature_store)
        f = pd.read_parquet(cfg.feature_store)
        f["league_id"] = f["league_id"].astype("category")
        return f
    loader = HFDataLoader(cfg)
    raw = loader.build_match_frame()
    feats = FeatureEngineer(cfg).build(raw, loader=loader)
    w = feats.copy()
    w["league_id"] = w["league_id"].astype("int32")
    w.to_parquet(cfg.feature_store, index=False)
    LOGGER.info("feature store -> %s", cfg.feature_store)
    return feats


def cmd_schema(cfg: Config) -> None:
    rep = HFDataLoader(cfg).schema_report()
    rep.to_csv(cfg.out_dir / "schema_report.csv", index=False)
    key = rep[rep["column"] == "__ROWS__"]
    print(key[["table", "n_rows", "unique_on_key", "rows_per_key"]].to_string(index=False))
    print("\nrows_per_key must be exactly 1.0 for fixtures and match_stats.")


def cmd_diagnose(cfg: Config, force: bool = False) -> None:
    from .diagnostics import run_full_diagnostics
    feats = build_feature_store(cfg, force=force)
    ov = pd.read_parquet(cfg.ov_file) if cfg.ov_file.exists() else None
    run_full_diagnostics(feats, cfg, ov)


def cmd_walkforward(cfg: Config, force: bool = False) -> pd.DataFrame:
    from .validation import WalkForwardValidator
    from .value import ValueEngine
    feats = build_feature_store(cfg, force=force)
    ov = WalkForwardValidator(cfg).run(feats)
    ValueEngine(cfg).backtest(ov, prob_prefix="prob_")
    return ov


def cmd_meta(cfg: Config):
    from .meta import OV_MetaModel
    if not cfg.ov_file.exists():
        raise FileNotFoundError(f"{cfg.ov_file} missing -- run walkforward first")
    feats = build_feature_store(cfg)
    ov = pd.read_parquet(cfg.ov_file)
    m = OV_MetaModel(cfg)
    m.fit(m.build_training_frame(feats, ov))
    return m


def cmd_predict(cfg: Config) -> pd.DataFrame:
    from .meta import OV_MetaModel
    feats = build_feature_store(cfg)
    return OV_MetaModel(cfg).load().predict_execution_year(feats)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser("ov2", description="1X2 walk-forward OOF meta-labeling pipeline")
    p.add_argument("command", choices=["schema", "diagnose", "walkforward",
                                       "meta", "predict", "all"])
    p.add_argument("--out-dir", default="./artifacts")
    p.add_argument("--cache-dir", default="./hf_cache")
    p.add_argument("--season-mode", default="calendar", choices=["calendar", "european"])
    p.add_argument("--walk-mode", default="expanding", choices=["expanding", "rolling"])
    p.add_argument("--early-stopping", default="growth", choices=["growth", "logloss"])
    p.add_argument("--weights", default="longshot", choices=["none", "longshot", "bettable"])
    p.add_argument("--calibration", default="vector", choices=["vector", "isotonic", "none"])
    p.add_argument("--lineups", action="store_true", help="join the 10M-row player tables")
    p.add_argument("--no-dc", action="store_true", help="disable Dixon-Coles features")
    p.add_argument("--lenient", action="store_true", help="warn instead of abort on duplicates")
    p.add_argument("--min-edge", type=float, default=0.04)
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = parse_args(argv)
    configure_logging(logging.DEBUG if a.verbose else logging.INFO)
    warnings.simplefilter("ignore", category=FutureWarning)

    cfg = Config(
        out_dir=Path(a.out_dir), cache_dir=Path(a.cache_dir),
        season_mode=a.season_mode, walk_mode=a.walk_mode,
        early_stopping_metric=a.early_stopping,
        sample_weight_mode=a.weights,
        calibration_method=a.calibration, calibrate=a.calibration != "none",
        use_lineups=a.lineups, use_dixon_coles=not a.no_dc,
        strict_integrity=not a.lenient, min_edge=a.min_edge,
    )

    if a.command == "schema":
        cmd_schema(cfg)
    elif a.command == "diagnose":
        cmd_diagnose(cfg, force=a.force_rebuild)
    elif a.command == "walkforward":
        cmd_walkforward(cfg, force=a.force_rebuild)
    elif a.command == "meta":
        cmd_meta(cfg)
    elif a.command == "predict":
        cmd_predict(cfg)
    elif a.command == "all":
        cmd_diagnose(cfg, force=a.force_rebuild)
        cmd_walkforward(cfg)
        cmd_meta(cfg)
        cmd_predict(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
