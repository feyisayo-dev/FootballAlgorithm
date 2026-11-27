"""Central configuration. Every knob that changes a result lives here."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

HF_REPO: str = "eatpizzanot/soccer-dataset"
HF_RESOLVE: str = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"

CLASS_NAMES: Tuple[str, str, str] = ("H", "D", "A")
CLASS_HOME, CLASS_DRAW, CLASS_AWAY = 0, 1, 2
UNLABELLED = -1


@dataclass
class Config:
    # --- IO -----------------------------------------------------------------
    out_dir: Path = Path("./artifacts")
    cache_dir: Optional[Path] = Path("./hf_cache")

    # --- Universe -----------------------------------------------------------
    walk_start_year: int = 2016
    walk_end_year: int = 2025
    execution_year: int = 2026
    history_lookback_years: int = 5
    season_mode: str = "calendar"          # 'calendar' | 'european'
    european_cutover_month: int = 8
    status_whitelist: Tuple[str, ...] = ("FT",)
    min_league_fixtures: int = 500
    require_odds: bool = True

    # --- Integrity ----------------------------------------------------------
    #: Abort instead of warn when a merge produces duplicate fixture rows.
    strict_integrity: bool = True
    #: Fixtures whose kickoff timestamp is exactly midnight are date-only rows
    #: from football-data.co.uk. Ordering within that day is unknowable.
    drop_midnight_timestamps: bool = False

    # --- Feature groups (ablation switches) ---------------------------------
    use_form: bool = True
    use_elo: bool = True
    use_market: bool = True
    use_dixon_coles: bool = True
    use_lineups: bool = False              # 10M-row join; opt in deliberately

    rolling_windows: Tuple[int, ...] = (5, 10, 20)
    rolling_min_periods: int = 3
    leak_guard_hours: float = 3.0

    elo_k: float = 20.0
    elo_home_adv: float = 60.0
    elo_start: float = 1500.0

    # --- Dixon-Coles --------------------------------------------------------
    #: Exponential time-decay half-life in days for the DC likelihood.
    dc_half_life_days: float = 180.0
    dc_min_league_matches: int = 300
    dc_max_goals: int = 10
    dc_maxiter: int = 200

    # --- Base model ---------------------------------------------------------
    base_params: Dict = field(default_factory=lambda: {
        "objective": "multiclass",
        "num_class": 3,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_data_in_leaf": 300,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l1": 0.5,
        "lambda_l2": 10.0,
        "max_bin": 255,
        "verbosity": -1,
        "num_threads": 0,
        "seed": 42,
    })
    base_num_rounds: int = 4000
    base_early_stopping: int = 200
    valid_tail_years: int = 1

    # --- Money-oriented training -------------------------------------------
    #: 'none'      -> plain logloss, every fixture weighted equally
    #: 'longshot'  -> weight by 1/max(market prob): tail fixtures dominate
    #: 'bettable'  -> weight 1.0 inside the bettable odds band, 0.1 outside
    sample_weight_mode: str = "longshot"
    bettable_odds: Tuple[float, float] = (1.5, 8.0)
    #: Early stopping metric. 'logloss' = accuracy-flavoured.
    #: 'growth' = expected log-bankroll growth on the validation fold.
    early_stopping_metric: str = "growth"

    # --- Calibration --------------------------------------------------------
    calibrate: bool = True
    calibration_method: str = "vector"     # 'vector' | 'isotonic' | 'none'
    calibration_tail_years: int = 1

    # --- Meta ---------------------------------------------------------------
    meta_params: Dict = field(default_factory=lambda: {
        "objective": "multiclass",
        "num_class": 3,
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_data_in_leaf": 400,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": 20.0,
        "verbosity": -1,
        "num_threads": 0,
        "seed": 1337,
    })
    meta_num_rounds: int = 4000
    meta_early_stopping: int = 200
    meta_start_year: int = 2018
    #: 'expanding' reproduces the original spec. 'rolling' gives every base
    #: model identical history depth, which removes the train-depth shift
    #: between the OOF probabilities and the execution-year probabilities.
    walk_mode: str = "expanding"           # 'expanding' | 'rolling'
    rolling_train_years: int = 6

    # --- Execution ----------------------------------------------------------
    min_edge: float = 0.04
    kelly_fraction: float = 0.20
    max_stake_frac: float = 0.02
    bootstrap_iters: int = 2000

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.season_mode not in {"calendar", "european"}:
            raise ValueError("season_mode must be 'calendar' or 'european'")
        if self.walk_mode not in {"expanding", "rolling"}:
            raise ValueError("walk_mode must be 'expanding' or 'rolling'")

    # -- derived paths -------------------------------------------------------
    @property
    def feature_store(self) -> Path:
        return self.out_dir / "feature_store.parquet"

    @property
    def ov_file(self) -> Path:
        return self.out_dir / "OV_file.parquet"

    @property
    def meta_model(self) -> Path:
        return self.out_dir / "ov_meta_model.txt"

    @property
    def predictions(self) -> Path:
        return self.out_dir / f"predictions_{self.execution_year}.parquet"

    def ablation(self, **groups: bool) -> "Config":
        """Return a shallow copy with feature groups toggled."""
        import copy
        cfg = copy.copy(self)
        for key, val in groups.items():
            if not hasattr(cfg, key):
                raise AttributeError(key)
            setattr(cfg, key, val)
        return cfg
