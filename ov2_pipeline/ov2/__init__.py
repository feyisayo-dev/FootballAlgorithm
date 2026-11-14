"""ov2 -- 1X2 walk-forward OOF meta-labeling pipeline with leak forensics."""
from .config import Config, CLASS_NAMES, CLASS_HOME, CLASS_DRAW, CLASS_AWAY
from .ioload import HFDataLoader, IntegrityError, assert_unique
from .features import FeatureEngineer
from .dixon_coles import DixonColesModel, DixonColesFeatureBuilder
from .calibration import VectorScaler, IsotonicCalibrator, fit_calibrator, reliability_table
from .validation import WalkForwardValidator
from .meta import OV_MetaModel
from .value import ValueEngine
from .utils import configure_logging, expected_log_growth, devig_shin

__all__ = [
    "Config", "CLASS_NAMES", "CLASS_HOME", "CLASS_DRAW", "CLASS_AWAY",
    "HFDataLoader", "IntegrityError", "assert_unique", "FeatureEngineer",
    "DixonColesModel", "DixonColesFeatureBuilder", "VectorScaler",
    "IsotonicCalibrator", "fit_calibrator", "reliability_table",
    "WalkForwardValidator", "OV_MetaModel", "ValueEngine",
    "configure_logging", "expected_log_growth", "devig_shin",
]
__version__ = "2.0.0"
