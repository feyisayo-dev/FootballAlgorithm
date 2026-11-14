"""
Probability calibration.

Raw gradient-boosted probabilities are miscalibrated precisely in the tails,
which is where every value bet lives. An EV filter applied to uncalibrated
probabilities manufactures fake edge: the model's 0.22 on a 6.0 shot is really
0.17, and 0.22*6 - 1 = +32% "edge" that does not exist.

Two methods:
  vector    : multiclass Platt / vector scaling. Learns W (diag) and b on the
              logits. Three-ish parameters per class, no overfit risk, keeps
              the ranking intact and fixes over-confidence.
  isotonic  : per-class isotonic regression then renormalise. More flexible,
              can fix non-monotone miscalibration, needs more holdout data.

Fit on a holdout that the base model did not train on. `WalkForwardValidator`
carves the last `calibration_tail_years` seasons of each training window.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression

from .utils import LOGGER, multiclass_logloss, safe_logit, softmax


class VectorScaler:
    """Diagonal vector scaling on class logits: z' = w * z + b."""

    def __init__(self) -> None:
        self.w = np.ones(3)
        self.b = np.zeros(3)
        self.fitted = False

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "VectorScaler":
        z = np.log(np.clip(proba, 1e-9, 1.0))

        def nll(p: np.ndarray) -> float:
            w, b = p[:3], p[3:]
            q = softmax(z * w + b)
            return multiclass_logloss(y, q)

        res = minimize(nll, np.concatenate([np.ones(3), np.zeros(3)]),
                       method="L-BFGS-B",
                       bounds=[(0.1, 5.0)] * 3 + [(-3.0, 3.0)] * 3)
        self.w, self.b = res.x[:3], res.x[3:]
        self.fitted = True
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return proba
        z = np.log(np.clip(proba, 1e-9, 1.0))
        return softmax(z * self.w + self.b)


class IsotonicCalibrator:
    """Per-class isotonic on one-vs-rest, then renormalise to a simplex."""

    def __init__(self) -> None:
        self.models: List[Optional[IsotonicRegression]] = [None, None, None]
        self.fitted = False

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        for k in range(3):
            iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip")
            iso.fit(proba[:, k], (y == k).astype(float))
            self.models[k] = iso
        self.fitted = True
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return proba
        out = np.column_stack([self.models[k].predict(proba[:, k]) for k in range(3)])
        out = np.clip(out, 1e-6, None)
        return out / out.sum(axis=1, keepdims=True)


def make_calibrator(method: str):
    if method == "vector":
        return VectorScaler()
    if method == "isotonic":
        return IsotonicCalibrator()
    return None


def fit_calibrator(method: str, proba: np.ndarray, y: np.ndarray):
    """Fit and report the improvement. If it does not help, say so."""
    cal = make_calibrator(method)
    if cal is None or len(y) < 500:
        return None
    before = multiclass_logloss(y, proba)
    cal.fit(proba, y)
    after = multiclass_logloss(y, cal.transform(proba))
    LOGGER.info("calibration: %s  %.5f -> %.5f (%+.5f)", method, before, after, after - before)
    if after >= before:
        LOGGER.warning("calibration did not improve holdout logloss; using raw probabilities")
        return None
    return cal


def reliability_table(y: np.ndarray, proba: np.ndarray, n_bins: int = 10):
    """
    Predicted vs realised frequency per class per bin.

    Read the tail rows. If predicted 0.25 realises at 0.19, every 4.0+ price
    your EV filter flags is noise.
    """
    import pandas as pd
    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    for k, name in enumerate(("H", "D", "A")):
        p = proba[:, k]
        idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
        for b in range(n_bins):
            m = idx == b
            if m.sum() < 20:
                continue
            rows.append({
                "class": name,
                "bin_lo": edges[b], "bin_hi": edges[b + 1],
                "n": int(m.sum()),
                "pred_mean": float(p[m].mean()),
                "actual": float((y[m] == k).mean()),
                "gap": float((y[m] == k).mean() - p[m].mean()),
            })
    return pd.DataFrame(rows)
