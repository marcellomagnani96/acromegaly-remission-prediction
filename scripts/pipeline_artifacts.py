#!/usr/bin/env python3
"""Shared helpers for canonical pipeline artifacts and manifest handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.utils import resample

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
CONFIG_PATH = PROJECT_DIR / "configs" / "config.yaml"
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_DIR = PROJECT_DIR / "model"
MANIFEST_PATH = MODEL_DIR / "model_manifest.json"

DEFAULT_ESTIMATOR = {
    "solver": "saga",
    "penalty": "elasticnet",
    "class_weight": "balanced",
    "max_iter": 5000,
}

FINAL_FEATURE_GROUPS = ("continuous", "ordinal", "binary")
CANONICAL_FEATURE_ORDER = [
    "Age",
    "Duration of medical treatment",
    "Sex",
    "Size",
    "Any prior surgical treatment",
    "KNOSP",
]


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_all_features(config: Dict[str, Any]) -> List[str]:
    features_cfg = config.get("data", {}).get("features", {})
    missing_groups = [g for g in FINAL_FEATURE_GROUPS if g not in features_cfg]
    if missing_groups:
        raise KeyError(
            "Missing feature groups in config['data']['features']: "
            f"{missing_groups}. Required groups: {list(FINAL_FEATURE_GROUPS)}."
        )

    unsupported_groups = [k for k in features_cfg.keys() if k not in FINAL_FEATURE_GROUPS]
    if unsupported_groups:
        raise ValueError(
            "Unsupported feature groups found in config['data']['features']: "
            f"{unsupported_groups}. Allowed groups: {list(FINAL_FEATURE_GROUPS)}."
        )

    features: List[str] = []
    for group in FINAL_FEATURE_GROUPS:
        group_values = features_cfg[group]
        if not isinstance(group_values, list):
            raise TypeError(
                f"config['data']['features']['{group}'] must be a list, got {type(group_values).__name__}."
            )
        features.extend(group_values)

    duplicated = sorted({name for name in features if features.count(name) > 1})
    if duplicated:
        raise ValueError(f"Duplicated feature names in config: {duplicated}")

    missing_canonical = [f for f in CANONICAL_FEATURE_ORDER if f not in features]
    unexpected = [f for f in features if f not in CANONICAL_FEATURE_ORDER]
    if missing_canonical or unexpected:
        raise ValueError(
            "Configured feature list does not match the canonical 6-feature model. "
            f"Missing: {missing_canonical}; Unexpected: {unexpected}."
        )

    if features != CANONICAL_FEATURE_ORDER:
        raise ValueError(
            "Configured feature order does not match canonical order. "
            f"Expected: {CANONICAL_FEATURE_ORDER}; Got: {features}."
        )

    return features


def get_estimator_config(config: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_ESTIMATOR)
    cfg.update(config.get("model", {}).get("estimator", {}))
    return cfg


def latest_artifact(pattern: str) -> Optional[Path]:
    files = sorted(RESULTS_DIR.glob(pattern))
    return files[-1] if files else None


def rel_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_DIR.resolve()))
    except ValueError:
        return str(path.resolve())


def _resolve_project_path(path_value: str) -> Path:
    p = Path(path_value)
    if p.is_absolute():
        return p
    return PROJECT_DIR / p


def load_model_manifest(required: bool = False) -> Optional[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        if required:
            raise FileNotFoundError(
                f"Missing model manifest: {MANIFEST_PATH}. Run scripts/02_nested_cv.py first."
            )
        return None
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_model_manifest(manifest: Dict[str, Any]) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return MANIFEST_PATH


def manifest_oof_path(manifest: Dict[str, Any]) -> Optional[Path]:
    path_value = (
        manifest.get("artifacts", {}).get("nested_cv_oof_file")
        if isinstance(manifest, dict)
        else None
    )
    if not path_value:
        return None
    path = _resolve_project_path(str(path_value))
    return path if path.exists() else None


def load_canonical_oof(required: bool = True) -> Tuple[pd.DataFrame, Path]:
    manifest = load_model_manifest(required=False)
    oof_path = manifest_oof_path(manifest) if manifest else None
    if oof_path is None:
        oof_path = latest_artifact("NestedCV_OOF_*.csv")

    if oof_path is None or not oof_path.exists():
        msg = "Missing NestedCV OOF artifact. Run scripts/02_nested_cv.py first."
        if required:
            raise FileNotFoundError(msg)
        return pd.DataFrame(), Path("")

    df = pd.read_csv(oof_path)
    required_cols = {"row_index", "fold", "y_true", "y_prob"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"OOF artifact {oof_path} missing columns {required_cols}. "
            "Re-run scripts/02_nested_cv.py to regenerate canonical OOF outputs."
        )
    df = df.sort_values("row_index").reset_index(drop=True)
    return df, oof_path


# ---------------------------------------------------------------------------
# Calibration-regression helpers (Steyerberg / Van Calster calibration
# hierarchy: mean calibration/CITL -> weak calibration/slope -> O:E -> BSS).
# Shared by 03_benchmark.py and 04_calibration.py.
# ---------------------------------------------------------------------------


def clip_probabilities(y_prob: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)


def fit_calibration_slope(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Calibration slope + free intercept: logistic regression of y on logit(p).

    Slope == 1 and intercept == 0 indicate perfect (weak) calibration.
    """
    lp = logit(clip_probabilities(y_prob)).reshape(-1, 1)
    model = LogisticRegression(penalty=None, solver="lbfgs")
    model.fit(lp, np.asarray(y_true))
    return float(model.coef_[0][0]), float(model.intercept_[0])


def fit_calibration_in_the_large(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calibration-in-the-large: MLE intercept a0 with slope fixed at 1.

    Solves sum(y_true) == sum(expit(a0 + logit(p))) for the scalar a0 via a
    1-D root-find (no closed form exists because expit() is nonlinear).
    """
    lp = logit(clip_probabilities(y_prob))
    target = float(np.sum(y_true))

    def score(a0: float) -> float:
        return float(np.sum(expit(a0 + lp))) - target

    return float(brentq(score, -25.0, 25.0))


def oe_ratio(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Observed:Expected ratio. >1 = model underestimates risk, <1 = overestimates."""
    return float(np.sum(y_true)) / float(np.sum(y_prob))


def brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier Skill Score vs. a prevalence-only baseline. >0 = better than baseline."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    brier_model = brier_score_loss(y_true, y_prob)
    prevalence = float(np.mean(y_true))
    brier_baseline = brier_score_loss(y_true, np.full_like(y_prob, prevalence, dtype=float))
    return float(1.0 - brier_model / brier_baseline)


def sd_linear_predictor(y_prob: np.ndarray) -> float:
    """SD of the linear predictor (logit(p)). Discrimination-adjacent spread
    diagnostic, not part of the core calibration hierarchy."""
    return float(np.std(logit(clip_probabilities(y_prob))))


def bootstrap_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    percentiles: Tuple[float, float] = (2.5, 97.5),
    seed: int = 42,
) -> Dict[str, float]:
    """Point estimates (full sample) + joint percentile-bootstrap CIs for
    calibration slope and calibration-in-the-large, resampling (y_true, y_prob)
    pairs together so all metrics per iteration are internally consistent."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    slope_point, _ = fit_calibration_slope(y_true, y_prob)
    citl_point = fit_calibration_in_the_large(y_true, y_prob)
    oe_point = oe_ratio(y_true, y_prob)
    bss_point = brier_skill_score(y_true, y_prob)

    slopes: List[float] = []
    citls: List[float] = []
    for i in range(n_boot):
        y_true_res, y_prob_res = resample(y_true, y_prob, random_state=seed + i)
        if len(np.unique(y_true_res)) < 2:
            continue
        slopes.append(fit_calibration_slope(y_true_res, y_prob_res)[0])
        citls.append(fit_calibration_in_the_large(y_true_res, y_prob_res))

    slopes_arr = np.array(slopes)
    citls_arr = np.array(citls)

    return {
        "slope": float(slope_point),
        "slope_ci_low": float(np.percentile(slopes_arr, percentiles[0])),
        "slope_ci_high": float(np.percentile(slopes_arr, percentiles[1])),
        "citl": float(citl_point),
        "citl_ci_low": float(np.percentile(citls_arr, percentiles[0])),
        "citl_ci_high": float(np.percentile(citls_arr, percentiles[1])),
        "oe_ratio": float(oe_point),
        "brier_skill_score": float(bss_point),
    }


def descale_coefficients(
    intercept_scaled: float,
    coefs_scaled: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Map StandardScaler-fitted logistic-regression coefficients back to the
    original predictor scale: beta_i/SD_i, with the intercept adjusted so the
    fitted logit is unchanged (see round-2 plan for the derivation)."""
    coefs_scaled = np.asarray(coefs_scaled, dtype=float)
    scaler_mean = np.asarray(scaler_mean, dtype=float)
    scaler_scale = np.asarray(scaler_scale, dtype=float)
    coefs_unscaled = coefs_scaled / scaler_scale
    intercept_unscaled = float(intercept_scaled - np.sum(coefs_scaled * scaler_mean / scaler_scale))
    return intercept_unscaled, coefs_unscaled
