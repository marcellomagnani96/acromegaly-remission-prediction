#!/usr/bin/env python3
"""
Step 08: Export model to JSON
=============================
Exports the final model, its scaler and the canonical manifest as a single
transparent JSON package, so the model can be applied without unpickling.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version

from pipeline_artifacts import (
    MODEL_DIR,
    RESULTS_DIR,
    descale_coefficients,
    latest_artifact,
    load_config,
    load_model_manifest,
    rel_project,
)

COEFFICIENT_TOLERANCE = 1e-6


def parse_nested_cv_metrics(csv_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if csv_path is None or not csv_path.exists():
        return None

    df = pd.read_csv(csv_path)
    if "AUC" not in df.columns or len(df) == 0:
        return None

    aucs = df["AUC"].astype(float).values
    mean_auc = float(np.mean(aucs))
    std_auc = float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0

    return {
        "source_file": rel_project(csv_path),
        "method": "Nested Cross-Validation",
        "AUC_mean": mean_auc,
        "AUC_std": std_auc,
        "AUC_95CI": [mean_auc - 1.96 * std_auc, mean_auc + 1.96 * std_auc],
        "n_outer_folds": int(len(aucs)),
    }


# Ordered most-specific-prefix-first: "Brier Skill Score..." and "Calibration
# slope"/"Calibration-in-the-large..." share a prefix with shorter labels
# ("Brier", "AUC" is not affected here but kept consistent), so longer/more
# specific prefixes must be checked before their shorter counterparts.
_CALIBRATION_LINE_PREFIXES = [
    ("Calibration slope", "Calibration_Slope", 0),
    ("Calibration-in-the-large (CITL)", "CITL", 0),
    ("O:E ratio", "OE_Ratio", 0),
    ("Brier Skill Score", "Brier_Skill_Score", 0),
    ("SD(linear predictor)", "SD_Linear_Predictor", 0),
    ("ECE", "ECE", -1),
    ("Brier", "Brier", -1),
    ("H-L p-value", "HL_p_value", -1),
    ("AUC", "AUC", -1),
]


def parse_calibration_report(txt_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if txt_path is None or not txt_path.exists():
        return None

    metrics: Dict[str, Any] = {"source_file": rel_project(txt_path)}
    with open(txt_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line.startswith("OOF source"):
                metrics["oof_source"] = line.split(":", 1)[1].strip()
                continue
            for prefix, key, idx in _CALIBRATION_LINE_PREFIXES:
                if line.startswith(prefix):
                    nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line)
                    if nums:
                        metrics[key] = float(nums[idx])
                    break

    return metrics if len(metrics) > 1 else None


def main() -> None:
    print("=" * 70)
    print("EXPORT MODEL TO JSON")
    print("=" * 70)

    config = load_config()
    manifest = load_model_manifest(required=True)

    model_path = MODEL_DIR / "final_model.joblib"
    scaler_path = MODEL_DIR / "scaler.joblib"
    features_path = MODEL_DIR / "feature_names.joblib"

    print("\n1. LOADING COMPONENTS...")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    features = list(joblib.load(features_path))

    target_col = manifest["data"]["target_col"]
    data_path = Path(manifest["data"]["data_file"])
    if not data_path.is_absolute():
        data_path = (MODEL_DIR.parent / data_path).resolve()

    df = pd.read_csv(data_path).dropna(how="all").dropna(subset=[target_col])
    y = df[target_col].astype(int)

    print(f"   Model: {model_path.name}")
    print(f"   Scaler: {scaler_path.name}")
    print(f"   Features: {len(features)}")

    print("\n2. READING VALIDATION ARTIFACTS...")
    nested_cv_file = latest_artifact("NestedCV_Audit_*.csv")
    calibration_file = latest_artifact("Calibration_Report_*.txt")

    nested_metrics = parse_nested_cv_metrics(nested_cv_file)
    calibration_metrics = parse_calibration_report(calibration_file)

    if nested_metrics:
        print(f"   Nested CV: {nested_cv_file.name}")
    else:
        print("   Nested CV artifact non trovato")

    if calibration_metrics:
        print(f"   Calibration: {calibration_file.name}")
    else:
        print("   Calibration artifact non trovato")

    print("\n3. BUILDING JSON...")
    coefficients = {feat: float(coef) for feat, coef in zip(features, model.coef_[0])}
    odds_ratios = {feat: float(np.exp(coef)) for feat, coef in zip(features, model.coef_[0])}
    scaler_means = {feat: float(mean) for feat, mean in zip(features, scaler.mean_)}
    scaler_stds = {feat: float(std) for feat, std in zip(features, scaler.scale_)}

    # Original-predictor-scale equation, for external sites without the
    # pickled StandardScaler: logit(p) = intercept_unscaled + sum(coef_i * x_i).
    # Point estimates are always recomputed directly from the fresh joblib
    # model/scaler (deterministic, in sync with the exported model). CI bounds
    # come from the bootstrap in 05_feature_interpretation.py's most recent
    # CSV, cross-checked against the recomputed point estimates -- if they
    # disagree beyond tolerance the CSV is stale (e.g. from a different model
    # fit) and a warning is emitted instead of silently trusting it.
    intercept_unscaled, coefs_unscaled = descale_coefficients(
        float(model.intercept_[0]), model.coef_[0], scaler.mean_, scaler.scale_
    )
    coefficients_unscaled = {feat: float(c) for feat, c in zip(features, coefs_unscaled)}
    odds_ratios_unscaled = {feat: float(np.exp(c)) for feat, c in zip(features, coefs_unscaled)}

    unscaled_ci_file = latest_artifact("Feature_Interp_Unscaled_*.csv")
    unscaled_ci: Dict[str, Any] = {}
    unscaled_warning: Optional[str] = None
    if unscaled_ci_file is not None:
        df_unscaled_ci = pd.read_csv(unscaled_ci_file).set_index("Feature")
        mismatches = []
        for feat, point_val in {**coefficients_unscaled, "(Intercept)": intercept_unscaled}.items():
            if feat not in df_unscaled_ci.index:
                mismatches.append(f"{feat}: missing from CSV")
                continue
            csv_val = float(df_unscaled_ci.loc[feat, "Coeff_Unscaled"])
            if abs(csv_val - point_val) > COEFFICIENT_TOLERANCE:
                mismatches.append(f"{feat}: recomputed={point_val:.6g} vs CSV={csv_val:.6g}")
                continue
            unscaled_ci[feat] = {
                "ci_low": float(df_unscaled_ci.loc[feat, "CI_Low_Unscaled"]),
                "ci_high": float(df_unscaled_ci.loc[feat, "CI_High_Unscaled"]),
            }
        if mismatches:
            unscaled_warning = (
                f"Feature_Interp_Unscaled CSV ({unscaled_ci_file.name}) disagrees with the "
                f"freshly recomputed unscaled coefficients beyond tolerance "
                f"({COEFFICIENT_TOLERANCE}); likely stale (re-run 05_feature_interpretation.py "
                f"after the current final model). Mismatches: {'; '.join(mismatches)}"
            )
    else:
        unscaled_warning = (
            "No Feature_Interp_Unscaled_*.csv found; run 05_feature_interpretation.py "
            "to get bootstrap CIs for the unscaled coefficients."
        )

    model_json: Dict[str, Any] = {
        "metadata": {
            "model_name": "Acromegaly Pre-Operative Biochemical Remission Model",
            "export_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "target_column": target_col,
            "positive_class": manifest["data"]["positive_class"],
            "positive_class_meaning": manifest["data"]["positive_class_meaning"],
            "negative_class": manifest["data"]["negative_class"],
            "negative_class_meaning": manifest["data"]["negative_class_meaning"],
            "training_samples": int(len(y)),
            "training_events": int(y.sum()),
            "event_rate": float(y.mean()),
            "manifest_source": "model/model_manifest.json",
        },
        "model_specification": {
            "type": "LogisticRegression",
            "library": f"scikit-learn {sklearn_version}",
            "parameters": manifest["final_params"],
            "search_space": manifest["model"]["param_grid"],
        },
        "features": {
            "names": features,
            "count": len(features),
            "types": config["data"]["features"],
        },
        "preprocessing": {
            "method": "StandardScaler",
            "means": scaler_means,
            "standard_deviations": scaler_stds,
        },
        "model_coefficients": {
            "intercept": float(model.intercept_[0]),
            "coefficients_scaled": coefficients,
            "odds_ratios_scaled": odds_ratios,
            "intercept_unscaled": intercept_unscaled,
            "coefficients_unscaled": coefficients_unscaled,
            "odds_ratios_unscaled": odds_ratios_unscaled,
            "coefficients_unscaled_ci_95": unscaled_ci if unscaled_ci else None,
            "unscaled_equation": "logit(p) = intercept_unscaled + sum(coefficients_unscaled[feature] * raw_feature_value)",
            **({"warning": unscaled_warning} if unscaled_warning else {}),
        },
        "validation_results": {
            "internal_validation": nested_metrics
            if nested_metrics
            else {"warning": "Nested CV artifact not found"},
            "calibration": calibration_metrics
            if calibration_metrics
            else {"warning": "Calibration artifact not found"},
        },
        "manifest_snapshot": manifest,
    }

    print("\n4. SAVING...")
    json_path = MODEL_DIR / "final_model.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(model_json, f, indent=2, ensure_ascii=False)
    print(f"   Saved: {json_path}")

    print("\n5. ANTEPRIMA COEFFICIENTI:")
    print(f"   {'Feature':<35} {'Coef':<12} {'OR':<10}")
    print(f"   {'-' * 62}")
    sorted_coefs = sorted(coefficients.items(), key=lambda x: abs(x[1]), reverse=True)
    for feat, coef in sorted_coefs:
        print(f"   {feat:<35} {coef:>+0.4f}      {odds_ratios[feat]:.4f}")

    print("\n" + "=" * 70)
    print("EXPORT COMPLETATO")
    print("=" * 70)


if __name__ == "__main__":
    main()
