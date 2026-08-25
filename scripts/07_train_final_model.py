#!/usr/bin/env python3
"""
Step 07: Final model training
=============================
Train the final canonical logistic-regression model on the full dataset
using parameters derived automatically in model/model_manifest.json.

Outputs:
- model/final_model.joblib
- model/scaler.joblib
- model/feature_names.joblib
- model/training_report.txt
- model/model_manifest.json (updated with training artifacts)
"""

from __future__ import annotations

import platform
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from pipeline_artifacts import (
    MODEL_DIR,
    get_all_features,
    load_config,
    load_model_manifest,
    save_model_manifest,
)


def main() -> None:
    print("=" * 70)
    print("STEP 07: FINAL MODEL TRAINING")
    print("=" * 70)

    config = load_config()
    manifest = load_model_manifest(required=True)

    seed = int(config["project"]["random_seed"])
    np.random.seed(seed)

    target_col = manifest["data"]["target_col"]
    features_manifest = manifest["features"]["names"]
    features_config = get_all_features(config)

    if features_manifest != features_config:
        raise ValueError(
            "Feature order mismatch between config and manifest. "
            "Regenerate manifest with scripts/02_nested_cv.py before training final model."
        )

    model_params = manifest["final_params"]

    # 1. Load data
    print("\n1. LOADING DATA...")
    data_path = Path(manifest["data"]["data_file"])
    if not data_path.is_absolute():
        data_path = (MODEL_DIR.parent / data_path).resolve()

    df = pd.read_csv(data_path).dropna(how="all").dropna(subset=[target_col])
    X = df[features_manifest].values
    y = df[target_col].astype(int).values

    n_pos = int(y.sum())
    print(f"   Dataset: {len(y)} patients")
    print(f"   Features: {len(features_manifest)}")
    print(f"   Biochemical remission (class 1): {n_pos} ({100 * n_pos / len(y):.1f}%)")

    # 2. Fit scaler
    print("\n2. FITTING STANDARDSCALER...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Train final model using canonical params from manifest
    print("\n3. TRAINING FINAL MODEL (CANONICAL PARAMETERS)...")
    final_model = LogisticRegression(
        C=float(model_params["C"]),
        l1_ratio=float(model_params["l1_ratio"]),
        penalty=model_params["penalty"],
        solver=model_params["solver"],
        class_weight=model_params["class_weight"],
        max_iter=int(model_params["max_iter"]),
        random_state=int(model_params["random_state"]),
    )
    final_model.fit(X_scaled, y)

    print(
        "   Parameters used: "
        f"C={model_params['C']}, l1_ratio={model_params['l1_ratio']}, "
        f"penalty={model_params['penalty']}"
    )
    print(f"   Iterations to convergence: {int(final_model.n_iter_[0])}")

    # Reference training performance (optimistic)
    y_prob_train = final_model.predict_proba(X_scaled)[:, 1]
    auc_train = float(roc_auc_score(y, y_prob_train))

    # 4. Save artifacts
    print("\n4. SAVING ARTIFACTS...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "final_model.joblib"
    scaler_path = MODEL_DIR / "scaler.joblib"
    features_path = MODEL_DIR / "feature_names.joblib"
    report_path = MODEL_DIR / "training_report.txt"

    joblib.dump(final_model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(features_manifest, features_path)

    # 5. Update manifest with final-training artifact pointers
    manifest.setdefault("artifacts", {})
    manifest["artifacts"].update(
        {
            "final_model_file": str(model_path.relative_to(MODEL_DIR.parent)),
            "final_scaler_file": str(scaler_path.relative_to(MODEL_DIR.parent)),
            "final_feature_order_file": str(features_path.relative_to(MODEL_DIR.parent)),
        }
    )
    manifest["final_training"] = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/07_train_final_model.py",
        "n_samples": int(len(y)),
        "n_positive": int(n_pos),
        "auc_training_reference": auc_train,
        "convergence_iterations": int(final_model.n_iter_[0]),
    }
    manifest.setdefault("environment", {})
    manifest["environment"].update(
        {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn_version,
        }
    )
    save_model_manifest(manifest)

    report = f"""=====================================================================
FINAL MODEL TRAINING REPORT
=====================================================================
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

DATASET
-------
Total patients: {len(y)}
Biochemical remission (class 1): {n_pos} ({100 * n_pos / len(y):.1f}%)
Features: {len(features_manifest)}
Target: {target_col}

CANONICAL PARAMETER SOURCE
--------------------------
model/model_manifest.json
C: {model_params['C']}
l1_ratio: {model_params['l1_ratio']}
Penalty: {model_params['penalty']}
Solver: {model_params['solver']}
Class weight: {model_params['class_weight']}
Random state: {model_params['random_state']}

TRAINING REFERENCE
------------------
AUC on training set: {auc_train:.4f} (optimistic; use Nested CV for internal performance)
Convergence iterations: {int(final_model.n_iter_[0])}

FILES SAVED
-----------
- {model_path.relative_to(MODEL_DIR.parent)}
- {scaler_path.relative_to(MODEL_DIR.parent)}
- {features_path.relative_to(MODEL_DIR.parent)}
- model/model_manifest.json (updated)
=====================================================================
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"   Saved: {model_path}")
    print(f"   Saved: {scaler_path}")
    print(f"   Saved: {features_path}")
    print(f"   Saved: {report_path}")
    print(f"   Aggiornato: {MODEL_DIR / 'model_manifest.json'}")

    print("\n" + "=" * 70)
    print("FINAL MODEL SAVED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
