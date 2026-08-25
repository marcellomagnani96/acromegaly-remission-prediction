#!/usr/bin/env python3
"""
Step 02: Nested Cross-Validation
================================
Canonical primary-model validation for the manuscript.

Outputs:
- results/NestedCV_Audit_<timestamp>.csv
- results/NestedCV_OOF_<timestamp>.csv
- model/model_manifest.json
"""

from __future__ import annotations

import platform
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline_artifacts import (
    MODEL_DIR,
    RESULTS_DIR,
    get_all_features,
    get_estimator_config,
    load_config,
    rel_project,
    save_model_manifest,
)


def load_ncv_summary(csv_path: Optional[Path]) -> Optional[Dict[str, float]]:
    if csv_path is None or not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    if "AUC" not in df.columns or len(df) == 0:
        return None
    return {
        "mean_auc": float(df["AUC"].mean()),
        "std_auc": float(df["AUC"].std(ddof=1)) if len(df) > 1 else 0.0,
        "n_folds": int(len(df)),
    }


def build_final_params(
    estimator_cfg: Dict[str, object],
    best_params: Dict[str, object],
    seed: int,
) -> Dict[str, object]:
    return {
        "C": float(best_params["clf__C"]),
        "l1_ratio": float(best_params["clf__l1_ratio"]),
        "penalty": str(estimator_cfg["penalty"]),
        "solver": str(estimator_cfg["solver"]),
        "class_weight": estimator_cfg["class_weight"],
        "max_iter": int(estimator_cfg["max_iter"]),
        "random_state": int(seed),
    }


def main() -> None:
    print("=" * 80)
    print("STEP 02: NESTED CROSS-VALIDATION")
    print("=" * 80)

    config = load_config()
    seed = int(config["project"]["random_seed"])
    np.random.seed(seed)

    # 1. Load data
    print("\n1. LOADING DATA...")
    data_path = Path(config["paths"]["data_file"])
    if not data_path.is_absolute():
        data_path = (RESULTS_DIR.parent / data_path).resolve()

    df = pd.read_csv(data_path).dropna(how="all")
    target_col = config["data"]["target_col"]
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    all_features = get_all_features(config)
    X = df[all_features]
    y = df[target_col].astype(int)
    n_pos = int(y.sum())

    print(f"   Dataset: {len(X)} patients, {X.shape[1]} features")
    print(f"   Class 1 (biochemical remission): {n_pos} ({100 * y.mean():.1f}%)")

    # 2. Nested CV setup
    print("\n2. SETUP NESTED CV...")
    n_outer = int(config["cv"]["n_outer_folds"])
    n_inner = int(config["cv"]["n_inner_folds"])

    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)

    estimator_cfg = get_estimator_config(config)
    param_grid = {
        "clf__C": list(config["model"]["param_grid"]["C"]),
        "clf__l1_ratio": list(config["model"]["param_grid"]["l1_ratio"]),
    }

    print(f"   Outer folds: {n_outer}")
    print(f"   Inner folds: {n_inner}")
    print(f"   Param grid C: {param_grid['clf__C']}")
    print(f"   Param grid l1_ratio: {param_grid['clf__l1_ratio']}")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    solver=estimator_cfg["solver"],
                    penalty=estimator_cfg["penalty"],
                    class_weight=estimator_cfg["class_weight"],
                    max_iter=int(estimator_cfg["max_iter"]),
                    random_state=seed,
                ),
            ),
        ]
    )

    # 3. Outer loop (performance + canonical OOF predictions)
    print("\n3. RUNNING NESTED CV...")
    print("-" * 80)

    fold_rows = []
    oof_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=inner_cv,
            scoring=config["cv"].get("scoring", "roc_auc"),
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)

        y_prob = grid.best_estimator_.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)

        best_c = float(grid.best_params_["clf__C"])
        best_l1 = float(grid.best_params_["clf__l1_ratio"])

        best_clf = grid.best_estimator_.named_steps["clf"]
        n_nonzero = int(np.sum(np.abs(best_clf.coef_[0]) > 1e-10))

        if best_l1 == 0.0:
            reg_type = "Ridge (L2)"
        elif best_l1 == 1.0:
            reg_type = "Lasso (L1)"
        else:
            reg_type = f"ElasticNet ({best_l1})"

        print(
            f"   Fold {fold_idx}: AUC={auc:.4f} | C={best_c} | "
            f"{reg_type} | Features non-zero={n_nonzero}"
        )

        fold_rows.append(
            {
                "Fold": fold_idx,
                "AUC": auc,
                "Best_C": best_c,
                "Best_L1_ratio": best_l1,
                "Reg_Type": reg_type,
                "N_Features": n_nonzero,
            }
        )

        for local_i, row_idx in enumerate(test_idx):
            oof_rows.append(
                {
                    "row_index": int(row_idx),
                    "fold": fold_idx,
                    "y_true": int(y_test.iloc[local_i]),
                    "y_prob": float(y_prob[local_i]),
                    "best_C": best_c,
                    "best_l1_ratio": best_l1,
                }
            )

    df_results = pd.DataFrame(fold_rows)
    df_oof = pd.DataFrame(oof_rows).sort_values("row_index").reset_index(drop=True)

    mean_auc = float(df_results["AUC"].mean())
    std_auc = float(df_results["AUC"].std(ddof=1)) if len(df_results) > 1 else 0.0
    ci_low = mean_auc - 1.96 * std_auc
    ci_high = mean_auc + 1.96 * std_auc

    print("-" * 80)
    print("\n4. FINAL RESULTS:")
    print(f"   AUC Mean: {mean_auc:.4f}")
    print(f"   AUC Std:  {std_auc:.4f}")
    print(f"   95% CI:   [{ci_low:.3f} - {ci_high:.3f}]")

    # 4. Save artifacts
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    previous_files = sorted(RESULTS_DIR.glob("NestedCV_Audit_*.csv"))
    previous_file = previous_files[-1] if previous_files else None

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    audit_path = RESULTS_DIR / f"NestedCV_Audit_{run_id}.csv"
    oof_path = RESULTS_DIR / f"NestedCV_OOF_{run_id}.csv"
    df_results.to_csv(audit_path, index=False)
    df_oof.to_csv(oof_path, index=False)

    print(f"\n   Saved: {audit_path}")
    print(f"   Saved: {oof_path}")

    # 5. Derive canonical downstream final params on full data
    print("\n5. DERIVING FINAL DOWNSTREAM PARAMETERS...")
    full_grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=inner_cv,
        scoring=config["cv"].get("scoring", "roc_auc"),
        n_jobs=-1,
    )
    full_grid.fit(X, y)

    final_params = build_final_params(estimator_cfg, full_grid.best_params_, seed)
    print(
        "   Derived final parameters: "
        f"C={final_params['C']}, l1_ratio={final_params['l1_ratio']}, "
        f"penalty={final_params['penalty']}"
    )

    # 6. Save canonical model manifest
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "manifest_version": "1.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "generated_by": "scripts/02_nested_cv.py",
        "run_id": run_id,
        "project": {
            "name": config["project"]["name"],
            "version": config["project"]["version"],
        },
        "data": {
            "data_file": rel_project(data_path),
            "target_col": target_col,
            "positive_class": 1,
            "positive_class_meaning": "Biochemical remission (YES)",
            "negative_class": 0,
            "negative_class_meaning": "Persistent hypersecretion (NO)",
            "n_samples": int(len(y)),
            "n_positive": int(y.sum()),
            "event_rate": float(y.mean()),
        },
        "features": {
            "names": all_features,
            "count": len(all_features),
        },
        "preprocessing": {
            "type": "StandardScaler",
            "with_mean": True,
            "with_std": True,
            "note": "Fit on training partitions in nested CV; fit on full data for final model training.",
        },
        "model": {
            "family": "LogisticRegression",
            "estimator": estimator_cfg,
            "param_grid": {
                "C": param_grid["clf__C"],
                "l1_ratio": param_grid["clf__l1_ratio"],
            },
            "cv": {
                "n_outer_folds": n_outer,
                "n_inner_folds": n_inner,
                "scoring": config["cv"].get("scoring", "roc_auc"),
            },
        },
        "selection": {
            "method": "GridSearchCV on full dataset with canonical inner CV",
            "best_score": float(full_grid.best_score_),
            "best_params_raw": {
                "clf__C": float(full_grid.best_params_["clf__C"]),
                "clf__l1_ratio": float(full_grid.best_params_["clf__l1_ratio"]),
            },
        },
        "final_params": final_params,
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn_version,
            "random_seed": seed,
        },
        "artifacts": {
            "nested_cv_audit_file": rel_project(audit_path),
            "nested_cv_oof_file": rel_project(oof_path),
        },
    }
    manifest_path = save_model_manifest(manifest)
    print(f"   Saved: {manifest_path}")

    # 7. Compare with previous artifact
    print("\n6. COMPARISON WITH THE MOST RECENT PREVIOUS ARTIFACT:")
    if previous_file:
        prev = load_ncv_summary(previous_file)
        if prev:
            print(f"   Previous file: {previous_file.name}")
            print(f"   Delta AUC mean: {mean_auc - prev['mean_auc']:+.4f}")
            print(f"   Delta AUC std:  {std_auc - prev['std_auc']:+.4f}")
        else:
            print("   Previous artifact found but could not be parsed")
    else:
        print("   No previous artifact available")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
