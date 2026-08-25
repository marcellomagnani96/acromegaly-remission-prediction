#!/usr/bin/env python3
"""
Step 03: Benchmark Models
=========================
Compares the primary penalized logistic regression with more complex
machine-learning families, to test whether added complexity buys discrimination.

Every family is tuned in the inner GridSearchCV with config['cv']['scoring'],
the same criterion used by 02_nested_cv.py, so that the LogisticRegression row
of this table is the primary model rather than a differently tuned instance.
For the same reason both estimators are reported: Mean_AUC (mean of the
per-fold AUCs, used by 02_nested_cv.py) and AUC_OOF (AUC pooled over the
out-of-fold predictions, used by 04_calibration.py).
"""

import pandas as pd
import numpy as np
import os
import time
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import brier_score_loss, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings

from pipeline_artifacts import fit_calibration_slope, get_all_features, get_estimator_config, load_config

warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# ==============================================================================
# MODEL DEFINITIONS
# ==============================================================================
def get_models(seed, config):
    """Model families and their hyperparameter grids."""
    
    estimator_cfg = get_estimator_config(config)
    lr_c_grid = config['model']['param_grid']['C']
    lr_l1_grid = config['model']['param_grid']['l1_ratio']

    models = {
        'LogisticRegression': {
            'model': LogisticRegression(
                solver=estimator_cfg['solver'],
                penalty=estimator_cfg['penalty'],
                class_weight=estimator_cfg['class_weight'],
                max_iter=estimator_cfg['max_iter'],
                random_state=seed
            ),
            'params': {
                'clf__C': lr_c_grid,
                'clf__l1_ratio': lr_l1_grid
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(
                class_weight='balanced', 
                random_state=seed
            ),
            'params': {
                'clf__n_estimators': [100, 200],
                'clf__max_depth': [3, 5, 10],
                'clf__min_samples_leaf': [2, 4]
            }
        },
        'SVM': {
            'model': SVC(
                probability=True, 
                class_weight='balanced', 
                random_state=seed
            ),
            'params': {
                'clf__C': [0.1, 1, 10],
                'clf__kernel': ['rbf', 'linear'],
                'clf__gamma': ['scale', 'auto']
            }
        },
        'XGBoost': {
            'model': xgb.XGBClassifier(
                eval_metric='logloss', 
                random_state=seed,
                use_label_encoder=False
            ),
            'params': {
                'clf__n_estimators': [100, 200],
                'clf__max_depth': [3, 5],
                'clf__learning_rate': [0.01, 0.1]
            }
        },
        'LightGBM': {
            'model': lgb.LGBMClassifier(
                class_weight='balanced', 
                random_state=seed, 
                verbose=-1
            ),
            'params': {
                'clf__n_estimators': [100, 200],
                'clf__num_leaves': [15, 31],
                'clf__learning_rate': [0.01, 0.1]
            }
        },
        'CatBoost': {
            'model': CatBoostClassifier(
                verbose=0, 
                random_state=seed, 
                allow_writing_files=False
            ),
            'params': {
                'clf__iterations': [100, 200],
                'clf__depth': [4, 6],
                'clf__learning_rate': [0.01, 0.1]
            }
        }
    }
    
    return models

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("=" * 80)
    print("STEP 03: BENCHMARK MODELS")
    print("=" * 80)
    
    config = load_config()
    SEED = config['project']['random_seed']
    np.random.seed(SEED)
    
    # 1. Load data
    print("\n1. LOADING DATA...")
    data_path = os.path.join(PROJECT_DIR, config['paths']['data_file'])
    df = pd.read_csv(data_path)
    df = df.dropna(how='all')
    
    target = config['data']['target_col']
    df = df.dropna(subset=[target])
    
    all_features = get_all_features(config)
    
    X = df[all_features]
    y = df[target]
    
    print(f"   Dataset: {len(X)} patients, {X.shape[1]} features")
    
    # 2. Setup CV
    outer_cv = StratifiedKFold(
        n_splits=config['cv']['n_outer_folds'],
        shuffle=True,
        random_state=SEED
    )
    inner_cv = StratifiedKFold(
        n_splits=config['cv']['n_inner_folds'],
        shuffle=True,
        random_state=SEED
    )
    
    models_dict = get_models(SEED, config)
    results = []
    
    # 3. Model loop
    print("\n2. RUNNING BENCHMARK...")
    print("-" * 80)
    
    for name, model_config in models_dict.items():
        print(f"\n   Evaluating {name}...", end=" ", flush=True)
        start_time = time.time()
        
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', model_config['model'])
        ])
        
        auc_scores = []
        oof_true = np.zeros(len(y), dtype=float)
        oof_prob = np.zeros(len(y), dtype=float)

        for train_idx, test_idx in outer_cv.split(X, y):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            grid = GridSearchCV(
                pipeline,
                model_config['params'],
                cv=inner_cv,
                scoring=config['cv'].get('scoring', 'roc_auc'),
                n_jobs=-1
            )
            grid.fit(X_train, y_train)
            y_prob = grid.best_estimator_.predict_proba(X_test)[:, 1]

            auc_scores.append(roc_auc_score(y_test, y_prob))
            oof_true[test_idx] = y_test.values
            oof_prob[test_idx] = y_prob

        mean_auc = np.mean(auc_scores)
        std_auc = np.std(auc_scores, ddof=1)
        auc_oof = roc_auc_score(oof_true, oof_prob)
        brier = brier_score_loss(oof_true, oof_prob)
        calibration_slope, _ = fit_calibration_slope(oof_true, oof_prob)
        elapsed = time.time() - start_time

        print(
            f"AUC = {mean_auc:.4f} ± {std_auc:.4f} | AUC_OOF = {auc_oof:.4f} | "
            f"Brier = {brier:.4f} | Cal.Slope = {calibration_slope:.4f} ({elapsed:.1f}s)"
        )

        results.append({
            'Model': name,
            'Mean_AUC': mean_auc,
            'Std_AUC': std_auc,
            'AUC_OOF': auc_oof,
            'Brier': brier,
            'Calibration_Slope': calibration_slope,
            'Time_Sec': elapsed
        })
    
    # 4. Summary
    print("\n" + "-" * 80)
    df_results = pd.DataFrame(results).sort_values(by='Mean_AUC', ascending=False)
    
    print("\n3. FINAL RANKING:")
    print("-" * 60)
    print(f"{'Rank':<5} {'Model':<20} {'AUC':<15} {'Std':<10}")
    print("-" * 60)
    
    for rank, (_, row) in enumerate(df_results.iterrows(), 1):
        marker = ">" if rank == 1 else " "
        print(f"{marker}{rank:<3} {row['Model']:<20} {row['Mean_AUC']:.4f}         {row['Std_AUC']:.4f}")
    
    print("-" * 60)
    
    # 5. Is the primary model competitive?
    lr_auc = df_results[df_results['Model'] == 'LogisticRegression']['Mean_AUC'].values[0]
    best_auc = df_results['Mean_AUC'].max()
    
    print("\n4. ANALYSIS:")
    print(f"   LogReg AUC: {lr_auc:.4f}")
    print(f"   Best AUC:   {best_auc:.4f}")
    print(f"   Difference: {best_auc - lr_auc:.4f}")
    
    if lr_auc >= best_auc - 0.02:
        print("   Logistic regression is competitive (within 0.02 of the best model)")
        print("   The choice is justified by interpretability")
    else:
        print("   Logistic regression is not the best-performing model")
    
    # 6. Save
    results_dir = os.path.join(PROJECT_DIR, config['paths']['results_dir'])
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    csv_path = os.path.join(results_dir, f"Benchmark_Audit_{timestamp}.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n   Results saved: {csv_path}")
    
    print("\n" + "=" * 80)
    
    return df_results

if __name__ == "__main__":
    main()
