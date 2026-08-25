#!/usr/bin/env python3
"""
Step 01: Data Validation
========================
Checks dataset integrity, column presence, data types and value ranges.
"""

import pandas as pd
import os
import sys

from pipeline_artifacts import get_all_features, load_config

# ==============================================================================
# CONFIGURATION
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# ==============================================================================
# MAIN
# ==============================================================================
def main():
    print("=" * 80)
    print("STEP 01: DATA VALIDATION")
    print("=" * 80)
    
    config = load_config()
    data_path = os.path.join(PROJECT_DIR, config['paths']['data_file'])
    
    # 1. Load
    print("\n1. LOADING DATASET...")
    df = pd.read_csv(data_path)
    print(f"   Rows in CSV: {len(df)}")
    
    # 2. Drop empty rows
    df_clean = df.dropna(how='all')
    print(f"   Rows after dropping empty rows: {len(df_clean)}")
    
    target = config['data']['target_col']
    df_clean = df_clean.dropna(subset=[target])
    print(f"   Rows with a valid target: {len(df_clean)}")
    
    # 3. Feature presence
    print("\n2. CHECKING FEATURES...")
    all_features = get_all_features(config)
    print(f"   Expected features: {len(all_features)}")
    
    missing_cols = [f for f in all_features if f not in df_clean.columns]
    if missing_cols:
        print(f"   ERROR: missing columns: {missing_cols}")
        sys.exit(1)
    else:
        print(f"   All {len(all_features)} features present")
    
    # 4. Data types
    print("\n3. CHECKING DATA TYPES...")
    
    X = df_clean[all_features]
    
    type_errors = []
    for col in all_features:
        if not pd.api.types.is_numeric_dtype(X[col]):
            type_errors.append(col)
    
    if type_errors:
        print(f"   ERROR: non-numeric columns: {type_errors}")
        sys.exit(1)
    else:
        print("   All features are numeric")
    
    # 5. Value ranges
    print("\n4. CHECKING VALUE RANGES...")
    
    range_checks = {
        'KNOSP': (0, 1),   # binary: 0 = grades 0-II, 1 = grades III-IV
        'Size': (0, 1),
        'Age': (10, 100),
    }
    
    for col, (min_val, max_val) in range_checks.items():
        actual_min = df_clean[col].min()
        actual_max = df_clean[col].max()
        status = "OK  " if actual_min >= min_val and actual_max <= max_val else "WARN"
        print(f"   {status} {col}: [{actual_min} - {actual_max}] (expected: [{min_val} - {max_val}])")
    
    # 6. Target distribution
    print("\n5. TARGET DISTRIBUTION...")
    y = df_clean[target]
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    print(f"   Class 1 (biochemical remission): {n_pos} ({100*n_pos/len(y):.1f}%)")
    print(f"   Class 0 (persistent hypersecretion): {n_neg} ({100*n_neg/len(y):.1f}%)")
    
    # 7. Missing Values
    print("\n6. MISSING VALUES...")
    missing_per_col = X.isnull().sum()
    if missing_per_col.sum() == 0:
        print("   No missing values in the features")
    else:
        print("   Missing values found:")
        for col, count in missing_per_col[missing_per_col > 0].items():
            print(f"      - {col}: {count}")
    
    # 8. Summary Statistics
    print("\n7. SUMMARY STATISTICS...")
    print(df_clean[all_features].describe().T[['mean', 'std', 'min', 'max']].to_string())
    
    # 9. Final report
    print("\n" + "=" * 80)
    print("VALIDATION COMPLETED")
    print(f"   Dataset ready: {len(df_clean)} patients, {len(all_features)} features")
    print("=" * 80)
    
    return df_clean

if __name__ == "__main__":
    main()
