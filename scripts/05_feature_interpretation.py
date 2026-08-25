#!/usr/bin/env python3
"""
Step 05: Feature Interpretation
===============================
Odds ratios with bootstrap 95% confidence intervals for the final model.
Include sia coefficienti scaled che unscaled.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import warnings

from pipeline_artifacts import descale_coefficients, get_all_features, load_config, load_model_manifest

warnings.filterwarnings('ignore')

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
    print("STEP 05: FEATURE INTERPRETATION")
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
    
    # 2. Fit the final model
    print("\n2. FITTING FINAL MODEL...")
    
    manifest = load_model_manifest(required=True)
    model_params = manifest['final_params']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression(
        C=model_params['C'],
        l1_ratio=model_params['l1_ratio'],
        penalty=model_params['penalty'],
        solver=model_params['solver'],
        class_weight=model_params['class_weight'],
        max_iter=model_params['max_iter'],
        random_state=SEED
    )
    model.fit(X_scaled, y)

    main_coefs_scaled = model.coef_[0]
    main_intercept_scaled = float(model.intercept_[0])

    # 3. Bootstrap confidence intervals
    n_boot = config['bootstrap']['n_iterations']
    print(f"\n3. BOOTSTRAP ({n_boot} iterations)...")

    boot_coefs_scaled = []
    # Intercept CI cannot reuse the "divide fixed-SD" shortcut used for the
    # per-feature coefficients below: the unscaled intercept is a linear
    # combination of jointly-resampled bootstrap quantities (the intercept and
    # every coefficient), so it must be reconstructed *inside* each bootstrap
    # iteration (using this iteration's own intercept/coefficients, combined
    # with the fixed main-model scaler.mean_/scaler.scale_), not derived
    # afterward from percentiles of the scaled intercept alone.
    boot_intercepts_unscaled = []
    X_arr = X.values
    y_arr = y.values

    for i in range(n_boot):
        X_res, y_res = resample(X_arr, y_arr, random_state=i)
        scaler_boot = StandardScaler()
        X_res_scaled = scaler_boot.fit_transform(X_res)

        model_boot = LogisticRegression(
            C=model_params['C'],
            l1_ratio=model_params['l1_ratio'],
            penalty=model_params['penalty'],
            solver=model_params['solver'],
            class_weight=model_params['class_weight'],
            max_iter=model_params['max_iter'],
            random_state=SEED
        )
        model_boot.fit(X_res_scaled, y_res)
        boot_coefs_scaled.append(model_boot.coef_[0])

        intercept_unscaled_i, _ = descale_coefficients(
            float(model_boot.intercept_[0]), model_boot.coef_[0], scaler.mean_, scaler.scale_
        )
        boot_intercepts_unscaled.append(intercept_unscaled_i)

        if (i + 1) % 200 == 0:
            print(f"   ... {i+1}/{n_boot}")

    boot_matrix = np.array(boot_coefs_scaled)
    ci_low_scaled = np.percentile(boot_matrix, 2.5, axis=0)
    ci_high_scaled = np.percentile(boot_matrix, 97.5, axis=0)

    boot_intercepts_unscaled = np.array(boot_intercepts_unscaled)
    intercept_ci_low_unscaled = float(np.percentile(boot_intercepts_unscaled, 2.5))
    intercept_ci_high_unscaled = float(np.percentile(boot_intercepts_unscaled, 97.5))
    
    # 4. Odds ratios on the standardized scale
    print("\n4. COMPUTING ODDS RATIOS (SCALED)...")
    
    df_scaled = pd.DataFrame({
        'Feature': all_features,
        'Coeff_Scaled': main_coefs_scaled,
        'CI_Low_Scaled': ci_low_scaled,
        'CI_High_Scaled': ci_high_scaled,
        'OR_Scaled': np.exp(main_coefs_scaled),
        'OR_Low_Scaled': np.exp(ci_low_scaled),
        'OR_High_Scaled': np.exp(ci_high_scaled),
    })
    
    # Purely descriptive flag: whether the bootstrap percentile interval
    # crosses OR = 1.0. This is NOT a significance test. The coefficients are
    # L2-penalized (ridge) and therefore shrunk toward zero, so these intervals
    # do not have the nominal coverage a hypothesis test would require.
    df_scaled['CI_Excludes_1'] = ~((df_scaled['OR_Low_Scaled'] < 1.0) &
                                   (df_scaled['OR_High_Scaled'] > 1.0))
    
    # 5. Coefficients on the original measurement scale
    # beta_unscaled = beta_scaled / sd_feature
    print("\n5. COMPUTING UNSCALED COEFFICIENTS...")
    
    feature_stds = scaler.scale_

    intercept_unscaled, coefs_unscaled = descale_coefficients(
        main_intercept_scaled, main_coefs_scaled, scaler.mean_, scaler.scale_
    )
    ci_low_unscaled = ci_low_scaled / feature_stds
    ci_high_unscaled = ci_high_scaled / feature_stds

    df_unscaled = pd.DataFrame({
        'Feature': all_features,
        'Coeff_Unscaled': coefs_unscaled,
        'CI_Low_Unscaled': ci_low_unscaled,
        'CI_High_Unscaled': ci_high_unscaled,
        'OR_Unscaled': np.exp(coefs_unscaled),
        'OR_Low_Unscaled': np.exp(ci_low_unscaled),
        'OR_High_Unscaled': np.exp(ci_high_unscaled),
        'Feature_Std': feature_stds
    })

    df_unscaled['CI_Excludes_1'] = ~((df_unscaled['OR_Low_Unscaled'] < 1.0) &
                                     (df_unscaled['OR_High_Unscaled'] > 1.0))

    # Intercept row: logit(p) = Coeff_Unscaled('(Intercept)') + sum(coef_i * x_i),
    # directly usable by an external site with the raw (unscaled) predictors.
    # CI computed from the per-iteration bootstrap distribution above -- NOT
    # from dividing the scaled-intercept CI by a fixed SD (invalid, see comment
    # at the bootstrap loop). OR_Unscaled here is the baseline odds (all raw
    # predictors = 0), not an odds ratio -- 'CI_Excludes_1'/'Feature_Std' don't
    # apply and are left as NaN.
    intercept_row = pd.DataFrame([{
        'Feature': '(Intercept)',
        'Coeff_Unscaled': intercept_unscaled,
        'CI_Low_Unscaled': intercept_ci_low_unscaled,
        'CI_High_Unscaled': intercept_ci_high_unscaled,
        'OR_Unscaled': np.exp(intercept_unscaled),
        'OR_Low_Unscaled': np.exp(intercept_ci_low_unscaled),
        'OR_High_Unscaled': np.exp(intercept_ci_high_unscaled),
        'Feature_Std': np.nan,
        'CI_Excludes_1': np.nan,
    }])
    df_unscaled = pd.concat([intercept_row, df_unscaled], ignore_index=True)
    
    # 6. Report
    print("\n" + "-" * 100)
    print("ODDS RATIOS (SCALED - per 1 SD change)")
    print("-" * 100)
    print(f"{'Feature':<35} {'OR':<10} {'95% CI':<20} {'CI excl. 1':<12}")
    print("-" * 100)

    df_sorted = df_scaled.sort_values('OR_Scaled', ascending=False)
    for _, row in df_sorted.iterrows():
        flag = "yes" if row['CI_Excludes_1'] else "no"
        print(f"{row['Feature']:<35} {row['OR_Scaled']:.4f}     "
              f"({row['OR_Low_Scaled']:.3f} - {row['OR_High_Scaled']:.3f})     {flag}")
    
    print("-" * 100)
    
    print("\n" + "-" * 100)
    print("ODDS RATIOS (UNSCALED - per 1 unit change)")
    print("-" * 100)
    print(f"{'Feature':<35} {'OR':<10} {'95% CI':<20} {'CI excl. 1':<12}")
    print("-" * 100)

    df_features_uns = df_unscaled[df_unscaled['Feature'] != '(Intercept)']
    df_sorted_uns = df_features_uns.sort_values('OR_Unscaled', ascending=False)
    for _, row in df_sorted_uns.iterrows():
        flag = "yes" if row['CI_Excludes_1'] else "no"
        print(f"{row['Feature']:<35} {row['OR_Unscaled']:.4f}     "
              f"({row['OR_Low_Unscaled']:.3f} - {row['OR_High_Unscaled']:.3f})     {flag}")

    print("-" * 100)
    print(
        f"{'(Intercept), baseline odds':<35} {np.exp(intercept_unscaled):.4f}     "
        f"({np.exp(intercept_ci_low_unscaled):.3f} - {np.exp(intercept_ci_high_unscaled):.3f})"
    )
    print("-" * 100)

    n_excl_scaled = int(df_scaled['CI_Excludes_1'].sum())
    n_excl_unscaled = int(df_features_uns['CI_Excludes_1'].sum())
    print(f"\nFeatures whose 95% CI excludes 1.0 (scaled): {n_excl_scaled}/{len(all_features)}")
    print(f"Features whose 95% CI excludes 1.0 (unscaled): {n_excl_unscaled}/{len(all_features)}")
    print("Note: L2-penalized (ridge) coefficients with bootstrap percentile intervals.")
    print("      These intervals are descriptive and are not tests of statistical significance.")
    
    # 7. Save
    results_dir = os.path.join(PROJECT_DIR, config['paths']['results_dir'])
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    csv_scaled = os.path.join(results_dir, f"Feature_Interp_Scaled_{timestamp}.csv")
    df_scaled.to_csv(csv_scaled, index=False)
    
    csv_unscaled = os.path.join(results_dir, f"Feature_Interp_Unscaled_{timestamp}.csv")
    df_unscaled.to_csv(csv_unscaled, index=False)
    
    print(f"\n   Scaled: {csv_scaled}")
    print(f"   Unscaled: {csv_unscaled}")
    
    print("\n" + "=" * 80)
    
    return df_scaled, df_unscaled

if __name__ == "__main__":
    main()
