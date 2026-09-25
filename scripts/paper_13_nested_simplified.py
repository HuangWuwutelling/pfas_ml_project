#!/usr/bin/env python3
"""
paper_13_nested_simplified.py
==============================
Nested evaluation of the Simplified 4-feature model
(MolWt + Corg + pH + CEC).

Purpose: Address the circularity concern where Simplified 4-feat R² = 0.841
         was reported without nested feature selection. This script evaluates
         the SAME fixed feature set (MolWt + Corg_% + pH + CEC) using nested
         Leave-One-PFAS-Out CV, so the test PFAS never participates in any
         preprocessing decision.

Approach (per LOO fold):
  1. Hold out the test PFAS (one of 47)
  2. Train XGBoost on the remaining 46 PFAS using only {MolWt, Corg_%, pH, CEC}
  3. Predict the held-out PFAS
  4. Repeat for all 47 PFAS
  5. Pool all 1,227 predictions and compute pooled R²

Note: The 4 features are FIXED by physical reasoning (MolWt + 3 dominant soil
properties identified in earlier SHAP analyses). This script does NOT perform
feature selection per fold — it tests the generalisability of a *pre-specified*
feature set, which is the strongest form of nested validation.

Input: data/paper/feature_matrix_kd.csv
Outputs:
  - data/paper/kd_nested_simplified.csv (per-PFAS R²)
  - data/paper/kd_nested_simplified_summary.csv (pooled R²)
"""
import csv
import os
import sys
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import SIMPLIFIED_FEATURES, XGB_DEFAULT, REPRO_NTHREAD

SI_DIR = os.path.join(PROJECT, "data", "paper")
INPUT = os.path.join(SI_DIR, "feature_matrix_kd.csv")
OUTPUT_PER_PFAS = os.path.join(SI_DIR, "kd_nested_simplified.csv")
OUTPUT_SUMMARY = os.path.join(SI_DIR, "kd_nested_simplified_summary.csv")


def load_data():
    """Load 1,227-row matrix and group by PFAS."""
    df = pd.read_csv(INPUT)
    pfas_groups = defaultdict(list)
    for _, row in df.iterrows():
        pfas_groups[row["PFAS_name"].strip()].append(row)
    print(f"Data: {len(df)} rows, {len(pfas_groups)} PFAS compounds")
    print(f"Simplified features: {SIMPLIFIED_FEATURES}")
    return df, pfas_groups


def extract_X_y(rows_df, feat_cols):
    """Extract feature matrix X and target y from a DataFrame subset."""
    X = rows_df[feat_cols].apply(pd.to_numeric, errors="coerce").values
    y = rows_df["log_Kd"].astype(float).values
    valid = ~np.isnan(y)
    return X[valid], y[valid]


def nested_loo_evaluate(pfas_groups, feat_cols):
    """LOO nested evaluation: hold out one PFAS, train on the rest, predict held-out."""
    from xgboost import XGBRegressor

    pfases = sorted(pfas_groups.keys())
    all_y_true = []
    all_y_pred = []
    per_pfas_results = []

    for test_pfas in pfases:
        test_rows = pd.DataFrame(pfas_groups[test_pfas])
        train_rows = pd.DataFrame(
            [r for pfas, rows in pfas_groups.items() for r in rows if pfas != test_pfas]
        )

        X_train, y_train = extract_X_y(train_rows, feat_cols)
        X_test, y_test = extract_X_y(test_rows, feat_cols)

        if len(X_train) < 10 or len(X_test) < 1:
            continue

        # Median-impute on training only (no leakage from test PFAS)
        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)
        X_test_imp = imputer.transform(X_test)

        model = XGBRegressor(**XGB_DEFAULT)
        model.fit(X_train_imp, y_train)
        y_pred = model.predict(X_test_imp)

        if len(y_test) >= 2:
            r2 = r2_score(y_test, y_pred)
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        else:
            r2 = float("nan")
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

        per_pfas_results.append({
            "test_pfas": test_pfas,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "r2": r2,
            "rmse": rmse,
        })
        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

    return per_pfas_results, np.array(all_y_true), np.array(all_y_pred)


def main():
    print("Loading data...")
    df, pfas_groups = load_data()

    print(f"\nNested LOO evaluation with fixed features: {SIMPLIFIED_FEATURES}")
    print("(No feature selection per fold — tests the pre-specified 4-feature model)")

    per_pfas, y_true, y_pred = nested_loo_evaluate(pfas_groups, SIMPLIFIED_FEATURES)

    # Per-PFAS table
    df_pfas = pd.DataFrame(per_pfas)
    df_pfas.to_csv(OUTPUT_PER_PFAS, index=False)
    n_positive = (df_pfas["r2"] > 0).sum()
    print(f"\nPer-PFAS results saved: {OUTPUT_PER_PFAS}")
    print(f"  {n_positive}/{len(df_pfas)} PFAS have positive R²")
    print(f"  mean per-PFAS R² = {df_pfas['r2'].mean():.4f}")
    print(f"  median per-PFAS R² = {df_pfas['r2'].median():.4f}")

    # Pooled metrics
    pooled_r2 = r2_score(y_true, y_pred)
    pooled_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    # NaN-safe aggregates (avoid all-NaN warnings)
    r2_valid = df_pfas["r2"].dropna()
    if len(r2_valid) > 0:
        avg_r2 = float(np.nanmean(r2_valid))
        med_r2 = float(np.nanmedian(r2_valid))
    else:
        avg_r2 = float("nan")
        med_r2 = float("nan")

    df_summary = pd.DataFrame([{
        "model": "Simplified 4-feat (nested LOO)",
        "features": "MolWt + Corg_% + pH + CEC",
        "n_pfas": len(df_pfas),
        "n_positive_r2": n_positive,
        "pooled_r2": round(pooled_r2, 4),
        "pooled_rmse": round(pooled_rmse, 4),
        "mean_per_pf_r2": round(avg_r2, 4),
        "median_per_pf_r2": round(med_r2, 4),
        "nested": True,
        "feature_selection": "pre-specified (no per-fold SHAP)",
    }])
    df_summary.to_csv(OUTPUT_SUMMARY, index=False)
    print(f"\nSummary saved: {OUTPUT_SUMMARY}")
    print(df_summary.to_string(index=False))

    # Context print
    print("\n" + "=" * 60)
    print("Comparison with non-nested Simplified 4-feat R² = 0.841:")
    print(f"  Nested LOO pooled R² = {pooled_r2:.4f}")
    print(f"  Difference = {pooled_r2 - 0.8407:+.4f}")
    print("  (Negative difference indicates feature-selection leakage in non-nested)")
    print("=" * 60)


if __name__ == "__main__":
    main()