"""paper_11_external_validation_fu.py
=====================================
Apply our trained XGBoost Kd model to the Fu et al. (2025) ES&T dataset.

This is an INDEPENDENT external validation:
- Training: Fabregat-Palau 2025 (47 PFAS, 1227 rows) - used in our paper
- Test: Fu 2025 (44 PFAS, 5868 rows) - independent meta-analysis

Two model variants:
- Full 234-feat (RDKit + soil, all columns of feature_matrix_kd.csv;
  the 88 zero-variance columns add no signal so R² matches the post-Threshold
  146-feature Model C byte-for-byte)
- Simplified 4-feat (MolWt + Corg + pH + CEC)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared_config import (
    DATA_PAPER,
    REPRO_NTHREAD,
    SIMPLIFIED_FEATURES,
    SOIL_FEATURES,
    XGB_DEFAULT,
)

FU_DATA = PROJECT_ROOT / "data" / "source" / "fu2025" / "fu_raw_with_smiles.csv"
FU_DESC = Path(DATA_PAPER) / "descriptors_fu2025.csv"
TRAIN_FEATURES = Path(DATA_PAPER) / "feature_matrix_kd.csv"
OUTPUT_PRED = Path(DATA_PAPER) / "kd_fu2025_external_validation.csv"
OUTPUT_SUMMARY = Path(DATA_PAPER) / "kd_fu2025_external_validation_summary.csv"


def train_full_model():
    """Train Model C (Combined 234-feat) on our 1227-row dataset.

    Returns (model, feat_cols, train_medians) where train_medians is the
    column-wise median of the training X, recomputed here so the external
    validation imputer uses TRAINING statistics (not Fu statistics).
    """
    df = pd.read_csv(TRAIN_FEATURES)
    drop_cols = {"PFAS_name", "log_Kd", "Kd_L_kg", "log_Koc", "_n_soil_missing"}
    feat_cols = [c for c in df.columns if c not in drop_cols]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = df["log_Kd"].astype(float)
    train_medians = X.median(numeric_only=True)
    # Median impute (consistent with our paper_03)
    X = X.fillna(train_medians)
    model = XGBRegressor(**XGB_DEFAULT)
    model.fit(X, y)
    return model, feat_cols, train_medians


def predict_on_fu(model, feat_cols, df_fu, fu_desc, train_medians):
    """Predict log Kd on Fu data using our trained model.

    Returns (y_pred_aligned_to_df_fu_index, X_fu). NaN where PFAS lacks descriptors.
    Imputation uses training-set medians (NOT Fu medians) — critical for an
    independent external validation: leaking Fu distribution statistics into
    the imputer would inflate R² and create subtle train/test contamination.
    """
    desc_cols = [c for c in fu_desc.columns if c not in ("PFAS types", "Smiles")]
    desc_lookup = fu_desc.set_index("PFAS types")[desc_cols]

    pfas_in_desc = set(desc_lookup.index)

    # Build feature matrix row-aligned to df_fu (NaN where PFAS has no descriptor row)
    rows = []
    for _, fu_row in df_fu.iterrows():
        pfas = fu_row["PFAS types"]
        row = {}
        # Soil features
        for sf in SOIL_FEATURES:
            if sf == "Corg_%":
                row[sf] = fu_row.get("SOC", np.nan)
            elif sf == "foc":
                soc = fu_row.get("SOC", np.nan)
                row[sf] = soc / 100.0 if pd.notna(soc) else np.nan
            else:
                row[sf] = fu_row.get(sf, np.nan)
        # RDKit descriptors
        if pfas in pfas_in_desc:
            for dc in desc_cols:
                row[dc] = desc_lookup.loc[pfas, dc]
        else:
            for dc in desc_cols:
                row[dc] = np.nan
        rows.append(row)

    X_fu = pd.DataFrame(rows, index=df_fu.index)
    # Align columns with training
    for col in feat_cols:
        if col not in X_fu.columns:
            X_fu[col] = np.nan
    X_fu = X_fu[feat_cols]
    X_fu = X_fu.apply(pd.to_numeric, errors="coerce")
    # Impute using training-set medians. Fill missing columns (not in train
    # median index, e.g. an entirely-NaN descriptor column in Fu) with NaN;
    # the median-imputed values then propagate as NaN so the downstream
    # 'has_no_desc' mask still excludes those rows.
    X_fu = X_fu.fillna(train_medians)

    y_pred = model.predict(X_fu)
    # Replace predictions with NaN where PFAS has no descriptors (rows had all-NaN descriptor block)
    has_no_desc = ~df_fu["PFAS types"].isin(pfas_in_desc).values
    y_pred = np.where(has_no_desc, np.nan, y_pred)
    return y_pred, X_fu


def main():
    print("Loading Fu 2025 data...")
    df_fu = pd.read_csv(FU_DATA)
    df_fu["PFAS types"] = df_fu["PFAS types"].str.strip()
    fu_desc = pd.read_csv(FU_DESC)

    print("Training our Model C on 1227-row training set...")
    model, feat_cols, train_medians = train_full_model()
    print(f"  Trained on {len(feat_cols)} features")

    # Predict on Fu data (full model)
    print("Predicting on Fu data with Full 234-feat model...")
    y_pred_full, X_fu = predict_on_fu(model, feat_cols, df_fu, fu_desc, train_medians)

    # Build output
    df_out = df_fu.copy()
    df_out["y_pred_full"] = y_pred_full

    # Also train and apply Simplified 4-feat
    print("Training Simplified 4-feat model...")
    df_train = pd.read_csv(TRAIN_FEATURES)
    simp_train = df_train[SIMPLIFIED_FEATURES].apply(pd.to_numeric, errors="coerce")
    simp_train_medians = simp_train.median(numeric_only=True)
    X_simple = simp_train.fillna(simp_train_medians)
    y_train = df_train["log_Kd"].astype(float)
    model_simple = XGBRegressor(**XGB_DEFAULT)
    model_simple.fit(X_simple, y_train)

    # Predict simplified
    simp_features_for_fu = pd.DataFrame()
    for sf in SIMPLIFIED_FEATURES:
        if sf == "Corg_%":
            simp_features_for_fu[sf] = df_fu["SOC"].values
        else:
            simp_features_for_fu[sf] = df_fu[sf].values if sf in df_fu.columns else np.nan

    # Get MolWt from descriptors
    desc_cols_simple = [c for c in fu_desc.columns if c not in ("PFAS types", "Smiles")]
    desc_lookup_simple = fu_desc.set_index("PFAS types")[desc_cols_simple]
    molwt_col = "MolWt" if "MolWt" in desc_lookup_simple.columns else None
    if molwt_col:
        simp_features_for_fu["MolWt"] = df_fu["PFAS types"].map(
            desc_lookup_simple[molwt_col]
        ).values
    simp_features_for_fu = simp_features_for_fu.apply(pd.to_numeric, errors="coerce")
    # Impute using training-set medians, not Fu medians, for the same reason
    # as the Full path (true external validation; no train/test leakage).
    simp_features_for_fu = simp_features_for_fu.fillna(simp_train_medians)
    y_pred_simple = model_simple.predict(simp_features_for_fu)
    # Match the Full 234-feat path: rows whose PFAS has no computed descriptor
    # (i.e. MolWt is NaN before imputation) get y_pred_simple = NaN. Without
    # this, Simplified would silently report n=5868 while Full reports n=5814.
    has_no_desc_simple = (
        ~df_fu["PFAS types"].isin(set(desc_lookup_simple.index)).values
        if molwt_col
        else np.ones(len(df_fu), dtype=bool)
    )
    y_pred_simple = np.where(has_no_desc_simple, np.nan, y_pred_simple)
    df_out["y_pred_simplified"] = y_pred_simple

    # Save predictions
    OUTPUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUTPUT_PRED, index=False)
    print(f"OK predictions saved: {OUTPUT_PRED}")

    # Compute R-squared headline
    y_true = df_out["logKd"].astype(float).values
    summary_rows = []
    for label, col in [("Full 234-feat", "y_pred_full"), ("Simplified 4-feat", "y_pred_simplified")]:
        y_pred = df_out[col].astype(float).values
        valid = ~(np.isnan(y_pred) | np.isnan(y_true))
        r2 = r2_score(y_true[valid], y_pred[valid])
        rmse = np.sqrt(mean_squared_error(y_true[valid], y_pred[valid]))
        n = int(valid.sum())
        summary_rows.append({"model": label, "n": n, "r2": round(float(r2), 4), "rmse": round(float(rmse), 4)})

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUTPUT_SUMMARY, index=False)
    print(f"OK summary saved: {OUTPUT_SUMMARY}")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()