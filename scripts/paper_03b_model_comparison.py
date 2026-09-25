"""paper_03b_model_comparison.py
=================================
Multi-model comparison: XGBoost vs LightGBM vs RandomForest vs CatBoost
on the same 1227-row training set, for Models A (RDKit-only),
B (soil-only), and C (combined).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.utils import shuffle

warnings.filterwarnings("ignore")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _patch_lightgbm_sklearn_compat():
    """Monkey-patch LightGBM 4.5 for sklearn 1.6+/1.9 compatibility.

    LightGBM 4.5 still calls sklearn's validation with the pre-1.6 kwarg
    `force_all_finite`, which was renamed to `ensure_all_finite`. Without
    this patch, every ``LGBMRegressor.fit/predict`` call raises
    ``TypeError: check_X_y() got an unexpected keyword argument 'force_all_finite'``.
    """
    import lightgbm.compat as _compat

    _orig_xy = _compat._LGBMCheckXY
    _orig_arr = _compat._LGBMCheckArray

    def _rename(kwargs):
        if "force_all_finite" in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return kwargs

    def _patched_xy(X, y=None, **kwargs):
        kwargs = _rename(kwargs)
        if y is None:
            return _orig_xy(X, **kwargs)
        return _orig_xy(X, y, **kwargs)

    def _patched_arr(X, **kwargs):
        return _orig_arr(X, **_rename(kwargs))

    _compat._LGBMCheckXY = _patched_xy
    _compat._LGBMCheckArray = _patched_arr
    import lightgbm.sklearn as _lgb_sk
    _lgb_sk._LGBMCheckXY = _patched_xy
    _lgb_sk._LGBMCheckArray = _patched_arr


_patch_lightgbm_sklearn_compat()
from _shared_config import (
    DATA_PAPER,
    MODEL_REGISTRY,
    NON_FEATURE,
    REPRO_NTHREAD,
    SOIL_FEATURES,
    make_model,
)

DATA_DIR = Path(DATA_PAPER)
INPUT = DATA_DIR / "feature_matrix_kd.csv"
OUTPUT = DATA_DIR / "kd_model_results_comparison.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_and_split():
    """Load data and split into train/test. Return X_train, X_test, y_train, y_test, feat_cols."""
    df = pd.read_csv(INPUT)
    feat_cols = [c for c in df.columns if c not in NON_FEATURE]
    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = df["log_Kd"].astype(float)
    # Identify soil vs RDKit columns
    soil_cols = [c for c in SOIL_FEATURES if c in feat_cols]
    rdkit_cols = [c for c in feat_cols if c not in soil_cols]
    return df, X, y, feat_cols, soil_cols, rdkit_cols


def train_and_evaluate(model_name, X_train, X_test, y_train, y_test, feat_subset):
    """Train one model variant, return metrics dict.

    Note (2026-09-25): sklearn 1.9.0 + LightGBM 4.5.0 + CatBoost 1.2.8 have
    version-conflict issues when wrapped in sklearn.Pipeline:
      * LightGBM 4.5 passes `force_all_finite` to sklearn's check_X_y, which
        was removed in sklearn 1.6+.
      * CatBoost 1.2.8 lacks the new `__sklearn_tags__` attribute required by
        sklearn 1.6+.
    To keep all 4 models trainable we apply the imputer + variance-threshold
    steps manually (fit on train only, then transform train/test) and call the
    model's .fit()/.predict() directly. This preserves the leakage-free
    semantics of the original Pipeline approach for these deterministic
    preprocessing steps.
    """
    X_train_sub = X_train[feat_subset]
    X_test_sub = X_test[feat_subset]
    # Manual preprocessing (fit only on training data → no test leakage)
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_sub)
    X_test_imp = imputer.transform(X_test_sub)
    var = VarianceThreshold(threshold=1e-10)
    X_train_clean = var.fit_transform(X_train_imp)
    X_test_clean = var.transform(X_test_imp)

    model = make_model(model_name)
    model.fit(X_train_clean, y_train)
    y_pred = model.predict(X_test_clean)
    r2 = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    # 5-fold CV on training set (more honest estimate). Try Pipeline-based
    # CV first (works for XGBoost / LightGBM / RandomForest). For models that
    # don't support sklearn Pipeline (CatBoost 1.2.8 lacks __sklearn_tags__),
    # fall back to manual K-fold CV with the same leakage-free preprocessing.
    cv_r2_mean = None
    cv_r2_std = None
    from sklearn.model_selection import KFold

    # Use a shuffled KFold with the same random_state for both the Pipeline
    # path (XGBoost / LightGBM / RandomForest) and the manual-CV fallback
    # (CatBoost, which lacks __sklearn_tags__ and forces cross_val_score to
    # return NaN). This guarantees all 4 models share the same fold
    # composition — without it, the default KFold(5, no shuffle) for the
    # Pipeline path differs from the shuffled KFold used in the fallback,
    # producing an apples-to-oranges CV std comparison.
    cv_kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def _manual_cv(model_cls_name):
        scores = []
        for tr_idx, va_idx in cv_kf.split(X_train_sub):
            Xtr = X_train_sub.iloc[tr_idx]
            Xva = X_train_sub.iloc[va_idx]
            ytr = y_train.iloc[tr_idx] if hasattr(y_train, "iloc") else y_train[tr_idx]
            yva = y_train.iloc[va_idx] if hasattr(y_train, "iloc") else y_train[va_idx]
            imp = SimpleImputer(strategy="median").fit(Xtr)
            vt = VarianceThreshold(threshold=1e-10).fit(imp.transform(Xtr))
            m = make_model(model_cls_name)
            m.fit(vt.transform(imp.transform(Xtr)), ytr)
            pred = m.predict(vt.transform(imp.transform(Xva)))
            scores.append(r2_score(yva, pred))
        return np.array(scores)

    try:
        from sklearn.base import BaseEstimator, TransformerMixin

        class _Preprocessor(BaseEstimator, TransformerMixin):
            def fit(self, X, y=None):
                self.imputer_ = SimpleImputer(strategy="median")
                self.imputer_.fit(X)
                X_imp = self.imputer_.transform(X)
                self.var_ = VarianceThreshold(threshold=1e-10)
                self.var_.fit(X_imp)
                return self

            def transform(self, X):
                return self.var_.transform(self.imputer_.transform(X))

        cv_pipe = Pipeline([
            ("prep", _Preprocessor()),
            ("model", make_model(model_name)),
        ])
        cv_scores = cross_val_score(
            cv_pipe, X_train_sub, y_train, cv=cv_kf, scoring="r2", n_jobs=REPRO_NTHREAD
        )
        if np.all(~np.isnan(cv_scores)):
            cv_r2_mean = round(float(cv_scores.mean()), 4)
            cv_r2_std = round(float(cv_scores.std()), 4)
        else:
            # sklearn sets NaN when scoring fails (e.g. CatBoost missing
            # __sklearn_tags__). Fall back to manual CV.
            cv_scores = _manual_cv(model_name)
            cv_r2_mean = round(float(cv_scores.mean()), 4)
            cv_r2_std = round(float(cv_scores.std()), 4)
    except Exception as cv_err:
        # Fall back to manual CV (works for CatBoost)
        try:
            cv_scores = _manual_cv(model_name)
            cv_r2_mean = round(float(cv_scores.mean()), 4)
            cv_r2_std = round(float(cv_scores.std()), 4)
        except Exception as manual_err:
            print(f"    CV failed for {model_name}: pipe={cv_err}; manual={manual_err}")

    return {
        "model_name": model_name,
        "n_features": len(feat_subset),
        "r2": round(float(r2), 4),
        "rmse": round(rmse, 4),
        "cv_r2_mean": cv_r2_mean,
        "cv_r2_std": cv_r2_std,
    }


def main():
    print("Loading and splitting data...")
    df, X, y, feat_cols, soil_cols, rdkit_cols = load_and_split()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows")

    variants = {
        "rdkit_only": rdkit_cols,
        "soil_only": soil_cols,
        "combined": feat_cols,
    }

    results = []
    for model_name in MODEL_REGISTRY:
        for variant_name, cols in variants.items():
            print(f"Training {model_name} ({variant_name}, {len(cols)} features)...")
            try:
                metrics = train_and_evaluate(
                    model_name, X_train, X_test, y_train, y_test, cols
                )
                metrics["variant"] = variant_name
                results.append(metrics)
                print(f"  → R² = {metrics['r2']}, RMSE = {metrics['rmse']}")
            except Exception as e:
                print(f"  ❌ FAILED: {e}")
                results.append({
                    "model_name": model_name,
                    "variant": variant_name,
                    "n_features": len(cols),
                    "r2": None,
                    "rmse": None,
                    "cv_r2_mean": None,
                    "cv_r2_std": None,
                    "error": str(e),
                })

    df_out = pd.DataFrame(results)
    df_out.to_csv(OUTPUT, index=False)
    print(f"✅ saved: {OUTPUT}")
    print()
    print("Summary (Combined variant only):")
    combined = df_out[df_out["variant"] == "combined"]
    print(combined[["model_name", "r2", "rmse", "cv_r2_mean", "cv_r2_std"]].to_string(index=False))


if __name__ == "__main__":
    main()