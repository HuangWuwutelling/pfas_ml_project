"""Tests for paper_03b multi-model comparison."""
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_comparison_file_exists():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_model_results_comparison.csv"
    assert output.exists(), f"Missing {output}"


def test_has_4_models_3_variants():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_model_results_comparison.csv"
    df = pd.read_csv(output)
    assert len(df) == 12, f"Expected 12 rows (4 models × 3 variants), got {len(df)}"
    models = set(df["model_name"])
    assert models == {"XGBoost", "LightGBM", "RandomForest", "CatBoost"}
    variants = set(df["variant"])
    assert variants == {"rdkit_only", "soil_only", "combined"}


def test_combined_r2_in_expected_range():
    """All 4 models' combined R² should be in [0.80, 0.90]."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_model_results_comparison.csv"
    df = pd.read_csv(output)
    combined = df[df["variant"] == "combined"]
    for _, row in combined.iterrows():
        r2 = row["r2"]
        assert 0.80 <= r2 <= 0.90, f"{row['model_name']} combined R² = {r2}, outside [0.80, 0.90]"


def test_combined_cv_r2_std_consistency():
    """All 4 models must use the same CV fold composition, so their
    cv_r2_std values must agree tightly. Without this check, a regression
    that re-introduces the old 'CatBoost uses a different KFold' bug would
    produce an outlier std and slip past the simple range assertion above.

    Threshold of 0.04 reflects the current observed max−min of ~0.036.
    """
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_model_results_comparison.csv"
    df = pd.read_csv(output)
    combined = df[df["variant"] == "combined"]
    stds = combined["cv_r2_std"].astype(float)
    spread = float(stds.max() - stds.min())
    assert spread < 0.04, (
        f"cv_r2_std spread across 4 combined-variant models = {spread:.4f} "
        f"(max={stds.max():.4f}, min={stds.min():.4f}); expected < 0.04. "
        f"This indicates inconsistent CV fold composition across models."
    )