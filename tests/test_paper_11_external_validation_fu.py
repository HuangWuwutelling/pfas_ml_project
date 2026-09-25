"""Tests for Fu 2025 external validation."""
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_predictions_file_exists():
    """predictions CSV should exist after running."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_external_validation.csv"
    assert output.exists(), f"Missing {output}"


def test_predictions_have_all_fu_rows():
    """Predictions should cover all 5868 rows."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_external_validation.csv"
    df = pd.read_csv(output)
    assert len(df) == 5868, f"Expected 5868 rows, got {len(df)}"


def test_summary_file_exists():
    """summary CSV should exist."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_external_validation_summary.csv"
    assert output.exists(), f"Missing {output}"


def test_summary_has_positive_r2():
    """R-squared should be > +0.40 (weak but positive cross-study signal)
    for BOTH the Full 234-feat and the Simplified 4-feat rows. The previous
    implementation only checked df.iloc[0], which would silently pass if the
    row order changed or one variant collapsed to a low R².
    """
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_external_validation_summary.csv"
    df = pd.read_csv(output)
    assert (df["r2"] > 0.40).all(), (
        f"At least one model has r² <= 0.40:\n{df.to_string(index=False)}"
    )


def test_summary_has_simplified_and_full():
    """Both simplified and full model should be reported."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_external_validation_summary.csv"
    df = pd.read_csv(output)
    models = set(df["model"])
    assert "Full 234-feat" in models, "Missing full model in summary"
    assert "Simplified 4-feat" in models, "Missing simplified model in summary"