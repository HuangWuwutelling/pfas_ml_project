"""Tests for the provenance sensitivity analysis."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from paper_20_number_ledger import provenance_class  # noqa: E402
from paper_23_provenance_sensitivity import provenance_class as provenance_class_23  # noqa: E402

CSV = ROOT / "data" / "paper" / "provenance_sensitivity.csv"


def test_provenance_classifier_labels_the_three_families():
    assert provenance_class("Calculated in this study from reported Koc at Cw = 10 nM") == "koc_derived"
    assert provenance_class("Calculated in this study at Cw = 10% S") == "compiler_derived"
    assert provenance_class("Reported Kd at the soil pH condition") == "directly_reported"
    assert provenance_class("nan") == "directly_reported"


def test_both_scripts_use_the_same_classifier():
    assert provenance_class is provenance_class_23


def test_scenarios_are_reported():
    assert CSV.exists(), f"Missing {CSV} - run scripts/paper_23_provenance_sensitivity.py"
    df = pd.read_csv(CSV)
    assert set(df["scenario"]) == {"all", "exclude_koc_derived", "directly_reported_only"}
    assert df["n_rows"].max() == 1227
    assert df.loc[df["scenario"] == "exclude_koc_derived", "n_rows"].iloc[0] == 1227 - 83
    assert df.loc[df["scenario"] == "directly_reported_only", "n_rows"].iloc[0] == 951


def test_removing_koc_derived_rows_does_not_change_the_conclusions():
    df = pd.read_csv(CSV).set_index("scenario")
    allr = df.loc["all", "pooled_r2"]
    reduced = df.loc["exclude_koc_derived", "pooled_r2"]
    assert abs(allr - reduced) < 0.05, (
        f"removing the 83 Koc-derived rows changed pooled R2 by {abs(allr-reduced):.3f}")
