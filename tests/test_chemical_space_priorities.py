"""Tests for the 11,000-compound experimental priority list."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

CSV = ROOT / "data" / "paper" / "priority_list_11k.csv"
SUMMARY = ROOT / "data" / "paper" / "priority_list_summary.json"

REQUIRED_COLUMNS = [
    "DTXSID", "PREFERRED_NAME", "SMILES", "MolWt", "carbon_count",
    "fluorine_count", "speciation_class", "speciation_flag",
    "predicted_log_Kd", "pred_lo_90", "pred_hi_90",
    "max_similarity_to_characterised", "n_neighbours_in_domain",
    "stratum", "priority_score", "priority_rank", "reliability_tier",
]


def test_priority_list_exists_with_required_columns():
    assert CSV.exists(), f"Missing {CSV} - run scripts/paper_21_chemical_space_priorities.py"
    df = pd.read_csv(CSV)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    assert not missing, f"missing columns: {missing}"


def test_priority_list_covers_the_whole_inventory():
    df = pd.read_csv(CSV)
    assert len(df) >= 10000, f"expected the full inventory, got {len(df)}"
    assert df["DTXSID"].is_unique


def test_prediction_intervals_are_ordered_and_finite():
    df = pd.read_csv(CSV)
    sub = df.dropna(subset=["predicted_log_Kd"])
    assert len(sub) > 10000
    assert (sub["pred_lo_90"] <= sub["predicted_log_Kd"]).all()
    assert (sub["predicted_log_Kd"] <= sub["pred_hi_90"]).all()
    widths = (sub["pred_hi_90"] - sub["pred_lo_90"]).dropna()
    assert widths.min() > 0.5, "90% interval should be at least ~0.6 log units wide"


def test_speciation_flag_marks_the_ph_sensitive_classes():
    df = pd.read_csv(CSV)
    assert set(df["speciation_class"]) <= {"UNAMBIGUOUS", "PH-SENSITIVE"}
    assert (df.loc[df["speciation_class"] == "PH-SENSITIVE", "speciation_flag"]
            == "pKa required").all()
    assert df["speciation_flag"].notna().all()


def test_priority_rank_is_a_permutation():
    df = pd.read_csv(CSV)
    assert sorted(df["priority_rank"].tolist()) == list(range(1, len(df) + 1))


def test_reliability_tiers_are_from_the_allowed_set():
    df = pd.read_csv(CSV)
    assert set(df["reliability_tier"]) <= {"A", "B", "C"}
    # tier A requires both proximity to the characterised set and unambiguous speciation
    a = df[df["reliability_tier"] == "A"]
    assert (a["speciation_class"] == "UNAMBIGUOUS").all()
    assert (a["max_similarity_to_characterised"] >= 0.55).all()


def test_summary_json_has_the_expected_sections():
    assert SUMMARY.exists()
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    for key in ("n_compounds", "reference_soil", "conformal_q_90",
                "n_by_speciation_class", "n_by_reliability_tier", "n_by_stratum"):
        assert key in s, f"summary missing {key}"
