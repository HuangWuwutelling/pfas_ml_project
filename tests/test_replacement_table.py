"""Tests for the replacement-chemistry soil-sorption comparison table."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

CSV = ROOT / "data" / "paper" / "replacement_chemistry_table.csv"

REQUIRED = ["PFAS_name", "subfamily", "n_measurements", "MW",
            "predicted_log_Kd", "pred_lo_90", "pred_hi_90", "loo_compound_r2",
            "reliability_tier", "evidence_level"]


def test_table_exists_with_required_columns():
    assert CSV.exists(), f"Missing {CSV} - run scripts/paper_22_replacement_table.py"
    df = pd.read_csv(CSV)
    missing = [c for c in REQUIRED if c not in df.columns]
    assert not missing, f"missing columns: {missing}"


def test_table_covers_all_47_characterised_compounds():
    df = pd.read_csv(CSV)
    assert len(df) == 47, f"expected 47 compounds, got {len(df)}"
    assert df["PFAS_name"].is_unique


def test_key_replacement_chemicals_are_present():
    df = pd.read_csv(CSV)
    names = set(df["PFAS_name"])
    for compound in ("GenX", "ADONA", "4:2 FTS", "8:2 FTS", "PFOA", "PFOS"):
        assert compound in names, f"{compound} missing from the table"


def test_tiers_and_intervals_are_consistent():
    df = pd.read_csv(CSV)
    assert set(df["reliability_tier"]) <= {"A", "B", "C"}
    ok = df.dropna(subset=["predicted_log_Kd"])
    assert (ok["pred_lo_90"] <= ok["predicted_log_Kd"]).all()
    assert (ok["predicted_log_Kd"] <= ok["pred_hi_90"]).all()


def test_evidence_level_is_from_the_allowed_set():
    df = pd.read_csv(CSV)
    assert set(df["evidence_level"]) <= {
        "measured in this compilation",
        "cross-compilation benchmarked",
        "model extrapolation",
    }


def test_replacement_chemistries_are_flagged_and_carry_wide_intervals():
    """The compounds the model handles worst must be visible in the table."""
    df = pd.read_csv(CSV)
    repl = df[df["compound_role"].str.startswith("replacement")]
    assert len(repl) >= 5
    widths = repl["pred_hi_90"] - repl["pred_lo_90"]
    assert widths.min() > 0.5, "conformal interval must be wide"
    # GenX is one of the compounds whose leave-one-compound-out R2 is negative
    genx = df[df["PFAS_name"] == "GenX"].iloc[0]
    assert genx["reliability_tier"] == "C"
