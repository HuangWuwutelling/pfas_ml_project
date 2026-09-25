"""Tests for Fu 2025 SMILES enrichment."""
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from paper_11_enrich_smiles import enrich_fu_data_with_smiles


def test_enrichment_preserves_all_rows():
    """All 5868 rows should remain after enrichment (no row drop)."""
    df = enrich_fu_data_with_smiles()
    assert len(df) == 5868, f"Expected 5868 rows, got {len(df)}"


def test_smiles_column_added():
    """A 'Smiles' column should be present in output."""
    df = enrich_fu_data_with_smiles()
    assert "Smiles" in df.columns, "Smiles column missing"


def test_pfoa_has_smiles():
    """PFOA should have a valid SMILES after enrichment."""
    df = enrich_fu_data_with_smiles()
    pfoa_smiles = df[df["PFAS types"] == "PFOA"]["Smiles"].iloc[0]
    assert isinstance(pfoa_smiles, str) and len(pfoa_smiles) > 5, f"Invalid PFOA SMILES: {pfoa_smiles}"


def test_at_least_30_pfas_have_smiles():
    """At least 30 PFAS (out of 44) should have SMILES (mapped)."""
    df = enrich_fu_data_with_smiles()
    mapped = df[df["Smiles"].notna() & (df["Smiles"] != "")]["PFAS types"].nunique()
    assert mapped >= 30, f"Only {mapped} PFAS have SMILES, expected >=30"