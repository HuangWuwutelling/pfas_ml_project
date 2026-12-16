"""Tests for Fu 2025 SMILES enrichment."""
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from paper_11_enrich_smiles import FU_DATA, enrich_fu_data_with_smiles

# The Fu 2025 SI is not redistributed with this repository, so these tests can
# only run where the SI has been downloaded and extracted to data/source/fu2025/.
# See README "Data sources" for the download instructions.
requires_fu_si = pytest.mark.skipif(
    not Path(FU_DATA).exists(),
    reason=(
        "Fu 2025 SI is not present. It is not redistributed with this repository; "
        "download it from https://doi.org/10.1021/acs.est.4c11313 and extract it to "
        "data/source/fu2025/ (see README 'Data sources')."
    ),
)


@requires_fu_si
def test_enrichment_preserves_all_rows():
    """All 5868 rows should remain after enrichment (no row drop)."""
    df = enrich_fu_data_with_smiles()
    assert len(df) == 5868, f"Expected 5868 rows, got {len(df)}"


@requires_fu_si
def test_smiles_column_added():
    """A 'Smiles' column should be present in output."""
    df = enrich_fu_data_with_smiles()
    assert "Smiles" in df.columns, "Smiles column missing"


@requires_fu_si
def test_pfoa_has_smiles():
    """PFOA should have a valid SMILES after enrichment."""
    df = enrich_fu_data_with_smiles()
    pfoa_smiles = df[df["PFAS types"] == "PFOA"]["Smiles"].iloc[0]
    assert isinstance(pfoa_smiles, str) and len(pfoa_smiles) > 5, f"Invalid PFOA SMILES: {pfoa_smiles}"


@requires_fu_si
def test_at_least_30_pfas_have_smiles():
    """At least 30 PFAS (out of 44) should have SMILES (mapped)."""
    df = enrich_fu_data_with_smiles()
    mapped = df[df["Smiles"].notna() & (df["Smiles"] != "")]["PFAS types"].nunique()
    assert mapped >= 30, f"Only {mapped} PFAS have SMILES, expected >=30"


@requires_fu_si
def test_no_na_string_smiles():
    """No row should carry a literal 'N.A.' (or similar marker) SMILES.

    PFAS_Properties.csv uses 'N.A.' to mark 'no SMILES available'. The
    enrich script must filter these to NaN; otherwise downstream
    RDKit/PaDEL crashes on 8:2 FtSaB (49 rows).

    The script's INVALID_SMILES_MARKERS set includes the empty string '',
    which we explicitly check here too — an empty Smiles cell from a
    mapped PFAS whose Smiles column is blank would otherwise pass the
    previous narrower check.
    """
    df = enrich_fu_data_with_smiles()
    invalid = {"N.A.", "N/A", "NA", ""}
    bad = df[df["Smiles"].isin(invalid)]
    assert len(bad) == 0, (
        f"Found {len(bad)} rows with invalid SMILES markers; "
        f"first offenders: {bad[['PFAS types', 'Smiles']].head().to_dict('records')}"
    )