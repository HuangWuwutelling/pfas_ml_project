"""paper_11_enrich_smiles.py
============================
Add SMILES column to Fu 2025 raw data using our name mapping.
"""
import json
import os
import sys

import pandas as pd

# Pull path constants from the shared config to avoid drift across the
# 21-script pipeline (see _shared_config.py docstring). Falls back to
# project-relative paths if the shared module cannot be imported.
try:
    from _shared_config import PROJECT_ROOT, PFAS_PROPERTIES  # noqa: F401
except ImportError:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    PFAS_PROPERTIES = os.path.join(PROJECT_ROOT, "data", "paper", "PFAS_Properties.csv")

sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

FU_DATA = os.path.join(PROJECT_ROOT, "data", "source", "fu2025", "Data",
                       "All 5868 pieces of raw data.xlsx")
MAPPING = os.path.join(PROJECT_ROOT, "data", "source", "fu2025",
                       "fu_name_to_our_name.json")
OUR_PFAS = PFAS_PROPERTIES
OUTPUT = os.path.join(PROJECT_ROOT, "data", "source", "fu2025",
                      "fu_raw_with_smiles.csv")

# Markers in the PFAS_Properties.csv "Smiles" column that indicate
# "no SMILES available" rather than a real SMILES string. The CSV uses
# "N.A." literally in the cell; downstream code (RDKit / PaDEL) would
# crash on these. Normalise all such markers to NaN so that
# n_with_smiles reflects the true count of usable SMILES.
INVALID_SMILES_MARKERS = {"N.A.", "N/A", "NA", ""}


def _load_smiles_table():
    """Load our PFAS table and return dict: PFAS_name → SMILES.

    Invalid markers ("N.A.", "N/A", "NA", empty / whitespace-only) are
    normalised to NaN so that downstream chemistry/descriptor code never
    sees them as valid SMILES.
    """
    df = pd.read_csv(OUR_PFAS)
    df["PFAS abbreviation"] = df["PFAS abbreviation"].str.strip()
    df["Smiles"] = df["Smiles"].str.strip()
    # Convert invalid markers to NaN
    df.loc[df["Smiles"].isna(), "Smiles"] = pd.NA
    invalid_mask = df["Smiles"].str.upper().isin({m.upper() for m in INVALID_SMILES_MARKERS})
    df.loc[invalid_mask, "Smiles"] = pd.NA
    return dict(zip(df["PFAS abbreviation"], df["Smiles"]))


def enrich_fu_data_with_smiles():
    """Add Smiles column to Fu's 5868-row dataset.

    Returns: DataFrame with original Fu columns + 'Smiles' + 'our_name' columns.
    """
    df = pd.read_excel(FU_DATA)
    df["PFAS types"] = df["PFAS types"].str.strip()

    with open(MAPPING, encoding="utf-8") as f:
        mapping = json.load(f)

    df["our_name"] = df["PFAS types"].map(mapping)

    smiles_dict = _load_smiles_table()
    df["Smiles"] = df["our_name"].map(smiles_dict)

    return df


def main():
    df = enrich_fu_data_with_smiles()
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    df.to_csv(OUTPUT, index=False)
    n_total = len(df)
    n_with_smiles = df["Smiles"].notna().sum()
    n_pfas_mapped = df[df["Smiles"].notna()]["PFAS types"].nunique()
    print(f"✅ enriched data saved: {OUTPUT}")
    print(f"   total rows: {n_total}")
    print(f"   rows with SMILES: {n_with_smiles} ({100*n_with_smiles/n_total:.1f}%)")
    print(f"   PFAS with SMILES: {n_pfas_mapped}/44")


if __name__ == "__main__":
    main()