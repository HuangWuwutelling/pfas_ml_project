"""paper_11_enrich_smiles.py
============================
Add SMILES column to Fu 2025 raw data using our name mapping.
"""
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

FU_DATA = PROJECT_ROOT / "data" / "source" / "fu2025" / "Data" / "All 5868 pieces of raw data.xlsx"
MAPPING = PROJECT_ROOT / "data" / "source" / "fu2025" / "fu_name_to_our_name.json"
OUR_PFAS = PROJECT_ROOT / "data" / "paper" / "PFAS_Properties.csv"
OUTPUT = PROJECT_ROOT / "data" / "source" / "fu2025" / "fu_raw_with_smiles.csv"


def _load_smiles_table():
    """Load our PFAS table and return dict: PFAS_name → SMILES."""
    df = pd.read_csv(OUR_PFAS)
    df["PFAS abbreviation"] = df["PFAS abbreviation"].str.strip()
    df["Smiles"] = df["Smiles"].str.strip()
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
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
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