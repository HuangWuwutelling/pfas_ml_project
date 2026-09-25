"""paper_11_calc_descriptors_fu.py
==================================
Compute 225 RDKit descriptors for Fu 2025 PFAS (those with SMILES).
Uses same logic as paper_01_calc_descriptors.py.
"""
import csv
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared_config import DATA_PAPER

INPUT = PROJECT_ROOT / "data" / "source" / "fu2025" / "fu_raw_with_smiles.csv"
OUTPUT = Path(DATA_PAPER) / "descriptors_fu2025.csv"


def calc_pfas_specific(mol):
    """Compute 8 PFAS-specific custom features (matches paper_01_calc_descriptors)."""
    features = {
        "carbon_count": 0,
        "fluorine_count": 0,
        "has_sulfonate": 0,
        "has_carboxyl": 0,
        "has_ether": 0,
        "has_aromatic": 0,
        "has_double_bond": 0,
        "perfluoro_ratio": 0.0,
    }
    if mol is None:
        return features
    atoms = mol.GetAtoms()
    total_atoms = len(atoms)
    c_count = sum(1 for a in atoms if a.GetAtomicNum() == 6)
    f_count = sum(1 for a in atoms if a.GetAtomicNum() == 9)
    features["carbon_count"] = c_count
    features["fluorine_count"] = f_count
    features["perfluoro_ratio"] = round(f_count / max(total_atoms, 1), 4)
    sulfonate = Chem.MolFromSmarts("[S](=O)(=O)[O]")
    carboxyl = Chem.MolFromSmarts("[CX3](=O)[OX2]")
    ether = Chem.MolFromSmarts("[CX4][OX2][CX4]")
    if sulfonate and mol.HasSubstructMatch(sulfonate):
        features["has_sulfonate"] = 1
    if carboxyl and mol.HasSubstructMatch(carboxyl):
        features["has_carboxyl"] = 1
    if ether and mol.HasSubstructMatch(ether):
        features["has_ether"] = 1
    if any(a.GetIsAromatic() for a in atoms):
        features["has_aromatic"] = 1
    for bond in mol.GetBonds():
        if bond.GetBondTypeAsDouble() == 2.0:
            begin = bond.GetBeginAtom()
            end = bond.GetEndAtom()
            if begin.GetAtomicNum() == 6 and end.GetAtomicNum() == 6:
                features["has_double_bond"] = 1
                break
    return features


def calc_one(smiles):
    """Compute all RDKit descriptors + 8 PFAS-specific custom features.

    Returns dict (217 RDKit + 8 custom = 225 + 2 ID cols) or None on parse failure.
    """
    if not smiles or pd.isna(smiles):
        return None
    try:
        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return None
        out = {}
        for name, func in Descriptors._descList:
            try:
                out[name] = func(mol)
            except Exception:
                out[name] = None
        # Add 8 PFAS-specific features so columns match the training feature matrix
        out.update(calc_pfas_specific(mol))
        return out
    except Exception:
        return None


def main():
    df = pd.read_csv(INPUT)

    # Get unique PFAS with SMILES
    pfases = df[df["Smiles"].notna() & (df["Smiles"] != "")][
        ["PFAS types", "Smiles"]
    ].drop_duplicates()

    print(f"Computing RDKit descriptors for {len(pfases)} PFAS...")

    rows = []
    for i, (_, row) in enumerate(pfases.iterrows(), 1):
        result = calc_one(row["Smiles"])
        if result is None:
            print(f"  [{i}/{len(pfases)}] FAILED {row['PFAS types']}: parse failed")
            continue
        result["PFAS types"] = row["PFAS types"]
        result["Smiles"] = row["Smiles"]
        rows.append(result)
        if i % 10 == 0:
            print(f"  [{i}/{len(pfases)}] OK {row['PFAS types']}")

    out_df = pd.DataFrame(rows)
    # Reorder: identifiers first
    cols = ["PFAS types", "Smiles"] + [c for c in out_df.columns if c not in ("PFAS types", "Smiles")]
    out_df = out_df[cols]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT, index=False)
    print(f"OK saved: {OUTPUT}")
    print(f"   {len(out_df)} PFAS x {len(out_df.columns)} columns")


if __name__ == "__main__":
    main()