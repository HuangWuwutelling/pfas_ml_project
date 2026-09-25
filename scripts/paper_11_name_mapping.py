"""paper_11_name_mapping.py
==========================
Map PFAS names from Fu et al. (2025) ES&T dataset to our paper's PFAS naming.

Known equivalences (manually verified):
  Fu 2025    | Our paper       | Chemical identity
  -----------|-----------------|------------------------
  FOSA       | PFOSA           | Perfluorooctane sulfonamide
  PFUnDA     | PFUnA           | Perfluoroundecanoic acid
  PFDoDA     | PFDoA           | Perfluorododecanoic acid
  PFTeDA     | PFTeA           | Perfluorotetradecanoic acid
  PFTrDA     | PFTrA           | Perfluorotridecanoic acid
  9Cl-PF3ONS | 8:2 Cl-PFAES    | Chloroether sulfonate
  PFNS       | PFNS            | Perfluorononanesulfonic acid (same)

Slash-style PFPiA:
  C6/C6 PFPiA  ↔ C6/6 PFPiA
  C6/C8 PFPiA  ↔ C6/8 PFPiA
  C8/C8 PFPiA  ↔ C8/8 PFPiA
"""
import csv
import json
import os
import sys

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
OUR_PFAS = PFAS_PROPERTIES
OUTPUT = os.path.join(PROJECT_ROOT, "data", "source", "fu2025",
                      "fu_name_to_our_name.json")

# Manual name mapping (verified 2026-09-25 from data inspection)
KNOWN_EQUIVALENCES = {
    "FOSA": "PFOSA",
    "PFUnDA": "PFUnA",
    "PFDoDA": "PFDoA",
    "PFTeDA": "PFTeA",
    "PFTrDA": "PFTrA",
    "9Cl-PF3ONS": "8:2 Cl-PFAES",
    "C6/C6 PFPiA": "C6/6 PFPiA",
    "C6/C8 PFPiA": "C6/8 PFPiA",
    "C8/C8 PFPiA": "C8/8 PFPiA",
    # Numeric-class PFPAs in Fu use space (C10 PFPA), Ours uses slash (C10 PFPiA — note: PFPA in Fu, PFPiA in Ours — they are SAME phosphonic acids, our paper writes PFPiA but PFAS_Properties.csv has PFPA)
    "C6 PFPA": "PFHxPA",
    "C8 PFPA": "PFOPA",
    "C10 PFPA": "PFDPA",
}


def load_fu_pfas_names():
    """Return list of unique PFAS names from Fu 2025 raw data."""
    import openpyxl
    wb = openpyxl.load_workbook(FU_DATA, read_only=True)
    ws = wb["Sheet1"]
    # Resolve the PFAS name column by name (header row) instead of a hardcoded
    # column index — the index '10' breaks silently if Fu re-orders their xlsx.
    header = next(ws.iter_rows(min_row=1, max_row=1, values_only=True))
    pfas_col_idx = None
    for i, h in enumerate(header):
        if h is not None and str(h).strip() == "PFAS types":
            pfas_col_idx = i
            break
    if pfas_col_idx is None:
        raise RuntimeError(
            f"'PFAS types' column not found in Fu xlsx header: {header}"
        )
    names = set()
    for row in ws.iter_rows(min_row=2, values_only=True):
        val = row[pfas_col_idx] if pfas_col_idx < len(row) else None
        if val:
            names.add(str(val).strip())
    return sorted(names)


def load_our_pfas_names():
    """Return list of unique PFAS names from our paper."""
    names = set()
    with open(OUR_PFAS, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            names.add(row["PFAS abbreviation"].strip())
    return sorted(names)


def build_name_mapping():
    """Build mapping from Fu PFAS name → Our PFAS name.

    For overlapping names (e.g., 'PFOA' in both), maps to self.
    For known equivalences (e.g., 'FOSA' → 'PFOSA'), maps accordingly.
    For names only in Fu (no equivalent in Ours), maps to None.
    """
    fu_names = load_fu_pfas_names()
    our_names = set(load_our_pfas_names())

    mapping = {}
    for name in fu_names:
        if name in our_names:
            # Direct overlap
            mapping[name] = name
        elif name in KNOWN_EQUIVALENCES:
            # Known manual mapping
            target = KNOWN_EQUIVALENCES[name]
            if target in our_names:
                mapping[name] = target
            else:
                mapping[name] = None  # Manual map points to non-existent name
        else:
            mapping[name] = None  # No mapping found

    return mapping


def main():
    mapping = build_name_mapping()
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)

    n_mapped = sum(1 for v in mapping.values() if v is not None)
    n_unmapped = sum(1 for v in mapping.values() if v is None)
    print(f"✅ name mapping saved: {OUTPUT}")
    print(f"   mapped: {n_mapped}/{len(mapping)}")
    print(f"   unmapped: {n_unmapped}")
    if n_unmapped > 0:
        print(f"   unmapped names: {[k for k, v in mapping.items() if v is None]}")


if __name__ == "__main__":
    main()