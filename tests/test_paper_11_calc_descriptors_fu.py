"""Tests for Fu 2025 RDKit descriptor computation."""
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_descriptors_file_exists():
    """descriptors_fu2025.csv should exist after running the script."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "descriptors_fu2025.csv"
    assert output.exists(), f"Missing {output}"


def test_descriptor_count():
    """Should produce at least 30 PFAS rows (those with SMILES)."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "descriptors_fu2025.csv"
    df = pd.read_csv(output)
    assert len(df) >= 30, f"Only {len(df)} PFAS rows, expected >=30"


def test_descriptor_columns():
    """Should have ~225 descriptor columns + SMILES + name."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "descriptors_fu2025.csv"
    df = pd.read_csv(output)
    # Should be ~225 RDKit descriptors + identifier columns
    assert df.shape[1] >= 220, f"Only {df.shape[1]} columns, expected >=220"