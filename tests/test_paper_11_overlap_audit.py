"""Tests for Fu 2025 source-overlap audit."""
import json
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_overlap_report_exists():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_overlap_report.json"
    assert output.exists()


def test_overlap_report_has_required_keys():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_overlap_report.json"
    with open(output) as f:
        report = json.load(f)
    assert "n_fu_total" in report
    assert "n_overlap_strict" in report or "n_strict_overlap" in report
    assert "disjoint_subset_size" in report


def test_disjoint_csv_exists():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_disjoint_validation.csv"
    assert output.exists()


def test_disjoint_subset_smaller_than_total():
    """Disjoint subset should be smaller than total Fu."""
    full = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_external_validation.csv"
    disj = Path(__file__).resolve().parent.parent / "data" / "paper" / "kd_fu2025_disjoint_validation.csv"
    n_full = len(pd.read_csv(full))
    n_disj = len(pd.read_csv(disj))
    assert n_disj < n_full, f"Disjoint ({n_disj}) not smaller than full ({n_full})"
    assert n_disj > 1000, f"Disjoint too small: {n_disj}"