"""Tests for paper_12 head-group analysis."""
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_table_exists():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "head_group_effect_table.csv"
    assert output.exists()


def test_table_has_required_columns():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "head_group_effect_table.csv"
    df = pd.read_csv(output)
    assert "subfamily" in df.columns
    assert "n" in df.columns
    assert "mean_log_kd" in df.columns


def test_anova_exists():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "head_group_anova.csv"
    assert output.exists()


def test_anova_pvalue_significant():
    """At least one MW-bin's ANOVA should have p < 0.05."""
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "head_group_anova.csv"
    df = pd.read_csv(output)
    if "p_value" in df.columns:
        assert (df["p_value"] < 0.05).any(), "No significant ANOVA result"


def test_boxplot_exists():
    output = Path(__file__).resolve().parent.parent / "data" / "paper" / "head_group_boxplot.png"
    assert output.exists()
    assert output.stat().st_size > 1000, "Boxplot file suspiciously small"