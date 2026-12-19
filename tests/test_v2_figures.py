"""Tests that the v2 figures exist and are non-trivial."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

FIG_DIR = ROOT / "data" / "paper"

FIGURES = [
    "fig_v2_variance_components.png",
    "fig_v2_leakage_staircase.png",
    "fig_v2_study_bias.png",
    "fig_v2_feature_arms.png",
    "fig_v2_koc_normalisation.png",
    "fig_v2_priority_map.png",
]


def test_all_figures_exist():
    missing = [f for f in FIGURES if not (FIG_DIR / f).exists()]
    assert not missing, f"missing figures: {missing} - run scripts/gen_v2_figures.py"


def test_figures_are_not_empty():
    for f in FIGURES:
        p = FIG_DIR / f
        assert p.stat().st_size > 20000, f"{f} is suspiciously small ({p.stat().st_size} bytes)"
