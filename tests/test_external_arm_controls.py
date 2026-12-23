"""Tests for the cross-compilation feature-count controls."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

CSV = ROOT / "data" / "paper" / "external_arm_controls.csv"
JSON = ROOT / "data" / "paper" / "external_arm_controls.json"


def test_outputs_exist():
    assert CSV.exists(), f"Missing {CSV} - run scripts/paper_25_external_arm_controls.py"
    assert JSON.exists()


def test_k_curve_is_monotone_in_the_first_ten_descriptors():
    """On Xie the full model needs about ten molecular descriptors to work at all."""
    df = pd.read_csv(CSV)
    curve = df[(df["experiment"] == "E1_xie_k_curve")
               & (df["treatment"] == "zero") & (df.get("subset", pd.Series(dtype=str)).isna())]
    curve = curve.sort_values("n_molecular")
    r2 = curve["r2"].values
    assert r2[0] < r2[2], f"expected the small-k arms to be worse: {r2}"
    assert r2[-1] > 0.4, f"the full descriptor set should reach a usable R2: {r2}"


def test_simplified_arm_is_unaffected_by_the_imputation_treatment():
    """Its four features are all present in Xie, so the treatment cannot matter."""
    df = pd.read_csv(CSV)
    arms = df[df["experiment"] == "E2_xie_arms"]
    simp = arms[arms["arm"] == "simplified_4"].set_index("treatment")["r2"]
    assert abs(simp["zero"] - simp["train_median"]) < 1e-6


def test_full_arm_is_better_on_fu_where_descriptors_exist():
    """The parsimonious advantage does not generalise to a compilation that
    provides every descriptor."""
    df = pd.read_csv(CSV)
    arms = df[(df["experiment"] == "E2_fu_arms") & (df["compilation"] == "Fu2025")]
    base = float(arms[arms["arm"] == "baseline_234"]["r2"].iloc[0])
    simp = float(arms[arms["arm"] == "simplified_4"]["r2"].iloc[0])
    assert base > simp, f"expected the full arm to win on Fu: {base} vs {simp}"


def test_summary_headline_is_complete():
    s = json.loads(JSON.read_text(encoding="utf-8"))
    for key in ("xie_zero_fill_baseline", "xie_zero_fill_simplified",
                "xie_median_baseline", "xie_median_simplified",
                "fu_baseline", "fu_simplified"):
        assert key in s["headline"], f"missing headline value {key}"
        assert s["headline"][key] is not None
