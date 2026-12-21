"""Tests for the B8 feature-count control and the B14 reference-soil sensitivity."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from review_audit_controls import (  # noqa: E402
    control_arms, main_novel_groups, reference_soil_sensitivity, run_feature_count_control,
)

CSV = ROOT / "data" / "paper" / "review_feature_count_control.csv"
SOIL_CSV = ROOT / "data" / "paper" / "review_reference_soil_sensitivity.csv"
S0_SUMMARY = ROOT / "data" / "paper" / "s0_summary.json"


def test_control_arms_have_matched_feature_counts():
    arms = control_arms()
    assert set(arms) == {"baseline", "t1_arm", "random32", "top32_2d"}
    counts = {k: len(v) for k, v in arms.items()}
    # the three 234/266-feature arms must be matched on the *added* block size
    assert counts["t1_arm"] == counts["random32"] == counts["top32_2d"]
    assert counts["baseline"] == counts["t1_arm"] - 32


def test_control_arms_do_not_overlap_in_their_added_blocks():
    arms = control_arms()
    added = {k: set(v) for k, v in arms.items()}
    t1 = set(arms["t1_arm"]) - set(arms["baseline"])
    rnd = set(arms["random32"]) - set(arms["baseline"])
    top = set(arms["top32_2d"]) - set(arms["baseline"])
    assert len(t1) == 32
    assert not (t1 & rnd) and not (t1 & top)


def test_feature_count_control_results_are_written():
    assert CSV.exists(), f"Missing {CSV} - run scripts/review_audit_controls.py"
    df = pd.read_csv(CSV)
    assert set(df["arm"]) == {"baseline", "t1_arm", "random32", "top32_2d"}
    assert df["pooled_r2"].between(0.0, 1.0).all()


def test_reference_soil_sensitivity_is_written():
    assert SOIL_CSV.exists()
    df = pd.read_csv(SOIL_CSV)
    assert len(df) >= 3
    assert df["spearman_rank_corr_vs_median_soil"].between(-1.0, 1.0).all()


# ---------------------------------------------------------------------------
# Additional guards for the audit itself (not part of the original brief)
# ---------------------------------------------------------------------------

def test_main_novel_grouping_is_subfamily_based_with_manuscript_sizes():
    """MAIN = PFCA + PFSA + FTOH -> 23 compounds; NOVEL -> 24 compounds."""
    g = main_novel_groups()
    assert set(g["group"]) == {"MAIN", "NOVEL"}
    by_group = g.groupby("group")["PFAS_name"].nunique().to_dict()
    assert by_group["MAIN"] == 23
    assert by_group["NOVEL"] == 24
    main_subs = set(g.loc[g["group"] == "MAIN", "subfamily"])
    assert main_subs == {"PFCA", "PFSA", "FTOH"}


def test_added_blocks_are_new_columns_disjoint_from_the_t1_block():
    arms = control_arms()
    base = set(arms["baseline"])
    t1 = set(arms["t1_arm"]) - base
    rnd = set(arms["random32"]) - base
    assert len(t1) == 32
    assert all(c.startswith("t1_") for c in t1)
    # the count-matched null control must contribute 32 columns that are not
    # already in the baseline, so the arm really carries 32 extra candidate
    # features (a duplicated column would not be count-matched)
    assert len(rnd) == 32
    assert not (rnd & base)
    assert not (rnd & t1)


def test_control_arms_reproduce_the_s0_diagnostic_numbers():
    """baseline == S0 B2D, t1_arm == S0 B2D+T1 (same folds, same features)."""
    df = pd.read_csv(CSV).set_index("arm")
    s0 = json.loads(S0_SUMMARY.read_text(encoding="utf-8"))
    assert round(df.loc["baseline", "pooled_r2"], 4) == round(s0["metrics"]["B2D"]["pooled_r2"], 4)
    assert round(df.loc["t1_arm", "pooled_r2"], 4) == round(s0["metrics"]["B2D+T1"]["pooled_r2"], 4)
    assert round(df.loc["baseline", "novel_r2"], 4) == round(s0["metrics"]["B2D::NOVEL"]["pooled_r2"], 4)
    assert round(df.loc["t1_arm", "novel_r2"], 4) == round(s0["metrics"]["B2D+T1::NOVEL"]["pooled_r2"], 4)


def test_control_arms_report_distinct_feature_counts():
    df = pd.read_csv(CSV).set_index("arm")
    assert df.loc["baseline", "n_features"] == 234
    assert df.loc["t1_arm", "n_features"] == 266
    assert df.loc["random32", "n_features"] == 266
    assert df.loc["top32_2d", "n_features"] == 266
    # the two controls are matched on the number of candidate features too
    assert df.loc["random32", "n_unique_features"] == 266
