"""Tests for the v2 number ledger.

The ledger is the single source of truth for every number quoted in
manuscript_v2. v1 shipped with six internal inconsistencies, so the ledger
is generated from committed artefacts and every entry must point at its source.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

LEDGER_CSV = ROOT / "data" / "paper" / "number_ledger.csv"
LEDGER_MD = ROOT / "manuscript_v2" / "number_ledger.md"

EXPECTED_KEYS = [
    "variance.compound.share",
    "variance.soil.share",
    "variance.study.share",
    "variance.residual.share",
    "variance.study.sd_log_units",
    "variance.study.ci95_low",
    "variance.study.ci95_high",
    "variance.total.sd_log_units",
    "loo.random_split.r2",
    "loo.compound.r2",
    "loo.study.r2",
    "loo.study.simplified_r2",
    "loo.study.realised_lab_effect_variance",
    "loo.study.per_study_bias_sd",
    "loo.study.n_studies_bias_gt_0_3",
    "arms.base.novel_r2",
    "arms.t1.novel_r2",
    "arms.pka.novel_r2",
    "arms.rule.novel_r2",
    "dataset.n_rows",
    "dataset.n_compounds",
    "dataset.n_soils",
    "dataset.n_studies",
    "dataset.n_source_entries",
    "dataset.source_rows_compiled",
    "dataset.source_outliers_removed",
    "koc.mean_abs_log_difference",
    "koc.pfna_r_with_corg",
    "koc.pfna_r_with_logkoc",
    "speciation.audit_agreement",
]


def test_ledger_csv_exists_with_required_keys():
    assert LEDGER_CSV.exists(), f"Missing {LEDGER_CSV} - run scripts/paper_20_number_ledger.py"
    df = pd.read_csv(LEDGER_CSV)
    missing = [k for k in EXPECTED_KEYS if k not in set(df["key"])]
    assert not missing, f"ledger missing keys: {missing}"


def test_every_row_has_a_source():
    df = pd.read_csv(LEDGER_CSV)
    assert df["source_file"].notna().all()
    assert (df["source_file"].str.len() > 0).all()


def test_source_files_exist():
    df = pd.read_csv(LEDGER_CSV)
    for src in df["source_file"].unique():
        if src.startswith("external:"):
            continue          # values quoted from the literature, cited inline
        candidates = [ROOT / "data" / "paper" / src, ROOT / "data" / "source" / src,
                      ROOT / "scripts" / src, ROOT / src]
        assert any(c.exists() for c in candidates), \
            f"ledger points at a missing file: {src}"


def test_ledger_markdown_lists_every_key():
    df = pd.read_csv(LEDGER_CSV)
    md = LEDGER_MD.read_text(encoding="utf-8")
    missing = [k for k in df["key"] if k not in md]
    assert not missing, f"markdown ledger missing keys: {missing}"


def test_known_values_are_correct():
    """Spot-check the headline numbers against the committed artefacts."""
    df = pd.read_csv(LEDGER_CSV).set_index("key")["value"].astype(float)
    assert abs(df["variance.study.share"] - 0.147) < 0.002
    assert abs(df["variance.study.sd_log_units"] - 0.443) < 0.005
    assert abs(df["loo.study.r2"] - 0.6516) < 0.002
    assert abs(df["loo.compound.r2"] - 0.7394) < 0.002
    assert abs(df["loo.study.realised_lab_effect_variance"] - 0.0815) < 0.003
    assert abs(df["koc.mean_abs_log_difference"] - 1.882) < 0.005
