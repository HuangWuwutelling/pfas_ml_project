"""Tests for the B7 Koc-circularity audit."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import review_audit_koc as M  # noqa: E402
from review_audit_koc import load_compilation, verdict  # noqa: E402

CSV = ROOT / "data" / "paper" / "review_koc_circularity.csv"
JSON = ROOT / "data" / "paper" / "review_koc_circularity.json"

# Scratch files for the guard tests. The directory is gitignored
# (.gitignore: `_test_run_*/`), so the tree stays clean.
SCRATCH = ROOT / "_test_run_tmp" / "koc_audit_guard"


def _frame(log_kd, log_koc_reported, foc, provenance="directly_reported"):
    """Minimal frame with the columns `verdict()` needs.

    The definitional columns are built exactly the way the script builds them,
    so the frame is a faithful input for the verdict logic.
    """
    df = pd.DataFrame({
        "log_Kd": list(log_kd),
        "log_Koc_reported": list(log_koc_reported),
        "foc": list(foc),
        "provenance": provenance,
    })
    df["log_Koc_definitional"] = df["log_Kd"] - np.log10(df["foc"])
    df["delta_reported_vs_definitional"] = (
        df["log_Koc_reported"] - df["log_Koc_definitional"])
    df["definitional_match"] = df["delta_reported_vs_definitional"].abs() < M.MATCH_TOL
    return df


def _write_guard_inputs(log_kd, corg, tag):
    """Write a synthetic merged matrix + source compilation into the scratch dir."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    fm = pd.DataFrame({
        "PFAS_name": ["PFOS", "PFOA", "PFNA"],
        "log_Kd": list(log_kd),
        "log_Koc": [2.0, 3.0, 4.0],
        "Corg_%": list(corg),
    })
    fd = pd.DataFrame({
        "First author (name)": ["A", "B", "C"],
        "PFAS (abreviation)": ["PFOS", "PFOA", "PFNA"],
        "Comments on the derivation of Kd (from literature studies)": [
            "Reported Kd at Cw = 0.5 ppb"] * 3,
    })
    fm_path = SCRATCH / f"feature_matrix_kd_{tag}.csv"
    fd_path = SCRATCH / f"Final_data_{tag}.csv"
    fm.to_csv(fm_path, index=False)
    fd.to_csv(fd_path, index=False)
    return fm_path, fd_path


def test_compilation_loads_with_expected_columns():
    df = load_compilation()
    for col in ("PFAS_name", "log_Kd", "log_Koc_reported", "foc", "provenance",
                "log_Koc_definitional", "definitional_match"):
        assert col in df.columns, f"missing column {col}"
    assert len(df) == 1227, f"expected 1,227 rows, got {len(df)}"


def test_definitional_koc_is_the_identity():
    df = load_compilation()
    expected = df["log_Kd"] - np.log10(df["foc"])
    assert np.allclose(df["log_Koc_definitional"], expected)


def test_verdict_reports_the_identity_gap():
    df = load_compilation()
    v = verdict(df)
    assert "mean_abs_logkd_minus_logkoc" in v
    assert "mean_abs_log_foc" in v
    assert v["verdict"] in {"DEFINITIONAL_ARTIFACT", "GENUINE_MISMATCH", "MIXED"}
    assert 0.0 <= v["share_reported_equals_definitional"] <= 1.0


def test_audit_outputs_exist_and_agree():
    assert CSV.exists(), f"Missing {CSV} - run scripts/review_audit_koc.py"
    assert JSON.exists()
    df = pd.read_csv(CSV)
    assert len(df) == 1227
    j = json.loads(JSON.read_text(encoding="utf-8"))
    v = verdict(load_compilation())
    for key in ("n_rows", "n_pairs", "n_koc_derived",
                "mean_abs_logkd_minus_logkoc", "mean_abs_log_foc", "identity_gap",
                "share_reported_equals_definitional",
                "share_reported_equals_definitional_excluding_koc_derived",
                "verdict", "identity_holds_in_source_compilation",
                "source_max_abs_deviation", "source_n_rows_checked"):
        assert j[key] == v[key], f"committed JSON {key!r} = {j[key]!r} != recomputed {v[key]!r}"
    assert j["n_pairs"] == j["n_rows"], "no row may be dropped from the means"


def test_thresholds_are_pinned():
    """The decision constants are part of the audit's contract - pin them.

    They are read from the module (not hard-coded into the verdict logic), so
    changing a constant in `scripts/review_audit_koc.py` breaks this test.
    """
    assert M.MATCH_TOL == 0.05, f"MATCH_TOL changed to {M.MATCH_TOL}"
    assert M.GAP_TOL == 0.05, f"gap threshold changed to {M.GAP_TOL}"
    assert M.SHARE_TOL == 0.8, f"share threshold changed to {M.SHARE_TOL}"
    assert M.SOURCE_IDENTITY_TOL == 1e-9


def test_verdict_branches_are_reachable_and_distinguishable():
    """Drive `verdict()` into each of its three branches.

    All three frames use the same soils (f_oc = 0.1, so |log f_oc| = 1) and the
    same log Kd (0); they differ only in the reported Koc:
      * reported == the definitional Koc (1.0)          -> DEFINITIONAL_ARTIFACT
      * reported offset on 3 of 10 rows (same magnitude) -> MIXED
      * reported offset by a constant (+1 log unit)      -> GENUINE_MISMATCH
    """
    n = 10
    matching = _frame([0.0] * n, [1.0] * n, [0.1] * n)
    mixed = _frame([0.0] * n, [1.0] * 7 + [-1.0] * 3, [0.1] * n)
    boundary = _frame([0.0] * n, [1.0] * 8 + [-1.0] * 2, [0.1] * n)
    shifted = _frame([0.0] * n, [2.0] * n, [0.1] * n)

    v_match = verdict(matching)
    assert v_match["verdict"] == "DEFINITIONAL_ARTIFACT"
    assert v_match["identity_gap"] < M.GAP_TOL
    assert v_match["share_reported_equals_definitional_excluding_koc_derived"] > M.SHARE_TOL

    v_mixed = verdict(mixed)
    assert v_mixed["verdict"] == "MIXED"
    assert v_mixed["identity_gap"] < M.GAP_TOL
    assert v_mixed["share_reported_equals_definitional_excluding_koc_derived"] <= M.SHARE_TOL

    # share exactly 0.8: the share test is strict ("> 0.8"), so this is MIXED
    v_boundary = verdict(boundary)
    assert v_boundary["share_reported_equals_definitional_excluding_koc_derived"] == 0.8
    assert v_boundary["verdict"] == "MIXED"

    v_shift = verdict(shifted)
    assert v_shift["verdict"] == "GENUINE_MISMATCH"
    assert v_shift["identity_gap"] >= M.GAP_TOL

    verdicts = {v_match["verdict"], v_mixed["verdict"], v_shift["verdict"]}
    assert len(verdicts) == 3, f"the three branches are not distinguishable: {verdicts}"


def test_a_zero_foc_is_rejected(monkeypatch):
    """A zero f_oc must abort the audit, not silently change the verdict."""
    fm_path, fd_path = _write_guard_inputs([1.0, 2.0, 3.0], [0.5, 0.0, 1.2], "zero_foc")
    monkeypatch.setattr(M, "FEATURE_MATRIX", str(fm_path))
    monkeypatch.setattr(M, "FINAL_DATA", str(fd_path))
    with pytest.raises(RuntimeError, match="f_oc"):
        M.load_compilation()


def test_a_nan_foc_is_rejected(monkeypatch):
    fm_path, fd_path = _write_guard_inputs([1.0, 2.0, 3.0], [0.5, np.nan, 1.2], "nan_foc")
    monkeypatch.setattr(M, "FEATURE_MATRIX", str(fm_path))
    monkeypatch.setattr(M, "FINAL_DATA", str(fd_path))
    with pytest.raises(RuntimeError, match="missing"):
        M.load_compilation()


def test_an_unparseable_value_is_rejected(monkeypatch):
    fm_path, fd_path = _write_guard_inputs(
        [1.0, "not_a_number", 3.0], [0.5, 1.0, 1.2], "unparseable")
    monkeypatch.setattr(M, "FEATURE_MATRIX", str(fm_path))
    monkeypatch.setattr(M, "FINAL_DATA", str(fd_path))
    with pytest.raises(RuntimeError, match="not numeric"):
        M.load_compilation()


def test_a_missing_log_koc_is_rejected(monkeypatch):
    fm_path, fd_path = _write_guard_inputs([1.0, 2.0, 3.0], [0.5, 1.0, 1.2], "nan_logkoc")
    fm = pd.read_csv(fm_path)
    fm.loc[1, "log_Koc"] = np.nan
    fm.to_csv(fm_path, index=False)
    monkeypatch.setattr(M, "FEATURE_MATRIX", str(fm_path))
    monkeypatch.setattr(M, "FINAL_DATA", str(fd_path))
    with pytest.raises(RuntimeError, match="missing"):
        M.load_compilation()


def test_row_misalignment_is_rejected():
    """The alignment guards must fire on a permuted or truncated source frame."""
    fm_path, fd_path = _write_guard_inputs([1.0, 2.0, 3.0], [0.5, 1.0, 1.2], "align")
    fm = pd.read_csv(fm_path)
    fd = pd.read_csv(fd_path)
    permuted = fd.copy()
    permuted.loc[1, "PFAS (abreviation)"] = "WRONG"
    with pytest.raises(RuntimeError, match="row-aligned"):
        M.build_audit_frame(fm, permuted)
    with pytest.raises(RuntimeError, match="row mismatch"):
        M.build_audit_frame(fm, fd.iloc[:2])


def test_source_identity_is_recorded_in_the_artefact():
    """The circularity must be shown in the SOURCE compilation, not only in prose."""
    j = json.loads(JSON.read_text(encoding="utf-8"))
    assert j["identity_holds_in_source_compilation"] is True
    assert j["source_max_abs_deviation"] < 1e-9
    assert j["source_n_rows_checked"] == 1227
    assert j["source_max_rel_residual_kd_vs_koc_x_foc"] < 1e-9


def test_source_identity_holds_in_the_source_columns():
    """Recompute the source identity from Final_data.csv's own columns."""
    fd = M._read_final_data()
    fd = fd[fd["First author (name)"].notna()]
    koc = pd.to_numeric(fd["log Koc ([-])"], errors="coerce").to_numpy(dtype=float)
    kd = pd.to_numeric(fd["log Kd ([-])"], errors="coerce").to_numpy(dtype=float)
    foc = pd.to_numeric(fd["foc"], errors="coerce").to_numpy(dtype=float)
    deviation = np.abs(koc - (kd - np.log10(foc)))
    assert deviation.max() < 1e-9
    assert M.source_identity_check()["identity_holds_in_source_compilation"] is True
