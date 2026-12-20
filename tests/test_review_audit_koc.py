"""Tests for the B7 Koc-circularity audit."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from review_audit_koc import load_compilation, verdict  # noqa: E402

CSV = ROOT / "data" / "paper" / "review_koc_circularity.csv"
JSON = ROOT / "data" / "paper" / "review_koc_circularity.json"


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
    import json
    j = json.loads(JSON.read_text(encoding="utf-8"))
    assert j["verdict"] == verdict(load_compilation())["verdict"]
