"""Tests for the data-integrity, provenance-rule and determinism audits."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from review_audit_integrity import (  # noqa: E402
    data_integrity, determinism_check, provenance_rule_audit, shared_soil_tags,
)

JSON = ROOT / "data" / "paper" / "review_data_integrity.json"


def test_data_integrity_reports_the_empty_rows():
    d = data_integrity()
    assert d["n_rows_with_metadata"] == 1227
    # the exported sheet carries several hundred trailing empty rows
    assert d["n_empty_rows_in_sheet"] >= 600
    assert d["n_rows_compound_soil_duplicates"] >= 0
    assert d["n_unique_composite_soils"] == 448


def test_provenance_rule_audit_reports_alternative_rules():
    p = provenance_rule_audit()
    assert "n_koc_derived_rule_in_use" in p
    assert "n_koc_derived_alternative_rule" in p
    assert p["n_koc_derived_rule_in_use"] >= 67


def test_shared_soil_tags_are_justified():
    s = shared_soil_tags()
    # only a small minority of reused tags are genuinely the same soil
    assert s["n_tags_with_identical_ph_and_corg"] < s["n_tags_reused_across_studies"]
    assert s["share_of_rows_in_those_tags"] < 0.10


def test_determinism_check_is_byte_identical():
    d = determinism_check(["scripts/paper_15_s0_diagnostic.py"])
    assert d["byte_identical"] is True, d


def test_audit_json_is_written_and_consistent():
    assert JSON.exists(), f"Missing {JSON} - run scripts/review_audit_integrity.py"
    j = json.loads(JSON.read_text(encoding="utf-8"))
    for section in ("data_integrity", "provenance_rule_audit", "shared_soil_tags",
                    "determinism"):
        assert section in j, f"missing section {section}"
    assert j["data_integrity"]["n_rows_with_metadata"] == 1227
    assert j["determinism"]["byte_identical"] is True
