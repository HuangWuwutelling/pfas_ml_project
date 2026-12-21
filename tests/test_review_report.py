"""The review report and its tracking table must agree."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

MD = ROOT / "docs" / "reviews" / "v2-hostile-review-2026-12.md"
CSV = ROOT / "docs" / "reviews" / "v2-hostile-review-2026-12.csv"

from review_report import COLUMNS, FINDINGS, validate  # noqa: E402


def test_report_and_tracker_agree():
    assert MD.exists() and CSV.exists()
    with open(CSV, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "the tracking table is empty"
    text = MD.read_text(encoding="utf-8")
    missing = [r["id"] for r in rows if r["id"] not in text]
    assert not missing, f"findings missing from the report: {missing}"


def test_every_finding_has_a_severity_and_a_class():
    with open(CSV, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        assert r["severity"] in {"fatal", "major", "moderate", "wording"}
        assert r["class"] in {"F1", "F2", "F3"}
        assert r["status"] in {"open", "fixed", "decided", "closed"}


def test_csv_header_matches_the_declared_columns():
    with open(CSV, encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header == COLUMNS


def test_findings_data_is_self_consistent():
    assert not validate(list(dict(zip(COLUMNS, f)) for f in FINDINGS))
    ids = [f[0] for f in FINDINGS]
    assert len(ids) == len(set(ids)), "duplicate finding ids"
