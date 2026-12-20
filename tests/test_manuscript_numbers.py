"""The manuscript must not contain numbers that are absent from the ledger."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_manuscript_numbers_are_in_the_ledger():
    res = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts" / "check_manuscript_numbers.py")],
        capture_output=True, text=True)
    assert res.returncode == 0, (
        "manuscript contains numbers missing from the ledger:\n"
        + res.stdout + res.stderr)
