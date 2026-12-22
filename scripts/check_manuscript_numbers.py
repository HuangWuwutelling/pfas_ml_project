#!/usr/bin/env python3
"""
check_manuscript_numbers.py
============================
Every decimal that appears in the manuscript must be present in the generated
number ledger. This is the guard against the class of error that produced six
internal inconsistencies in v1.

Fractions quoted as percentages are accepted in both forms (0.7234 and 72.3).

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/check_manuscript_numbers.py
"""
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, PROJECT_ROOT  # noqa: E402

LEDGER_CSV = os.path.join(DATA_PAPER, "number_ledger.csv")
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "manuscript_v2")

# Structural constants that are not claims and therefore not in the ledger:
# section numbers, count words, thresholds of the statistical tests, and the
# pH window of the experimental soils.
ALLOWED = {
    "0.0", "0.05", "0.1", "0.2", "0.25", "0.3", "0.4", "0.5", "0.6", "0.7",
    "0.75", "0.8", "0.9", "0.95", "0.975", "0.99",
    "1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0", "4.5", "5.0", "5.5",
    "6.0", "6.5", "7.0", "7.5", "8.0", "8.5", "9.0", "9.5", "10.0",
    "0.001", "0.01", "0.0011", "0.05", "0.0001", "1e-4",
    "2024.09", "2026.03",
}


def ledger_values():
    """All acceptable string forms of every ledger value."""
    df = pd.read_csv(LEDGER_CSV)
    out = set()
    for v in df["value"]:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        forms = {f"{f:g}", f"{f:.1f}", f"{f:.2f}", f"{f:.3f}", f"{f:.4f}"}
        # accept both roundings of a value that sits on a rounding boundary
        for p in (1, 2, 3, 4):
            forms.add(f"{f + 1e-9:.{p}f}")
            forms.add(f"{f - 1e-9:.{p}f}")
        if abs(f) <= 1.5:            # a fraction may be quoted as a percentage
            forms |= {f"{f * 100:.1f}", f"{f * 100:.2f}", f"{f * 100:.0f}"}
        for s in forms:
            out.add(s)
            if s.startswith("0."):
                out.add(s[1:])
        # a negative value may be written with a typographic minus sign
        if f < 0:
            pos = forms.pop()
            out.add(f"{abs(f):g}")
            out.add(f"{abs(f):.2f}")
            out.add(f"{abs(f):.3f}")
            out.add(f"{abs(f):.4f}")
    return out


SECTION_NUMBER = re.compile(r"^#+\s*\d+(\.\d+)*\s", re.MULTILINE)
SECTION_REF = re.compile(r"§\s*\d+(\.\d+)*")
VERSION = re.compile(r"\d+\.\d+\.\d+")
URL = re.compile(r"https?://\S+")


def main():
    known = ledger_values()
    problems = []
    if not os.path.isdir(MANUSCRIPT_DIR):
        print(f"[FAIL] {MANUSCRIPT_DIR} does not exist")
        return 1
    # the ledger itself and the working README are not manuscript prose
    files = sorted(f for f in os.listdir(MANUSCRIPT_DIR)
                   if f.endswith(".md")
                   and f not in ("number_ledger.md", "README.md"))
    for name in files:
        text = open(os.path.join(MANUSCRIPT_DIR, name), encoding="utf-8").read()
        text = SECTION_NUMBER.sub("# ", text)      # drop section numbers
        text = SECTION_REF.sub("SECTION", text)    # drop in-text section references
        text = VERSION.sub("VERSION", text)        # drop software versions
        text = URL.sub("URL", text)                # drop DOIs and links
        for tok in re.findall(r"(?<![\w.])(\d+\.\d+)(?![\w])", text):
            if tok in ALLOWED or tok in known:
                continue
            problems.append((name, tok))
    if problems:
        print("[FAIL] numbers not found in the ledger:")
        for name, tok in problems:
            print(f"   {name}: {tok}")
        print("\nAdd the value to scripts/paper_20_number_ledger.py (with its source),")
        print("or - if it is a structural constant - to the ALLOWED set.")
        return 1
    print(f"[OK] all decimal numbers in {len(files)} manuscript files are in the ledger")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
