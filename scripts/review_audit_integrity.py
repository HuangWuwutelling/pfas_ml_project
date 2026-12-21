#!/usr/bin/env python3
"""
review_audit_integrity.py
=========================
Audits B15 (data integrity of the compilation), B16 (does the provenance
classification rule miss or misclassify rows?) and B17 (is the pipeline
byte-for-byte deterministic?).

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/review_audit_integrity.py
"""
import hashlib
import json
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FINAL_DATA, PROJECT_ROOT  # noqa: E402
from paper_20_number_ledger import provenance_class  # noqa: E402

OUT = os.path.join(DATA_PAPER, "review_data_integrity.json")

# artefacts whose content must be reproduced byte for byte on a re-run
WATCHED = ["s0_summary.json", "s0_per_compound.csv", "s0_predictions_B2D.csv",
           "s0_predictions_B2D_T1.csv", "s0_predictions_B2D_pKa.csv",
           "s0_shap_B2D.csv"]


def _final_data():
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    return fd


def data_integrity():
    """Empty rows, duplicate measurements and the soil-count justification."""
    fd = _final_data()
    with open(FINAL_DATA, encoding="utf-8") as fh:
        n_lines = sum(1 for _ in fh)
    meta = fd[fd["First author (name)"].notna()].copy()
    key = ["PFAS (abreviation)", "Sample name (tag)", "pH (measured)", "log Kd ([-])"]
    dups = int(meta.duplicated(subset=key).sum())
    composite = (meta["First author (name)"].astype(str) + "|"
                 + meta["Sample name (tag)"].astype(str)).nunique()
    return {
        "n_rows_with_metadata": int(len(meta)),
        "n_empty_rows_in_sheet": int(n_lines - 1 - len(meta)),
        "n_unique_sample_tags": int(meta["Sample name (tag)"].nunique()),
        "n_unique_composite_soils": int(composite),
        "n_rows_compound_soil_duplicates": dups,
        "note": ("the manuscript reports 448 soil samples (composite key); the "
                 "compilation's own narrative quotes a different number, so the "
                 "figure used in the manuscript must match the composite count"),
    }


def provenance_rule_audit():
    """How sensitive is the Koc-derived count to the classification rule?"""
    fd = _final_data()
    meta = fd[fd["First author (name)"].notna()]
    comment = meta["Comments on the derivation of Kd (from literature studies)"]
    lower = comment.astype(str).str.lower()
    in_use = comment.map(provenance_class) == "koc_derived"
    # deliberately broader rule: any comment that mentions koc at all
    broad = lower.str.contains("koc")
    borderline = meta.loc[(~in_use) & broad,
                          ["PFAS (abreviation)",
                           "Comments on the derivation of Kd (from literature studies)"]]
    return {
        "n_koc_derived_rule_in_use": int(in_use.sum()),
        "n_koc_derived_alternative_rule": int(broad.sum()),
        "n_rows_mentioning_koc_but_not_classed_as_derived": int(len(borderline)),
        "examples": borderline.head(10).to_dict("records"),
    }


def shared_soil_tags():
    """Are sample tags reused across studies, and are they the same soil?"""
    fd = _final_data()
    meta = fd[fd["First author (name)"].notna()].copy()
    meta["study"] = (meta["First author (name)"].astype(str) + "|"
                     + meta["publication (year)"].astype(str))
    per_tag = meta.groupby("Sample name (tag)")["study"].nunique()
    shared = per_tag[per_tag > 1].index
    sub = meta[meta["Sample name (tag)"].isin(shared)]
    chk = sub.groupby("Sample name (tag)").agg(
        n_ph=("pH (measured)", "nunique"),
        n_corg=("Corg (%)", "nunique"),
        n_rows=("log Kd ([-])", "size"))
    identical = chk[(chk.n_ph == 1) & (chk.n_corg == 1)]
    return {
        "n_tags_reused_across_studies": int(len(shared)),
        "n_tags_with_identical_ph_and_corg": int(len(identical)),
        "n_rows_in_those_tags": int(identical.n_rows.sum()),
        "share_of_rows_in_those_tags": round(float(identical.n_rows.sum()) / len(meta), 4),
        "note": ("tags with identical pH and organic carbon are the same soil and "
                 "should share a composite key; the rest are different soils that "
                 "reuse a label, so the composite key is correct"),
    }


def determinism_check(scripts):
    """Re-run the given scripts and compare their outputs byte for byte."""
    before = {}
    for name in WATCHED:
        p = os.path.join(DATA_PAPER, name)
        if os.path.exists(p):
            before[name] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    for script in scripts:
        subprocess.run([sys.executable, "-I", "-u", script], cwd=PROJECT_ROOT,
                       check=True, capture_output=True)
    after = {}
    for name in WATCHED:
        p = os.path.join(DATA_PAPER, name)
        if os.path.exists(p):
            after[name] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    differing = [k for k in before if before[k] != after.get(k)]
    return {"scripts": scripts, "byte_identical": not differing,
            "differing_outputs": differing, "checked": sorted(before)}


def main():
    out = {
        "data_integrity": data_integrity(),
        "provenance_rule_audit": provenance_rule_audit(),
        "shared_soil_tags": shared_soil_tags(),
        "determinism": determinism_check(["scripts/paper_15_s0_diagnostic.py"]),
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[DONE] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
