#!/usr/bin/env python3
"""
review_audit_koc.py
===================
Audit B7: is the reported difference between log Kd and log Koc a finding about
PFAS, or an artefact of the definitional identity Kd = Koc x foc?

For every measurement we compute the definitional Koc (log Kd - log foc) and
compare it with the Koc value reported by the source compilation. If the two
agree, the headline "mean |log Kd - log Koc| = 1.88 log units" is just the
average organic-carbon fraction of the data set and carries no information
about PFAS; if they disagree, the compilation reports two mutually
inconsistent quantities and that is a substantive (if uncomfortable) result.

Three things are checked, and all three end up in the JSON artefact:

1. the input is usable at all - a zero/negative/NaN f_oc, or a column that
   only becomes numeric after a silent coercion, aborts the audit with a
   RuntimeError instead of quietly changing the verdict;
2. the identity is re-tested on the SOURCE compilation's own columns
   (data/paper/Final_data.csv: 'log Koc ([-])' against 'log Kd ([-])' minus
   log10 of that file's own 'foc' column), so the artefact states where the
   circularity comes from and not only what the merged matrix looks like;
3. the verdict (DEFINITIONAL_ARTIFACT / MIXED / GENUINE_MISMATCH) follows from
   the pinned thresholds MATCH_TOL, GAP_TOL and SHARE_TOL.

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/review_audit_koc.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FEATURE_MATRIX, FINAL_DATA  # noqa: E402
from paper_20_number_ledger import provenance_class  # noqa: E402

MATCH_TOL = 0.05          # log units; the compilation rounds to 2-3 decimals
GAP_TOL = 0.05            # log units; |mean difference - mean identity| below this
                          # means the two means are the same to reporting precision
SHARE_TOL = 0.8           # fraction of the non-koc_derived rows that must match the
                          # identity for the verdict to be DEFINITIONAL_ARTIFACT
SOURCE_IDENTITY_TOL = 1e-9   # log units; the source identity must hold to machine
                             # precision, not merely to MATCH_TOL
OUT_CSV = os.path.join(DATA_PAPER, "review_koc_circularity.csv")
OUT_JSON = os.path.join(DATA_PAPER, "review_koc_circularity.json")


def _numeric_or_raise(raw, name, source):
    """Coerce a column to numeric, failing loudly on unusable values.

    `pd.to_numeric(..., errors="coerce")` turns unparseable text into NaN
    without a word, which would silently drop a row from the means and change
    the verdict. Refuse the audit instead.
    """
    coerced = pd.to_numeric(raw, errors="coerce")
    unparsed = int((raw.notna() & coerced.isna()).sum())
    if unparsed:
        raise RuntimeError(
            f"{source}: column {name!r} has {unparsed} row(s) whose value is not "
            f"numeric (the value would be silently coerced to NaN); refusing to "
            f"audit a silently coerced column.")
    missing = int(coerced.isna().sum())
    if missing:
        raise RuntimeError(
            f"{source}: column {name!r} is missing (NaN) in {missing} row(s); "
            f"refusing to audit a column with missing values.")
    return coerced


def build_audit_frame(fm, fd):
    """Assemble the row-aligned audit frame from the merged matrix + source rows.

    `fm` is the merged feature matrix (PFAS_name, log_Kd, log_Koc, Corg_%);
    `fd` is the source compilation (Final_data.csv) after the same column
    normalisation and header-row filtering that `load_compilation()` applies.

    Raises RuntimeError - never a quiet NaN - for every condition that would
    change the verdict: a row misalignment, a column that does not parse, a
    missing value, or a f_oc that is zero, negative or not finite.
    """
    if len(fd) != len(fm):
        raise RuntimeError(f"row mismatch: {len(fd)} vs {len(fm)}")
    if not (fd["PFAS (abreviation)"].astype(str).values == fm["PFAS_name"].values).all():
        raise RuntimeError("Final_data and feature matrix are not row-aligned")

    source = "feature_matrix_kd.csv"
    log_kd = _numeric_or_raise(fm["log_Kd"], "log_Kd", source)
    log_koc = _numeric_or_raise(fm["log_Koc"], "log_Koc", source)
    corg = _numeric_or_raise(fm["Corg_%"], "Corg_%", source)

    foc = corg.to_numpy(dtype=float) / 100.0
    bad_foc = ~np.isfinite(foc) | (foc <= 0)
    n_bad_foc = int(bad_foc.sum())
    if n_bad_foc:
        finite = foc[np.isfinite(foc)]
        min_foc = float(finite.min()) if finite.size else float("nan")
        raise RuntimeError(
            f"{source}: {n_bad_foc} row(s) have a zero, negative or non-finite "
            f"f_oc (f_oc = Corg_% / 100; min f_oc = {min_foc:.6g}); log10(f_oc) is "
            f"undefined for those rows, so the definitional identity cannot be "
            f"evaluated on them.")

    comment = fd["Comments on the derivation of Kd (from literature studies)"]
    out = pd.DataFrame({
        "PFAS_name": fm["PFAS_name"].values,
        "log_Kd": log_kd.to_numpy(dtype=float),
        "log_Koc_reported": log_koc.to_numpy(dtype=float),
        "Corg_pct": corg.to_numpy(dtype=float),
        "provenance": comment.map(provenance_class).values,
    })
    out["foc"] = foc
    out["log_Koc_definitional"] = out["log_Kd"] - np.log10(out["foc"])
    out["delta_reported_vs_definitional"] = (
        out["log_Koc_reported"] - out["log_Koc_definitional"])
    out["definitional_match"] = (
        out["delta_reported_vs_definitional"].abs() < MATCH_TOL)
    return out


def load_compilation():
    """Row-aligned compilation with reported and definitional Koc."""
    fm = pd.read_csv(FEATURE_MATRIX)
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)
    out = build_audit_frame(fm, fd)
    out.attrs["source_identity"] = source_identity_check()
    return out


def _read_final_data():
    """Read the source compilation with the same column normalisation as above."""
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    return fd


def source_identity_check():
    """Test the identity Kd = Koc x foc on the SOURCE compilation's own columns.

    This reads data/paper/Final_data.csv directly - the merged feature matrix
    plays no part in it - so the result is a statement about the source
    workbook rather than about this pipeline's merge step. That is the
    difference between "our merge computed Koc from Kd" and "the compilation
    ships a Koc column that was computed from its own Kd and f_oc".
    """
    fd = _read_final_data()
    koc_raw = fd["log Koc ([-])"]
    kd_raw = fd["log Kd ([-])"]
    foc_raw = fd["foc"]
    koc = pd.to_numeric(koc_raw, errors="coerce")
    kd = pd.to_numeric(kd_raw, errors="coerce")
    foc = pd.to_numeric(foc_raw, errors="coerce")

    # The workbook keeps 622 blank trailing rows; only the filled ones count.
    filled = koc_raw.notna() | kd_raw.notna() | foc_raw.notna()
    unusable = int((filled & (koc.isna() | kd.isna() | foc.isna())).sum())
    if unusable:
        raise RuntimeError(
            f"Final_data.csv: {unusable} row(s) have a missing or non-numeric "
            f"value in 'log Koc ([-])', 'log Kd ([-])' or 'foc'; the identity in the "
            f"source compilation cannot be checked on them.")
    nonpositive = int((filled & (foc <= 0)).sum())
    if nonpositive:
        raise RuntimeError(
            f"Final_data.csv: {nonpositive} row(s) have a zero or negative 'foc'; "
            f"the identity in the source compilation cannot be checked on them.")
    check = filled
    n_checked = int(check.sum())
    if n_checked == 0:
        raise RuntimeError(
            "Final_data.csv: no row has a usable 'log Koc ([-])', 'log Kd ([-])' "
            "and positive 'foc'; the source identity cannot be checked.")

    dev = (koc[check] - (kd[check] - np.log10(foc[check]))).abs()
    max_dev = float(dev.max())

    # Cross-check in linear units on the compilation's own linear columns:
    # Kd = Koc x foc must also hold there, to machine precision.
    rel_residual = None
    if "Kd (L/Kg)" in fd.columns and "Koc (L/Kg OC)" in fd.columns:
        kd_lin = pd.to_numeric(fd["Kd (L/Kg)"], errors="coerce")
        koc_lin = pd.to_numeric(fd["Koc (L/Kg OC)"], errors="coerce")
        usable = check & kd_lin.notna() & koc_lin.notna() & (kd_lin != 0)
        if int(usable.sum()) > 0:
            rel = ((kd_lin[usable] - koc_lin[usable] * foc[usable]).abs()
                   / kd_lin[usable].abs())
            rel_residual = float(rel.max())

    return {
        "identity_holds_in_source_compilation": bool(max_dev < SOURCE_IDENTITY_TOL),
        "source_max_abs_deviation": max_dev,
        "source_n_rows_checked": n_checked,
        "source_max_rel_residual_kd_vs_koc_x_foc": rel_residual,
    }


def verdict(df):
    """Summarise whether the Kd/Koc difference is definitional."""
    d = df["log_Kd"] - df["log_Koc_reported"]
    identity = np.log10(df["foc"]).abs()
    mean_abs = float(d.abs().mean())
    mean_identity = float(identity.mean())
    gap = abs(mean_abs - mean_identity)
    non_koc = df["provenance"] != "koc_derived"
    share_all = float(df["definitional_match"].mean())
    share_non_koc = float(df.loc[non_koc, "definitional_match"].mean())
    if gap < GAP_TOL and share_non_koc > SHARE_TOL:
        v = "DEFINITIONAL_ARTIFACT"
    elif gap < GAP_TOL:
        v = "MIXED"
    else:
        v = "GENUINE_MISMATCH"
    out = {
        "n_rows": int(len(df)),
        "n_pairs": int((df["log_Kd"].notna() & df["log_Koc_reported"].notna()).sum()),
        "n_koc_derived": int((df["provenance"] == "koc_derived").sum()),
        "mean_abs_logkd_minus_logkoc": round(mean_abs, 4),
        "mean_abs_log_foc": round(mean_identity, 4),
        "identity_gap": round(gap, 4),
        "share_reported_equals_definitional": round(share_all, 4),
        "share_reported_equals_definitional_excluding_koc_derived": round(share_non_koc, 4),
        "verdict": v,
    }
    source = df.attrs.get("source_identity") if hasattr(df, "attrs") else None
    if source is None:
        source = source_identity_check()
    out.update(source)
    out["interpretation"] = {
        "DEFINITIONAL_ARTIFACT": "the reported Kd/Koc difference is the identity "
                                "Kd = Koc x foc and carries no information about PFAS; "
                                "section 3.6 must be rewritten or removed",
        "MIXED": "the difference is mostly the identity, but some rows report an "
                 "independently derived Koc",
        "GENUINE_MISMATCH": "the two columns are not the same quantity; the "
                            "difference is a substantive property of the compilation",
    }[v]
    return out


def main():
    df = load_compilation()
    v = verdict(df)
    df.to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(v, fh, indent=2, ensure_ascii=False)
    print("[AUDIT B7] Koc circularity")
    for k, val in v.items():
        if k != "interpretation":
            print(f"   {k}: {val}")
    print(f"   interpretation: {v['interpretation']}")
    print(f"[DONE] {OUT_CSV}")
    print(f"[DONE] {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
