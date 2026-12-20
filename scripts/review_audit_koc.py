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
OUT_CSV = os.path.join(DATA_PAPER, "review_koc_circularity.csv")
OUT_JSON = os.path.join(DATA_PAPER, "review_koc_circularity.json")


def load_compilation():
    """Row-aligned compilation with reported and definitional Koc."""
    fm = pd.read_csv(FEATURE_MATRIX)
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)
    if len(fd) != len(fm):
        raise RuntimeError(f"row mismatch: {len(fd)} vs {len(fm)}")
    if not (fd["PFAS (abreviation)"].astype(str).values == fm["PFAS_name"].values).all():
        raise RuntimeError("Final_data and feature matrix are not row-aligned")

    comment = fd["Comments on the derivation of Kd (from literature studies)"]
    out = pd.DataFrame({
        "PFAS_name": fm["PFAS_name"].values,
        "log_Kd": pd.to_numeric(fm["log_Kd"], errors="coerce").values,
        "log_Koc_reported": pd.to_numeric(fm["log_Koc"], errors="coerce").values,
        "Corg_pct": pd.to_numeric(fm["Corg_%"], errors="coerce").values,
        "provenance": comment.map(provenance_class).values,
    })
    out["foc"] = out["Corg_pct"] / 100.0
    out["log_Koc_definitional"] = out["log_Kd"] - np.log10(out["foc"])
    out["delta_reported_vs_definitional"] = (
        out["log_Koc_reported"] - out["log_Koc_definitional"])
    out["definitional_match"] = (
        out["delta_reported_vs_definitional"].abs() < MATCH_TOL)
    return out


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
    if gap < 0.05 and share_non_koc > 0.8:
        v = "DEFINITIONAL_ARTIFACT"
    elif gap < 0.05:
        v = "MIXED"
    else:
        v = "GENUINE_MISMATCH"
    return {
        "n_rows": int(len(df)),
        "n_koc_derived": int((df["provenance"] == "koc_derived").sum()),
        "mean_abs_logkd_minus_logkoc": round(mean_abs, 4),
        "mean_abs_log_foc": round(mean_identity, 4),
        "identity_gap": round(gap, 4),
        "share_reported_equals_definitional": round(share_all, 4),
        "share_reported_equals_definitional_excluding_koc_derived": round(share_non_koc, 4),
        "verdict": v,
        "interpretation": {
            "DEFINITIONAL_ARTIFACT": "the reported Kd/Koc difference is the identity "
                                    "Kd = Koc x foc and carries no information about PFAS; "
                                    "section 3.6 must be rewritten or removed",
            "MIXED": "the difference is mostly the identity, but some rows report an "
                     "independently derived Koc",
            "GENUINE_MISMATCH": "the two columns are not the same quantity; the "
                                "difference is a substantive property of the compilation",
        }[v],
    }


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
