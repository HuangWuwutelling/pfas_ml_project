#!/usr/bin/env python3
"""
paper_23_provenance_sensitivity.py
==================================
Stage S2c of the v2 paper: how sensitive are the conclusions to the *provenance*
of the training targets?

83 of the 1,227 training rows (6.8%) carry a Kd that the source compilers
derived from a reported or calculated Koc. Because Corg is one of our
predictors, a Kd that was itself computed as Koc x foc could in principle make
the Corg weight look better than it is. This script removes that objection by
re-running the leave-one-compound-out protocol on three scenarios:

    all                     1,227 rows
    exclude_koc_derived     1,144 rows  (the 83 Koc-derived rows removed)
    directly_reported_only    951 rows  (only Kds reported as measured)

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/paper_23_provenance_sensitivity.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FEATURE_MATRIX, FINAL_DATA, NON_FEATURE  # noqa: E402
from paper_15_s0_diagnostic import loo_compound, pooled_r2  # noqa: E402
from paper_20_number_ledger import provenance_class  # noqa: E402

OUT = os.path.join(DATA_PAPER, "provenance_sensitivity.csv")


def main():
    fm = pd.read_csv(FEATURE_MATRIX)
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)
    if len(fd) != len(fm):
        raise RuntimeError(f"row mismatch: Final_data {len(fd)} vs feature matrix {len(fm)}")
    if not (fd["PFAS (abreviation)"].astype(str).values == fm["PFAS_name"].values).all():
        raise RuntimeError("Final_data and feature matrix are not row-aligned")

    col = "Comments on the derivation of Kd (from literature studies)"
    labels = fd[col].map(provenance_class).to_numpy()
    fm = fm.copy()
    fm["_provenance"] = labels

    print("[INFO] provenance of the 1,227 training targets:")
    for cls, n in pd.Series(labels).value_counts().items():
        print(f"         {cls:18s} {n:5d}")

    model_cols = [c for c in fm.columns
                  if c not in NON_FEATURE and c != "_provenance"
                  and pd.api.types.is_numeric_dtype(fm[c])]

    scenarios = {
        "all": np.ones(len(fm), dtype=bool),
        "exclude_koc_derived": labels != "koc_derived",
        "directly_reported_only": labels == "directly_reported",
    }

    rows = []
    for name, mask in scenarios.items():
        sub = fm.loc[mask].reset_index(drop=True)
        y, pred = loo_compound(sub, model_cols)
        resid = y - pred
        rows.append({
            "scenario": name,
            "n_rows": int(len(sub)),
            "n_compounds": int(sub["PFAS_name"].nunique()),
            "pooled_r2": round(pooled_r2(y, pred), 4),
            "rmse": round(float(np.sqrt(np.mean(resid ** 2))), 4),
            "mean_abs_resid": round(float(np.mean(np.abs(resid))), 4),
        })
        print(f"[INFO] {name:22s} n={len(sub):5d} compounds={sub['PFAS_name'].nunique():3d} "
              f"R2={rows[-1]['pooled_r2']:.4f} RMSE={rows[-1]['rmse']:.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    base = out.loc[out["scenario"] == "all", "pooled_r2"].iloc[0]
    for _, r in out.iterrows():
        print(f"[INFO] {r['scenario']:22s} delta R2 vs all = {r['pooled_r2'] - base:+.4f}")
    print(f"[DONE] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
