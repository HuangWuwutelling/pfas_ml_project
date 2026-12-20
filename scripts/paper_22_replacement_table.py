#!/usr/bin/env python3
"""
paper_22_replacement_table.py
=============================
Deliverable S-A: the soil-sorption comparison table for the 47 characterised
PFAS, with an explicit reliability tier and evidence level for every row, so
that replacement chemistries (GenX, ADONA, 6:2/8:2 FTS, PFECA ...) can be
compared against PFOA/PFOS on an honest basis.

Predictions are the **leave-one-compound-out** predictions, i.e. what the model
would have produced for each compound had it never been measured. This is the
quantity a reader needs, and it keeps the table comparable with the priority
list for the 10,971 uncharacterised compounds.

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/paper_22_replacement_table.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, conformal_q  # noqa: E402
from _speciation_rules import speciation_class  # noqa: E402

FM = os.path.join(DATA_PAPER, "feature_matrix_kd.csv")
FINAL = os.path.join(DATA_PAPER, "Final_data.csv")
LOO_PRED = os.path.join(DATA_PAPER, "s0_predictions_B2D.csv")
STUDY_BIAS = os.path.join(DATA_PAPER, "loo_study_per_study_bias.csv")
XIE = os.path.join(DATA_PAPER, "kd_external_validation_xie2024.csv")
FU = os.path.join(DATA_PAPER, "kd_fu2025_external_validation.csv")
OUT = os.path.join(DATA_PAPER, "replacement_chemistry_table.csv")

ALPHA = 0.10
LABEL_BY_SUBFAMILY = {
    "PFECA": "replacement ether acid", "FTS": "replacement telomer sulfonate",
    "PFSA": "legacy sulfonate", "PFCA": "legacy carboxylate",
    "FTOH": "legacy alcohol", "FOSA": "legacy sulfonamide",
    "FOSAA": "legacy sulfonamidoacetate", "PFAES": "chlorinated ether sulfonate",
    "PFPA": "phosphonic/phosphinic acid", "Zwitterionic": "zwitterionic",
    "Cationic": "cationic", "acid": "short-chain acid",
}
REPLACEMENT_CHEMISTRY = {"GenX", "ADONA", "4:2 FTS", "6:2 FTS", "8:2 FTS",
                         "PFEtCHxS", "8:2 Cl-PFAES"}


def cross_compilation_names():
    """PFAS names that appear in the Xie 2024 or Fu 2025 compilations."""
    names = set()
    if os.path.exists(XIE):
        x = pd.read_csv(XIE)
        col = "PFAS" if "PFAS" in x.columns else x.columns[0]
        names |= set(x[col].astype(str))
    if os.path.exists(FU):
        f = pd.read_csv(FU)
        for col in ("our_name", "PFAS types"):
            if col in f.columns:
                names |= set(f[col].astype(str))
                break
    return names


def main():
    fm = pd.read_csv(FM)
    fd = pd.read_csv(FINAL)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)
    loo = pd.read_csv(LOO_PRED)

    # ---- per-compound aggregates --------------------------------------------
    agg = (fm.groupby("PFAS_name")
             .agg(n_measurements=("log_Kd", "size"),
                  MW=("MolWt", "first"),
                  log_Kd_observed_mean=("log_Kd", "mean"),
                  log_Kd_observed_sd=("log_Kd", "std"))
             .reset_index())

    sub = (fd[["PFAS (abreviation)", "PFAS (Subfamily)", "pKa1 ([-])"]]
           .drop_duplicates("PFAS (abreviation)")
           .rename(columns={"PFAS (abreviation)": "PFAS_name",
                            "PFAS (Subfamily)": "subfamily",
                            "pKa1 ([-])": "pka1"}))
    sub["pka1"] = pd.to_numeric(sub["pka1"], errors="coerce")
    sub["speciation_class"] = [speciation_class([p]) for p in sub["pka1"]]

    # ---- leave-one-compound-out predictions and per-compound accuracy ------
    q = conformal_q((loo["log_Kd"] - loo["pred_B2D"]).values, ALPHA)
    rows = []
    for name, grp in loo.groupby("PFAS_name"):
        yy = grp["log_Kd"].values
        pp = grp["pred_B2D"].values
        ss_res = float(((yy - pp) ** 2).sum())
        ss_tot = float(((yy - yy.mean()) ** 2).sum())
        r2 = (1 - ss_res / ss_tot) if (len(yy) >= 3 and ss_tot > 0) else np.nan
        rows.append({
            "PFAS_name": name,
            "predicted_log_Kd": float(np.mean(pp)),
            "pred_lo_90": float(np.mean(pp) - q),
            "pred_hi_90": float(np.mean(pp) + q),
            "loo_compound_r2": r2,
            "loo_compound_rmse": float(np.sqrt(np.mean((yy - pp) ** 2))),
            "loo_compound_n": int(len(yy)),
        })
    out = pd.DataFrame(rows).merge(agg, on="PFAS_name", how="left")
    out = out.merge(sub, on="PFAS_name", how="left")

    # ---- laboratory bias of the studies that measured each compound ---------
    bias = pd.read_csv(STUDY_BIAS)
    bias_map = dict(zip(bias["study"].astype(str), bias["mean_residual"]))
    fd2 = fd.assign(compound=fd["PFAS (abreviation)"].astype(str),
                    study=fd["First author (name)"].astype(str) + "|"
                    + fd["publication (year)"].astype(str))
    studies_per_compound = fd2.groupby("compound")["study"].apply(list).to_dict()

    def mean_abs_bias(name):
        vals = [bias_map.get(s) for s in studies_per_compound.get(name, [])
                if s in bias_map]
        return float(np.mean(np.abs(vals))) if vals else np.nan

    out["loo_study_bias_log_units"] = out["PFAS_name"].map(mean_abs_bias)
    out["n_studies"] = out["PFAS_name"].map(
        lambda n: len(studies_per_compound.get(n, [])))

    # ---- reliability tier and evidence level --------------------------------
    out["reliability_tier"] = np.where(
        (out["loo_compound_r2"] > 0.5) & (out["n_measurements"] >= 10), "A",
        np.where(out["loo_compound_r2"] > 0, "B", "C"))

    cross = cross_compilation_names()

    def evidence(name, n):
        if n >= 10:
            return "measured in this compilation"
        if name in cross:
            return "cross-compilation benchmarked"
        return "model extrapolation"

    out["evidence_level"] = [evidence(n_, c_) for n_, c_ in
                             zip(out["PFAS_name"], out["n_measurements"])]
    out["compound_role"] = np.where(out["PFAS_name"].isin(REPLACEMENT_CHEMISTRY),
                                    "replacement / emerging chemistry", "legacy chemistry")

    notes = []
    for _, r in out.iterrows():
        parts = []
        if r["speciation_class"] == "PH-SENSITIVE":
            parts.append("speciation-sensitive: measured or calculated pKa required")
        if pd.notna(r["loo_study_bias_log_units"]) and r["loo_study_bias_log_units"] > 0.3:
            parts.append(f"laboratory bias {r['loo_study_bias_log_units']:.2f} log units")
        if r["subfamily"] in LABEL_BY_SUBFAMILY:
            parts.append(LABEL_BY_SUBFAMILY[r["subfamily"]])
        notes.append("; ".join(parts))
    out["note"] = notes

    keep = ["PFAS_name", "subfamily", "compound_role", "n_measurements", "n_studies",
            "MW", "log_Kd_observed_mean", "log_Kd_observed_sd",
            "speciation_class", "predicted_log_Kd", "pred_lo_90", "pred_hi_90",
            "loo_compound_r2", "loo_compound_rmse", "loo_study_bias_log_units",
            "reliability_tier", "evidence_level", "note"]
    out[keep].sort_values(["compound_role", "PFAS_name"]).to_csv(OUT, index=False)

    print(f"[INFO] conformal q (90%) = {q:.3f}")
    print(f"[INFO] tiers: {out['reliability_tier'].value_counts().to_dict()}")
    print(f"[INFO] evidence: {out['evidence_level'].value_counts().to_dict()}")
    repl = out[out["compound_role"].str.startswith("replacement")]
    print("\n[REPLACEMENT CHEMISTRY]")
    print(repl[["PFAS_name", "subfamily", "n_measurements", "predicted_log_Kd",
                "pred_lo_90", "pred_hi_90", "loo_compound_r2",
                "reliability_tier", "evidence_level"]].to_string(index=False))
    print(f"\n[DONE] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
