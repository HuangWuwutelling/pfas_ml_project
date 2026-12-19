"""
paper_17_class_stratified.py
=============================
Stage S0.6 of the paper redesign (spec: docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md).

**Question**: S0.5 failed its aggregate criterion (structure-only rule-based
speciation did not match the pKa arm on the NOVEL group). But the per-compound
result showed a *class-dependent* pattern: the rule arm was far better for the
replacement chemistries (ADONA +2.47, GenX +0.69, PFHxPA +0.39 R2) and far
worse for the pH-sensitive sulfonamides (FBSA -3.09).

This script tests that pattern directly, **without refitting anything** (it
re-uses the four arms' LOO predictions from S0 / S0.5):

  H1  For compounds whose ionisation state is unambiguous across the soil pH
      range, structure-only speciation is as good as measured pKa.
  H2  For compounds whose ionisation is pH-sensitive (sulfonamide NH,
      polyphosphinic acids, protonatable amines), measured or QM-predicted pKa
      is required and structure-only speciation fails.

The classification uses the pKa1 values of the source compilation, which is
exactly the information the rule arm does *not* have - i.e. the classification
is the thing an end user would need to be told ("this compound needs a pKa").

Outputs
-------
data/paper/s0_6_class_stratified.csv   per-compound arms x speciation class
data/paper/s0_6_summary.json           stratum-level metrics and verdicts
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FINAL_DATA  # noqa: E402
from paper_15_s0_diagnostic import pooled_r2  # noqa: E402

ARMS = {
    "B2D": "s0_predictions_B2D.csv",
    "B2D+T1": "s0_predictions_B2D_T1.csv",
    "B2D+pKa": "s0_predictions_B2D_pKa.csv",
    "B2D+rule": "s0_predictions_B2D_rule.csv",
}

# pH window of the experimental soils: below it the compound is fully
# protonated, above it fully deprotonated -> ionisation state unambiguous.
SOIL_PH_MIN, SOIL_PH_MAX = 4.0, 8.0
# a compound is speciation-sensitive if any of its ionisation steps falls
# inside the soil pH window
SENSITIVE_PKA_MIN, SENSITIVE_PKA_MAX = 3.0, 9.0


def speciation_class(pka1, pka2):
    """'UNAMBIGUOUS' or 'PH-SENSITIVE' from the source compilation's pKa."""
    steps = [p for p in (pka1, pka2) if p is not None and np.isfinite(p)]
    steps = [p for p in steps if p > 0]
    if not steps:
        return "UNAMBIGUOUS"
    if any(SENSITIVE_PKA_MIN <= p <= SENSITIVE_PKA_MAX for p in steps):
        return "PH-SENSITIVE"
    return "UNAMBIGUOUS"


def main():
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()]
    pka = (fd[["PFAS (abreviation)", "PFAS (Subfamily)", "pKa1 ([-])", "pKa2 ([-])"]]
           .drop_duplicates("PFAS (abreviation)")
           .rename(columns={"PFAS (abreviation)": "PFAS_name",
                            "PFAS (Subfamily)": "subfamily",
                            "pKa1 ([-])": "pka1", "pKa2 ([-])": "pka2"}))
    pka["pka1"] = pd.to_numeric(pka["pka1"], errors="coerce")
    pka["pka2"] = pd.to_numeric(pka["pka2"], errors="coerce")
    pka["speciation_class"] = [speciation_class(a, b)
                               for a, b in zip(pka["pka1"], pka["pka2"])]

    # ---- load the four arms' LOO predictions -------------------------------
    frames = {}
    for label, fname in ARMS.items():
        path = os.path.join(DATA_PAPER, fname)
        if not os.path.exists(path):
            print(f"[FATAL] missing predictions: {path}")
            return 1
        frames[label] = pd.read_csv(path)
    base = frames["B2D"]
    for label, d in frames.items():
        assert len(d) == len(base)

    # per-compound metrics for each arm
    rows = []
    for compound, idx in base.groupby("PFAS_name").groups.items():
        idx = np.asarray(idx)
        y = base.loc[idx, "log_Kd"].values
        rec = {"PFAS_name": compound, "n": len(idx)}
        for label, d in frames.items():
            p = d.loc[idx, f"pred_{label}"].values
            ss_res = float(((y - p) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            rec[f"r2_{label}"] = (1 - ss_res / ss_tot) if (len(y) >= 3 and ss_tot > 0) else np.nan
            rec[f"rmse_{label}"] = float(np.sqrt(np.mean((y - p) ** 2)))
        rows.append(rec)
    per = pd.DataFrame(rows).merge(pka[["PFAS_name", "subfamily", "pka1", "pka2",
                                        "speciation_class"]], on="PFAS_name", how="left")
    per["delta_rule"] = per["r2_B2D+rule"] - per["r2_B2D"]
    per["delta_pka"] = per["r2_B2D+pKa"] - per["r2_B2D"]
    per["delta_t1"] = per["r2_B2D+T1"] - per["r2_B2D"]
    per = per.sort_values("delta_rule", ascending=False)
    per.to_csv(os.path.join(DATA_PAPER, "s0_6_class_stratified.csv"), index=False)

    # ---- stratum-level pooled metrics --------------------------------------
    metrics, verdicts = {}, {}
    for cls in ("UNAMBIGUOUS", "PH-SENSITIVE"):
        sub = per[per["speciation_class"] == cls]
        m = base["PFAS_name"].isin(sub["PFAS_name"]).values
        metrics[cls] = {"n_compounds": int(len(sub)),
                         "subfamilies": sorted(sub["subfamily"].unique().tolist()),
                         "mean_delta_r2_rule": float(sub["delta_rule"].mean()),
                         "mean_delta_r2_pka": float(sub["delta_pka"].mean()),
                         "mean_delta_r2_t1": float(sub["delta_t1"].mean()),
                         "median_delta_r2_rule": float(sub["delta_rule"].median()),
                         "n_rule_better": int((sub["delta_rule"] > sub["delta_pka"]).sum()),
                         "n_pka_better": int((sub["delta_pka"] > sub["delta_rule"]).sum())}
        for label, d in frames.items():
            metrics[cls][f"pooled_r2_{label}"] = pooled_r2(
                base.loc[m, "log_Kd"].values, d.loc[m, f"pred_{label}"].values)

    ua = per[per["speciation_class"] == "UNAMBIGUOUS"]
    ps = per[per["speciation_class"] == "PH-SENSITIVE"]
    verdicts["H1_rule_adequate_for_unambiguous"] = {
        "pass": bool(ua["delta_rule"].mean() >= ua["delta_pka"].mean() - 0.05),
        "mean_delta_rule_UNAMBIGUOUS": float(ua["delta_rule"].mean()),
        "mean_delta_pka_UNAMBIGUOUS": float(ua["delta_pka"].mean()),
        "criterion": "rule arm within 0.05 mean R2 of the pKa arm for unambiguous compounds"}
    verdicts["H2_pka_needed_for_ph_sensitive"] = {
        "pass": bool(ps["delta_pka"].mean() > ps["delta_rule"].mean() + 0.10),
        "mean_delta_rule_PH_SENSITIVE": float(ps["delta_rule"].mean()),
        "mean_delta_pka_PH_SENSITIVE": float(ps["delta_pka"].mean()),
        "criterion": "pKa arm beats the rule arm by > 0.10 mean R2 for pH-sensitive compounds"}

    summary = {
        "stage": "S0.6",
        "spec": "docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md",
        "soil_ph_window": [SOIL_PH_MIN, SOIL_PH_MAX],
        "sensitive_pka_window": [SENSITIVE_PKA_MIN, SENSITIVE_PKA_MAX],
        "metrics": metrics,
        "verdicts": verdicts,
        "decision": ("CLASS-AWARE DELIVERABLE: structure-only speciation is sufficient for "
                     "the unambiguous class (include them in the 11,000 list); the "
                     "pH-sensitive class must carry a 'measured/QM pKa required' flag"
                     if verdicts["H1_rule_adequate_for_unambiguous"]["pass"]
                     and verdicts["H2_pka_needed_for_ph_sensitive"]["pass"]
                     else "PATTERN NOT CONFIRMED - report the aggregate result only"),
    }
    with open(os.path.join(DATA_PAPER, "s0_6_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print("S0.6 — is the speciation requirement class-dependent?")
    print("=" * 96)
    print("\n[PER-COMPOUND, sorted by rule-arm gain]")
    show = per[["PFAS_name", "subfamily", "speciation_class", "n", "pka1", "pka2",
                "r2_B2D", "r2_B2D+rule", "delta_rule", "r2_B2D+pKa", "delta_pka",
                "delta_t1"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("\n[STRATUM METRICS]")
    for cls, m in metrics.items():
        print(f"  {cls:14s} n_comp={m['n_compounds']:2d}  "
              f"pooled R2: base={m['pooled_r2_B2D']:.3f} rule={m['pooled_r2_B2D+rule']:.3f} "
              f"pKa={m['pooled_r2_B2D+pKa']:.3f} T1={m['pooled_r2_B2D+T1']:.3f}")
        print(f"                 mean dR2: rule={m['mean_delta_r2_rule']:+.3f} "
              f"pKa={m['mean_delta_r2_pka']:+.3f} T1={m['mean_delta_r2_t1']:+.3f}  "
              f"| rule>pKa: {m['n_rule_better']}, pKa>rule: {m['n_pka_better']}")
        print(f"                 subfamilies: {', '.join(m['subfamilies'])}")
    print("\n[VERDICTS]")
    for k, v in verdicts.items():
        print(f"  {'PASS' if v['pass'] else 'FAIL'}  {k}")
        for kk, vv in v.items():
            if kk != "pass":
                print(f"          {kk}: {vv}")
    print(f"\n[DECISION] {summary['decision']}")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
