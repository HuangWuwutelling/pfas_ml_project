"""
paper_16_rule_speciation.py
============================
Stage S0.5 of the paper redesign (spec: docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md).

**Question**: the S0 diagnostic showed that pH-dependent speciation (pKa /
charge-density features) improves leave-one-PFAS-out prediction exactly on the
ionizable / replacement-chemistry compounds, while static 3D / electrostatic
descriptors do not (they make it worse). But only 47 PFAS have measured pKa,
whereas the 11,000-compound inventory has none.

So: **can a structure-only, rule-based speciation reproduce the gain of the
pKa arm?** If yes, the speciation-aware model can be extended to the whole
inventory and the prioritisation deliverable (S-B) is defensible.

Method
------
1. Functional groups are detected from SMILES with RDKit SMARTS.
2. Each group is assigned a *class* pKa, taken from the per-subfamily values in
   the source compilation (Fabregat-Palau et al. 2025 SI), i.e. the rule set
   is calibrated on the training compilation rather than on ad-hoc constants.
3. Species fractions are computed at the **measured soil pH of each row**
   with Henderson-Hasselbalch, giving f_anion / f_cation / f_zwitter /
   f_neutral and a net charge density.
4. The resulting arm "B2D+rule" is evaluated with the identical leave-one-PFAS-out
   protocol and compared against the three arms already computed in S0
   (B2D, B2D+pKa, B2D+T1), whose predictions are re-used from disk.

Outputs
-------
data/paper/rule_speciation_features.csv   per-molecule group counts + class pKa
data/paper/s0_5_speciation_audit.csv      rule speciation vs the compiler's own
data/paper/s0_5_per_compound.csv          per-compound metrics for all four arms
data/paper/s0_5_summary.json              pooled/group metrics + verdicts
"""

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FEATURE_MATRIX, FINAL_DATA, NON_FEATURE  # noqa: E402
from paper_15_s0_diagnostic import (  # noqa: E402
    MAIN_SUBFAMILIES, PKA_ARM_FEATURES, loo_compound, per_compound_table,
    pooled_r2, bootstrap_delta,
)

warnings.filterwarnings("ignore")

from rdkit import Chem, RDLogger  # noqa: E402
RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Functional-group SMARTS and the class pKa assigned to each group.
#
# Class pKa values are taken from the per-subfamily pKa1 values in the source
# compilation (Fabregat-Palau et al. 2025 SI), i.e. they are calibrated on the
# training data rather than chosen ad hoc:
#   carboxylic acid (PFCA / PFECA / FOSAA / TFA) : -0.2 .. 3.9  -> class -0.2
#   sulfonic acid (PFSA / FTS / PFAES)            :  0.1 .. 0.4  -> class  0.1
#   phosphonic acid (PFPA)                        :  2.1 / 4.5 .. 5.6
#   sulfonamide N-H (FOSA)                        :  6.2 .. 9.0
#   protonatable amine (AmPr / TAmPr-FHxSA)      :  9.2
# ---------------------------------------------------------------------------
GROUP_SMARTS = {
    "carboxyl": ("[CX3](=O)[OX2H1]", "[CX3](=O)[OX1-]"),      # acid or carboxylate
    "sulfonic": ("[SX4](=O)(=O)[OX2H1]", "[SX4](=O)(=O)[OX1-]"),
    "phosphonic": ("[PX4](=O)([OX2H1])", "[PX4](=O)([OX1-])", "[PX3](=O)[OX2H1]"),
    "sulfonamide_NH": ("[SX4](=O)(=O)[NX3;H1,H2]",),
    # the source SMILES encode some sulfonamides in their already deprotonated
    # zwitterionic form ([N-]), e.g. TAmPr-FHxSA. The deprotonated N has only
    # two connections (a lone pair takes the third valence), so the pattern
    # must not require NX3.
    "sulfonamide_deprot": ("[SX4](=O)(=O)[N;H0]",),
    "quat_N": ("[NX4+]",),
    "amine": ("[NX3;H0,H1;!$(N-[!#6;!#1]);!$(N-C(=O));!$(N-S(=O)=O)]",),
    "alcohol": ("[OX2H][CX4]",),
}

# class pKa used for each group (None = permanent / not ionisable in this way)
CLASS_PKA = {
    "carboxyl": -0.2,       # perfluoroalkyl carboxylic acid: fully ionised at soil pH
    "sulfonic": 0.1,        # fully ionised at soil pH
    "phosphonic": (2.4, 4.5),
    "sulfonamide_NH": 6.2,  # ambiguous class (6.2-9.0 in the compilation)
    "amine": 9.2,
}

RULE_FEATURES = [
    "rule_n_acidic", "rule_n_basic", "rule_n_quat", "rule_n_sulfonamide",
    "rule_f_anion", "rule_f_cation", "rule_f_zwitter", "rule_f_neutral",
    "rule_net_charge", "rule_charge_density",
]


# ---------------------------------------------------------------------------
def count_groups(mol):
    """Count functional groups of each class in a molecule."""
    counts = {}
    for name, patterns in GROUP_SMARTS.items():
        n = 0
        for pat in patterns:
            p = Chem.MolFromSmarts(pat)
            if p is not None:
                n += len(mol.GetSubstructMatches(p))
        counts[name] = n
    return counts


def speciation(counts, mw, ph):
    """Henderson-Hasselbalch species fractions at soil pH (per molecule)."""
    def frac_deprot(pka, ph):
        return 1.0 / (1.0 + 10.0 ** (pka - ph))

    def frac_prot(pka, ph):
        return 1.0 / (1.0 + 10.0 ** (ph - pka))

    n_acid_charge = 0.0
    n_phosphonic = counts.get("phosphonic", 0)
    if n_phosphonic:
        pka1, pka2 = CLASS_PKA["phosphonic"]
        # first dissociation essentially complete; second is pH-dependent
        n_acid_charge += n_phosphonic * frac_deprot(pka1, ph)
        n_acid_charge += n_phosphonic * max(0.0, frac_deprot(pka2, ph) - frac_deprot(pka1, ph))
    if counts.get("carboxyl"):
        n_acid_charge += counts["carboxyl"] * frac_deprot(CLASS_PKA["carboxyl"], ph)
    if counts.get("sulfonic"):
        n_acid_charge += counts["sulfonic"] * frac_deprot(CLASS_PKA["sulfonic"], ph)

    n_sulfonamide = counts.get("sulfonamide_NH", 0)
    n_sulf_deprot = n_sulfonamide * frac_deprot(CLASS_PKA["sulfonamide_NH"], ph)
    n_acid_charge += n_sulf_deprot
    # sulfonamides already written in their deprotonated form contribute -1
    n_acid_charge += counts.get("sulfonamide_deprot", 0)

    n_quat = counts.get("quat_N", 0)
    n_amine = counts.get("amine", 0)
    n_base = n_quat + n_amine * frac_prot(CLASS_PKA["amine"], ph)

    net = n_base - n_acid_charge
    # zwitterionic whenever an acidic and a basic group are both appreciably
    # populated - not only when a permanent quaternary cation is present
    # (AmPr- / TAmPr-FHxSA are acid+base zwitterions without a quaternary N).
    if n_acid_charge > 0.05 and n_base > 0.05:
        zwitter = min(n_acid_charge, n_base)
        f_cation = max(0.0, n_base - zwitter)
        f_anion = max(0.0, n_acid_charge - zwitter)
        f_neutral = max(0.0, 1.0 - zwitter - f_cation - f_anion)
    else:
        zwitter = 0.0
        f_anion = max(0.0, -net)
        f_cation = max(0.0, net)
        f_neutral = max(0.0, 1.0 - f_anion - f_cation)
    f_zwitter = zwitter
    total = f_anion + f_cation + f_zwitter + f_neutral
    if total > 0:
        f_anion, f_cation, f_zwitter, f_neutral = (
            f_anion / total, f_cation / total, f_zwitter / total, f_neutral / total)
    return {
        "f_anion": f_anion, "f_cation": f_cation, "f_zwitter": f_zwitter,
        "f_neutral": f_neutral, "net_charge": net,
        "n_acidic": counts.get("carboxyl", 0) + counts.get("sulfonic", 0)
                    + n_phosphonic + n_sulfonamide,
        "n_basic": n_amine,
        "n_quat": n_quat, "n_sulfonamide": n_sulfonamide,
    }


def build_rule_features(smiles, mw, ph_array):
    """Per-molecule group counts and per-row speciation features."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("unparseable SMILES")
    counts = count_groups(mol)
    rows = []
    for ph in ph_array:
        sp = speciation(counts, mw, ph)
        rows.append({
            "rule_n_acidic": sp["n_acidic"],
            "rule_n_basic": sp["n_basic"],
            "rule_n_quat": sp["n_quat"],
            "rule_n_sulfonamide": sp["n_sulfonamide"],
            "rule_f_anion": sp["f_anion"],
            "rule_f_cation": sp["f_cation"],
            "rule_f_zwitter": sp["f_zwitter"],
            "rule_f_neutral": sp["f_neutral"],
            "rule_net_charge": sp["net_charge"],
            "rule_charge_density": sp["net_charge"] / mw if mw else np.nan,
        })
    return counts, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def main():
    fm = pd.read_csv(FEATURE_MATRIX)
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)

    sub = (fd[["PFAS (abreviation)", "PFAS (Subfamily)"]].drop_duplicates()
           .rename(columns={"PFAS (abreviation)": "PFAS_name",
                            "PFAS (Subfamily)": "subfamily"}))
    fm = fm.merge(sub, on="PFAS_name", how="left")
    fm["group"] = np.where(fm["subfamily"].isin(MAIN_SUBFAMILIES), "MAIN", "NOVEL")

    # SMILES source
    props = pd.read_csv(os.path.join(DATA_PAPER, "descriptors_51pfas.csv"))
    smi_col = "RDKIT_SMILES" if "RDKIT_SMILES" in props.columns else "Original_SMILES"
    smiles = (props[["PFAS_name", smi_col]].rename(columns={smi_col: "smiles"})
              .drop_duplicates("PFAS_name"))
    fm = fm.merge(smiles, on="PFAS_name", how="left")

    # compiler speciation (for the audit) and pH
    for src, dst in (("net charge density ([C/g])", "cmp_net_charge_density"),
                     ("f(+) ([-])", "cmp_f_cation"), ("f(+-) ([-])", "cmp_f_zwitter"),
                     ("f(-) ([-])", "cmp_f_anion"), ("f (0) ([-])", "cmp_f_neutral")):
        fm[dst] = pd.to_numeric(fd[src], errors="coerce").values
    fm["pH_soil"] = pd.to_numeric(fm["pH"], errors="coerce")

    # ---- rule-based speciation -------------------------------------------
    # NB: the rule features are row-level (species depend on the soil pH of
    # each measurement), so they must be assigned by row index. Merging on
    # PFAS_name would create a cartesian product (n_compound rows x n_compound
    # rule rows) and inflate the feature matrix by two orders of magnitude.
    audit_rows = []
    for compound, grp in fm.groupby("PFAS_name", sort=False):
        smi = grp["smiles"].iloc[0]
        mw = float(grp["MolWt"].iloc[0]) if "MolWt" in grp.columns else float("nan")
        try:
            counts, sp = build_rule_features(smi, mw, grp["pH_soil"].values)
        except Exception as exc:
            print(f"[SKIP] {compound}: {exc}")
            continue
        fm.loc[grp.index, RULE_FEATURES] = sp[RULE_FEATURES].values
        audit_rows.append({
            "PFAS_name": compound,
            "subfamily": grp["subfamily"].iloc[0],
            **{f"n_{k}": v for k, v in counts.items()},
            "cmp_f_anion": grp["cmp_f_anion"].iloc[0],
            "cmp_f_cation": grp["cmp_f_cation"].iloc[0],
            "cmp_f_zwitter": grp["cmp_f_zwitter"].iloc[0],
            "cmp_f_neutral": grp["cmp_f_neutral"].iloc[0],
            "rule_f_anion_mean": sp["rule_f_anion"].mean(),
            "rule_f_cation_mean": sp["rule_f_cation"].mean(),
            "rule_f_zwitter_mean": sp["rule_f_zwitter"].mean(),
            "rule_f_neutral_mean": sp["rule_f_neutral"].mean(),
            "n_rows": len(grp),
        })

    audit = pd.DataFrame(audit_rows)
    # sanity: the feature matrix must still be one row per measurement
    assert len(fm) == len(pd.read_csv(FEATURE_MATRIX)), (
        f"row count changed: {len(fm)} vs {len(pd.read_csv(FEATURE_MATRIX))}")
    assert fm["PFAS_name"].value_counts().sum() == len(fm)
    print(f"[INFO] feature matrix rows after speciation: {len(fm)}")
    audit["dominant_compiler"] = audit[["cmp_f_anion", "cmp_f_cation",
                                        "cmp_f_zwitter", "cmp_f_neutral"]].idxmax(axis=1)
    audit["dominant_rule"] = audit[["rule_f_anion_mean", "rule_f_cation_mean",
                                    "rule_f_zwitter_mean", "rule_f_neutral_mean"]].idxmax(axis=1)
    audit["dominant_match"] = (audit["dominant_compiler"].str.replace("cmp_f_", "", regex=False)
                               == audit["dominant_rule"].str.replace("rule_f_", "", regex=False)
                               .str.replace("_mean", "", regex=False))
    audit.to_csv(os.path.join(DATA_PAPER, "s0_5_speciation_audit.csv"), index=False)
    n_match = int(audit["dominant_match"].sum())
    print(f"[INFO] rule speciation agrees with the compiler's speciation for "
          f"{n_match}/{len(audit)} compounds")
    if len(audit) and n_match < len(audit):
        bad = audit.loc[~audit["dominant_match"],
                        ["PFAS_name", "subfamily", "dominant_compiler", "dominant_rule"]]
        print(bad.to_string(index=False))

    # ---- arms --------------------------------------------------------------
    base_cols = [c for c in fm.columns if c not in NON_FEATURE
                 and c not in RULE_FEATURES and c not in PKA_ARM_FEATURES
                 and c not in ("subfamily", "group", "smiles", "pH_soil",
                               "cmp_net_charge_density", "cmp_f_cation", "cmp_f_zwitter",
                               "cmp_f_anion", "cmp_f_neutral")
                 and fm[c].dtype != object]
    print(f"[INFO] B2D features: {len(base_cols)} | rule features: {len(RULE_FEATURES)}")

    y = fm["log_Kd"].values
    t0 = time.time()
    y_rule, p_rule = loo_compound(fm, base_cols + RULE_FEATURES)
    print(f"[INFO] LOO for B2D+rule finished in {time.time()-t0:.1f}s", flush=True)
    assert np.allclose(y, y_rule)
    pd.DataFrame({"PFAS_name": fm["PFAS_name"].values, "group": fm["group"].values,
                  "log_Kd": y, "pred_B2D+rule": p_rule}).to_csv(
        os.path.join(DATA_PAPER, "s0_predictions_B2D_rule.csv"), index=False)

    # re-use the S0 predictions for the other arms
    preds = {}
    for label, fname in (("B2D", "s0_predictions_B2D.csv"),
                         ("B2D+pKa", "s0_predictions_B2D_pKa.csv"),
                         ("B2D+T1", "s0_predictions_B2D_T1.csv")):
        path = os.path.join(DATA_PAPER, fname)
        if not os.path.exists(path):
            print(f"[FATAL] missing S0 predictions: {path}")
            return 1
        d = pd.read_csv(path)
        assert len(d) == len(fm)
        preds[label] = d[f"pred_{label}"].values
    preds["B2D+rule"] = p_rule

    # ---- metrics -----------------------------------------------------------
    tabs = {label: per_compound_table(fm, y, p, label) for label, p in preds.items()}
    metrics = {}
    for label, p in preds.items():
        metrics[label] = {"pooled_r2": pooled_r2(y, p),
                          "rmse": float(np.sqrt(np.mean((y - p) ** 2)))}
        for g in ("MAIN", "NOVEL"):
            m = (fm["group"] == g).values
            metrics[f"{label}::{g}"] = {"pooled_r2": pooled_r2(y[m], p[m]),
                                        "rmse": float(np.sqrt(np.mean((y[m] - p[m]) ** 2))),
                                        "n_compounds": int(fm.loc[m, "PFAS_name"].nunique())}

    merged = tabs["B2D"].merge(tabs["B2D+rule"], on=["PFAS_name", "subfamily", "group", "n"],
                                suffixes=("_base", "_rule"))
    for label in ("B2D+pKa", "B2D+T1"):
        other = (tabs[label][["PFAS_name", "r2", "rmse"]]
                 .rename(columns={"r2": f"r2_{label}", "rmse": f"rmse_{label}"}))
        merged = merged.merge(other, on="PFAS_name", how="left")
    merged["delta_r2_rule"] = merged["r2_rule"] - merged["r2_base"]
    merged["delta_rmse_rule"] = merged["rmse_rule"] - merged["rmse_base"]

    novel = merged[merged["group"] == "NOVEL"]
    # NB: slice rows of the measurement frame with a boolean mask; `novel.index`
    # refers to the per-compound table and would index the wrong rows.
    novel_mask = (fm["group"] == "NOVEL").values
    mean_delta_novel, ci_novel = bootstrap_delta(
        y[novel_mask], preds["B2D"][novel_mask], preds["B2D+rule"][novel_mask],
        fm["PFAS_name"].values[novel_mask])

    verdicts = {
        "rule_reproduces_pka_gain": {
            "pass": bool(metrics["B2D+rule::NOVEL"]["pooled_r2"]
                         >= metrics["B2D+pKa::NOVEL"]["pooled_r2"] - 0.02),
            "novel_r2_B2D": metrics["B2D::NOVEL"]["pooled_r2"],
            "novel_r2_B2D+rule": metrics["B2D+rule::NOVEL"]["pooled_r2"],
            "novel_r2_B2D+pKa": metrics["B2D+pKa::NOVEL"]["pooled_r2"],
            "novel_r2_B2D+T1": metrics["B2D+T1::NOVEL"]["pooled_r2"],
            "criterion": "B2D+rule within 0.02 R2 of B2D+pKa on the NOVEL group"},
        "rule_beats_base": {
            "pass": bool(metrics["B2D+rule::NOVEL"]["pooled_r2"]
                         > metrics["B2D::NOVEL"]["pooled_r2"] + 0.01),
            "delta_novel_pooled_r2": (metrics["B2D+rule::NOVEL"]["pooled_r2"]
                                      - metrics["B2D::NOVEL"]["pooled_r2"]),
            "bootstrap_delta_mean": mean_delta_novel,
            "bootstrap_delta_ci95": list(ci_novel)},
        "rule_speciation_agrees_with_compiler": {
            "pass": bool(n_match == len(audit)),
            "n_agree": n_match, "n_total": int(len(audit))},
    }
    proceed = verdicts["rule_reproduces_pka_gain"]["pass"] and verdicts["rule_beats_base"]["pass"]

    merged.sort_values("delta_r2_rule", ascending=False).to_csv(
        os.path.join(DATA_PAPER, "s0_5_per_compound.csv"), index=False)
    summary = {
        "stage": "S0.5",
        "spec": "docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md",
        "metrics": metrics,
        "speciation_audit": {"n_agree": n_match, "n_total": int(len(audit))},
        "verdicts": verdicts,
        "decision": ("PROCEED: structure-only speciation supports the 11,000-compound "
                     "deliverable (S-B)" if proceed
                     else "DO NOT extend to 11,000: the list must carry a "
                          "'speciation required' flag"),
    }
    with open(os.path.join(DATA_PAPER, "s0_5_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("S0.5 — can structure-only rule-based speciation replace the pKa arm?")
    print("=" * 78)
    print("\n[POOLED leave-one-PFAS-out]")
    for label in ("B2D", "B2D+T1", "B2D+pKa", "B2D+rule"):
        print(f"  {label:10s} R2 = {metrics[label]['pooled_r2']:.4f}   RMSE = {metrics[label]['rmse']:.4f}")
    print("\n[BY GROUP]")
    for g in ("MAIN", "NOVEL"):
        cells = "   ".join(f"{k}={metrics[f'{k}::{g}']['pooled_r2']:.3f}"
                           for k in ("B2D", "B2D+T1", "B2D+pKa", "B2D+rule"))
        print(f"  {g:6s} {cells}")
    print(f"\n  NOVEL bootstrap delta (rule - base): {mean_delta_novel:+.4f} "
          f"(95% CI {ci_novel[0]:+.4f} .. {ci_novel[1]:+.4f})")
    print("\n[PER-COMPOUND, NOVEL group, sorted by rule gain]")
    show = novel.sort_values("delta_r2_rule", ascending=False)[
        ["PFAS_name", "subfamily", "n", "r2_base", "r2_rule", "delta_r2_rule",
         "r2_B2D+pKa", "r2_B2D+T1"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("\n[VERDICTS]")
    for k, v in verdicts.items():
        print(f"  {'PASS' if v['pass'] else 'FAIL'}  {k}")
        for kk, vv in v.items():
            if kk != "pass":
                print(f"          {kk}: {vv}")
    print(f"\n[DECISION] {summary['decision']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
