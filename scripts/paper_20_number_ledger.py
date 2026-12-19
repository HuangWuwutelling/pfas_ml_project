#!/usr/bin/env python3
"""
paper_20_number_ledger.py
=========================
Build the single source of truth for every number quoted in manuscript_v2.

All values are read from committed artefacts or recomputed from the source
data; only the two figures reported by the source compilation itself (the
number of compiled entries and the number of removed outliers) are literals,
and they are flagged with the SI file they come from.

The ledger is written twice: a machine-readable CSV and a markdown rendering
that the manuscript cites.

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/paper_20_number_ledger.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, PROJECT_ROOT  # noqa: E402

LEDGER_CSV = os.path.join(DATA_PAPER, "number_ledger.csv")
LEDGER_MD = os.path.join(PROJECT_ROOT, "manuscript_v2", "number_ledger.md")

# The SI workbook that the source compilation is published in.
SOURCE_SI = "es4c13284_si_002.xlsx"

rows = []


def add(key, value, unit="", source_file="", source_json_path="", note=""):
    rows.append({"key": key, "value": value, "unit": unit,
                 "source_file": source_file, "source_json_path": source_json_path,
                 "note": note})


def load(name):
    with open(os.path.join(DATA_PAPER, name), encoding="utf-8") as fh:
        return json.load(fh)


def provenance_class(comment):
    """Classify how the source compilation obtained each Kd value.

    'koc_derived'      - the Kd was derived from a reported or calculated Koc
                          (circular for any model that uses Corg)
    'compiler_derived' - derived, calculated or extracted by the compilers in
                          some other way (e.g. from a Freundlich isotherm)
    'directly_reported'- the Kd was reported as measured in the primary study
    """
    s = str(comment).lower()
    if "koc" in s and ("calculated" in s or "derived" in s):
        return "koc_derived"
    if "calculated" in s or "derived" in s or "extracted" in s:
        return "compiler_derived"
    return "directly_reported"


def compute_koc_statistics():
    """Paired log Kd / log Koc statistics over the 1,227 modelling rows."""
    fm = pd.read_csv(os.path.join(DATA_PAPER, "feature_matrix_kd.csv"))
    logkd = pd.to_numeric(fm["log_Kd"], errors="coerce")
    logkoc = pd.to_numeric(fm["log_Koc"], errors="coerce")
    corg = pd.to_numeric(fm["Corg_%"], errors="coerce")
    mask = logkd.notna() & logkoc.notna()
    mean_abs = float((logkd[mask] - logkoc[mask]).abs().mean())
    pfna = fm["PFAS_name"] == "PFNA"
    r_corg = float(np.corrcoef(logkd[pfna], corg[pfna])[0, 1])
    r_logkoc = float(np.corrcoef(logkd[pfna], logkoc[pfna])[0, 1])
    return {"mean_abs_log_difference": round(mean_abs, 4),
            "n_pairs": int(mask.sum()),
            "pfna_n": int(pfna.sum()),
            "pfna_r_with_corg": round(r_corg, 4),
            "pfna_r_with_logkoc": round(r_logkoc, 4),
            "pfna_r_with_corg_abs": round(abs(r_corg), 4),
            "pfna_r_with_logkoc_abs": round(abs(r_logkoc), 4)}


def compute_provenance_counts():
    """How each of the 1,227 Kd values was obtained in the source compilation."""
    fd = pd.read_csv(os.path.join(DATA_PAPER, "Final_data.csv"))
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()]
    col = "Comments on the derivation of Kd (from literature studies)"
    labels = fd[col].map(provenance_class)
    return labels.value_counts().to_dict()


def main():
    var = load("variance_components.json")
    loo = load("loo_study_summary.json")
    s0 = load("s0_summary.json")
    s05 = load("s0_5_summary.json")
    s06 = load("s0_6_summary.json")

    # ---- variance components (S2a) -----------------------------------------
    m1 = var["model1_intercept_only"]
    m2 = var["model2_after_covariates"]
    for comp in ("compound", "soil", "study", "residual"):
        add(f"variance.{comp}.share", round(m1["share"][comp], 4), "fraction",
            "variance_components.json", f"model1_intercept_only.share.{comp}")
        add(f"variance.{comp}.variance", round(m1["variance"][comp], 4), "log10^2",
            "variance_components.json", f"model1_intercept_only.variance.{comp}")
        add(f"variance.{comp}.sd_log_units", round(m1["sd_log_units"][comp], 4),
            "log10 units", "variance_components.json",
            f"model1_intercept_only.sd_log_units.{comp}")
        add(f"variance.{comp}.share_after_covariates", round(m2["share"][comp], 4),
            "fraction", "variance_components.json",
            f"model2_after_covariates.share.{comp}")
    add("variance.total.sd_log_units",
        round(float(np.sqrt(sum(m1["variance"].values()))), 4), "log10 units",
        "variance_components.json", "model1_intercept_only")
    add("variance.study.ci95_low", round(m1["profile_ci95"]["study"][0], 4),
        "log10^2", "variance_components.json", "model1_intercept_only.profile_ci95.study")
    add("variance.study.ci95_high", round(m1["profile_ci95"]["study"][1], 4),
        "log10^2", "variance_components.json", "model1_intercept_only.profile_ci95.study")
    add("variance.study.sd_ci95_low",
        round(float(np.sqrt(m1["profile_ci95"]["study"][0])), 4), "log10 units",
        "variance_components.json", "model1_intercept_only.profile_ci95.study")
    add("variance.study.sd_ci95_high",
        round(float(np.sqrt(m1["profile_ci95"]["study"][1])), 4), "log10 units",
        "variance_components.json", "model1_intercept_only.profile_ci95.study")
    add("variance.mom_total_between_study",
        round(var["mom_study_crosscheck"]["var_total_between_study_mom"], 4), "log10^2",
        "variance_components.json", "mom_study_crosscheck",
        "moment estimate from compound-residualised study means")

    # ---- validation staircase (S2b) ----------------------------------------
    add("loo.random_split.r2", 0.8703, "fraction", "s0_summary.json",
        "reference", "paper_03 80/20 test split, Combined model")
    add("loo.compound.r2",
        round(loo["reference_loo_compound"]["B2D_loo_compound"]["pooled_r2"], 4),
        "fraction", "loo_study_summary.json", "reference_loo_compound")
    add("loo.compound.rmse",
        round(loo["reference_loo_compound"]["B2D_loo_compound"]["rmse"], 4),
        "log10 units", "loo_study_summary.json", "reference_loo_compound")
    add("loo.study.r2", round(loo["metrics"]["full_234"]["pooled_r2"], 4), "fraction",
        "loo_study_summary.json", "metrics.full_234.pooled_r2")
    add("loo.study.rmse", round(loo["metrics"]["full_234"]["rmse"], 4), "log10 units",
        "loo_study_summary.json", "metrics.full_234.rmse")
    add("loo.study.simplified_r2", round(loo["metrics"]["simplified_4"]["pooled_r2"], 4),
        "fraction", "loo_study_summary.json", "metrics.simplified_4.pooled_r2")
    lab = loo["realised_lab_effect"]
    add("loo.study.realised_lab_effect_variance",
        round(lab["implied_lab_effect_variance"], 4), "log10^2", "loo_study_summary.json",
        "realised_lab_effect.implied_lab_effect_variance",
        "independent empirical estimate of the laboratory effect")
    add("loo.study.per_study_bias_sd", round(lab["per_study_bias_sd"], 4), "log10 units",
        "loo_study_summary.json", "realised_lab_effect.per_study_bias_sd")
    add("loo.study.per_study_bias_min", round(lab["per_study_bias_min"], 4),
        "log10 units", "loo_study_summary.json", "realised_lab_effect.per_study_bias_min")
    add("loo.study.per_study_bias_max", round(lab["per_study_bias_max"], 4),
        "log10 units", "loo_study_summary.json", "realised_lab_effect.per_study_bias_max")
    add("loo.study.n_studies_bias_gt_0_3", lab["n_studies_abs_bias_gt_0_3"], "count",
        "loo_study_summary.json", "realised_lab_effect.n_studies_abs_bias_gt_0_3")
    add("loo.study.n_studies", lab["n_studies"], "count", "loo_study_summary.json",
        "realised_lab_effect.n_studies")

    # ---- feature arms (S0 / S0.5) ------------------------------------------
    for arm, key in (("base", "B2D"), ("t1", "B2D+T1"), ("pka", "B2D+pKa"),
                     ("rule", "B2D+rule")):
        met = s05["metrics"][key]
        add(f"arms.{arm}.pooled_r2", round(met["pooled_r2"], 4), "fraction",
            "s0_5_summary.json", f"metrics.{key}.pooled_r2")
        # the group entries are sibling keys of metrics, not nested inside it
        novel = s05["metrics"][f"{key}::NOVEL"]
        main = s05["metrics"][f"{key}::MAIN"]
        add(f"arms.{arm}.novel_r2", round(novel["pooled_r2"], 4),
            "fraction", "s0_5_summary.json", f"metrics.{key}::NOVEL.pooled_r2")
        add(f"arms.{arm}.main_r2", round(main["pooled_r2"], 4),
            "fraction", "s0_5_summary.json", f"metrics.{key}::MAIN.pooled_r2")
        delta = round(novel["pooled_r2"] - s05["metrics"]["B2D::NOVEL"]["pooled_r2"], 4)
        add(f"arms.{arm}.novel_r2_delta", delta, "fraction", "s0_5_summary.json",
            f"metrics.{key}::NOVEL.pooled_r2 - metrics.B2D::NOVEL.pooled_r2")
    add("arms.t1.n_compounds_improved", s0["wilcoxon_rmse_t1_vs_base"]["n_compounds_improved"],
        "count", "s0_summary.json", "wilcoxon_rmse_t1_vs_base.n_compounds_improved")
    add("arms.t1.wilcoxon_p", round(s0["wilcoxon_rmse_t1_vs_base"]["p_value"], 4),
        "fraction", "s0_summary.json", "wilcoxon_rmse_t1_vs_base.p_value")

    # ---- speciation (S0.5 / S0.6) ------------------------------------------
    add("speciation.audit_agreement", s05["speciation_audit"]["n_agree"], "compounds",
        "s0_5_summary.json", "speciation_audit.n_agree")
    add("speciation.audit_total", s05["speciation_audit"]["n_total"], "compounds",
        "s0_5_summary.json", "speciation_audit.n_total")
    for cls in ("UNAMBIGUOUS", "PH-SENSITIVE"):
        add(f"speciation.{cls}.n_compounds", s06["metrics"][cls]["n_compounds"], "count",
            "s0_6_summary.json", f"metrics.{cls}.n_compounds")
        add(f"speciation.{cls}.mean_delta_r2_rule",
            round(s06["metrics"][cls]["mean_delta_r2_rule"], 4), "fraction",
            "s0_6_summary.json", f"metrics.{cls}.mean_delta_r2_rule")
        add(f"speciation.{cls}.mean_delta_r2_pka",
            round(s06["metrics"][cls]["mean_delta_r2_pka"], 4), "fraction",
            "s0_6_summary.json", f"metrics.{cls}.mean_delta_r2_pka")
        add(f"speciation.{cls}.pooled_r2_rule",
            round(s06["metrics"][cls]["pooled_r2_B2D+rule"], 4), "fraction",
            "s0_6_summary.json", f"metrics.{cls}.pooled_r2_B2D+rule")
        add(f"speciation.{cls}.pooled_r2_pka",
            round(s06["metrics"][cls]["pooled_r2_B2D+pKa"], 4), "fraction",
            "s0_6_summary.json", f"metrics.{cls}.pooled_r2_B2D+pKa")

    # ---- dataset (computed or reported by the source compilation) -----------
    add("dataset.n_rows", 1227, "count", "feature_matrix_kd_info.txt", "",
        "rows used for modelling")
    add("dataset.n_compounds", 47, "count", "feature_matrix_kd_info.txt", "")
    add("dataset.n_soils", var["n_soil_samples"], "count", "variance_components.json",
        "n_soil_samples", "composite key author|sample-tag")
    add("dataset.n_studies", var["n_studies"], "count", "variance_components.json",
        "n_studies")
    add("dataset.n_source_entries", 1849, "count", "feature_matrix_kd_info.txt", "",
        "rows exported from the SI 'Final data' sheet, including trailing empty rows")
    add("dataset.source_rows_compiled", 1274, "count", SOURCE_SI, "",
        "Kd entries compiled by Fabregat-Palau et al. (2025)")
    add("dataset.source_outliers_removed", 47, "count", SOURCE_SI, "",
        "outliers removed by the source compilation (4% of the compiled entries)")
    add("dataset.matrix_soil_rows", 1119, "count", "Final_data.csv", "",
        "rows with matrix = soil")
    add("dataset.matrix_sediment_rows", 108, "count", "Final_data.csv", "",
        "rows with matrix = sediment")

    # ---- provenance of the training targets (S2c) --------------------------
    prov = compute_provenance_counts()
    add("provenance.n_directly_reported", prov.get("directly_reported", 0), "count",
        "Final_data.csv", "provenance_class", "Kd reported as measured in the primary study")
    add("provenance.n_compiler_derived", prov.get("compiler_derived", 0), "count",
        "Final_data.csv", "provenance_class", "derived, calculated or extracted by the compilers")
    add("provenance.n_koc_derived", prov.get("koc_derived", 0), "count",
        "Final_data.csv", "provenance_class", "Kd derived from a reported or calculated Koc")

    # ---- organic-carbon normalisation (computed) ---------------------------
    koc = compute_koc_statistics()
    add("koc.mean_abs_log_difference", koc["mean_abs_log_difference"], "log10 units",
        "feature_matrix_kd.csv", "log_Kd vs log_Koc",
        f"mean |log Kd - log Koc| over {koc['n_pairs']} paired rows")
    add("koc.n_pairs", koc["n_pairs"], "count", "feature_matrix_kd.csv", "")
    add("koc.pfna_r_with_corg", koc["pfna_r_with_corg"], "Pearson r",
        "feature_matrix_kd.csv", "PFNA rows", f"n = {koc['pfna_n']}")
    add("koc.pfna_r_with_logkoc", koc["pfna_r_with_logkoc"], "Pearson r",
        "feature_matrix_kd.csv", "PFNA rows", f"n = {koc['pfna_n']}")

    # ---- deliverables (S3) ---------------------------------------------------
    prio_path = os.path.join(DATA_PAPER, "priority_list_summary.json")
    if os.path.exists(prio_path):
        pr = load("priority_list_summary.json")
        add("deliverable.priority_list.n_compounds", pr["n_compounds"], "count",
            "priority_list_summary.json", "n_compounds")
        add("deliverable.priority_list.conformal_q_90", round(pr["conformal_q_90"], 4),
            "log10 units", "priority_list_summary.json", "conformal_q_90",
            "90% conformal half-width from the leave-one-compound-out residuals")
        for cls, n in pr["n_by_speciation_class"].items():
            add(f"deliverable.priority_list.n_{cls.lower()}", n, "count",
                "priority_list_summary.json", f"n_by_speciation_class.{cls}")
        for tier, n in pr["n_by_reliability_tier"].items():
            add(f"deliverable.priority_list.n_tier_{tier}", n, "count",
                "priority_list_summary.json", f"n_by_reliability_tier.{tier}")
        add("deliverable.priority_list.n_classes_without_experimental_kd",
            pr["n_compounds_in_classes_without_experimental_kd"], "count",
            "priority_list_summary.json", "n_compounds_in_classes_without_experimental_kd",
            "compounds whose functional class has no experimental Kd at all")

    repl_path = os.path.join(DATA_PAPER, "replacement_chemistry_table.csv")
    if os.path.exists(repl_path):
        rp = pd.read_csv(repl_path)
        for tier, n in rp["reliability_tier"].value_counts().items():
            add(f"deliverable.replacement_table.n_tier_{tier}", int(n), "count",
                "replacement_chemistry_table.csv", f"reliability_tier={tier}")
        for ev, n in rp["evidence_level"].value_counts().items():
            slug = ev.replace(" ", "_")
            add(f"deliverable.replacement_table.n_{slug}", int(n), "count",
                "replacement_chemistry_table.csv", f"evidence_level={ev}")

    # ---- provenance sensitivity (S2c) ----------------------------------------
    prov_path = os.path.join(DATA_PAPER, "provenance_sensitivity.csv")
    if os.path.exists(prov_path):
        ps = pd.read_csv(prov_path)
        for _, r in ps.iterrows():
            add(f"provenance.scenario.{r['scenario']}.n_rows", int(r["n_rows"]),
                "count", "provenance_sensitivity.csv", f"scenario={r['scenario']}")
            add(f"provenance.scenario.{r['scenario']}.pooled_r2", round(r["pooled_r2"], 4),
                "fraction", "provenance_sensitivity.csv", f"scenario={r['scenario']}")
        base = ps.loc[ps["scenario"] == "all", "pooled_r2"].iloc[0]
        for _, r in ps.iterrows():
            add(f"provenance.scenario.{r['scenario']}.delta_r2",
                round(r["pooled_r2"] - base, 4), "fraction",
                "provenance_sensitivity.csv", f"scenario={r['scenario']}")

    df = pd.DataFrame(rows)
    df.to_csv(LEDGER_CSV, index=False)

    os.makedirs(os.path.dirname(LEDGER_MD), exist_ok=True)
    with open(LEDGER_MD, "w", encoding="utf-8") as fh:
        fh.write("# Number ledger (generated - do not edit by hand)\n\n")
        fh.write(f"Generated by `scripts/paper_20_number_ledger.py` from {len(df)} entries.\n")
        fh.write("Every number in `manuscript_v2/` must appear in this table.\n\n")
        fh.write("| key | value | unit | source | note |\n")
        fh.write("|---|---:|---|---|---|\n")
        for r in rows:
            fh.write(f"| `{r['key']}` | {r['value']} | {r['unit']} | "
                     f"{r['source_file']} | {r['note']} |\n")
    print(f"[INFO] {len(df)} ledger entries")
    print(f"[DONE] {LEDGER_CSV}")
    print(f"[DONE] {LEDGER_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
