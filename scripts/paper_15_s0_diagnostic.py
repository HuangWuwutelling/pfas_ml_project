"""
paper_15_s0_diagnostic.py
=========================
Stage S0 of the paper redesign (spec: docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md).

**Hypothesis test**: does adding the T1 computational-chemistry descriptor
block (RDKit 3D + MMFF94 charges + electrostatic features) extend the *reliable
prediction domain* of the PFAS soil-Kd model?

Protocol
--------
Leave-one-PFAS-out (47 folds). Two feature sets, identical folds, identical
hyperparameters, identical split:

  B2D      = the 234 features in feature_matrix_kd.csv (225 molecular + 9 soil)
  B2D+T1   = B2D + the T1 descriptors from paper_14_t1_descriptors.py

No per-fold feature selection is performed, so the comparison isolates the
*information content* of the T1 block rather than a selection artefact.
Imputation is left to XGBoost's native NaN handling.

Compound groups (subfamilies from the Fabregat-Palau 2025 compilation):
  MAIN   = PFCA + PFSA + FTOH                     -> prediction P1 (no change)
  NOVEL  = everything else (zwitterionic, cationic, FOSA, FOSAA, PFPA, PFECA,
            acid, FTS, PFAES)                      -> prediction P2 (improvement)

Outputs
-------
data/paper/s0_per_compound.csv   per-compound metrics for both models + deltas
data/paper/s0_summary.json        pooled metrics, group metrics, P1-P4 verdicts
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FEATURE_MATRIX, FINAL_DATA, NON_FEATURE, make_xgb  # noqa: E402

warnings.filterwarnings("ignore")

MAIN_SUBFAMILIES = {"PFCA", "PFSA", "FTOH"}
BOOTSTRAP_N = 2000
RNG_SEED = 42
CV_UNSTABLE_THRESHOLD = 0.25   # pre-registered: median conformer CV above this -> exclude

# T1 features that encode charge / electrostatics (for the P4 SHAP criterion)
ELECTROSTATIC_FEATURES = {
    "t1_q_sum", "t1_q_max", "t1_q_min", "t1_q_absmax", "t1_q_abs_sum",
    "t1_n_polar_atoms", "t1_polar_atom_frac", "t1_dipole_D", "t1_coulomb_kcal",
    "t1_esp_min", "t1_esp_max", "t1_esp_mean", "t1_esp_std", "t1_esp_neg_frac",
    "t1_esp_range", "t1_qmom1", "t1_qmom2", "t1_qmom3", "t1_CAI",
    "t1_charge_gyr_ratio", "t1_PLOC", "t1_qsep_rg",
}

# Charge-density / speciation features from the source compilation
# (Fabregat-Palau et al. 2025 SI). These are the "charge density" features
# that PFASorptionML uses and that require pKa values - the arm that tests
# whether MMFF-based electrostatics can substitute for pKa-based speciation.
PKA_ARM_FEATURES = [
    "pKa1", "pKa2", "net_charge_density", "f_cation", "f_zwitter",
    "f_anion", "f_neutral", "charge_pos_per_mol", "charge_neg_per_mol",
]
# T1 features that encode size / shape
SIZE_FEATURES = {"MolWt", "ExactMolWt", "HeavyAtomMolWt", "t1_Rg", "t1_PMI1",
                 "t1_PMI2", "t1_PMI3", "t1_NPR1", "t1_NPR2"}


# ---------------------------------------------------------------------------
def load_inputs():
    fm = pd.read_csv(FEATURE_MATRIX)
    t1 = pd.read_csv(os.path.join(DATA_PAPER, "t1_descriptors.csv"))

    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)

    # the feature matrix was built row-by-row from Final_data, so the two are
    # row-aligned; assert it before attaching the pKa arm.
    if len(fd) != len(fm):
        raise RuntimeError(f"row count mismatch: Final_data {len(fd)} vs feature matrix {len(fm)}")
    aligned = (np.allclose(pd.to_numeric(fd["log Kd ([-])"], errors="coerce").values,
                           pd.to_numeric(fm["log_Kd"], errors="coerce").values)
               and (fd["PFAS (abreviation)"].values == fm["PFAS_name"].values).all())
    if not aligned:
        raise RuntimeError("Final_data and feature matrix are not row-aligned")
    print("[INFO] Final_data <-> feature matrix row alignment verified")

    sub = (fd[["PFAS (abreviation)", "PFAS (Subfamily)"]]
           .drop_duplicates()
           .rename(columns={"PFAS (abreviation)": "PFAS_name",
                            "PFAS (Subfamily)": "subfamily"}))
    fm = fm.merge(sub, on="PFAS_name", how="left")
    fm["group"] = np.where(fm["subfamily"].isin(MAIN_SUBFAMILIES), "MAIN", "NOVEL")
    if fm["subfamily"].isna().any():
        missing = sorted(fm.loc[fm["subfamily"].isna(), "PFAS_name"].unique())
        print(f"[WARN] no subfamily for: {missing}")

    # --- pKa / charge-density arm (from the source compilation) -------------
    pka_map = {
        "pKa1 ([-])": "pKa1",
        "pKa2 ([-])": "pKa2",
        "net charge density ([C/g])": "net_charge_density",
        "f(+) ([-])": "f_cation",
        "f(+-) ([-])": "f_zwitter",
        "f(-) ([-])": "f_anion",
        "f (0) ([-])": "f_neutral",
        "charge [+] / mol ([C/mol])": "charge_pos_per_mol",
        "charge [-] / mol ([C/mol])": "charge_neg_per_mol",
    }
    for src, dst in pka_map.items():
        if src not in fd.columns:
            raise RuntimeError(f"source compilation lacks column {src!r}")
        fm[dst] = pd.to_numeric(fd[src], errors="coerce").values

    # --- T1 block ------------------------------------------------------------
    t1_meta = {"t1_charge_method", "t1_n_conformers", "t1_conformer_cv_max"}
    t1_cols = [c for c in t1.columns if c.startswith("t1_") and c not in t1_meta]

    # pre-registered instability rule: drop T1 features whose median conformer
    # CV exceeds the threshold (they would inject conformer noise).
    stab_path = os.path.join(DATA_PAPER, "t1_conformer_stability.csv")
    excluded = []
    if os.path.exists(stab_path):
        stab = pd.read_csv(stab_path)
        med_cv = stab.groupby("feature")["cv"].median()
        unstable = sorted(med_cv[med_cv > CV_UNSTABLE_THRESHOLD].index.tolist())
        excluded = [c for c in unstable if c in t1_cols]
        print(f"[INFO] conformer-unstable T1 features excluded (median CV > "
              f"{CV_UNSTABLE_THRESHOLD}): {excluded}")
    else:
        print(f"[WARN] {stab_path} missing -> no instability filtering applied")

    t1_used = [c for c in t1_cols if c not in excluded]
    fm = fm.merge(t1[["PFAS_name"] + t1_used], on="PFAS_name", how="left")
    if fm[t1_used].isna().all(axis=1).any():
        print("[WARN] some rows have no T1 features")
    return fm, t1_used, excluded


def loo_compound(fm, feature_cols, target="log_Kd"):
    """Leave-one-PFAS-out predictions. Returns (y_true, y_pred).

    Folds are fitted in parallel using **threads** (not processes): XGBoost
    releases the GIL during training, so threads give the same speed-up while
    sharing a single copy of the feature matrix. The process-based backend
    spawned 8 workers that each held their own copy of the matrix (~200-800 MB
    RSS each) and exhausted the machine's memory.
    Each XGBoost model keeps n_jobs=1, so results are identical to a
    sequential run.
    """
    from joblib import Parallel, delayed

    y = fm[target].values
    names = fm["PFAS_name"].values
    X = fm[feature_cols].values.astype(float)

    def fit_fold(compound):
        test = names == compound
        train = ~test
        model = make_xgb()
        model.fit(X[train], y[train])
        return test, model.predict(X[test])

    results = Parallel(n_jobs=min(4, os.cpu_count() or 1), prefer="threads")(
        delayed(fit_fold)(c) for c in pd.unique(names))
    pred = np.zeros(len(fm))
    for test, p in results:
        pred[test] = p
    return y, pred


def per_compound_table(fm, y, pred, label):
    rows = []
    for compound, grp in fm.groupby("PFAS_name"):
        yy = y[grp.index.values]
        pp = pred[grp.index.values]
        n = len(yy)
        ss_res = float(((yy - pp) ** 2).sum())
        ss_tot = float(((yy - yy.mean()) ** 2).sum())
        r2 = (1 - ss_res / ss_tot) if (n >= 3 and ss_tot > 0) else np.nan
        pearson = (np.corrcoef(yy, pp)[0, 1]
                   if n >= 4 and yy.std() > 0 and pp.std() > 0 else np.nan)
        rows.append({
            "model": label,
            "PFAS_name": compound,
            "subfamily": grp["subfamily"].iloc[0],
            "group": grp["group"].iloc[0],
            "n": n,
            "r2": r2,
            "rmse": float(np.sqrt(np.mean((yy - pp) ** 2))),
            "mae": float(np.mean(np.abs(yy - pp))),
            "pearson_r": pearson,
        })
    return pd.DataFrame(rows)


def pooled_r2(y, p):
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0:
        return float("nan")
    return 1 - ss_res / ss_tot


def bootstrap_delta(y, p_base, p_t1, compounds, n_boot=BOOTSTRAP_N, seed=RNG_SEED):
    """Compound-level bootstrap of the pooled-R2 difference (B2D+T1 minus B2D)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(compounds)
    idx_by_compound = {c: np.where(compounds == c)[0] for c in uniq}
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_compound[c] for c in pick])
        d = pooled_r2(y[idx], p_t1[idx]) - pooled_r2(y[idx], p_base[idx])
        if np.isfinite(d):
            deltas.append(d)
    if len(deltas) < 10:
        return float("nan"), (float("nan"), float("nan"))
    return float(np.mean(deltas)), (float(np.percentile(deltas, 2.5)),
                                    float(np.percentile(deltas, 97.5)))


def shap_comparison(fm, arms):
    """Mean |SHAP| for every feature set on an identical 80/20 split."""
    from sklearn.model_selection import train_test_split
    import shap

    y = fm["log_Kd"].values
    out = {}
    for label, cols in arms.items():
        X = fm[cols].values.astype(float)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        model = make_xgb()
        model.fit(Xtr, ytr)
        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(Xte))
        imp = np.abs(sv).mean(axis=0)
        out[label] = pd.DataFrame({"feature": cols, "mean_abs_shap": imp})
    return out


# ---------------------------------------------------------------------------
def main():
    fm, t1_cols, t1_excluded = load_inputs()
    feature_cols_base = [c for c in fm.columns if c not in NON_FEATURE
                         and c not in t1_cols
                         and c not in PKA_ARM_FEATURES
                         and c not in ("subfamily", "group")
                         and fm[c].dtype != object]
    arms = {
        "B2D": feature_cols_base,
        "B2D+T1": feature_cols_base + t1_cols,
        "B2D+pKa": feature_cols_base + PKA_ARM_FEATURES,
    }
    print(f"[INFO] B2D features: {len(feature_cols_base)} | T1 added: {len(t1_cols)} "
          f"(excluded {len(t1_excluded)}) | pKa arm: {len(PKA_ARM_FEATURES)}")
    print(f"[INFO] compounds: {fm['PFAS_name'].nunique()} | "
          f"MAIN rows: {(fm['group']=='MAIN').sum()} | NOVEL rows: {(fm['group']=='NOVEL').sum()}")

    y = fm["log_Kd"].values
    preds, tabs = {}, {}
    for label, cols in arms.items():
        y_arm, p_arm = loo_compound(fm, cols)
        assert np.allclose(y, y_arm)
        preds[label] = p_arm
        tabs[label] = per_compound_table(fm, y, p_arm, label)
        # persist each arm immediately so a later failure cannot cost a re-fit
        pd.DataFrame({"PFAS_name": fm["PFAS_name"].values, "group": fm["group"].values,
                      "log_Kd": y, f"pred_{label}": p_arm}).to_csv(
            os.path.join(DATA_PAPER, f"s0_predictions_{label.replace('+', '_')}.csv"),
            index=False)
    p_base, p_t1, p_pka = preds["B2D"], preds["B2D+T1"], preds["B2D+pKa"]

    merged = tabs["B2D"].merge(tabs["B2D+T1"], on=["PFAS_name", "subfamily", "group", "n"],
                                suffixes=("_base", "_t1"))
    pka_arm = (tabs["B2D+pKa"][["PFAS_name", "r2", "rmse", "mae", "pearson_r"]]
               .rename(columns={"r2": "r2_pka", "rmse": "rmse_pka",
                                "mae": "mae_pka", "pearson_r": "pearson_r_pka"}))
    merged = merged.merge(pka_arm, on="PFAS_name", how="left")
    merged["delta_r2"] = merged["r2_t1"] - merged["r2_base"]
    merged["delta_rmse"] = merged["rmse_t1"] - merged["rmse_base"]
    merged["delta_mae"] = merged["mae_t1"] - merged["mae_base"]
    merged["delta_pearson_r"] = merged["pearson_r_t1"] - merged["pearson_r_base"]
    merged["delta_r2_pka"] = merged["r2_pka"] - merged["r2_base"]

    # ---- pooled + group metrics -------------------------------------------
    metrics = {}
    for label, p in preds.items():
        metrics[label] = {"pooled_r2": pooled_r2(y, p),
                          "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
                          "mae": float(np.mean(np.abs(y - p)))}
        for g in ("MAIN", "NOVEL"):
            m = (fm["group"] == g).values
            metrics[f"{label}::{g}"] = {
                "pooled_r2": pooled_r2(y[m], p[m]),
                "rmse": float(np.sqrt(np.mean((y[m] - p[m]) ** 2))),
                "n_rows": int(m.sum()),
                "n_compounds": int(fm.loc[m, "PFAS_name"].nunique())}

    mean_delta, ci = bootstrap_delta(y, p_base, p_t1, fm["PFAS_name"].values)
    mean_delta_pka, ci_pka = bootstrap_delta(y, p_base, p_pka, fm["PFAS_name"].values)

    # ---- statistical test on per-compound RMSE -----------------------------
    from scipy.stats import wilcoxon
    pairs = merged.dropna(subset=["rmse_base", "rmse_t1"])
    try:
        stat, pval = wilcoxon(pairs["rmse_t1"], pairs["rmse_base"])
    except ValueError:
        stat, pval = np.nan, np.nan
    rmse_better = int((pairs["delta_rmse"] < 0).sum())
    try:
        stat_pka, pval_pka = wilcoxon(pairs["rmse_pka"], pairs["rmse_base"])
    except ValueError:
        stat_pka, pval_pka = np.nan, np.nan

    # ---- SHAP comparison ----------------------------------------------------
    shap_tables = shap_comparison(fm, arms)
    shap_share = {}
    for label, tbl in shap_tables.items():
        tot = float(tbl["mean_abs_shap"].sum())
        electro = float(tbl.loc[tbl["feature"].isin(ELECTROSTATIC_FEATURES), "mean_abs_shap"].sum())
        size = float(tbl.loc[tbl["feature"].isin(SIZE_FEATURES), "mean_abs_shap"].sum())
        pka = float(tbl.loc[tbl["feature"].isin(PKA_ARM_FEATURES), "mean_abs_shap"].sum())
        shap_share[label] = {"electrostatic_share": electro / tot,
                             "size_share": size / tot,
                             "pka_share": pka / tot,
                             "electrostatic_abs": electro,
                             "total_abs": tot}
        tbl.to_csv(os.path.join(DATA_PAPER, f"s0_shap_{label.replace('+','_')}.csv"), index=False)

    # ---- verdicts -----------------------------------------------------------
    main_grp = merged[merged["group"] == "MAIN"]
    novel_grp = merged[merged["group"] == "NOVEL"]
    main_mean_dr2 = float(main_grp["delta_r2"].mean())
    novel_gain = novel_grp[(novel_grp["delta_r2"] >= 0.15)]
    n_novel_gain = int(len(novel_gain))

    sse_base = float(((y - p_base) ** 2).sum())
    sse_t1 = float(((y - p_t1) ** 2).sum())
    novel_mask = (fm["group"] == "NOVEL").values
    sse_improvement_total = sse_base - sse_t1
    sse_improvement_novel = float(((y - p_base)[novel_mask] ** 2).sum()
                                   - ((y - p_t1)[novel_mask] ** 2).sum())

    p1_pass = abs(main_mean_dr2) < 0.02
    p2_pass = n_novel_gain >= 3
    p3_pass = ((sse_improvement_total <= 0)
               or (sse_improvement_novel / (abs(sse_improvement_total) + 1e-9) >= 0.5))
    p4_pass = (shap_share["B2D+T1"]["electrostatic_share"]
               > shap_share["B2D"]["electrostatic_share"])
    # P5': can MMFF-based electrostatics substitute for pKa-based speciation?
    p5_pass = (metrics["B2D+T1::NOVEL"]["pooled_r2"]
               >= metrics["B2D+pKa::NOVEL"]["pooled_r2"] - 0.02)

    verdicts = {
        "P1_main_series_unchanged": {"pass": bool(p1_pass),
                                     "mean_delta_r2_MAIN": main_mean_dr2,
                                     "criterion": "|mean delta R2 (MAIN)| < 0.02"},
        "P2_novel_group_improves": {"pass": bool(p2_pass),
                                    "n_compounds_delta_r2_ge_0.15": n_novel_gain,
                                    "compounds": sorted(novel_gain["PFAS_name"].tolist()),
                                    "criterion": ">=3 compounds with delta R2 >= +0.15"},
        "P3_gain_concentrated_in_novel": {"pass": bool(p3_pass),
                                          "share_of_sse_improvement_from_NOVEL":
                                              float(sse_improvement_novel / (abs(sse_improvement_total) + 1e-9)),
                                          "sse_base": sse_base, "sse_t1": sse_t1},
        "P4_electrostatic_shap_share_up": {"pass": bool(p4_pass),
                                           "share_B2D": shap_share["B2D"]["electrostatic_share"],
                                           "share_B2D+T1": shap_share["B2D+T1"]["electrostatic_share"]},
        "P5_mmff_electrostatics_match_pka_arm": {"pass": bool(p5_pass),
                                                  "novel_r2_B2D+T1": metrics["B2D+T1::NOVEL"]["pooled_r2"],
                                                  "novel_r2_B2D+pKa": metrics["B2D+pKa::NOVEL"]["pooled_r2"],
                                                  "criterion": "MMFF arm within 0.02 R2 of pKa arm on NOVEL group"},
    }
    overall_pass = p1_pass and p2_pass

    # ---- write outputs ------------------------------------------------------
    merged.sort_values("delta_r2", ascending=False).to_csv(
        os.path.join(DATA_PAPER, "s0_per_compound.csv"), index=False)

    summary = {
        "stage": "S0",
        "spec": "docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md",
        "n_rows": int(len(fm)),
        "n_compounds": int(fm["PFAS_name"].nunique()),
        "n_features": {k: len(v) for k, v in arms.items()},
        "t1_features_excluded_unstable": t1_excluded,
        "metrics": metrics,
        "bootstrap_pooled_r2_delta_mean": mean_delta,
        "bootstrap_pooled_r2_delta_ci95": list(ci),
        "bootstrap_pooled_r2_delta_mean_vs_pka": mean_delta_pka,
        "bootstrap_pooled_r2_delta_ci95_vs_pka": list(ci_pka),
        "wilcoxon_rmse_t1_vs_base": {"statistic": float(stat), "p_value": float(pval),
                                      "n_pairs": int(len(pairs)),
                                      "n_compounds_improved": rmse_better},
        "wilcoxon_rmse_pka_vs_base": {"statistic": float(stat_pka), "p_value": float(pval_pka)},
        "shap": shap_share,
        "verdicts": verdicts,
        "decision": ("PROCEED to S1 (xtb T2 quantum layer)" if overall_pass
                     else "STOP / DOWNGRADE: P2 not met -> deliverable-only paper (S-A + S-B), no computational chemistry"),
    }
    with open(os.path.join(DATA_PAPER, "s0_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    # ---- console report -----------------------------------------------------
    print("\n" + "=" * 78)
    print("S0 DIAGNOSTIC — does the T1 computational-chemistry block extend the")
    print("reliable prediction domain of the PFAS soil-Kd model?")
    print("=" * 78)
    print("\n[POOLED, leave-one-PFAS-out]")
    for k in ("B2D", "B2D+T1", "B2D+pKa"):
        print(f"  {k:10s} R2 = {metrics[k]['pooled_r2']:.4f}   RMSE = {metrics[k]['rmse']:.4f}")
    print(f"  bootstrap delta pooled R2 (T1 vs base)   = {mean_delta:+.4f} "
          f"(95% CI {ci[0]:+.4f} .. {ci[1]:+.4f})")
    print(f"  bootstrap delta pooled R2 (pKa vs base)  = {mean_delta_pka:+.4f} "
          f"(95% CI {ci_pka[0]:+.4f} .. {ci_pka[1]:+.4f})")
    print(f"  Wilcoxon per-compound RMSE T1 vs base: p = {pval:.4g}  "
          f"({rmse_better}/{len(pairs)} compounds improved)")
    print(f"  Wilcoxon per-compound RMSE pKa vs base: p = {pval_pka:.4g}")

    print("\n[BY GROUP]")
    for g in ("MAIN", "NOVEL"):
        sub = merged[merged["group"] == g]
        cells = "   ".join(
            f"{k}={metrics[f'{k}::{g}']['pooled_r2']:.3f}" for k in ("B2D", "B2D+T1", "B2D+pKa"))
        print(f"  {g:6s} n_comp={metrics[f'B2D::{g}']['n_compounds']:2d}  {cells}   "
              f"mean per-compound dR2(T1) = {sub['delta_r2'].mean():+.3f}")

    print("\n[PER-COMPOUND DELTAS, sorted by delta R2]")
    show = merged.sort_values("delta_r2", ascending=False)[
        ["PFAS_name", "subfamily", "group", "n", "r2_base", "r2_t1", "delta_r2",
         "r2_pka", "delta_rmse"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    print("\n[SHAP shares]")
    for k in ("B2D", "B2D+T1", "B2D+pKa"):
        print(f"  {k:10s} electrostatic={shap_share[k]['electrostatic_share']*100:5.1f}%  "
              f"size={shap_share[k]['size_share']*100:5.1f}%  "
              f"pKa/charge-density={shap_share[k]['pka_share']*100:5.1f}%")
    print("  top-10 (B2D+T1):")
    for rec in shap_tables["B2D+T1"].sort_values("mean_abs_shap", ascending=False).head(10).itertuples():
        print(f"    {rec.feature:22s} {rec.mean_abs_shap:.4f}")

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
