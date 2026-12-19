"""
paper_19_loo_study.py
=====================
Stage S2b of the paper redesign (spec: docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md).

**Empirical counterpart of the variance decomposition (S2a)**.

S2a showed that 14.7% of the total variance in published PFAS log Kd values
(14.7% -> 8.5% after the known soil covariates are removed) sits at the level
of the *primary study*, i.e. between laboratories and protocols. A model that
sees only molecular structure and measured soil properties cannot learn that
component. This script measures what that costs in predictive performance.

Protocol
--------
Leave-one-STUDY-out (47 folds): for each primary study, all of its rows are
held out and the model is trained on the rows of the other 46 studies. This
simulates the realistic use case for a screening model - predicting sorption
in a soil/laboratory setting that was never represented in the training data.

The same two model configurations used throughout the project are evaluated:
  * full   : 234 features (225 molecular + 9 soil)
  * simpl. : 4 features (MolWt + Corg + pH + CEC)

Results are compared with the already-computed leave-one-PFAS-out pooled R²
(random-split R2 = 0.870 is the optimistic reference).

Outputs
-------
data/paper/loo_study_results.csv        per-study predictions and metrics
data/paper/loo_study_summary.json       pooled metrics and comparison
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

from joblib import Parallel, delayed  # noqa: E402


def loo_group(fm, feature_cols, group_values, target="log_Kd", n_jobs=4):
    """Leave-one-group-out predictions (groups given by an explicit label array)."""
    y = fm[target].values
    X = fm[feature_cols].values.astype(float)
    labels = np.asarray(group_values)

    def fit_fold(label):
        test = labels == label
        model = make_xgb()
        model.fit(X[~test], y[~test])
        return test, model.predict(X[test])

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(fit_fold)(g) for g in pd.unique(labels))
    pred = np.zeros(len(fm))
    for test, p in results:
        pred[test] = p
    return y, pred


def pooled_r2(y, p):
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float("nan") if ss_tot <= 0 else 1 - ss_res / ss_tot


def lab_effect_from_residuals(resid, studies):
    """Realised lab effect in the LOO-study experiment.

    The per-study mean residual of a leave-one-study-out model is an
    estimate of that laboratory's systematic offset. Its variance is

        Var(mean residual_i) = sigma_lab^2 + sigma_e^2 / n_i

    so the implied lab-effect variance is Var(mean residual) minus the noise
    contribution sigma_e^2 * mean(1/n_i). This provides an *independent*
    check of the REML variance-components estimate (S2a): the LOO-study
    model already has the soil covariates, so it should reproduce the
    "after covariates" REML value rather than the total-variance one.
    """
    resid = np.asarray(resid)
    studies = np.asarray(studies)
    df = pd.DataFrame({"r": resid, "s": studies})
    a = df.groupby("s")["r"].mean()
    n = df.groupby("s")["r"].size()
    sigma2_e = float((resid ** 2).sum() / len(resid))
    var_a = float(a.var(ddof=1))
    correction = sigma2_e * float(np.mean(1.0 / n.values))
    return {
        "var_per_study_mean_residual": var_a,
        "noise_correction": correction,
        "implied_lab_effect_variance": var_a - correction,
        "residual_sd": float(np.sqrt(sigma2_e)),
        "per_study_bias_sd": float(a.std(ddof=1)),
        "per_study_bias_min": float(a.min()),
        "per_study_bias_max": float(a.max()),
        "n_studies_abs_bias_gt_0_3": int((a.abs() > 0.3).sum()),
        "n_studies": int(len(a)),
        "bias_table": a.reset_index().rename(columns={"r": "mean_residual", "s": "study"}),
    }


def main():
    fm = pd.read_csv(FEATURE_MATRIX)
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)
    assert len(fd) == len(fm)

    study = (fd["First author (name)"].astype(str) + "|" +
             fd["publication (year)"].astype(str)).values
    base_cols = [c for c in fm.columns if c not in NON_FEATURE
                 and fm[c].dtype != object]
    arms = {
        "full_234": base_cols,
        "simplified_4": ["MolWt", "Corg_%", "pH", "CEC"],
    }
    print(f"[INFO] n = {len(fm)} | studies = {len(set(study))} | "
          f"rows per study: min {pd.Series(study).value_counts().min()}, "
          f"median {pd.Series(study).value_counts().median():.0f}, "
          f"max {pd.Series(study).value_counts().max()}")

    y = fm["log_Kd"].values
    results = {}
    for label, cols in arms.items():
        y_arm, pred = loo_group(fm, cols, study)
        assert np.allclose(y, y_arm)
        results[label] = pred
        pd.DataFrame({"PFAS_name": fm["PFAS_name"].values, "study": study,
                      "log_Kd": y, f"pred_{label}": pred}).to_csv(
            os.path.join(DATA_PAPER, f"loo_study_predictions_{label}.csv"), index=False)
        print(f"[INFO] {label}: LOO-study done", flush=True)

    # ---- per-study metrics -------------------------------------------------
    rows = []
    for s in pd.unique(study):
        m = study == s
        yy = y[m]
        rec = {"study": s, "n": int(m.sum()),
               "n_compounds": int(fm.loc[m, "PFAS_name"].nunique())}
        for label, pred in results.items():
            p = pred[m]
            ss_res = float(((yy - p) ** 2).sum())
            ss_tot = float(((yy - yy.mean()) ** 2).sum())
            rec[f"r2_{label}"] = (1 - ss_res / ss_tot) if (len(yy) >= 3 and ss_tot > 0) else np.nan
            rec[f"rmse_{label}"] = float(np.sqrt(np.mean((yy - p) ** 2)))
        rows.append(rec)
    per_study = pd.DataFrame(rows).sort_values("n", ascending=False)
    per_study.to_csv(os.path.join(DATA_PAPER, "loo_study_results.csv"), index=False)

    metrics = {}
    for label, pred in results.items():
        metrics[label] = {
            "pooled_r2": pooled_r2(y, pred),
            "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "mae": float(np.mean(np.abs(y - pred))),
            "median_per_study_rmse": float(per_study[f"rmse_{label}"].median()),
            "n_studies_with_r2": int(per_study[f"r2_{label}"].notna().sum()),
            "n_studies_r2_gt_0": int((per_study[f"r2_{label}"] > 0).sum()),
            "n_studies_r2_gt_0_5": int((per_study[f"r2_{label}"] > 0.5).sum()),
        }

    # ---- reference numbers already computed elsewhere -----------------------
    refs = {}
    for label, fname, key in (
            ("B2D_loo_compound", "s0_predictions_B2D.csv", "pred_B2D"),):
        path = os.path.join(DATA_PAPER, fname)
        if os.path.exists(path):
            d = pd.read_csv(path)
            refs[label] = {"pooled_r2": pooled_r2(d["log_Kd"].values, d[key].values),
                           "rmse": float(np.sqrt(np.mean((d["log_Kd"] - d[key]) ** 2)))}

    drop = {}
    for label in results:
        base = refs.get("B2D_loo_compound", {}).get("pooled_r2")
        if base is not None and label == "full_234":
            drop[label] = base - metrics[label]["pooled_r2"]
        elif label == "simplified_4":
            drop[label] = None

    # ---- realised lab effect in the LOO-study experiment --------------------
    resid_full = y - results["full_234"]
    lab = lab_effect_from_residuals(resid_full, study)
    bias = lab.pop("bias_table")
    bias["study"] = bias["study"].astype(str).str.encode("ascii", "replace").str.decode("ascii")
    bias = bias.merge(per_study[["study", "n", "n_compounds"]], on="study", how="left")
    bias = bias.sort_values("mean_residual")
    bias.to_csv(os.path.join(DATA_PAPER, "loo_study_per_study_bias.csv"), index=False)

    summary = {
        "stage": "S2b",
        "spec": "docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md",
        "protocol": "leave-one-primary-study-out (47 folds)",
        "n_rows": int(len(fm)),
        "n_studies": int(len(set(study))),
        "metrics": metrics,
        "reference_loo_compound": refs,
        "realised_lab_effect": lab,
        "reml_study_variance_reference": {
            "model1_total_variance": 0.1966,
            "model1_ci95": [0.1193, 0.4163],
            "model2_after_covariates": 0.1039,
            "note": ("the LOO-study model already uses the soil covariates, so it "
                     "should track the model-2 REML value"),
        },
        "random_split_reference": {"pooled_r2": 0.870, "note": "paper_03 test split"},
        "interpretation": {
            "study_level_variance_share_from_S2a": 0.147,
            "study_level_sd_log_units_from_S2a": 0.443,
            "note": ("LOO-study pooled R2 is the empirical price of transferring a model "
                     "to a laboratory/protocol that was never represented in training; "
                     "compare with LOO-compound (unseen compound, seen laboratories) "
                     "and the random split (both seen)"),
        },
    }
    with open(os.path.join(DATA_PAPER, "loo_study_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("\n" + "=" * 84)
    print("S2b — leave-one-STUDY-out validation (transfer to an unseen laboratory)")
    print("=" * 84)
    print("\n[POOLED]")
    for label, m in metrics.items():
        print(f"  {label:14s} R2 = {m['pooled_r2']:.4f}   RMSE = {m['rmse']:.4f}   "
              f"median per-study RMSE = {m['median_per_study_rmse']:.3f}")
    if refs:
        for label, m in refs.items():
            print(f"  [ref] {label:11s} R2 = {m['pooled_r2']:.4f}   RMSE = {m['rmse']:.4f}")
    print("  [ref] random 80/20 split  R2 = 0.870")
    print("\n[PER-STUDY, 20 largest studies]")
    show = per_study.head(20)[["study", "n", "n_compounds", "r2_full_234",
                                "rmse_full_234", "r2_simplified_4"]].copy()
    # study labels contain non-ASCII author names (e.g. "n" with tilde);
    # keep the console output ASCII-safe on Windows consoles
    show["study"] = show["study"].astype(str).str.encode("ascii", "replace").str.decode("ascii")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n[PER-STUDY R2 distribution, full model]")
    r2s = per_study["r2_full_234"].dropna()
    print(f"  studies with a defined R2: {len(r2s)} | R2 > 0: {(r2s > 0).sum()} | "
          f"R2 > 0.5: {(r2s > 0.5).sum()} | median {r2s.median():.3f}")

    print("\n[REALISED LAB EFFECT in the LOO-study experiment]")
    print(f"  variance of per-study mean residual = {lab['var_per_study_mean_residual']:.4f}")
    print(f"  noise correction sigma_e^2*mean(1/n) = {lab['noise_correction']:.4f}")
    print(f"  => implied lab-effect variance       = "
          f"{lab['implied_lab_effect_variance']:.4f}")
    print(f"  REML (model 1, total)                 = 0.1966  [0.1193, 0.4163]")
    print(f"  REML (model 2, after covariates)      = 0.1039")
    print(f"  per-study bias: sd {lab['per_study_bias_sd']:.3f} log units, "
          f"range {lab['per_study_bias_min']:+.3f} to {lab['per_study_bias_max']:+.3f}; "
          f"{lab['n_studies_abs_bias_gt_0_3']}/{lab['n_studies']} studies exceed 0.3")

    print("\n[DONE] loo_study_results.csv / loo_study_summary.json / "
          "loo_study_predictions_*.csv / loo_study_per_study_bias.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
