#!/usr/bin/env python3
"""
paper_24_review_analyses.py
============================
The statistical additions that the hostile review asked for (F2 items).

  F2-a  class-specific soil variance components: does the single pooled soil
        variance change the between-study share? (a generalisation of the REML
        fit in paper_18, with one soil variance per compound group)
  F2-b  sensitivity fit on the 24 compounds that were measured in more than
        one study, where the compound and study effects are separable
  F2-d  is the model usable for ranking? compare rank agreement for pairs
        measured in the same laboratory with pairs measured in different
        laboratories

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/paper_24_review_analyses.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FEATURE_MATRIX, FINAL_DATA  # noqa: E402
from paper_18_variance_decomposition import design_blocks, fit_reml  # noqa: E402

MAIN_SUBFAMILIES = {"PFCA", "PFSA", "FTOH"}
OUT_JSON = os.path.join(DATA_PAPER, "review_f2_analyses.json")


def load_frame():
    """Row-aligned measurement frame with compound, soil and study labels."""
    fm = pd.read_csv(FEATURE_MATRIX)
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)
    if len(fd) != len(fm):
        raise RuntimeError(f"row mismatch: {len(fd)} vs {len(fm)}")
    if not (fd["PFAS (abreviation)"].astype(str).values == fm["PFAS_name"].values).all():
        raise RuntimeError("Final_data and feature matrix are not row-aligned")
    out = fm.copy()
    out["study"] = (fd["First author (name)"].astype(str) + "|"
                    + fd["publication (year)"].astype(str)).values
    out["soil"] = (fd["First author (name)"].astype(str) + "|"
                   + fd["Sample name (tag)"].astype(str)).values
    sub = (fd[["PFAS (abreviation)", "PFAS (Subfamily)"]]
           .drop_duplicates("PFAS (abreviation)")
           .rename(columns={"PFAS (abreviation)": "PFAS_name",
                            "PFAS (Subfamily)": "subfamily"}))
    out = out.merge(sub, on="PFAS_name", how="left")
    out["group"] = np.where(out["subfamily"].isin(MAIN_SUBFAMILIES), "MAIN", "NOVEL")
    return out


def _fit(df, extra_soil_class=False):
    """Fit the crossed model; optionally with one soil variance per group."""
    y = pd.to_numeric(df["log_Kd"], errors="coerce").values
    if extra_soil_class:
        g = df["group"].values
        masks = {"MAIN": g == "MAIN", "NOVEL": g == "NOVEL"}
        soil_blocks = []
        for name in ("MAIN", "NOVEL"):
            labels = df["soil"].where(masks[name], "__other__").values
            soil_blocks.append(design_blocks([labels])[0])
        blocks = ([design_blocks([df["PFAS_name"].values])[0]]
                  + soil_blocks
                  + [design_blocks([df["study"].values])[0]])
    else:
        blocks = design_blocks([df["PFAS_name"].values, df["soil"].values,
                                df["study"].values])
    variances, _ = fit_reml(y, np.ones((len(y), 1)), blocks)
    total = variances.sum()
    names = (["compound", "soil_MAIN", "soil_NOVEL", "study"] if extra_soil_class
             else ["compound", "soil", "study"])
    parts = {n: {"variance": float(v), "share": float(v / total),
                 "sd": float(np.sqrt(v))} for n, v in zip(names, variances)}
    residual = {"variance": float(variances[-1]),
                "share": float(variances[-1] / total),
                "sd": float(np.sqrt(variances[-1]))}
    return dict(zip(names, variances)), parts, residual


def sensitivity_multi_study_compounds(df):
    """F2-b: refit on the compounds measured in more than one study."""
    studies_per_compound = df.groupby("PFAS_name")["study"].nunique()
    keep = studies_per_compound[studies_per_compound >= 2].index
    sub = df[df["PFAS_name"].isin(keep)].reset_index(drop=True)
    _, parts, resid = _fit(sub, extra_soil_class=False)
    return {
        "n_compounds_in_full_set": int(df["PFAS_name"].nunique()),
        "n_compounds_measured_in_multiple_studies": int(len(keep)),
        "n_compounds_measured_in_one_study": int(
            (studies_per_compound == 1).sum()),
        "n_rows": int(len(sub)),
        "n_studies": int(sub["study"].nunique()),
        "n_soils": int(sub["soil"].nunique()),
        "components": parts,
        "residual": resid,
    }


def class_specific_soil_variance(df):
    """F2-a: one soil variance per compound group instead of one pooled value."""
    _, parts_pooled, resid_pooled = _fit(df, extra_soil_class=False)
    _, parts_class, resid_class = _fit(df, extra_soil_class=True)
    return {
        "pooled_soil_variance": parts_pooled["soil"]["variance"],
        "class_specific_soil_variance": {
            "MAIN": parts_class["soil_MAIN"]["variance"],
            "NOVEL": parts_class["soil_NOVEL"]["variance"]},
        "study_share_pooled": parts_pooled["study"]["share"],
        "study_share_class_specific": parts_class["study"]["share"],
        "components_pooled": parts_pooled,
        "components_class_specific": parts_class,
        "residual_pooled": resid_pooled,
        "residual_class_specific": resid_class,
    }


def ranking_validity(df=None):
    """F2-d: rank agreement for pairs measured within versus across laboratories."""
    path = os.path.join(DATA_PAPER, "loo_study_predictions_full_234.csv")
    loo = pd.read_csv(path)
    r_pred = loo["pred_full_234"].rank(method="average").values
    r_obs = loo["log_Kd"].rank(method="average").values
    study = loo["study"].to_numpy()
    n = len(loo)
    d_pred = r_pred[:, None] - r_pred[None, :]
    d_obs = r_obs[:, None] - r_obs[None, :]
    same = study[:, None] == study[None, :]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    out = {}
    for label, mask in (("same_laboratory", same & upper),
                        ("different_laboratories", (~same) & upper)):
        dp = d_pred[mask]
        do = d_obs[mask]
        rho = float(np.corrcoef(dp, do)[0, 1]) if len(dp) > 2 else float("nan")
        out[label] = {"n_pairs": int(mask.sum()), "rank_agreement_rho": round(rho, 4)}
    out["interpretation"] = (
        "rank agreement between predictions and observations, computed over "
        "within-laboratory and cross-laboratory pairs of the leave-one-study-out "
        "predictions; if the two agree, the model can rank compounds even though "
        "its absolute values carry a laboratory-level offset")
    return out


def held_out_study_size_stratification():
    """Does the headline leave-one-study-out value depend on tiny folds?

    A fold whose study contributed one or two rows leaves the model almost
    unchanged, so those folds are the ones most likely to flatter the result.
    """
    path = os.path.join(DATA_PAPER, "loo_study_predictions_full_234.csv")
    loo = pd.read_csv(path)
    loo["n_in_study"] = loo.groupby("study")["study"].transform("size")
    out = {}
    for label, lo, hi in (("studies_with_1_to_3_rows", 1, 3),
                          ("studies_with_4_to_15_rows", 4, 15),
                          ("studies_with_16_or_more_rows", 16, 10 ** 9)):
        m = (loo["n_in_study"] >= lo) & (loo["n_in_study"] <= hi)
        if not m.any():
            continue
        y = loo.loc[m, "log_Kd"].values
        p = loo.loc[m, "pred_full_234"].values
        out[label] = {"n_rows": int(m.sum()), "n_studies": int(loo.loc[m, "study"].nunique()),
                       "pooled_r2": round(1 - ((y - p) ** 2).sum()
                                          / ((y - y.mean()) ** 2).sum(), 4)}
    m = loo["n_in_study"] >= 4
    y = loo.loc[m, "log_Kd"].values
    p = loo.loc[m, "pred_full_234"].values
    out["all_studies_with_4_or_more_rows"] = {
        "n_rows": int(m.sum()), "n_studies": int(loo.loc[m, "study"].nunique()),
        "pooled_r2": round(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 4)}
    return out


def conformal_coverage():
    """Coverage of the published half-width under the two transfer regimes."""
    from _shared_config import conformal_q
    comp = pd.read_csv(os.path.join(DATA_PAPER, "s0_predictions_B2D.csv"))
    study = pd.read_csv(os.path.join(DATA_PAPER, "loo_study_predictions_full_234.csv"))
    rc = np.abs(comp["log_Kd"] - comp["pred_B2D"]).values
    rs = np.abs(study["log_Kd"] - study["pred_full_234"]).values
    q = conformal_q(rc, 0.10)
    return {
        "half_width": round(float(q), 4),
        "coverage_leave_one_compound_out": round(float((rc <= q).mean() * 100), 1),
        "coverage_leave_one_study_out": round(float((rs <= q).mean() * 100), 1),
        "half_width_needed_for_lab_transfer": round(float(np.percentile(rs, 90)), 4),
        "note": ("the published half-width is calibrated for compound transfer; "
                 "laboratory transfer needs a wider interval"),
    }


def main():
    df = load_frame()
    result = {
        "stage": "F2 (hostile review additions)",
        "sensitivity_multi_study_compounds": sensitivity_multi_study_compounds(df),
        "class_specific_soil_variance": class_specific_soil_variance(df),
        "ranking_validity": ranking_validity(df),
        "held_out_study_size_stratification": held_out_study_size_stratification(),
        "conformal_coverage": conformal_coverage(),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[DONE] {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
