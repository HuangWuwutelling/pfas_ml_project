#!/usr/bin/env python3
"""
paper_25_external_arm_controls.py
==================================
Repeat the feature-count-matched control comparison on the two independent
compilations (Xie et al. 2024 and Fu et al. 2025).

Why this exists. The in-sample diagnostic (paper_15 / review_audit_controls)
showed that the apparent penalty of the 32 static three-dimensional and
electrostatic descriptors was reproduced exactly by 32 signal-free columns, so
it was a feature-count effect rather than a property of those descriptors. The
same trap could still be at work in the cross-compilation benchmarks, where a
parsimonious model was reported to transfer better than the full model. This
script tests that claim directly.

Three experiments.

  E1  Xie: how the full model performs as a function of how many molecular
      descriptors it needs, under the two imputation treatments in use
      (zero-fill, as in paper_10; training-set medians, as in paper_11).
  E2  both compilations: the four arms (baseline, simplified, baseline plus 32
      signal-free columns, simplified plus 32 signal-free columns), so that
      any advantage of the parsimonious arm can be attributed.
  E3  Fu: the full four-arm comparison of the in-sample diagnostic, replicated
      on an independent compilation whose descriptors are all computable.

Every model is trained on the same 1,227-row compilation with the
external-validation hyperparameters used by paper_10 and paper_11
(500 estimators, depth 4, learning rate 0.05, seed 42, single-threaded).

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/paper_25_external_arm_controls.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FEATURE_MATRIX, NON_FEATURE  # noqa: E402

RNG_SEED = 42
NULL_BLOCK = 32
EXTERNAL_PARAMS = dict(n_estimators=500, max_depth=4, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, random_state=RNG_SEED,
                       n_jobs=1)
SIMPLIFIED = ["MolWt", "Corg_%", "pH", "CEC"]
OUT_CSV = os.path.join(DATA_PAPER, "external_arm_controls.csv")
OUT_JSON = os.path.join(DATA_PAPER, "external_arm_controls.json")


# ---------------------------------------------------------------------------
def training_frame():
    fm = pd.read_csv(FEATURE_MATRIX)
    feats = [c for c in fm.columns if c not in NON_FEATURE]
    return fm, feats


def null_block(fm, cols, seed=RNG_SEED):
    """Signal-free copies of `cols`: values permuted across rows.

    They keep the marginal distributions of the original descriptors but carry
    no molecule-property relation, so they are a count-matched null control.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for i, c in enumerate(cols):
        values = pd.to_numeric(fm[c], errors="coerce").values.copy()
        rng.shuffle(values)
        out[f"null_{i:02d}_{c}"] = values
    return out


def fit_predict(fm, feats, y, external, fill):
    """Train on the compilation, predict for an external frame.

    `external` is a DataFrame whose columns are the model's features;
    missing values are filled with `fill` ('zero' or 'train_median').
    """
    X = fm[feats].values.astype(float)
    model = xgb.XGBRegressor(**EXTERNAL_PARAMS)
    model.fit(X, y)
    medians = fm[feats].median(numeric_only=True)
    Xe = external.reindex(columns=feats)
    if fill == "zero":
        Xe = Xe.fillna(0.0)
    elif fill == "train_median":
        Xe = Xe.fillna(medians)
    else:
        raise ValueError(f"unknown fill {fill!r}")
    pred = model.predict(Xe.values.astype(float))
    return pred


def evaluate(y, pred):
    mask = np.isfinite(pred) & np.isfinite(y)
    y, p = y[mask], pred[mask]
    return {"n_scored": int(mask.sum()), "r2": round(float(r2_score(y, p)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 4)}


def xie_frame(path):
    d = pd.read_csv(path)
    d = d.rename(columns={"Corg_%": "Corg_%"})
    d["foc"] = pd.to_numeric(d["Corg_%"], errors="coerce") / 100.0
    return d


def fu_frame(path, desc_path):
    """External frame with the 234 training features for the Fu compilation."""
    fu = pd.read_csv(path)
    desc = pd.read_csv(desc_path)
    desc_cols = [c for c in desc.columns if c not in ("PFAS types", "Smiles")]
    lookup = desc.set_index("PFAS types")[desc_cols]
    rows = []
    for _, r in fu.iterrows():
        row = {}
        soc = pd.to_numeric(r.get("SOC"), errors="coerce")
        row["Corg_%"] = soc
        row["foc"] = soc / 100.0 if pd.notna(soc) else np.nan
        for c in ("CEC", "Sand", "Silt", "Clay", "pH"):
            row[c] = pd.to_numeric(r.get(c), errors="coerce")
        row["Fe_g_kg"] = np.nan
        row["Al_g_kg"] = np.nan
        pfas = r.get("PFAS types")
        if pfas in lookup.index:
            for dc in desc_cols:
                row[dc] = lookup.loc[pfas, dc]
        else:
            for dc in desc_cols:
                row[dc] = np.nan
        rows.append(row)
    out = pd.DataFrame(rows, index=fu.index)
    out["_has_desc"] = fu["PFAS types"].isin(lookup.index).values
    return out, fu


def main():
    fm, feats = training_frame()
    y = fm["log_Kd"].values.astype(float)
    mol_feats = [c for c in feats if c not in
                 ("Corg_%", "foc", "pH", "Sand", "Silt", "Clay", "CEC",
                  "Fe_g_kg", "Al_g_kg")]
    soil_feats = ["Corg_%", "foc", "pH", "Sand", "Silt", "Clay", "CEC",
                  "Fe_g_kg", "Al_g_kg"]
    rows = []
    summary = {}

    # ---------------------------------------------------------------- E1: Xie
    xie = xie_frame(os.path.join(DATA_PAPER, "kd_external_validation_xie2024.csv"))
    xie_dis = xie_frame(os.path.join(DATA_PAPER,
                                      "kd_external_validation_xie2024_disjoint.csv"))
    for fill in ("zero", "train_median"):
        for k in (1, 4, 10, 25, 50, 100, len(mol_feats)):
            use = soil_feats + mol_feats[:k]
            pred = fit_predict(fm, use, y, xie, fill)
            rec = {"experiment": "E1_xie_k_curve", "compilation": "Xie2024",
                   "treatment": fill, "arm": f"soil+{k}_molecular",
                   "n_molecular": k, "n_features": len(use)}
            rec.update(evaluate(xie["log_Kd"].values, pred))
            rows.append(rec)
            pred_dis = fit_predict(fm, use, y, xie_dis, fill)
            rec_d = dict(rec)
            rec_d["subset"] = "disjoint"
            rec_d.update(evaluate(xie_dis["log_Kd"].values, pred_dis))
            rows.append(rec_d)
            print(f"[E1] Xie {fill:12s} k={k:3d} -> R2 {rec['r2']:+.4f} "
                  f"(n={rec['n_scored']})")

    # ------------------------------------------------- E2: four arms, both
    xie_sets = {"Xie2024": xie, "Xie2024_disjoint": xie_dis}
    fu, fu_raw = fu_frame(os.path.join(DATA_PAPER, "kd_fu2025_external_validation.csv"),
                           os.path.join(DATA_PAPER, "descriptors_fu2025.csv"))
    fu_dis, _ = fu_frame(os.path.join(DATA_PAPER, "kd_fu2025_disjoint_validation.csv"),
                          os.path.join(DATA_PAPER, "descriptors_fu2025.csv"))
    fu_sets = {"Fu2025": fu, "Fu2025_disjoint": fu_dis}
    y_fu = fu_raw["logKd"].values.astype(float)
    y_fu_dis = pd.read_csv(os.path.join(DATA_PAPER,
                                       "kd_fu2025_disjoint_validation.csv"))["logKd"].values.astype(float)

    null_mid = list(np.random.default_rng(RNG_SEED).choice(mol_feats, NULL_BLOCK, replace=False))
    null_small = list(np.random.default_rng(RNG_SEED + 1).choice(mol_feats, NULL_BLOCK, replace=False))
    fm_null = fm.copy()
    for c, v in null_block(fm, null_mid).items():
        fm_null[c] = v
    for c, v in null_block(fm, null_small).items():
        fm_null[c] = v

    arms = {
        "baseline_234": (fm, feats),
        "simplified_4": (fm, SIMPLIFIED),
        "baseline_plus32_null": (fm_null, feats + [f"null_{i:02d}_{c}"
                                                  for i, c in enumerate(null_mid)]),
        "simplified_plus32_null": (fm_null, SIMPLIFIED + [f"null_{i:02d}_{c}"
                                                           for i, c in enumerate(null_small)]),
    }
    for name, (train_frame, train_feats) in arms.items():
        for fill in ("zero", "train_median"):
            pred = fit_predict(train_frame, train_feats, y, xie, fill)
            rec = {"experiment": "E2_xie_arms", "compilation": "Xie2024",
                   "treatment": fill, "arm": name, "n_features": len(train_feats)}
            rec.update(evaluate(xie["log_Kd"].values, pred))
            rows.append(rec)
            print(f"[E2] Xie {fill:12s} {name:22s} -> R2 {rec['r2']:+.4f}")
        for subset, frame, yv in (("Fu2025", fu, y_fu), ("Fu2025_disjoint", fu_dis, y_fu_dis)):
            frame2 = frame.copy()
            for c in [f"null_{i:02d}_{cc}" for i, cc in enumerate(null_mid)] + \
                     [f"null_{i:02d}_{cc}" for i, cc in enumerate(null_small)]:
                frame2[c] = np.nan
            pred = fit_predict(train_frame, train_feats, y, frame2, "train_median")
            rec = {"experiment": "E2_fu_arms", "compilation": subset,
                   "treatment": "train_median", "arm": name,
                   "n_features": len(train_feats)}
            rec.update(evaluate(yv, pred))
            rows.append(rec)
            print(f"[E2] {subset:16s} {name:22s} -> R2 {rec['r2']:+.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    summary = {
        "stage": "S2b-cross-compilation controls",
        "spec": "docs/superpowers/specs/2026-12-20-v2-hostile-review-design.md",
        "n_training_rows": int(len(fm)),
        "external_hyperparameters": EXTERNAL_PARAMS,
        "arms": {k: len(v[1]) for k, v in arms.items()},
        "xie_k_curve": rows[:14],
        "headline": {},
    }
    # headline comparisons
    def pick(compilation, treatment, arm):
        for r in rows:
            if (r["compilation"] == compilation and r["treatment"] == treatment
                    and r["arm"] == arm):
                return r["r2"]
        return None

    summary["headline"] = {
        "xie_zero_fill_baseline": pick("Xie2024", "zero", "baseline_234"),
        "xie_zero_fill_simplified": pick("Xie2024", "zero", "simplified_4"),
        "xie_median_baseline": pick("Xie2024", "train_median", "baseline_234"),
        "xie_median_simplified": pick("Xie2024", "train_median", "simplified_4"),
        "fu_baseline": pick("Fu2025", "train_median", "baseline_234"),
        "fu_simplified": pick("Fu2025", "train_median", "simplified_4"),
        "fu_baseline_plus32_null": pick("Fu2025", "train_median", "baseline_plus32_null"),
        "fu_simplified_plus32_null": pick("Fu2025", "train_median", "simplified_plus32_null"),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("\n[HEADLINE]")
    for k, v in summary["headline"].items():
        print(f"  {k:32s} {v}")
    print(f"[DONE] {OUT_CSV}")
    print(f"[DONE] {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
