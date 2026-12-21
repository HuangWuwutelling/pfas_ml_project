#!/usr/bin/env python3
"""
review_audit_controls.py
=========================
Audit B8 (feature-count control) and B14 (reference-soil sensitivity).

B8 - the four-arm comparison
----------------------------
The manuscript (results draft 3.5) compares four feature arms under the
leave-one-compound-out protocol: the 234-feature two-dimensional baseline
(B2D), the same baseline plus 32 static three-dimensional / electrostatic
descriptors (B2D+T1, 266 features), plus the measured-pKa arm and the
rule-based speciation arm.  The manuscript interprets the *degradation*
caused by the T1 block (pooled R2 0.739 -> 0.730, NOVEL group 0.652 -> 0.623)
mechanistically: partial charges, dipole moments and electrostatic potentials
computed from a single fixed protonation state describe the ionisation state
that prevails at soil pH incorrectly, so the model is actively misled.

That interpretation is only legitimate if the degradation is not simply the
price of carrying 32 extra features.  This audit therefore fits two
count-matched control arms that carry exactly the same number of extra
columns as the T1 arm:

  baseline  234 features - the S0 B2D arm, unchanged
  t1_arm    266 features - baseline + the 32 stable T1 descriptors
  random32  266 features - baseline + 32 *signal-destroyed* copies of
            randomly chosen, low-importance 2D descriptors
  top32_2d  266 features - baseline + a second column slot for the 32 most
            important 2D descriptors

The baseline already contains all 225 two-dimensional RDKit descriptors that
the pipeline computes (there is no unused 2D descriptor left to add), so the
"32 extra 2D descriptors" have to be constructed from the baseline block:

  * random32 is the strict count-matched null control.  Every added column
    is a genuine new column (the descriptor values are permuted across rows,
    so the marginal distribution is that of a real descriptor but the
    molecule-property relation is destroyed).  The arm therefore presents the
    tree with exactly the same number of candidate features as the T1 arm and
    isolates the cost of "32 extra columns" from their content.
  * top32_2d gives the 32 strongest 2D descriptors a second column slot.
    It carries 266 columns but only 234 *distinct* features, i.e. it is a
    re-weighting control rather than a strict count-matched one; the report
    states this explicitly.

Both controls use the identical folds, hyper-parameters and target as the S0
diagnostic, so the four rows of the table are directly comparable.

B14 - reference-soil sensitivity
---------------------------------
The 11k-compound priority list predicts for a single reference soil (the
median training soil).  This audit re-predicts the whole inventory under
alternative reference soils and reports how stable the resulting ranking is
(Spearman rank correlation against the median-soil ranking, and the overlap
of the 50 highest-scoring compounds).

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/review_audit_controls.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import (  # noqa: E402
    DATA_PAPER, DATA_PROCESSED, NON_FEATURE, SOIL_FEATURES, make_xgb,
)
from paper_15_s0_diagnostic import (  # noqa: E402
    MAIN_SUBFAMILIES, PKA_ARM_FEATURES, load_inputs, loo_compound, pooled_r2,
)

# --- constants --------------------------------------------------------------
T1_FEATURES = 32          # size of the T1 block used by the S0 diagnostic
RNG_SEED = 42
PERM_SUFFIX = "__perm"    # signal-destroyed copy of a descriptor
TOP_K = 50                # size of the compound set used for the overlap

OUT_CONTROL = os.path.join(DATA_PAPER, "review_feature_count_control.csv")
OUT_SOIL = os.path.join(DATA_PAPER, "review_reference_soil_sensitivity.csv")
S0_SUMMARY = os.path.join(DATA_PAPER, "s0_summary.json")
PRIORITY_LIST = os.path.join(DATA_PAPER, "priority_list_11k.csv")


# ---------------------------------------------------------------------------
# B8: feature-count-matched control arms
# ---------------------------------------------------------------------------
def _training_frame():
    """The S0 training frame plus the baseline column list.

    `load_inputs` (paper_15_s0_diagnostic) merges the T1 descriptor block into
    the 1,227-row feature matrix, applies the pre-registered conformer
    instability filter and attaches the MAIN/NOVEL labels derived from the
    PFAS subfamily (MAIN = PFCA + PFSA + FTOH -> 23 compounds, NOVEL -> 24
    compounds).  Re-using it guarantees that the audit's baseline and T1 arms
    are bit-for-bit the arms of the S0 diagnostic.
    """
    fm, t1_used, _excluded = load_inputs()
    base = [c for c in fm.columns
            if c not in NON_FEATURE
            and c not in t1_used
            and c not in PKA_ARM_FEATURES
            and c not in ("subfamily", "group")
            and fm[c].dtype != object]
    return fm, base, t1_used


def main_novel_groups():
    """PFAS_name / subfamily / group, grouped by subfamily (MAIN/NOVEL)."""
    fm, _base, _t1 = _training_frame()
    groups = (fm[["PFAS_name", "subfamily", "group"]]
              .drop_duplicates()
              .reset_index(drop=True))
    main_subs = set(groups.loc[groups["group"] == "MAIN", "subfamily"])
    if main_subs != MAIN_SUBFAMILIES:
        raise RuntimeError(f"MAIN group is not subfamily-based: {main_subs}")
    return groups


def _shap_ranking(base):
    """Descending mean |SHAP| of the baseline features (S0 SHAP table)."""
    shap = pd.read_csv(os.path.join(DATA_PAPER, "s0_shap_B2D.csv"))
    imp = shap.set_index("feature")["mean_abs_shap"]
    missing = [c for c in base if c not in imp.index]
    if missing:
        raise RuntimeError(f"S0 SHAP table lacks baseline features: {missing}")
    return imp.reindex(base).fillna(0.0).sort_values(ascending=False)


def _permuted_block(fm, cols, seed):
    """Signal-destroyed copies of `cols`.

    Each copy keeps the marginal distribution of the original descriptor (the
    values are permuted across rows) but has no molecule-property relation,
    so the model can use it for nothing.  This is what makes the null control
    a genuine count-matched control: 32 *new* candidate columns that carry no
    signal, against the 32 new columns of the T1 arm.
    """
    rng = np.random.default_rng(seed)
    block = {}
    for c in cols:
        values = pd.to_numeric(fm[c], errors="coerce").to_numpy(dtype=float)
        block[c + PERM_SUFFIX] = rng.permutation(values)
    return block


def _audit_frame_and_arms():
    """The training frame (with the permuted block) and the four arms."""
    fm, base, t1_used = _training_frame()
    rank = _shap_ranking(base)
    top32 = list(rank.index[:T1_FEATURES])
    # the random control avoids the 32 most and the 32 least important features
    middle = list(rank.index[T1_FEATURES:-T1_FEATURES])
    if len(middle) < T1_FEATURES:
        raise RuntimeError("not enough baseline features for the random control")
    rng = np.random.default_rng(RNG_SEED)
    random32 = [str(c) for c in rng.choice(middle, size=T1_FEATURES, replace=False)]

    block = _permuted_block(fm, random32, RNG_SEED + 1)
    fm = fm.copy()
    for name, values in block.items():
        fm[name] = values

    arms = {
        "baseline": list(base),
        "t1_arm": list(base) + list(t1_used),
        "random32": list(base) + list(block.keys()),
        "top32_2d": list(base) + list(top32),
    }
    return fm, arms


def control_arms():
    """The four arms of the feature-count-matched control.

    Returns a dict arm -> list of column names.  The three matched arms carry
    exactly the same number of columns (266 = 234 + 32); the baseline carries
    234.
    """
    _fm, arms = _audit_frame_and_arms()
    return arms


def run_feature_count_control():
    """Leave-one-compound-out performance of the four arms."""
    fm, arms = _audit_frame_and_arms()
    y_all = fm["log_Kd"].values
    group = fm["group"].values
    novel_mask = (group == "NOVEL")
    main_mask = (group == "MAIN")
    rows = []
    for name, cols in arms.items():
        y, pred = loo_compound(fm, cols)
        if not np.allclose(y, y_all):
            raise RuntimeError(f"target mismatch in arm {name}")
        rows.append({
            "arm": name,
            "n_features": len(cols),
            "n_unique_features": len(set(cols)),
            "pooled_r2": round(pooled_r2(y, pred), 4),
            "rmse": round(float(np.sqrt(np.mean((y - pred) ** 2))), 4),
            "main_r2": round(pooled_r2(y[main_mask], pred[main_mask]), 4),
            "novel_r2": round(pooled_r2(y[novel_mask], pred[novel_mask]), 4),
        })
    return pd.DataFrame(rows)


def _s0_reference():
    """The S0 diagnostics, used to prove that the audit's arms are the
    manuscript's arms."""
    if not os.path.exists(S0_SUMMARY):
        return None
    with open(S0_SUMMARY, encoding="utf-8") as fh:
        return json.load(fh)


def _check_against_s0(ctrl):
    """Compare the audit's baseline / t1_arm with the S0 diagnostic."""
    s0 = _s0_reference()
    if s0 is None:
        return None
    got = ctrl.set_index("arm")
    checks = []
    for arm, key in (("baseline", "B2D"), ("t1_arm", "B2D+T1")):
        for metric, suffix in (("pooled_r2", ""),
                               ("main_r2", "::MAIN"),
                               ("novel_r2", "::NOVEL")):
            ref = s0["metrics"][key + suffix]["pooled_r2"]
            got_v = float(got.loc[arm, metric])
            checks.append({
                "arm": arm,
                "metric": metric,
                "audit": round(got_v, 6),
                "s0": round(ref, 6),
                "match": bool(abs(got_v - ref) < 5e-4),
            })
    return checks


# ---------------------------------------------------------------------------
# B14: reference-soil sensitivity of the priority ranking
# ---------------------------------------------------------------------------
def _inventory():
    """The 11k inventory with its molecular descriptors (paper_21 protocol)."""
    desc = pd.read_csv(os.path.join(DATA_PROCESSED, "pfas_descriptors_full.csv"))
    clean = pd.read_csv(os.path.join(DATA_PROCESSED, "pfas_clean.csv"))
    return clean.merge(desc, on="DTXSID", how="inner", suffixes=("", "_d"))


def _soil_scenarios(fm):
    """The reference soils used for the sensitivity analysis."""
    med = {c: float(pd.to_numeric(fm[c], errors="coerce").median())
           for c in SOIL_FEATURES if c != "foc"}
    med["foc"] = med["Corg_%"] / 100.0
    return {
        "median_training_soil": dict(med),
        "low_organic_carbon": {**med, "Corg_%": 0.5, "foc": 0.005},
        "high_organic_carbon": {**med, "Corg_%": 3.0, "foc": 0.03},
        "acidic_soil": {**med, "pH": 5.5},
        "calcareous_soil": {**med, "pH": 7.5},
    }


def _reference_soil_table():
    """Predict the inventory under every reference soil and summarise."""
    from scipy.stats import spearmanr

    fm, base, _t1 = _training_frame()
    df = _inventory()
    # the inventory carries the molecular descriptors only; the soil properties
    # are the scenario variables and are filled in below
    missing = [c for c in base if c not in df.columns and c not in SOIL_FEATURES]
    if missing:
        raise RuntimeError(f"inventory lacks molecular features: {missing}")

    model = make_xgb()
    model.fit(fm[base].values.astype(float), fm["log_Kd"].values)

    mol_cols = [c for c in base if c not in SOIL_FEATURES]
    soils = _soil_scenarios(fm)
    X = df[mol_cols].copy()
    for c in SOIL_FEATURES:
        X[c] = np.nan
    preds, ranks = {}, {}
    for name, soil in soils.items():
        for c in SOIL_FEATURES:
            X[c] = soil[c]
        pred = model.predict(X[base].values.astype(float))
        preds[name] = pred
        ranks[name] = pd.Series(pred).rank(ascending=False, method="average")

    ref = ranks["median_training_soil"]
    top_ref = set(ref.nsmallest(TOP_K).index)
    rows = []
    for name, r in ranks.items():
        rho = float(spearmanr(ref, r).statistic)
        top_alt = set(r.nsmallest(TOP_K).index)
        rows.append({
            "reference_soil": name,
            "spearman_rank_corr_vs_median_soil": round(rho, 4),
            "top50_overlap_with_median_soil": len(top_ref & top_alt),
            "median_pred_log_Kd": round(float(np.median(preds[name])), 4),
            "mean_abs_pred_shift_vs_median": round(
                float(np.mean(np.abs(preds[name] - preds["median_training_soil"]))), 4),
        })
    return pd.DataFrame(rows), preds, df


def reference_soil_sensitivity():
    """Re-rank the priority list under alternative reference soils."""
    table, _preds, _df = _reference_soil_table()
    return table


def _priority_list_agreement(preds, df):
    """Check the median-soil predictions against the published priority list."""
    if not os.path.exists(PRIORITY_LIST):
        return None
    pl = pd.read_csv(PRIORITY_LIST)
    cmp = pl[["DTXSID", "predicted_log_Kd"]].merge(
        df[["DTXSID"]].assign(audit_pred=preds["median_training_soil"]),
        on="DTXSID", how="inner")
    if len(cmp) == 0:
        return None
    diff = np.abs(cmp["predicted_log_Kd"].to_numpy(dtype=float)
                  - cmp["audit_pred"].to_numpy(dtype=float))
    return {"n_compounds": int(len(cmp)),
            "max_abs_difference": round(float(diff.max()), 6),
            "mean_abs_difference": round(float(diff.mean()), 6)}


# ---------------------------------------------------------------------------
def main():
    ctrl = run_feature_count_control()
    ctrl.to_csv(OUT_CONTROL, index=False)
    print("[AUDIT B8] feature-count-matched control arms "
          "(leave-one-compound-out, 47 folds)")
    print(ctrl.to_string(index=False))

    checks = _check_against_s0(ctrl)
    if checks:
        ok = all(c["match"] for c in checks)
        print(f"[AUDIT B8] consistency with the S0 diagnostic "
              f"(paper_15_s0_diagnostic.py): {'PASS' if ok else 'FAIL'}")
        for c in checks:
            print(f"    {c['arm']:9s} {c['metric']:9s} audit={c['audit']:.4f} "
                  f"s0={c['s0']:.4f}  {'match' if c['match'] else 'MISMATCH'}")
        if not ok:
            raise SystemExit("[AUDIT B8] the audit arms do not reproduce the S0 arms")

    soil, preds, df = _reference_soil_table()
    soil.to_csv(OUT_SOIL, index=False)
    print("\n[AUDIT B14] reference-soil sensitivity of the priority ranking")
    print(soil.to_string(index=False))

    agree = _priority_list_agreement(preds, df)
    if agree:
        print(f"[AUDIT B14] median-soil predictions vs priority_list_11k.csv: "
              f"n={agree['n_compounds']} "
              f"max|diff|={agree['max_abs_difference']:.6f} "
              f"mean|diff|={agree['mean_abs_difference']:.6f}")

    print(f"[DONE] {OUT_CONTROL}")
    print(f"[DONE] {OUT_SOIL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
