"""
paper_18_variance_decomposition.py
==================================
Stage S2a of the paper redesign (spec: docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md).

**Scientific question**: how is the variance of published PFAS soil
sorption coefficients (log Kd) distributed between

    (i)  the PFAS compound,
    (ii) the soil sample,
    (iii) the *primary study* that produced the measurement, and
    (iv) residual error?

If (iii) is large, then a large part of the error of any PFAS Kd model is
inter-laboratory / inter-protocol heterogeneity rather than a lack of model
capacity - which would explain why every published algorithm (XGBoost,
LightGBM, CatBoost, RF) lands between R2 = 0.84 and 0.88 on this dataset, and
it would set a ceiling for what a QSAR can achieve from the published data.

Method
------
Crossed random-effects model fitted by REML:

    log Kd_i = X_i beta + u_compound[i] + u_soil[i] + u_study[i] + e_i

with u ~ N(0, sigma^2 I) per grouping and e ~ N(0, sigma^2_e I). The REML
log-likelihood is maximised over the four variance components by L-BFGS-B on
their logarithms; profile-likelihood 95% intervals are obtained by fixing one
component on a grid and re-optimising the others.

statsmodels is not available in this environment, so the REML machinery is
implemented here directly (Cholesky-based log-determinants and linear solves).
**The implementation is validated on synthetic data with known variance
components before it is applied to the real data** (see `selftest_recovery`);
the same check is mirrored in `tests/test_variance_decomposition.py`.

A second, model-free cross-check is the sequential OLS partition
(compound -> +soil -> +study) with partial-F tests, which is transparent and
requires no distributional assumptions.

Outputs
-------
data/paper/variance_components.json     REML estimates, profile-likelihood CIs
data/paper/variance_ols_partition.csv   sequential OLS partition + partial F
data/paper/variance_component_table.csv tidy table for the manuscript
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, FEATURE_MATRIX, FINAL_DATA  # noqa: E402

warnings.filterwarnings("ignore")

COMPONENTS = ["compound", "soil", "study"]
LOG_VAR_BOUNDS = [(-12.0, 2.0)] * 4     # log of the four variances


# ---------------------------------------------------------------------------
# REML machinery
# ---------------------------------------------------------------------------
def design_blocks(labels):
    """Return (Z @ Z.T) matrices for each grouping level."""
    mats = []
    for lab in labels:
        codes, _ = pd.factorize(lab, sort=True)
        n_lvl = codes.max() + 1
        Z = np.zeros((len(codes), n_lvl))
        Z[np.arange(len(codes)), codes] = 1.0
        mats.append(Z @ Z.T)
    return mats


def reml_objective(log_variances, y, X, gram_blocks):
    """Negative REML log-likelihood (up to an additive constant)."""
    var = np.exp(np.asarray(log_variances, dtype=float))
    n = len(y)
    V = np.zeros((n, n))
    for g, sigma2 in zip(gram_blocks, var[:-1]):
        V += sigma2 * g
    V[np.diag_indices(n)] += var[-1]
    try:
        L = cholesky(V, lower=True)
    except Exception:
        return 1e12
    logdet_V = 2.0 * np.sum(np.log(np.diag(L)))
    # L is already the Cholesky factor of V; pass it to cho_solve in the
    # (factor, lower) form. Re-factorising it with cho_factor would fail,
    # because L is triangular and not symmetric.
    cf = (L, True)
    Vinv_y = cho_solve(cf, y)
    XtVinvX = X.T @ cho_solve(cf, X)
    try:
        chol_xt = cholesky(XtVinvX, lower=True)
        logdet_XtVinvX = 2.0 * np.sum(np.log(np.diag(chol_xt)))
        beta = np.linalg.solve(XtVinvX, X.T @ Vinv_y)
    except Exception:
        return 1e12
    resid = y - X @ beta
    quad = resid @ cho_solve(cf, resid)
    if not np.isfinite(quad) or not np.isfinite(logdet_V):
        return 1e12
    return 0.5 * (logdet_V + logdet_XtVinvX + quad)


def fit_reml(y, X, gram_blocks, start=None):
    """Fit the crossed random-effects model by REML.

    `gram_blocks` may contain any number of variance blocks; the last variance
    is the residual. With the standard three blocks (compound, soil, study)
    this is identical to the model reported in the paper.
    """
    n_par = len(gram_blocks) + 1
    if start is None:
        start = np.log(np.full(n_par, 0.25))
    bounds = [(-12.0, 2.0)] * n_par
    res = minimize(reml_objective, start, args=(y, X, gram_blocks),
                   method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 400, "ftol": 1e-10})
    return np.exp(res.x), res


def profile_ci(y, X, gram_blocks, which, fitted, level=0.95, n_grid=13):
    """Profile-likelihood 95% interval for one variance component."""
    n_par = len(gram_blocks) + 1
    best = reml_objective(np.log(fitted), y, X, gram_blocks)
    # target: -2 logL difference of chi2(1, level)
    from scipy.stats import chi2
    target = chi2.ppf(level, 1)
    lo_vals = np.linspace(np.log(fitted[which]) - 3.0, np.log(fitted[which]), n_grid)
    hi_vals = np.linspace(np.log(fitted[which]), np.log(fitted[which]) + 3.0, n_grid)

    def profile(fixed_log_val):
        def inner(free):
            full = np.empty(n_par)
            full[which] = fixed_log_val
            free_idx = [i for i in range(n_par) if i != which]
            full[free_idx] = free
            return reml_objective(full, y, X, gram_blocks)
        free0 = [np.log(fitted[i]) for i in range(n_par) if i != which]
        r = minimize(inner, free0, method="L-BFGS-B",
                     bounds=[LOG_VAR_BOUNDS[i] for i in range(n_par) if i != which],
                     options={"maxiter": 200, "ftol": 1e-8})
        return r.fun

    lo = np.nan
    for v in lo_vals:
        if profile(v) - best <= target:
            lo = np.exp(v)
            break
    hi = np.nan
    for v in reversed(hi_vals):
        if profile(v) - best <= target:
            hi = np.exp(v)
            break
    return float(lo), float(hi)


def selftest_recovery(seed=0, n=1227, truth=(0.40, 0.20, 0.15, 0.25), tol=0.30):
    """Validate the REML implementation on synthetic data with known variances."""
    rng = np.random.default_rng(seed)
    n_c, n_s, n_t = 47, 384, 47
    compound = rng.integers(0, n_c, n)
    soil = rng.integers(0, n_s, n)
    study = rng.integers(0, n_t, n)
    blocks = design_blocks([compound, soil, study])
    y = (np.sqrt(truth[0]) * rng.normal(size=n_c)[compound]
         + np.sqrt(truth[1]) * rng.normal(size=n_s)[soil]
         + np.sqrt(truth[2]) * rng.normal(size=n_t)[study]
         + np.sqrt(truth[3]) * rng.normal(size=n))
    X = np.ones((n, 1))
    est, _ = fit_reml(y, X, blocks)
    rel = np.abs(est - np.array(truth)) / np.array(truth)
    ok = bool(np.all(rel < tol))
    return ok, est, np.array(truth)


def selftest_multiseed(seeds=(0, 1, 2, 3, 4), tol=0.35, max_mean_rel_err=0.20):
    """Validate the implementation across several synthetic replicates.

    A single replicate is a poor test: variance components are noisy, so one
    draw can miss a tolerance by chance (e.g. the study component at 0.15 can
    come out 60% high). The implementation check therefore asks that most
    replicates recover every component and that the *average* relative error
    across replicates and components is small.
    """
    truth = np.array([0.40, 0.20, 0.15, 0.25])
    details = []
    for s in seeds:
        ok, est, _ = selftest_recovery(seed=s, tol=tol)
        rel = np.abs(est - truth) / truth
        details.append({"seed": int(s), "all_within_tol": bool(ok),
                        "estimated": [float(v) for v in est],
                        "rel_err": [float(v) for v in rel]})
    n_pass = sum(d["all_within_tol"] for d in details)
    mean_rel = float(np.mean([d["rel_err"] for d in details]))
    ok = (n_pass >= max(1, len(seeds) - 1)) and (mean_rel < max_mean_rel_err)
    return ok, details, mean_rel


# ---------------------------------------------------------------------------
# OLS sequential partition (model-free cross-check)
# ---------------------------------------------------------------------------
def ols_partition(y, groups):
    """Sequential OLS partition: intercept -> +compound -> +soil -> +study.

    `groups` is a list of label arrays in that order; each step adds the
    next factor's dummy variables to the previous ones.
    """
    names = ["compound", "soil", "study"]
    out = []
    prev_sse, prev_df = None, None
    for k, name in enumerate(names):
        cols = [np.ones(len(y))]
        for arr in groups[:k + 1]:
            cols.append(pd.get_dummies(np.asarray(arr), dtype=float).values)
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        sse = float((resid ** 2).sum())
        rank = int(np.linalg.matrix_rank(X))
        df = len(y) - rank
        r2 = 1 - sse / float(((y - y.mean()) ** 2).sum())
        row = {"step": name, "n_params": rank, "sse": sse, "df_resid": df, "R2": r2}
        if prev_sse is not None:
            row["partial_R2"] = (prev_sse - sse) / prev_sse
            num_df = prev_df - df
            row["partial_F"] = ((prev_sse - sse) / num_df) / (sse / df) if num_df > 0 else np.nan
        else:
            row["partial_R2"] = np.nan
            row["partial_F"] = np.nan
        out.append(row)
        prev_sse, prev_df = sse, df
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
def moments_study_estimate(y, groups):
    """Method-of-moments estimate of the *total* between-study variance.

    IMPORTANT methodological note. Two dummy-variable approaches appear to
    show that there is no study effect, and both are structurally degenerate
    here:

      * the sequential OLS partition with soil before study (soil dummies span
        the study indicators because soils are nested within studies);
      * residualising on compound **and** soil dummies and then averaging the
        residuals per study - this gives exactly zero by construction, because
        the residuals sum to zero within every soil.

    To get a non-degenerate moment estimate we residualise on **compound only**
    and average per study. The resulting between-study variance then contains
    the lab effect plus the soil-population differences and the compound
    imbalance of each study, i.e. it is an **upper bound** for the study-level
    variance component, not a substitute for it. It is reported as such.

        Var(a_i) ~ sigma_study^2 + sigma_soil^2 * mean(1/n_soils_i)
                   + sigma_e^2 * mean(1/n_rows_i) + imbalance term

    so the comparison target is sigma_study^2 + sigma_soil^2 from the REML fit.
    """
    compound, soil, studies = groups[0], groups[1], np.asarray(groups[2])
    X = np.column_stack([np.ones(len(y)),
                         pd.get_dummies(np.asarray(compound), dtype=float).values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df = len(y) - np.linalg.matrix_rank(X)
    sigma2_e = float((resid ** 2).sum() / df)
    df_series = pd.Series(resid).groupby(studies)
    a = df_series.mean()
    n_rows = df_series.size()
    n_soils = pd.Series(np.asarray(soil)).groupby(studies).nunique()
    var_a = float(a.var(ddof=1))
    correction = sigma2_e * float(np.mean(1.0 / n_rows.values))
    n_comp = pd.Series(np.asarray(compound)).groupby(studies).nunique()
    imbalance = float(np.var(n_comp.values / n_comp.mean(), ddof=1))
    return {
        "var_total_between_study_mom": var_a,
        "noise_correction_rows": correction,
        "sigma2_e_compound_only": sigma2_e,
        "mean_inverse_n_rows": float(np.mean(1.0 / n_rows.values)),
        "mean_inverse_n_soils": float(np.mean(1.0 / n_soils.values)),
        "compound_imbalance_term": imbalance,
        "n_studies": int(len(a)),
        "note": ("upper bound on the study-level variance; dummy-variable "
                 "approaches cannot separate study from soil because soils are "
                 "nested within studies"),
    }


def main():
    # ---- load and assemble the design -------------------------------------
    fm = pd.read_csv(FEATURE_MATRIX)
    fd = pd.read_csv(FINAL_DATA)
    fd.columns = [c.strip().replace("\n", " ") for c in fd.columns]
    fd = fd[fd["First author (name)"].notna()].reset_index(drop=True)
    assert len(fd) == len(fm)

    y = pd.to_numeric(fm["log_Kd"], errors="coerce").values
    compound = fm["PFAS_name"].values
    # soil identity: sample tag within the study that produced it
    soil = (fd["First author (name)"].astype(str) + "|" +
            fd["Sample name (tag)"].astype(str)).values
    study = (fd["First author (name)"].astype(str) + "|" +
             fd["publication (year)"].astype(str)).values
    matrix_kind = fd["matrix (used)"].astype(str).values

    print(f"[INFO] n = {len(y)} | compounds = {len(set(compound))} | "
          f"soil samples = {len(set(soil))} | studies = {len(set(study))} | "
          f"tag-only soil ids = {fd['Sample name (tag)'].nunique()}")
    print(f"[INFO] matrix types: {pd.Series(matrix_kind).value_counts().to_dict()}")

    # ---- self-test of the REML implementation ------------------------------
    ok, details, mean_rel = selftest_multiseed()
    for d in details:
        print(f"[SELFTEST] seed {d['seed']}: estimated {np.round(d['estimated'], 3)} "
              f"(all within tolerance: {d['all_within_tol']})")
    print(f"[SELFTEST] multi-seed recovery: {'PASS' if ok else 'FAIL'} "
          f"(mean relative error {mean_rel:.3f})")
    if not ok:
        print("[FATAL] REML implementation did not recover the known variance "
              "components; refusing to report real-data estimates.")
        return 1

    # ---- model 1: total variance partition (intercept only) ---------------
    blocks = design_blocks([compound, soil, study])
    X = np.ones((len(y), 1))
    fitted, res = fit_reml(y, X, blocks)
    total = fitted.sum()
    names = COMPONENTS + ["residual"]
    print("\n[REML model 1: total variance partition, intercept only]")
    print(f"{'component':12s} {'variance':>10s} {'share':>8s} {'SD (log units)':>16s}")
    for nm, v in zip(names, fitted):
        print(f"{nm:12s} {v:10.4f} {v/total*100:7.1f}% {np.sqrt(v):16.3f}")
    print(f"{'total':12s} {total:10.4f} {100.0:7.1f}% {np.sqrt(total):16.3f}")
    print(f"  optimiser: {res.message} | iterations {res.nit}")

    cis = {}
    for i, nm in enumerate(COMPONENTS):
        cis[nm] = profile_ci(y, X, blocks, i, fitted)
        print(f"  profile 95% CI  {nm:10s} = [{cis[nm][0]:.4f}, {cis[nm][1]:.4f}] "
              f"(SD {np.sqrt(cis[nm][0]):.3f} - {np.sqrt(cis[nm][1]):.3f})")

    # ---- model 2: after the key soil covariates (fixed effects) -----------
    soil_fe = np.column_stack([
        np.ones(len(y)),
        pd.to_numeric(fm["pH"], errors="coerce").values,
        np.log1p(pd.to_numeric(fm["Corg_%"], errors="coerce").values),
        pd.to_numeric(fm["CEC"], errors="coerce").values,
        (matrix_kind == "sediment").astype(float),
    ])
    fitted2, res2 = fit_reml(y, soil_fe, blocks)
    total2 = fitted2.sum()
    print("\n[REML model 2: after pH, log(1+Corg), CEC and matrix type]")
    for nm, v in zip(names, fitted2):
        print(f"{nm:12s} {v:10.4f} {v/total2*100:7.1f}% {np.sqrt(v):16.3f}")

    # ---- OLS sequential partition (order-dependent; soils nest in studies) ---
    part = ols_partition(y, [compound, soil, study])
    part_rev = ols_partition(y, [compound, study, soil])
    part["order"] = "compound -> soil -> study"
    part_rev["order"] = "compound -> study -> soil"
    part_all = pd.concat([part, part_rev], ignore_index=True)
    part_all.to_csv(os.path.join(DATA_PAPER, "variance_ols_partition.csv"), index=False)
    print("\n[OLS sequential partition]")
    print("  NOTE: soils are nested within studies, so the dummy-variable")
    print("  partition is order-dependent and cannot separate the two factors.")
    print(part_all.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- method-of-moments upper bound on the study-level variance ----------
    mom = moments_study_estimate(y, [compound, soil, study])
    print("\n[METHOD-OF-MOMENTS: total between-study variance (upper bound)]")
    print(f"  compound-residualised study means: Var = "
          f"{mom['var_total_between_study_mom']:.4f} (n = {mom['n_studies']} studies)")
    print(f"  noise correction sigma_e^2 * mean(1/n_rows) = "
          f"{mom['noise_correction_rows']:.4f}")
    print(f"  => total between-study variance (MoM) = "
          f"{mom['var_total_between_study_mom'] - mom['noise_correction_rows']:.4f}")
    print(f"  comparison target from REML: sigma_study^2 + sigma_soil^2 = "
          f"{fitted[2] + fitted[1]:.4f}  (study {fitted[2]:.4f} + soil {fitted[1]:.4f})")
    print("  NOTE: dummy-variable approaches cannot separate study from soil here")
    print("        (soils are nested within studies); the variance-components")
    print("        model is required. The independent empirical check of the lab")
    print("        effect is the leave-one-study-out experiment (paper_19).")

    # ---- tidy table for the manuscript -------------------------------------
    tidy = pd.DataFrame({
        "component": names,
        "variance_model1": fitted,
        "share_model1": fitted / total,
        "sd_log_units_model1": np.sqrt(fitted),
        "variance_model2": fitted2,
        "share_model2": fitted2 / total2,
        "ci95_low": [cis[c][0] for c in COMPONENTS] + [np.nan],
        "ci95_high": [cis[c][1] for c in COMPONENTS] + [np.nan],
    })
    tidy.to_csv(os.path.join(DATA_PAPER, "variance_component_table.csv"), index=False)

    summary = {
        "stage": "S2a",
        "spec": "docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md",
        "model": "crossed random effects: compound + soil + study, REML",
        "n": int(len(y)),
        "n_compounds": int(len(set(compound))),
        "n_soil_samples": int(len(set(soil))),
        "n_studies": int(len(set(study))),
        "selftest_recovery": {"pass": bool(ok), "mean_relative_error": mean_rel,
                              "details": details},
        "model1_intercept_only": {
            "variance": {nm: float(v) for nm, v in zip(names, fitted)},
            "share": {nm: float(v / total) for nm, v in zip(names, fitted)},
            "sd_log_units": {nm: float(np.sqrt(v)) for nm, v in zip(names, fitted)},
            "profile_ci95": {k: list(map(float, v)) for k, v in cis.items()},
        },
        "model2_after_covariates": {
            "variance": {nm: float(v) for nm, v in zip(names, fitted2)},
            "share": {nm: float(v / total2) for nm, v in zip(names, fitted2)},
            "sd_log_units": {nm: float(np.sqrt(v)) for nm, v in zip(names, fitted2)},
        },
        "ols_sequential_partition": part_all.to_dict("records"),
        "ols_partition_note": ("soils are nested within studies; the dummy-variable "
                               "partition is order-dependent and cannot separate the "
                               "two factors - the variance-components model is required"),
        "mom_study_crosscheck": {k: (float(v) if isinstance(v, (int, float)) else v)
                                 for k, v in mom.items()},
        "headline": {
            "between_study_sd_log_units": float(np.sqrt(fitted[2])),
            "between_study_share_of_total_variance": float(fitted[2] / total),
            "between_study_share_after_covariates": float(fitted2[2] / total2),
            "between_compound_sd_log_units": float(np.sqrt(fitted[0])),
            "residual_sd_log_units": float(np.sqrt(fitted[3])),
        },
    }
    with open(os.path.join(DATA_PAPER, "variance_components.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    h = summary["headline"]
    print("\n[HEADLINE]")
    print(f"  between-study SD            = {h['between_study_sd_log_units']:.3f} log units")
    print(f"  between-study share (total) = {h['between_study_share_of_total_variance']*100:.1f}%")
    print(f"  between-study share (after covariates) = "
          f"{h['between_study_share_after_covariates']*100:.1f}%")
    print(f"  between-compound SD         = {h['between_compound_sd_log_units']:.3f} log units")
    print(f"  residual SD                 = {h['residual_sd_log_units']:.3f} log units")
    print("\n[DONE] variance_components.json / variance_component_table.csv / "
          "variance_ols_partition.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
