#!/usr/bin/env python3
"""
paper_21_chemical_space_priorities.py
======================================
Experimental priority list for the ~11,000 PFAS of the EPA PFASMASTER
inventory (deliverable S-B of the v2 manuscript).

The list is a *sampling design*: it says which compounds should be measured
next, not which are dangerous. Priority combines
  (i)   distance from the 47 characterised PFAS (information gain),
  (ii)  whether the ionisation state is speciation-sensitive (a measured pKa
        is needed, so a measurement is more valuable),
  (iii) whether the compound belongs to a functional class for which no
        experimental Kd exists at all (e.g. phosphinic acids),
  (iv)  structural diversity within each stratum.

Every prediction carries a 90% conformal interval calibrated on the
leave-one-PFAS-out residuals, because the honest error of this model on an
unseen compound is ~0.3-0.6 log units (see paper_18 / paper_19).

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/paper_21_chemical_space_priorities.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import (  # noqa: E402
    DATA_PAPER, DATA_PROCESSED, conformal_q, make_xgb,
)
from _speciation_rules import count_groups, speciation  # noqa: E402

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")

FEATURES_CSV = os.path.join(DATA_PROCESSED, "pfas_descriptors_full.csv")
CLEAN_CSV = os.path.join(DATA_PROCESSED, "pfas_clean.csv")
LOO_PRED_CSV = os.path.join(DATA_PAPER, "s0_predictions_B2D.csv")
FEATURE_MATRIX = os.path.join(DATA_PAPER, "feature_matrix_kd.csv")
CHARACTERISED_CSV = os.path.join(DATA_PAPER, "descriptors_51pfas.csv")

OUT_CSV = os.path.join(DATA_PAPER, "priority_list_11k.csv")
OUT_JSON = os.path.join(DATA_PAPER, "priority_list_summary.json")
OUT_TSNE = os.path.join(DATA_PAPER, "priority_list_11k_tSNE.csv")
OUT_TSNE_CHAR = os.path.join(DATA_PAPER, "priority_list_characterised_tSNE.csv")

ALPHA = 0.10                      # 90% conformal interval
SOIL_FEATURE_COLS = ["Corg_%", "pH", "CEC", "Sand", "Silt", "Clay",
                     "Fe_g_kg", "Al_g_kg", "foc"]
SIMILARITY_THRESHOLD = 0.30       # Tanimoto above which a compound is "in domain"
IN_DOMAIN_SIMILARITY = 0.55       # above this the model is expected to transfer
TSNE_PCA_COMPONENTS = 50
TSNE_PERPLEXITY = 30
FP_RADIUS, FP_BITS = 2, 2048


# ---------------------------------------------------------------------------
def reference_soil():
    """Median soil of the 1,227 training rows (the reference scenario)."""
    fm = pd.read_csv(FEATURE_MATRIX)
    ref = {}
    for c in SOIL_FEATURE_COLS:
        if c == "foc":
            ref[c] = float(pd.to_numeric(fm["Corg_%"], errors="coerce").median()) / 100.0
        else:
            ref[c] = float(pd.to_numeric(fm[c], errors="coerce").median())
    return ref


def functional_class(counts):
    """Coarse functional class from the detected groups (11k subfamily proxy)."""
    if counts.get("phosphonic"):
        return "phosphonic/phosphinic acid"
    if counts.get("sulfonamide_deprot") or counts.get("sulfonamide_NH"):
        if counts.get("carboxyl"):
            return "sulfonamido-carboxylic acid"
        return "sulfonamide"
    if counts.get("quat_N") and counts.get("carboxyl"):
        return "quaternary ammonium carboxylate"
    if counts.get("quat_N"):
        return "quaternary ammonium"
    if counts.get("amine"):
        return "amino sulfonamide"
    if counts.get("sulfonic"):
        return "sulfonic acid"
    if counts.get("carboxyl"):
        return "carboxylic acid"
    if counts.get("alcohol"):
        return "alcohol"
    return "other"


def morgan(smiles):
    """Morgan fingerprint as an explicit bit vector, or None."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    return gen.GetFingerprint(mol)


def joint_tsne(inventory, characterised):
    """PCA(50) -> joint t-SNE of the inventory and the characterised PFAS.

    The existing chemical-space scripts (paper_04 / paper_04b) only write PNGs,
    so the embedding is recomputed here with the same protocol (PCA to 50
    components, then t-SNE with perplexity 30 and random_state 42) and written
    to disk so the priority-map figure can reuse it.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    cols = [c for c in inventory.columns
            if c not in ("DTXSID", "SMILES", "RDKIT_SMILES", "SMILES_d")
            and pd.api.types.is_numeric_dtype(inventory[c])]
    common = [c for c in cols if c in characterised.columns]
    X = np.vstack([inventory[common].values.astype(float),
                   characterised[common].values.astype(float)])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    sd = X.std(axis=0)
    X = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    X = PCA(n_components=TSNE_PCA_COMPONENTS, random_state=42).fit_transform(X)
    emb = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY, random_state=42,
               init="pca").fit_transform(X)
    return emb[:len(inventory)], emb[len(inventory):]


# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    print("[INFO] loading inventory ...", flush=True)
    clean = pd.read_csv(CLEAN_CSV)
    desc = pd.read_csv(FEATURES_CSV)
    df = clean.merge(desc, on="DTXSID", how="inner", suffixes=("", "_d"))
    print(f"[INFO] {len(df)} compounds after merge")

    ref = reference_soil()
    print(f"[INFO] reference soil: {ref}")

    # ---- model + conformal interval -----------------------------------------
    fm = pd.read_csv(FEATURE_MATRIX)
    model_cols = [c for c in fm.columns
                  if c not in ("PFAS_name", "log_Kd", "Kd_L_kg", "log_Koc")
                  and pd.api.types.is_numeric_dtype(fm[c])]
    loo = pd.read_csv(LOO_PRED_CSV)
    q = conformal_q((loo["log_Kd"] - loo["pred_B2D"]).values, ALPHA)
    print(f"[INFO] conformal q (90%) from {len(loo)} LOO-compound residuals = {q:.3f}")

    model = make_xgb()
    model.fit(fm[model_cols].values.astype(float), fm["log_Kd"].values)

    # ---- characterised PFAS fingerprints -------------------------------------
    char = pd.read_csv(CHARACTERISED_CSV)
    char_fp, char_names, char_classes = [], [], []
    for _, r in char.iterrows():
        fp = morgan(r["RDKIT_SMILES"])
        if fp is None:
            continue
        counts = count_groups(Chem.MolFromSmiles(r["RDKIT_SMILES"]))
        char_fp.append(fp)
        char_names.append(r["PFAS_name"])
        char_classes.append(functional_class(counts))
    print(f"[INFO] fingerprints for {len(char_fp)} characterised PFAS")
    represented_classes = set(char_classes)

    # ---- per-compound features ----------------------------------------------
    rows = []
    n_unparsed = 0
    for i, r in enumerate(df.itertuples(index=False)):
        smi = getattr(r, "RDKIT_SMILES", None)
        if not isinstance(smi, str) or not smi:
            smi = getattr(r, "SMILES", None)
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            n_unparsed += 1
            counts, sp, fclass = {}, None, "unparsed"
            fp = None
        else:
            counts = count_groups(mol)
            sp = speciation(counts, float(getattr(r, "MolWt", 1.0) or 1.0), ref["pH"])
            fclass = functional_class(counts)
            fp = morgan(smi)
        best, n_neigh = 0.0, 0
        if fp is not None and char_fp:
            sims = DataStructs.BulkTanimotoSimilarity(fp, char_fp)
            best = float(max(sims))
            n_neigh = int(sum(1 for s in sims if s >= SIMILARITY_THRESHOLD))
        # a compound is speciation-sensitive when it carries an ionisable group
        # whose pKa can fall inside the soil pH window
        sensitive = (counts.get("sulfonamide_NH", 0) > 0
                     or counts.get("phosphonic", 0) > 0
                     or counts.get("amine", 0) > 0
                     or mol is None)
        rows.append({
            "DTXSID": r.DTXSID,
            "PREFERRED_NAME": r.PREFERRED_NAME,
            "SMILES": smi,
            "MolWt": getattr(r, "MolWt", np.nan),
            "carbon_count": getattr(r, "carbon_count", np.nan),
            "fluorine_count": getattr(r, "fluorine_count", np.nan),
            "functional_class": fclass,
            "speciation_class": "PH-SENSITIVE" if sensitive else "UNAMBIGUOUS",
            "speciation_flag": "pKa required" if sensitive else "rule-based ok",
            "max_similarity_to_characterised": round(best, 3),
            "n_neighbours_in_domain": n_neigh,
        })
        if (i + 1) % 2000 == 0:
            print(f"[INFO]   {i + 1}/{len(df)} compounds processed "
                  f"({time.time() - t_start:.0f}s)", flush=True)
    print(f"[INFO] unparseable SMILES: {n_unparsed}")
    out = pd.DataFrame(rows)

    # ---- predictions with the conformal interval -----------------------------
    mol_cols = [c for c in model_cols if c not in SOIL_FEATURE_COLS]
    X = df[mol_cols].copy()
    for c in SOIL_FEATURE_COLS:
        X[c] = ref[c]
    X = X[model_cols]
    pred = model.predict(X.values.astype(float))
    out["predicted_log_Kd"] = pred
    out["pred_lo_90"] = pred - q
    out["pred_hi_90"] = pred + q

    # ---- strata, priority score, tiers --------------------------------------
    # Compounds that are structurally identical to an already-characterised PFAS
    # (fingerprint similarity 1.000) are not candidates for future measurement
    # and are therefore removed from the released list.
    already = out["max_similarity_to_characterised"] >= 0.9999
    n_already = int(already.sum())
    out = out.loc[~already].reset_index(drop=True)
    print(f"[INFO] removed {n_already} entries that duplicate an already-characterised PFAS")

    out["stratum"] = (out["speciation_class"] + "/"
                      + pd.cut(out["max_similarity_to_characterised"],
                               bins=[-1, SIMILARITY_THRESHOLD, IN_DOMAIN_SIMILARITY, 1.01],
                               labels=["novel", "intermediate", "in-domain"]).astype(str))
    # NOTE: keep this as a numpy array and snapshot the classes as well - `out`
    # is re-sorted and re-indexed below, so anything positional must be taken
    # from the pre-sort frame.
    class_unrepresented = (~out["functional_class"].isin(represented_classes)).to_numpy()
    functional_class_pre = out["functional_class"].to_numpy()
    # Two transparent components instead of one opaque score:
    #   information gain      - how much a measurement would teach us
    #   environmental relevance - how PFAS-like (perfluoroalkyl content) the
    #                            compound is, and how much speciation matters
    carbon = pd.to_numeric(out["carbon_count"], errors="coerce").replace(0, np.nan)
    fluorine = pd.to_numeric(out["fluorine_count"], errors="coerce")
    out["perfluoro_content_F_over_C"] = (fluorine / carbon).round(3)
    fc = out["perfluoro_content_F_over_C"].fillna(0.0).clip(lower=0.0, upper=2.0)
    out["information_gain_score"] = (
        (1.0 - out["max_similarity_to_characterised"]).clip(lower=0) * 100.0
        + np.where(out["n_neighbours_in_domain"] == 0, 15.0, 0.0)
        + np.where(class_unrepresented, 20.0, 0.0))
    out["environmental_relevance_score"] = (
        (fc / 2.0) * 100.0
        + np.where(out["speciation_class"] == "PH-SENSITIVE", 25.0, 0.0))
    out["priority_score"] = (out["information_gain_score"]
                             + out["environmental_relevance_score"])
    out = out.sort_values("priority_score", ascending=False).reset_index(drop=True)
    out["priority_rank"] = np.arange(1, len(out) + 1)
    sim = out["max_similarity_to_characterised"]
    out["reliability_tier"] = np.where(
        sim >= IN_DOMAIN_SIMILARITY,
        np.where(out["speciation_class"] == "UNAMBIGUOUS", "A", "B"),
        np.where(sim >= SIMILARITY_THRESHOLD, "B", "C"))

    keep = ["DTXSID", "PREFERRED_NAME", "SMILES", "MolWt", "carbon_count",
            "fluorine_count", "functional_class", "speciation_class",
            "speciation_flag", "predicted_log_Kd", "pred_lo_90", "pred_hi_90",
            "max_similarity_to_characterised", "n_neighbours_in_domain",
            "perfluoro_content_F_over_C", "information_gain_score",
            "environmental_relevance_score",
            "stratum", "priority_score", "priority_rank", "reliability_tier"]
    out[keep].to_csv(OUT_CSV, index=False)

    # ---- chemical-space embedding -------------------------------------------
    char_desc = char.rename(columns={"RDKIT_SMILES": "SMILES"})
    print("[INFO] computing the joint t-SNE embedding ...", flush=True)
    emb_inv, emb_char = joint_tsne(desc, char_desc)
    pd.DataFrame({"DTXSID": desc["DTXSID"].values,
                  "tsne1": emb_inv[:, 0], "tsne2": emb_inv[:, 1]}).to_csv(
        OUT_TSNE, index=False)
    pd.DataFrame({"PFAS_name": char["PFAS_name"].values,
                  "tsne1": emb_char[:, 0], "tsne2": emb_char[:, 1]}).to_csv(
        OUT_TSNE_CHAR, index=False)

    summary = {
        "n_compounds": int(len(out)),
        "reference_soil": ref,
        "conformal_q_90": q,
        "alpha": ALPHA,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "in_domain_similarity": IN_DOMAIN_SIMILARITY,
        "n_by_speciation_class": out["speciation_class"].value_counts().to_dict(),
        "n_by_reliability_tier": out["reliability_tier"].value_counts().to_dict(),
        "n_by_stratum": out["stratum"].value_counts().to_dict(),
        "n_by_functional_class": out["functional_class"].value_counts().to_dict(),
        "n_unparseable_smiles": int(n_unparsed),
        "n_already_characterised_removed": n_already,
        "functional_classes_without_experimental_kd": sorted(
            set(functional_class_pre[class_unrepresented].tolist())),
        "n_compounds_in_classes_without_experimental_kd": int(
            class_unrepresented.sum()),
        "functional_classes_with_experimental_kd": sorted(represented_classes),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"[INFO] speciation classes: {summary['n_by_speciation_class']}")
    print(f"[INFO] reliability tiers: {summary['n_by_reliability_tier']}")
    print(f"[INFO] classes with no experimental Kd: "
          f"{summary['functional_classes_without_experimental_kd']}")
    print(f"[DONE] {OUT_CSV}")
    print(f"[DONE] {OUT_JSON}")
    print(f"[DONE] {OUT_TSNE}")
    print(f"[DONE] {OUT_TSNE_CHAR}")
    print(f"[INFO] total runtime {time.time() - t_start:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
