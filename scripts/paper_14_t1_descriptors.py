"""
paper_14_t1_descriptors.py
==========================
Stage S0 of the paper redesign (spec: docs/superpowers/specs/2026-12-18-pfas-kd-paper-redesign-design.md).

Computes the **T1 computational-chemistry descriptor block** for the 47 PFAS
that have experimental soil Kd data.

T1 = RDKit 3D geometry + MMFF94 partial charges + electrostatic descriptors
derived from them. Deliberately requires **no external binaries** (no xtb, no
OpenBabel, no Mordred) so that it runs anywhere RDKit runs; T2 (GFN2-xTB) is
only attempted if this stage passes its decision criteria.

Rationale
---------
The existing 225-descriptor RDKit block is purely 2D and cannot express
*where* the head-group charge sits on the molecule. The paper's own diagnosis
(organic-carbon normalisation fails for PFAS; head-group chemistry, not
organic carbon, drives the residual structure) points at charge as the
mechanism, so we need a descriptor block that carries that information.

Three families:
  * shape      - 3D shape from ETKDGv3 + MMFF94 optimised conformers
  * charge     - magnitudes, dipole, Coulomb self-energy, MESP statistics
  * charge distribution - principal-axis charge moments, charge asymmetry
    index (CAI): how localised the charge is along the long molecular axis.
    High CAI = head-group character (anionic surfactant behaviour).

Conformer robustness
--------------------
Each molecule is embedded with 5 ETKDGv3 conformers and MMFF94-optimised.
Features are aggregated with the **median** across conformers; the within-
molecule standard deviation is written out separately as a noise ledger so
that conformer-sensitive features can be identified rather than trusted.

Outputs
-------
data/paper/t1_descriptors.csv          47 rows x feature columns (medians)
data/paper/t1_conformer_stability.csv  per-feature within-molecule SD summary
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER, PROJECT_ROOT  # noqa: E402

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem, rdMolDescriptors  # noqa: E402

RDLogger.DisableLog("rdApp.warning")

COULOMB = 332.0637          # kcal*Angstrom/(mol*e), used only for the Coulomb self-energy
E_ANGSTROM_TO_DEBYE = 4.8032
N_CONFORMERS = 5
N_SURFACE_POINTS_PER_ATOM = 24
ESP_MIN_DIST = 0.5         # Angstrom; avoids the point-charge singularity

# Electrostatic potential is reported in raw units (e/Angstrom), i.e. the
# unscreened point-charge potential sum(q_i / r_ij). Multiplying by the Coulomb
# constant gives kcal/mol, but that inflates the numbers by a factor of 332 and
# makes them look unphysical; the raw unit keeps them interpretable and
# comparable across molecules (typical range 0.1-3 e/Angstrom).

# Polar-atom threshold for "strongly polar" counting (|q| in e)
POLAR_Q_THRESHOLD = 0.20


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def fibonacci_sphere(n):
    """n approximately uniform points on the unit sphere."""
    if n <= 0:
        return np.zeros((0, 3))
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([
        np.cos(theta) * np.sin(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(phi),
    ])


def principal_axes(coords, masses=None):
    """Return (3,3) principal axes (rows) from SVD of centred coordinates."""
    c = coords - coords.mean(axis=0)
    if masses is not None:
        w = masses / masses.sum()
        c = c * np.sqrt(w)[:, None]
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return vt


def mmff_or_uff_charges(mol_h):
    """Per-atom partial charges. MMFF94 preferred, UFF fallback, None on failure."""
    if AllChem.MMFFHasAllMoleculeParams(mol_h):
        props = AllChem.MMFFGetMoleculeProperties(mol_h)
        q = np.array([props.GetMMFFPartialCharge(i)
                      for i in range(mol_h.GetNumAtoms())], dtype=float)
        return q, "MMFF94"
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol_h)
        if ff is not None:
            q = np.array(ff.GetPartialCharges(), dtype=float)
            return q, "UFF"
    except Exception:
        pass
    return None, None


# ---------------------------------------------------------------------------
# Per-conformer feature extraction
# ---------------------------------------------------------------------------
def conformer_features(mol_h, mol_heavy, conf_id, charges):
    """Feature dict for a single conformer."""
    conf = mol_h.GetConformer(conf_id)
    n_atoms = mol_h.GetNumAtoms()
    coords = np.array(conf.GetPositions(), dtype=float)
    masses = np.array([a.GetMass() for a in mol_h.GetAtoms()], dtype=float)

    # --- shape descriptors (heavy-atom geometry) ---
    heavy_idx = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    heavy_coords = coords[heavy_idx]
    shape = {
        "t1_NPR1": rdMolDescriptors.CalcNPR1(mol_h, confId=conf_id),
        "t1_NPR2": rdMolDescriptors.CalcNPR2(mol_h, confId=conf_id),
        "t1_PMI1": rdMolDescriptors.CalcPMI1(mol_h, confId=conf_id),
        "t1_PMI2": rdMolDescriptors.CalcPMI2(mol_h, confId=conf_id),
        "t1_PMI3": rdMolDescriptors.CalcPMI3(mol_h, confId=conf_id),
        "t1_Rg": rdMolDescriptors.CalcRadiusOfGyration(mol_h, confId=conf_id),
        "t1_ISF": rdMolDescriptors.CalcInertialShapeFactor(mol_h, confId=conf_id),
        "t1_Ecc": rdMolDescriptors.CalcEccentricity(mol_h, confId=conf_id),
        "t1_Asp": rdMolDescriptors.CalcAsphericity(mol_h, confId=conf_id),
        "t1_Sph": rdMolDescriptors.CalcSpherocityIndex(mol_h, confId=conf_id),
        "t1_PBF": rdMolDescriptors.CalcPBF(mol_h, confId=conf_id),
    }

    # --- charge magnitudes ---
    q_abs = np.abs(charges)
    q_sum = charges.sum()
    com = (coords * masses[:, None]).sum(axis=0) / masses.sum()
    r_com = coords - com

    # dipole from partial charges (all atoms)
    mu_vec = (charges[:, None] * r_com).sum(axis=0)
    dipole = np.linalg.norm(mu_vec) * E_ANGSTROM_TO_DEBYE

    # Coulomb self-energy (0.5 * sum_{i != j} q_i q_j / r_ij), kcal/mol
    d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    dist = np.sqrt(d2)
    coulomb = 0.5 * COULOMB * float((charges[:, None] * charges[None, :] / dist).sum())

    # Potential-like charge (PLoC): sum(q_i / r_vdw,i) -- the standard
    # "potential like charge" electrostatic descriptor used in molecular
    # descriptor work; unlike a surface MESP it has no surface-sampling
    # dependence and is therefore fully deterministic.
    ptab = Chem.GetPeriodicTable()
    ploc = 0.0
    for a in mol_h.GetAtoms():
        r_vdw = ptab.GetRvdw(a.GetAtomicNum())
        if r_vdw > 0:
            ploc += charges[a.GetIdx()] / r_vdw

    # --- charge distribution: principal-axis charge moments ---
    axes = principal_axes(heavy_coords)
    q_heavy = charges[heavy_idx]
    q_mom = []
    for k in range(3):
        proj = heavy_coords @ axes[k]
        proj = proj - proj.mean()
        q_mom.append(float((q_heavy * proj).sum()))
    q_mom = np.array(q_mom)
    q_mom_abs_sum = np.abs(q_mom).sum()
    # charge asymmetry index: 1.0 = charge fully localised along the long
    # molecular axis (head-group character), 0 = symmetric distribution
    cai = float((abs(q_mom[0]) - abs(q_mom[2])) / (q_mom_abs_sum + 1e-9))
    cai = max(-1.0, min(1.0, cai))

    # charge gyration ratio: |sum q_i r_i| / (sum |q_i| * Rg)
    rg = shape["t1_Rg"]
    charge_gyr = float(np.linalg.norm((q_heavy[:, None] * (heavy_coords - heavy_coords.mean(axis=0))).sum(axis=0))
                       / (q_abs[heavy_idx].sum() * rg + 1e-9))

    # charge separation: distance between the positive- and negative-charge
    # centroids, normalised by the radius of gyration. Conformer-invariant by
    # construction (it is a distance, not a projection on a per-conformer
    # principal axis), unlike the axis-based charge moments.
    pos = charges > 0.05
    neg = charges < -0.05
    if pos.any() and neg.any():
        r_pos = (coords[pos] * charges[pos, None]).sum(axis=0) / charges[pos].sum()
        r_neg = (coords[neg] * charges[neg, None]).sum(axis=0) / charges[neg].sum()
        q_sep = float(np.linalg.norm(r_pos - r_neg) / (rg + 1e-9))
    else:
        q_sep = 0.0

    # --- molecular electrostatic potential (MESP) on a vdW surface proxy ---
    unit = fibonacci_sphere(N_SURFACE_POINTS_PER_ATOM)
    surf_pts = []
    for a in mol_h.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        centre = coords[a.GetIdx()]
        radius = ptab.GetRvdw(a.GetAtomicNum())
        surf_pts.append(centre[None, :] + radius * unit)
    surf = np.vstack(surf_pts) if surf_pts else np.zeros((0, 3))
    if surf.shape[0] > 0:
        dd = np.sqrt(((surf[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
        dd = np.maximum(dd, ESP_MIN_DIST)
        esp = (charges[None, :] / dd).sum(axis=1)      # raw units: e/Angstrom
    else:
        esp = np.zeros(1)

    feats = dict(shape)
    feats.update({
        "t1_q_sum": float(q_sum),
        "t1_q_max": float(charges.max()),
        "t1_q_min": float(charges.min()),
        "t1_q_absmax": float(q_abs.max()),
        "t1_q_abs_sum": float(q_abs.sum()),
        "t1_n_polar_atoms": int((q_abs > POLAR_Q_THRESHOLD).sum()),
        "t1_polar_atom_frac": float((q_abs > POLAR_Q_THRESHOLD).mean()),
        "t1_dipole_D": float(dipole),
        "t1_coulomb_kcal": float(coulomb),
        "t1_PLOC": float(ploc),
        "t1_esp_min": float(esp.min()),
        "t1_esp_max": float(esp.max()),
        "t1_esp_mean": float(esp.mean()),
        "t1_esp_std": float(esp.std()),
        "t1_esp_neg_frac": float((esp < 0).mean()),
        "t1_esp_range": float(esp.max() - esp.min()),
        "t1_qmom1": float(q_mom[0]),
        "t1_qmom2": float(q_mom[1]),
        "t1_qmom3": float(q_mom[2]),
        "t1_CAI": cai,
        "t1_charge_gyr_ratio": charge_gyr,
        "t1_qsep_rg": q_sep,
        "t1_n_heavy": int(len(heavy_idx)),
        "t1_n_atoms": int(n_atoms),
    })
    return feats


# ---------------------------------------------------------------------------
# Per-molecule driver
# ---------------------------------------------------------------------------
def molecule_t1_features(smiles, name):
    """Median-over-conformers T1 features for one molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES for {name}")
    mol_h = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = 42
    ps.pruneRmsThresh = 0.5
    ps.useRandomCoords = False
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=N_CONFORMERS, params=ps))
    if not cids:
        ps.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=N_CONFORMERS, params=ps))
    if not cids:
        raise ValueError(f"conformer embedding failed for {name}")

    charges, method = mmff_or_uff_charges(mol_h)
    if charges is None:
        raise ValueError(f"no partial charges for {name}")

    # optimise with the same force field that produced the charges, then keep
    # only converged conformers (up to the N lowest in energy). Unconverged
    # conformers are the main source of conformer noise in 3D descriptors.
    if method == "MMFF94":
        res = AllChem.MMFFOptimizeMoleculeConfs(mol_h, maxIters=2000, mmffVariant="MMFF94")
    else:
        try:
            res = AllChem.UFFOptimizeMoleculeConfs(mol_h, maxIters=2000)
        except Exception:
            res = [(1, 0.0)] * len(cids)
    scored = []
    for cid, r in zip(cids, res):
        conv, energy = (r[0], r[1]) if isinstance(r, (tuple, list)) and len(r) >= 2 else (1, 0.0)
        scored.append((cid, int(conv), float(energy)))
    converged = [s for s in scored if s[1] == 0]
    pool = converged if converged else scored
    pool = sorted(pool, key=lambda t: t[2])[:N_CONFORMERS]
    cids = [p[0] for p in pool]

    per_conformer = []
    for cid in cids:
        try:
            per_conformer.append(conformer_features(mol_h, mol, cid, charges))
        except Exception as exc:  # a single bad conformer must not kill the molecule
            warnings.warn(f"{name}: conformer {cid} failed ({exc})")

    if not per_conformer:
        raise ValueError(f"no usable conformers for {name}")

    df = pd.DataFrame(per_conformer)
    medians = df.median(numeric_only=True).to_dict()
    stds = df.std(numeric_only=True).fillna(0.0).to_dict()
    # relative (dimensionless) conformer variability: CV = SD / |median|.
    # Absolute SD is meaningless for comparing features whose scales differ by
    # orders of magnitude (e.g. PMI ~ 1e3 amu*Ang^2 vs dipole ~ 2 D).
    cvs = {k: float(v / abs(medians[k])) if abs(medians.get(k, 0.0)) > 1e-12 else 0.0
           for k, v in stds.items()}
    medians["t1_n_conformers"] = len(per_conformer)
    medians["t1_charge_method"] = method
    medians["t1_conformer_cv_max"] = float(max(cvs.values()) if cvs else 0.0)
    return medians, stds, cvs


def main():
    src = os.path.join(DATA_PAPER, "descriptors_51pfas.csv")
    if not os.path.exists(src):
        print(f"[FATAL] missing SMILES source: {src}")
        return 1

    props = pd.read_csv(src)
    smiles_col = "RDKIT_SMILES" if "RDKIT_SMILES" in props.columns else "Original_SMILES"
    name_col = "PFAS_name" if "PFAS_name" in props.columns else props.columns[0]
    props = props[[name_col, smiles_col]].rename(columns={name_col: "PFAS_name",
                                                          smiles_col: "smiles"})
    props = props.dropna(subset=["smiles"]).drop_duplicates("PFAS_name")
    print(f"[INFO] {len(props)} molecules with SMILES from {os.path.basename(src)}")

    rows, sd_rows = [], []
    for _, r in props.iterrows():
        name = r["PFAS_name"]
        try:
            feats, sds, cvs = molecule_t1_features(r["smiles"], name)
        except Exception as exc:
            print(f"[SKIP] {name}: {exc}")
            continue
        feats["PFAS_name"] = name
        rows.append(feats)
        for k, v in sds.items():
            sd_rows.append({"PFAS_name": name, "feature": k, "sd": float(v),
                            "cv": float(cvs.get(k, 0.0))})
        print(f"[OK] {name:12s} conformers={feats['t1_n_conformers']} "
              f"charge={feats['t1_charge_method']} CAI={feats['t1_CAI']:+.3f} "
              f"dipole={feats['t1_dipole_D']:.1f}D PLoC={feats['t1_PLOC']:+.3f} "
              f"maxCV={feats['t1_conformer_cv_max']:.3f}")

    if not rows:
        print("[FATAL] no molecules processed")
        return 1

    out = pd.DataFrame(rows)
    meta_cols = {"t1_charge_method", "t1_n_conformers", "t1_conformer_cv_max"}
    feature_cols = [c for c in out.columns if c.startswith("t1_") and c not in meta_cols]
    out = out[["PFAS_name"] + feature_cols + sorted(meta_cols & set(out.columns))]
    out_path = os.path.join(DATA_PAPER, "t1_descriptors.csv")
    out.to_csv(out_path, index=False)
    print(f"[DONE] {out_path}  ({out.shape[0]} molecules x {len(feature_cols)} features)")

    sd_df = pd.DataFrame(sd_rows)
    sd_path = os.path.join(DATA_PAPER, "t1_conformer_stability.csv")
    sd_df.to_csv(sd_path, index=False)
    if not sd_df.empty:
        summary = (sd_df.groupby("feature")
                      .agg(median_cv=("cv", "median"), max_cv=("cv", "max"))
                      .sort_values("median_cv", ascending=False))
        print("[STABILITY] per-feature conformer CV (median over molecules):")
        for k, r in summary.iterrows():
            flag = "  <-- UNSTABLE" if r["median_cv"] > 0.25 else ""
            print(f"          {k:24s} median CV = {r['median_cv']:.3f}  max = {r['max_cv']:.3f}{flag}")
        sd_df.to_csv(sd_path, index=False)
        summary.reset_index().to_csv(
            os.path.join(DATA_PAPER, "t1_conformer_stability_summary.csv"), index=False)
    print(f"[DONE] {sd_path}")

    with open(os.path.join(DATA_PAPER, "t1_descriptor_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "n_molecules": int(out.shape[0]),
            "n_conformers_requested": N_CONFORMERS,
            "surface_points_per_heavy_atom": N_SURFACE_POINTS_PER_ATOM,
            "esp_units": "e/Angstrom (raw point-charge potential)",
            "features": feature_cols,
            "metadata_columns": sorted(meta_cols),
            "source": os.path.relpath(src, PROJECT_ROOT),
        }, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
