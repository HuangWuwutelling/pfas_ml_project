"""paper_11_overlap_audit.py
============================
Source-aware strict-overlap audit between our training set and Fu 2025.

Strict overlap rule (PFAS + pH +/- 0.05 + OC +/- 0.05 + log10(Kd) +/- 0.005),
same as paper_10's check_xie_train_overlap.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Train against the actually-trained 1227-row feature matrix (not the 1849-row
# Final_data.csv superset) so the disjoint-subset claim reflects the artefact
# the model actually saw.
import _shared_config
TRAIN_DATA = Path(_shared_config.FEATURE_MATRIX)
FU_PRED = PROJECT_ROOT / "data" / "paper" / "kd_fu2025_external_validation.csv"
OUTPUT_REPORT = PROJECT_ROOT / "data" / "paper" / "kd_fu2025_overlap_report.json"
OUTPUT_DISJOINT = PROJECT_ROOT / "data" / "paper" / "kd_fu2025_disjoint_validation.csv"

PH_TOL = 0.05
OC_TOL = 0.05
LOGKD_TOL = 0.005


def _pick_col(columns, candidates):
    """Pick first matching column name from a list of candidates (case-insensitive)."""
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _resolve_training_columns(train_df):
    """Resolve pH / OC / logKd / PFAS columns from either feature_matrix_kd.csv or Final_data.csv."""
    # PFAS name
    pfas_col = _pick_col(train_df.columns, ["PFAS_name", "PFAS (abreviation)", "PFAS (Subfamily)"])
    # pH
    ph_col = _pick_col(train_df.columns, ["pH", "pH (measured)", "soil ph"])
    # OC percent
    oc_col = _pick_col(train_df.columns, ["Corg_%", "Corg (%)", "SOC", "soc", "oc", "oc_%"])
    # log Kd
    lkd_col = _pick_col(train_df.columns, ["log_Kd", "log Kd ([-])", "log_kd"])
    if not (pfas_col and ph_col and oc_col and lkd_col):
        # As a last resort, search by partial substring
        if not ph_col:
            for c in train_df.columns:
                cl = c.lower()
                if cl in ("ph", "soil ph") or "soil ph" in cl:
                    ph_col = c
                    break
        if not oc_col:
            for c in train_df.columns:
                cl = c.lower()
                if "corg" in cl or cl in ("soc", "oc", "oc_%"):
                    oc_col = c
                    break
        if not lkd_col:
            for c in train_df.columns:
                cl = c.lower()
                if "log_kd" in cl or cl == "log kd ([-])":
                    lkd_col = c
                    break
    return pfas_col, ph_col, oc_col, lkd_col


def find_strict_overlap(train_df, fu_df):
    """Find Fu rows that match a training row on (PFAS, pH, OC, logKd)."""
    train_df = train_df.copy()
    fu_df = fu_df.copy()

    pfas_col, ph_col, oc_col, lkd_col = _resolve_training_columns(train_df)

    info = {
        "pfas_col": pfas_col,
        "ph_col": ph_col,
        "oc_col": oc_col,
        "logkd_col": lkd_col,
        "n_train_rows": len(train_df),
    }

    if not (pfas_col and ph_col and oc_col and lkd_col):
        return np.array([False] * len(fu_df)), {**info, "error": "training columns not resolved",
                                                  "available_columns": list(train_df.columns)[:20]}

    train_ph = pd.to_numeric(train_df[ph_col], errors="coerce").values
    train_oc = pd.to_numeric(train_df[oc_col], errors="coerce").values
    train_lkd = pd.to_numeric(train_df[lkd_col], errors="coerce").values
    train_pfas = train_df[pfas_col].astype(str).str.strip().values

    fu_ph = pd.to_numeric(fu_df["pH"], errors="coerce").values
    fu_oc = pd.to_numeric(fu_df["SOC"], errors="coerce").values  # Fu uses 'SOC' for organic carbon %
    fu_lkd = pd.to_numeric(fu_df["logKd"], errors="coerce").values
    fu_pfas = fu_df["PFAS types"].astype(str).str.strip().values

    is_overlap = np.zeros(len(fu_df), dtype=bool)
    for i in range(len(fu_df)):
        if pd.isna(fu_ph[i]) or pd.isna(fu_oc[i]) or pd.isna(fu_lkd[i]):
            continue
        pfas_match = (train_pfas == fu_pfas[i])
        ph_match = np.abs(train_ph - fu_ph[i]) <= PH_TOL
        oc_match = np.abs(train_oc - fu_oc[i]) <= OC_TOL
        lkd_match = np.abs(train_lkd - fu_lkd[i]) <= LOGKD_TOL
        if (pfas_match & ph_match & oc_match & lkd_match).any():
            is_overlap[i] = True

    return is_overlap, info


def main():
    print("Loading training data...")
    train_df = pd.read_csv(TRAIN_DATA)

    print("Loading Fu predictions...")
    fu_pred = pd.read_csv(FU_PRED)

    print(f"Train: {len(train_df)} rows")
    print(f"Fu: {len(fu_pred)} rows")

    print(f"Finding strict-overlap rows (PFAS + pH +/- {PH_TOL} + OC +/- {OC_TOL} + logKd +/- {LOGKD_TOL})...")
    is_overlap, info = find_strict_overlap(train_df, fu_pred)
    n_overlap = int(is_overlap.sum())
    n_disjoint = int(len(fu_pred) - n_overlap)

    report = {
        "n_fu_total": int(len(fu_pred)),
        "n_overlap_strict": n_overlap,
        "n_disjoint": n_disjoint,
        "disjoint_subset_size": n_disjoint,
        "pct_overlap": round(100 * n_overlap / len(fu_pred), 2),
        "tolerances": {"ph": PH_TOL, "oc_pct": OC_TOL, "log10_kd": LOGKD_TOL},
        "info": info,
    }

    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    disjoint = fu_pred[~is_overlap].copy()
    disjoint.to_csv(OUTPUT_DISJOINT, index=False)

    print(f"OK overlap report: {OUTPUT_REPORT}")
    print(f"   strict overlap: {n_overlap} rows ({100*n_overlap/len(fu_pred):.1f}%)")
    print(f"   disjoint subset: {n_disjoint} rows")
    print(f"OK disjoint CSV: {OUTPUT_DISJOINT}")

    # Compute R^2 on disjoint subset
    from sklearn.metrics import r2_score, mean_squared_error

    y_true = pd.to_numeric(disjoint["logKd"], errors="coerce").values
    for label, col in [("Full 146-feat", "y_pred_full"), ("Simplified 4-feat", "y_pred_simplified")]:
        y_pred = pd.to_numeric(disjoint[col], errors="coerce").values
        valid = ~(np.isnan(y_pred) | np.isnan(y_true))
        r2 = r2_score(y_true[valid], y_pred[valid])
        rmse = np.sqrt(mean_squared_error(y_true[valid], y_pred[valid]))
        key = "disjoint_" + label.replace(" ", "_").replace("-", "_") + "_r2"
        report[key] = round(float(r2), 4)
        report["disjoint_" + label.replace(" ", "_").replace("-", "_") + "_rmse"] = round(float(rmse), 4)

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print()
    print("Disjoint subset performance:")
    print(f"  Full 146-feat:    R^2 = {report['disjoint_Full_146_feat_r2']:+.4f}")
    print(f"  Simplified 4-feat: R^2 = {report['disjoint_Simplified_4_feat_r2']:+.4f}")


if __name__ == "__main__":
    main()