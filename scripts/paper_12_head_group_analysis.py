"""paper_12_head_group_analysis.py
==================================
Quantify the effect of PFAS head-group chemistry on Kd at matched molecular weight.

For each carbon-number bin, compare log Kd across PFAS subfamilies
(PFCA, PFSA, FOSA, FTSA, FTOH) at the same chain length.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared_config import DATA_PAPER

_DATA_PAPER = Path(DATA_PAPER)
INPUT = _DATA_PAPER / "feature_matrix_kd.csv"
OUR_PFAS = _DATA_PAPER / "PFAS_Properties.csv"
OUTPUT_TABLE = _DATA_PAPER / "head_group_effect_table.csv"
OUTPUT_ANOVA = _DATA_PAPER / "head_group_anova.csv"
OUTPUT_FIG = _DATA_PAPER / "head_group_boxplot.png"


def load_data():
    df = pd.read_csv(INPUT)
    pfas_info = pd.read_csv(OUR_PFAS)
    pfas_info["PFAS abbreviation"] = pfas_info["PFAS abbreviation"].str.strip()
    # Extract carbon count from molecular formula (digits before 'C')
    # Or use the C number column if available
    if "C number" in pfas_info.columns:
        pfas_info["c_number"] = pfas_info["C number"].astype(float)
    else:
        # Parse from formula: e.g., C4HF7O2 → 4
        pfas_info["c_number"] = (
            pfas_info["Empirical formula"]
            .str.extract(r"C(\d+)", expand=False)
            .astype(float)
        )
    return df, pfas_info


def main():
    df, pfas_info = load_data()

    # Merge subfamily and c_number into main data
    df = df.merge(
        pfas_info[["PFAS abbreviation", "subfamily", "c_number"]],
        left_on="PFAS_name",
        right_on="PFAS abbreviation",
        how="left",
    )

    # Focus on key subfamilies with multiple PFAS at same MW
    focus_subfamilies = ["PFCA", "PFSA", "FOSA", "FTSA", "FTOH"]
    df_focus = df[df["subfamily"].isin(focus_subfamilies)].copy()

    print(f"Total rows: {len(df)}")
    print(f"Focus rows: {len(df_focus)}")

    # Bin by carbon number. Drop rows whose c_number is NaN before casting
    # to int — without this, a polymer mixture (e.g. polymeric PFAS without a
    # clean C-count formula) would crash the script with a TypeError on
    # `.astype(int)`.
    n_before = len(df_focus)
    df_focus = df_focus.dropna(subset=["c_number"]).copy()
    n_dropped = n_before - len(df_focus)
    if n_dropped:
        print(f"  dropped {n_dropped} rows with NaN c_number (polymer/oligomer)")
    df_focus["c_bin"] = df_focus["c_number"].round().astype(int)

    # Per-subfamily mean log Kd
    table = (
        df_focus.groupby(["c_bin", "subfamily"])
        .agg(
            n=("log_Kd", "size"),
            mean_log_kd=("log_Kd", "mean"),
            std_log_kd=("log_Kd", "std"),
            median_log_kd=("log_Kd", "median"),
        )
        .reset_index()
    )
    table.to_csv(OUTPUT_TABLE, index=False)
    print(f"✅ table saved: {OUTPUT_TABLE}")
    print(table.to_string())

    # ANOVA per c_bin: does subfamily affect log_Kd?
    anova_rows = []
    for c_bin in sorted(df_focus["c_bin"].unique()):
        subset = df_focus[df_focus["c_bin"] == c_bin]
        groups = [g["log_Kd"].values for _, g in subset.groupby("subfamily") if len(g) >= 2]
        if len(groups) >= 2:
            f_stat, p_val = stats.f_oneway(*groups)
            anova_rows.append({
                "c_bin": c_bin,
                "n_total": len(subset),
                "n_subfamilies": len(groups),
                "f_statistic": round(float(f_stat), 4),
                "p_value": float(p_val),
                "significant_005": p_val < 0.05,
            })
        else:
            anova_rows.append({
                "c_bin": c_bin,
                "n_total": len(subset),
                "n_subfamilies": len(groups),
                "f_statistic": None,
                "p_value": None,
                "significant_005": False,
            })
    anova_df = pd.DataFrame(anova_rows)
    anova_df.to_csv(OUTPUT_ANOVA, index=False)
    print(f"✅ ANOVA saved: {OUTPUT_ANOVA}")
    print(anova_df.to_string())

    # Boxplot: log_Kd by subfamily at common C bins
    common_c = sorted(
        c for c in df_focus["c_bin"].unique()
        if df_focus[df_focus["c_bin"] == c]["subfamily"].nunique() >= 2
    )
    if common_c:
        fig, axes = plt.subplots(1, len(common_c), figsize=(4 * len(common_c), 4), sharey=True)
        if len(common_c) == 1:
            axes = [axes]
        for ax, c_bin in zip(axes, common_c):
            subset = df_focus[df_focus["c_bin"] == c_bin]
            sub_order = (
                subset.groupby("subfamily")["log_Kd"].median().sort_values().index.tolist()
            )
            data = [subset[subset["subfamily"] == s]["log_Kd"].values for s in sub_order]
            bp = ax.boxplot(data, labels=sub_order, patch_artist=True)
            for patch, color in zip(bp["boxes"], ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"][:len(sub_order)]):
                patch.set_facecolor(color)
            ax.set_title(f"C = {c_bin}")
            ax.set_ylabel("log Kd" if c_bin == common_c[0] else "")
            ax.tick_params(axis="x", rotation=30)
        fig.suptitle("Head-group effect on log Kd at matched carbon number")
        fig.tight_layout()
        fig.savefig(OUTPUT_FIG, dpi=200)
        plt.close(fig)
        print(f"✅ boxplot saved: {OUTPUT_FIG}")


if __name__ == "__main__":
    main()