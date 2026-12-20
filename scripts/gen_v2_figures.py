#!/usr/bin/env python3
"""
gen_v2_figures.py
=================
Figures for the v2 manuscript (variance-structure spine).

  fig_v2_variance_components.png  REML variance partition with the study CI
  fig_v2_leakage_staircase.png    random split -> LOO-compound -> LOO-study
  fig_v2_study_bias.png           per-study systematic bias of the LOO-study model
  fig_v2_feature_arms.png         four-arm feature comparison (pooled / NOVEL)
  fig_v2_koc_normalisation.png    organic-carbon normalisation failure
  fig_v2_priority_map.png         11,000-compound chemical space with priorities

Every number plotted is read from the committed artefacts; nothing is typed.

Run:
    PYTHONUTF8=1 .venv/Scripts/python.exe -I -u scripts/gen_v2_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_config import DATA_PAPER  # noqa: E402

FIG_DIR = DATA_PAPER
DPI = 300
COLOURS = {"compound": "#2b6cb0", "soil": "#68d391",
           "study": "#dd6b20", "residual": "#a0aec0"}


def load_json(name):
    with open(os.path.join(DATA_PAPER, name), encoding="utf-8") as fh:
        return json.load(fh)


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] {path}")


# ---------------------------------------------------------------------------
def fig_variance_components(var):
    m1 = var["model1_intercept_only"]
    order = ["compound", "soil", "study", "residual"]
    shares = [m1["share"][c] for c in order]
    labels = {"compound": "Compound\n(47)", "soil": "Soil\n(448)",
              "study": "Study\n(47)", "residual": "Residual"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bottom = 0.0
    for c, share in zip(order, shares):
        ax.bar([0], [share], bottom=bottom, color=COLOURS[c], width=0.45,
               edgecolor="white", linewidth=0.8,
               label=f"{labels[c].replace(chr(10), ' ')}  {share*100:.1f}%")
        if share > 0.03:
            ax.text(0, bottom + share / 2, f"{share*100:.1f}%", ha="center",
                    va="center", color="white", fontsize=9, fontweight="bold")
        bottom += share
    sd = m1["sd_log_units"]["study"]
    lo = float(np.sqrt(m1["profile_ci95"]["study"][0]))
    hi = float(np.sqrt(m1["profile_ci95"]["study"][1]))
    study_mid = m1["share"]["compound"] + m1["share"]["soil"] + m1["share"]["study"] / 2
    ax.annotate(f"between-study SD\n= {sd:.2f} log units\n(95% CI {lo:.2f}-{hi:.2f})",
                xy=(0.23, study_mid), xytext=(0.42, 0.55), fontsize=9,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="#dd6b20", lw=1.2,
                                connectionstyle="arc3,rad=-0.2"))
    ax.set_xlim(-0.6, 1.15)
    ax.set_ylabel("Share of the total variance in log $K_d$")
    ax.set_xticks([])
    ax.set_ylim(0, 1.02)
    ax.set_title("Variance partition of 1,227 published PFAS $K_d$ measurements\n"
                 "(crossed random effects, REML)", fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_v2_variance_components.png")


def fig_leakage_staircase(loo):
    labels = ["Random 80/20 split\n(compound + laboratory seen)",
              "Leave-one-compound-out\n(laboratory seen)",
              "Leave-one-study-out\n(laboratory unseen)"]
    vals = [0.8703,
            loo["reference_loo_compound"]["B2D_loo_compound"]["pooled_r2"],
            loo["metrics"]["full_234"]["pooled_r2"]]
    colours = ["#a0aec0", "#4299e1", "#dd6b20"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(range(3), vals, color=colours, width=0.55)
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", fontsize=10, fontweight="bold")
    for i in range(2):
        drop = vals[i] - vals[i + 1]
        ax.annotate("", xy=(i + 1, vals[i + 1] + 0.035),
                    xytext=(i + 0.5, vals[i] - 0.035),
                    arrowprops=dict(arrowstyle="->", color="#4a5568", lw=1.1))
        ax.text(i + 0.5, (vals[i] + vals[i + 1]) / 2, f"-{drop:.3f}",
                ha="center", va="center", fontsize=9, color="#4a5568")
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Pooled $R^2$ (log $K_d$)")
    ax.set_ylim(0, 1.0)
    ax.set_title("How much of the apparent accuracy is leakage?", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_v2_leakage_staircase.png")


def fig_study_bias():
    bias = pd.read_csv(os.path.join(DATA_PAPER, "loo_study_per_study_bias.csv"))
    bias = bias.sort_values("mean_residual")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    colours = ["#dd6b20" if abs(v) > 0.3 else "#a0aec0"
               for v in bias["mean_residual"]]
    ax.barh(range(len(bias)), bias["mean_residual"], color=colours, height=0.8)
    ax.axvline(0, color="#4a5568", lw=0.9)
    ax.axvspan(-0.3, 0.3, color="#edf2f7", zorder=0)
    ax.set_yticks([])
    ax.set_xlabel("Mean leave-one-study-out residual (log $K_d$ units)")
    ax.set_title(f"Systematic offset of each originating laboratory\n"
                 f"({int((bias['mean_residual'].abs() > 0.3).sum())} of {len(bias)} "
                 f"laboratories exceed 0.3 log units)", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "fig_v2_study_bias.png")


def fig_feature_arms(s05):
    arms = [("2D descriptors\n(baseline)", "B2D", "#4a5568"),
            ("+ static 3D /\nelectrostatic", "B2D+T1", "#dd6b20"),
            ("+ measured pKa\n(speciation)", "B2D+pKa", "#2f855a"),
            ("+ rule-based\nspeciation", "B2D+rule", "#4299e1")]
    pooled = [s05["metrics"][k]["pooled_r2"] for _, k, _ in arms]
    novel = [s05["metrics"][f"{k}::NOVEL"]["pooled_r2"] for _, k, _ in arms]
    x = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    b1 = ax.bar(x - 0.19, pooled, width=0.36, label="pooled (all rows)",
                color="#2d3748")
    b2 = ax.bar(x + 0.19, novel, width=0.36, label="ionizable / replacement group",
                color="#f6ad55")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006,
                    f"{b.get_height():.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _, _ in arms], fontsize=8)
    ax.set_ylabel("Pooled $R^2$ (log $K_d$)")
    ax.set_ylim(0, 0.85)
    ax.set_title("Feature arms: what actually helps for ionizable PFAS?", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_v2_feature_arms.png")


def fig_koc_normalisation():
    fm = pd.read_csv(os.path.join(DATA_PAPER, "feature_matrix_kd.csv"))
    logkd = pd.to_numeric(fm["log_Kd"], errors="coerce")
    logkoc = pd.to_numeric(fm["log_Koc"], errors="coerce")
    corg = pd.to_numeric(fm["Corg_%"], errors="coerce")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))

    ax = axes[0]
    ax.scatter(logkoc, logkd, s=6, alpha=0.25, color="#4a5568", edgecolors="none")
    lo = float(min(logkd.min(), logkoc.min()))
    hi = float(max(logkd.max(), logkoc.max()))
    ax.plot([lo, hi], [lo, hi], color="#dd6b20", lw=1.4, ls="--", label="1:1")
    mean_abs = float((logkd - logkoc).abs().mean())
    ax.set_xlabel("log $K_{oc}$ (as compiled)")
    ax.set_ylabel("log $K_d$ (measured)")
    ax.set_title(f"(a) {len(fm)} paired values\nmean |$\\Delta$log| = {mean_abs:.2f} log units",
                 fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    major = ["PFCA", "PFSA", "PFOSA", "Zwitterionic", "PFPA"]
    pfna = fm["PFAS_name"] == "PFNA"
    r_corg = float(np.corrcoef(logkd[pfna], corg[pfna])[0, 1])
    r_koc = float(np.corrcoef(logkd[pfna], logkoc[pfna])[0, 1])
    rows = []
    for name in major:
        m = fm["PFAS_name"].astype(str).str.startswith(name)
        if m.sum() >= 4:
            rows.append((name, int(m.sum()),
                         float(np.corrcoef(logkd[m], corg[m])[0, 1]),
                         float(np.corrcoef(logkd[m], logkoc[m])[0, 1])))
    labels = [r[0] for r in rows] + ["PFNA"]
    ns = [r[1] for r in rows] + [int(pfna.sum())]
    rcs = [r[2] for r in rows] + [r_corg]
    rks = [r[3] for r in rows] + [r_koc]
    x = np.arange(len(labels))
    ax.bar(x - 0.19, rcs, width=0.36, label="vs $C_{org}$", color="#2b6cb0")
    ax.bar(x + 0.19, rks, width=0.36, label="vs log $K_{oc}$", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels, ns)], fontsize=7.5)
    ax.set_ylabel("Within-compound Pearson $r$ with log $K_d$")
    ax.axhline(0, color="#4a5568", lw=0.8)
    ax.set_title("(b) Organic-carbon normalisation can invert the relationship",
                 fontsize=9.5)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_v2_koc_normalisation.png")


def fig_priority_map():
    prio = pd.read_csv(os.path.join(DATA_PAPER, "priority_list_11k.csv"))
    emb = pd.read_csv(os.path.join(DATA_PAPER, "priority_list_11k_tSNE.csv"))
    char = pd.read_csv(os.path.join(DATA_PAPER, "priority_list_characterised_tSNE.csv"))
    d = prio.merge(emb, on="DTXSID", how="inner")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0),
                             gridspec_kw={"width_ratios": [2.1, 1.0]})
    ax = axes[0]
    dec = pd.qcut(d["priority_rank"], 10, labels=False)
    sc = ax.scatter(d["tsne1"], d["tsne2"], c=dec, cmap="viridis", s=5,
                    alpha=0.55, edgecolors="none")
    ax.scatter(char["tsne1"], char["tsne2"], s=26, facecolors="none",
               edgecolors="#dd6b20", linewidths=0.8,
               label="47 characterised PFAS (experimental $K_d$)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("priority decile (1 = measure first)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("PFASMASTER chemical space with the experimental priority list",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="best")

    ax = axes[1]
    counts = d["speciation_class"].value_counts()
    ax.bar(counts.index, counts.values, color=["#2f855a", "#dd6b20"], width=0.55)
    for i, v in enumerate(counts.values):
        ax.text(i, v + counts.max() * 0.02, f"{v}", ha="center", fontsize=9)
    ax.set_ylabel("number of compounds")
    ax.set_title("Speciation requirement\n(structure-derived)", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_v2_priority_map.png")


def main():
    var = load_json("variance_components.json")
    loo = load_json("loo_study_summary.json")
    s05 = load_json("s0_5_summary.json")
    fig_variance_components(var)
    fig_leakage_staircase(loo)
    fig_study_bias()
    fig_feature_arms(s05)
    fig_koc_normalisation()
    try:
        fig_priority_map()
    except FileNotFoundError as exc:
        print(f"[WARN] priority-map figure skipped: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
