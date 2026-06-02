#!/usr/bin/env python3
"""
Generate thesis figures from Phase 1, Phase 2, and Phase 3 experiment results.

Outputs (saved to thesis/figures/):
  fig_baseline_cindex.pdf   -- Phase 1 C-index horizontal bar chart with 95% CI
  fig_baseline_auc.pdf      -- Phase 1: 1yr / 3yr time-dependent AUC grouped bars
  fig_mri_dice.pdf          -- Phase 3: Prostate158 per-case CG / PZ Dice scatter+box
  fig_wsi_cindex.pdf        -- Phase 2: WSI modality comparison C-index bar chart
  fig_wsi_auc.pdf           -- Phase 2: WSI modality 1yr / 3yr AUC grouped bars

Usage:
  conda run -n pca4 python experiments/generate_figures.py
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Paths ──────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[2]
THESIS_ROOT = ROOT.parent / "thesis"
RES_DIR     = Path(__file__).resolve().parent / "results"
FIG_DIR     = THESIS_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

P1_JSON = RES_DIR / "phase1_clinical_baselines.json"
P2_JSON = RES_DIR / "phase2_wsi_experiments.json"

# ── Style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Serif",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
})

CAT_COLORS = {
    "Traditional stats": "#4C72B0",
    "Traditional ML":    "#DD8452",
    "Deep survival":     "#55A868",
}

MODEL_META = [
    ("Cox_PH",       "Cox PH",             "Traditional stats"),
    ("CAPRA_approx", "CAPRA (approx.)",    "Traditional stats"),
    ("GBM_Survival", "GBM Survival",       "Traditional ML"),
    ("RSF",          "Rand. Surv. Forest", "Traditional ML"),
    ("DeepSurv",     "DeepSurv",           "Deep survival"),
    ("MLP_DeepHit",  "MLP + DeepHit",      "Deep survival"),
]

with open(P1_JSON) as f:
    p1 = json.load(f)


# ══════════════════════════════════════════════════════════════
# Figure 1: C-index horizontal bar chart
# ══════════════════════════════════════════════════════════════
def fig_baseline_cindex():
    labels, colors = [], []
    cvals, ci_lo, ci_hi = [], [], []

    for key, label, cat in MODEL_META:
        m = p1[key]
        labels.append(label)
        colors.append(CAT_COLORS[cat])
        cvals.append(m["cindex"])
        ci_lo.append(m["cindex"] - m["cindex_ci_lo"])
        ci_hi.append(m["cindex_ci_hi"] - m["cindex"])

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))

    ax.barh(y, cvals, color=colors, alpha=0.82, height=0.55,
            xerr=[ci_lo, ci_hi],
            error_kw=dict(ecolor="#333", capsize=4, capthick=1.2, elinewidth=1.2))

    for i, (v, lo, hi) in enumerate(zip(cvals, ci_lo, ci_hi)):
        ax.text(v + hi + 0.006, i, f"{v:.3f}", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("C-index  (95% bootstrap CI from 5-fold means)")
    ax.set_xlim(0.50, 0.83)
    ax.axvline(0.5, color="gray", lw=0.8, ls=":")
    ax.axvline(cvals[0], color=CAT_COLORS["Traditional stats"],
               lw=1.1, ls="--", alpha=0.55, label="Cox PH reference")

    legend_patches = [mpatches.Patch(color=c, label=cat, alpha=0.82)
                      for cat, c in CAT_COLORS.items()]
    ax.legend(handles=legend_patches, loc="lower right", framealpha=0.9)
    ax.set_title("Clinical Baseline C-index  (TCGA-PRAD, 5-fold CV)", pad=8)
    fig.tight_layout()
    out = FIG_DIR / "fig_baseline_cindex.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════
# Figure 2: 1yr / 3yr AUC grouped bar chart
# ══════════════════════════════════════════════════════════════
def fig_baseline_auc():
    labels = [label for _, label, _ in MODEL_META]
    colors = [CAT_COLORS[cat] for _, _, cat in MODEL_META]
    auc1   = [p1[k]["auc_1yr"] for k, _, _ in MODEL_META]
    auc3   = [p1[k]["auc_3yr"] for k, _, _ in MODEL_META]
    auc1_e = [p1[k]["auc_1yr_std"] for k, _, _ in MODEL_META]
    auc3_e = [p1[k]["auc_3yr_std"] for k, _, _ in MODEL_META]

    x, w = np.arange(len(labels)), 0.35
    fig, ax = plt.subplots(figsize=(8.2, 4))

    ax.bar(x - w/2, auc1, width=w, label="1-yr AUC", alpha=0.85,
           color=colors, yerr=auc1_e,
           error_kw=dict(ecolor="#333", capsize=3, capthick=1))
    ax.bar(x + w/2, auc3, width=w, label="3-yr AUC", alpha=0.48,
           color=colors, yerr=auc3_e,
           error_kw=dict(ecolor="#333", capsize=3, capthick=1))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Time-dependent AUC  (+/-SD)")
    ax.set_ylim(0.50, 0.97)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")

    legend_lines = [
        mpatches.Patch(facecolor="gray", alpha=0.85, label="1-yr AUC"),
        mpatches.Patch(facecolor="gray", alpha=0.45, label="3-yr AUC"),
    ]
    ax.legend(handles=legend_lines, loc="upper right", framealpha=0.9)
    ax.set_title("Time-dependent AUC at 1 yr and 3 yr  (TCGA-PRAD)", pad=8)
    fig.tight_layout()
    out = FIG_DIR / "fig_baseline_auc.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════
# Figure 3: Prostate158 per-case Dice  (scatter + box)
# ══════════════════════════════════════════════════════════════
def fig_mri_dice():
    cg = [0.8343, 0.9179, 0.9219, 0.8504, 0.9049, 0.8809, 0.8988,
          0.8696, 0.8663, 0.8521, 0.8543, 0.8637, 0.8544, 0.8729,
          0.8957, 0.8609, 0.8733, 0.8763, 0.9197]
    pz = [0.8428, 0.7775, 0.7585, 0.7379, 0.7877, 0.7718, 0.7607,
          0.7807, 0.7246, 0.6872, 0.8270, 0.8224, 0.7576, 0.8387,
          0.7545, 0.7108, 0.7691, 0.6662, 0.6191]
    cases = np.arange(1, 20)
    cg_mean, cg_std = np.mean(cg), np.std(cg)
    pz_mean, pz_std = np.mean(pz), np.std(pz)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)

    # ── Left: per-case line ───────────────────────────────────
    ax = axes[0]
    ax.plot(cases, cg, "o-", color="#4C72B0", lw=1.4, ms=5,
            label=f"CG  mean={cg_mean:.3f}")
    ax.plot(cases, pz, "s--", color="#DD8452", lw=1.4, ms=5,
            label=f"PZ  mean={pz_mean:.3f}")
    ax.axhline(cg_mean, color="#4C72B0", lw=1.0, ls=":", alpha=0.65)
    ax.axhline(pz_mean, color="#DD8452", lw=1.0, ls=":", alpha=0.65)
    ax.fill_between(cases, cg_mean - cg_std, cg_mean + cg_std,
                    color="#4C72B0", alpha=0.10)
    ax.fill_between(cases, pz_mean - pz_std, pz_mean + pz_std,
                    color="#DD8452", alpha=0.10)
    ax.set_xlabel("Test case index")
    ax.set_ylabel("Dice coefficient")
    ax.set_ylim(0.55, 1.00)
    ax.set_xticks(cases)
    ax.set_xticklabels(cases, fontsize=7.5)
    ax.legend(loc="lower left", framealpha=0.9)
    ax.set_title("Per-case Dice scores", pad=6)

    # ── Right: box + scatter ──────────────────────────────────
    ax2 = axes[1]
    bp = ax2.boxplot([cg, pz],
                     labels=["Central gland (CG)", "Peripheral zone (PZ)"],
                     patch_artist=True,
                     medianprops=dict(color="black", lw=2),
                     boxprops=dict(alpha=0.7),
                     whiskerprops=dict(lw=1.2),
                     capprops=dict(lw=1.2))
    bp["boxes"][0].set_facecolor("#4C72B0")
    bp["boxes"][1].set_facecolor("#DD8452")

    rng = np.random.default_rng(0)
    for xi, vals, col in [(1, cg, "#4C72B0"), (2, pz, "#DD8452")]:
        jx = xi + rng.uniform(-0.07, 0.07, len(vals))
        ax2.scatter(jx, vals, alpha=0.55, s=22, zorder=3, color=col)
        m, s = np.mean(vals), np.std(vals)
        ax2.text(xi, 0.587, f"{m:.3f}+/-{s:.3f}", ha="center",
                 fontsize=8.5, color=col)

    ax2.set_ylabel("Dice coefficient")
    ax2.set_ylim(0.55, 1.00)
    ax2.set_title("Overall distribution  (n=19)", pad=6)

    fig.suptitle("Prostate158 Test Set: MRI Prostate Zone Segmentation"
                 "  (MONAI Prostate MRI Anatomy Bundle)",
                 fontsize=10.5, y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "fig_mri_dice.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════
# Figure 4: Phase 2 — WSI modality comparison C-index
# ══════════════════════════════════════════════════════════════
def fig_wsi_cindex():
    if not P2_JSON.exists():
        print(f"[SKIP] {P2_JSON} not found — run phase2_wsi_experiments.py first")
        return

    with open(P2_JSON) as f:
        p2 = json.load(f)

    # Phase 1 Cox PH reference (full 500-patient cohort)
    cox_c  = p1["Cox_PH"]["cindex"]
    cox_lo = p1["Cox_PH"]["cindex_ci_lo"]
    cox_hi = p1["Cox_PH"]["cindex_ci_hi"]

    WSI_COLORS = {
        "WSI only":          "#9467BD",
        "Clinical only":     "#4C72B0",
        "Clinical + WSI":    "#2CA02C",
        "Cox PH (Phase 1)":  "#8C8C8C",
    }

    model_rows = [
        ("WSI_only",           "WSI only",       "WSI only"),
        ("Clinical_only_subset","Clinical only",  "Clinical only"),
        ("Clinical_WSI_fusion","Clinical + WSI", "Clinical + WSI"),
    ]

    labels, cvals, ci_lo_err, ci_hi_err, colors = [], [], [], [], []

    for key, label, cat in model_rows:
        if key not in p2:
            continue
        m = p2[key]
        labels.append(label)
        colors.append(WSI_COLORS[cat])
        cvals.append(m["cindex"])
        ci_lo_err.append(m["cindex"] - m["cindex_ci_lo"])
        ci_hi_err.append(m["cindex_ci_hi"] - m["cindex"])

    # Append Phase 1 Cox PH as reference bar
    labels.append("Cox PH (Phase 1\nfull cohort)")
    colors.append(WSI_COLORS["Cox PH (Phase 1)"])
    cvals.append(cox_c)
    ci_lo_err.append(cox_c - cox_lo)
    ci_hi_err.append(cox_hi - cox_c)

    y   = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 4))

    ax.barh(y, cvals, color=colors, alpha=0.82, height=0.55,
            xerr=[ci_lo_err, ci_hi_err],
            error_kw=dict(ecolor="#333", capsize=4, capthick=1.2, elinewidth=1.2))

    for i, (v, lo, hi) in enumerate(zip(cvals, ci_lo_err, ci_hi_err)):
        ax.text(v + hi + 0.006, i, f"{v:.3f}", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("C-index  (95% bootstrap CI from 5-fold means)")
    all_vals = [v - lo for v, lo in zip(cvals, ci_lo_err)]
    ax.set_xlim(max(0.40, min(all_vals) - 0.05), 0.88)
    ax.axvline(0.5, color="gray", lw=0.8, ls=":")
    ax.axvline(cox_c, color=WSI_COLORS["Cox PH (Phase 1)"],
               lw=1.1, ls="--", alpha=0.6, label="Cox PH reference")

    legend_patches = [
        mpatches.Patch(color=WSI_COLORS[cat], label=cat, alpha=0.82)
        for cat in ["WSI only", "Clinical only", "Clinical + WSI", "Cox PH (Phase 1)"]
    ]
    ax.legend(handles=legend_patches, loc="lower right", framealpha=0.9)
    ax.set_title(
        "Phase 2: WSI Modality Comparison  (TCGA-PRAD, n≈50, 5-fold CV)",
        pad=8,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig_wsi_cindex.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ══════════════════════════════════════════════════════════════
# Figure 5: Phase 2 — WSI modality 1yr / 3yr AUC
# ══════════════════════════════════════════════════════════════
def fig_wsi_auc():
    if not P2_JSON.exists():
        print(f"[SKIP] {P2_JSON} not found — run phase2_wsi_experiments.py first")
        return

    with open(P2_JSON) as f:
        p2 = json.load(f)

    model_rows = [
        ("WSI_only",            "WSI only"),
        ("Clinical_only_subset","Clinical only"),
        ("Clinical_WSI_fusion", "Clinical + WSI"),
    ]

    labels, auc1, auc3, auc1_e, auc3_e, colors = [], [], [], [], [], []
    _pal = ["#9467BD", "#4C72B0", "#2CA02C"]

    for (key, label), col in zip(model_rows, _pal):
        if key not in p2:
            continue
        m = p2[key]
        a1 = m.get("auc_1yr", float("nan"))
        a3 = m.get("auc_3yr", float("nan"))
        if np.isnan(a1) and np.isnan(a3):
            continue
        labels.append(label)
        auc1.append(a1 if not np.isnan(a1) else 0)
        auc3.append(a3 if not np.isnan(a3) else 0)
        auc1_e.append(m.get("auc_1yr_std", 0))
        auc3_e.append(m.get("auc_3yr_std", 0))
        colors.append(col)

    if len(labels) == 0:
        print("[SKIP] No AUC data in phase2 results")
        return

    x, w = np.arange(len(labels)), 0.32
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(x - w/2, auc1, width=w, label="1-yr AUC", alpha=0.88,
           color=colors, yerr=auc1_e,
           error_kw=dict(ecolor="#333", capsize=3, capthick=1))
    ax.bar(x + w/2, auc3, width=w, label="3-yr AUC", alpha=0.48,
           color=colors, yerr=auc3_e,
           error_kw=dict(ecolor="#333", capsize=3, capthick=1))

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Time-dependent AUC  (+/- SD)")
    ax.set_ylim(0, 1.00)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")

    legend_lines = [
        mpatches.Patch(facecolor="gray", alpha=0.88, label="1-yr AUC"),
        mpatches.Patch(facecolor="gray", alpha=0.45, label="3-yr AUC"),
    ]
    ax.legend(handles=legend_lines, loc="upper right", framealpha=0.9)
    ax.set_title(
        "Phase 2: Time-dependent AUC — WSI Modality Comparison  (TCGA-PRAD)",
        pad=8,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig_wsi_auc.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    fig_baseline_cindex()
    fig_baseline_auc()
    fig_mri_dice()
    fig_wsi_cindex()
    fig_wsi_auc()
    print("\nAll figures generated.")
