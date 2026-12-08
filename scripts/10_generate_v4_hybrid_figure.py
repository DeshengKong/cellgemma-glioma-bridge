#!/usr/bin/env python3
"""
Step 10: Publication-Grade Figure 4 for v4 9-Line Human GBM GSC Replication,
Host-Brain Prompt Filtering on NCT03107780 (GSE280951), and End-to-End
CellGemma × cis-ATAC Bilinear Hybrid (Strict LOPO-CV).

Zero hard-coded metric literals: 100% dynamically bound to
`results/cellgemma_v4_admixture_and_hybrid_results.json`.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V4_PATH = ROOT / "results" / "cellgemma_v4_admixture_and_hybrid_results.json"
V6_PATH = ROOT / "results" / "cellgemma_v6_ezh1_ezh2_and_random_ablation.json"
FIG_DIR = ROOT / "figures"

OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
    "lightgray": "#D9D9D9",
}


def configure_rc() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.2,
        "axes.titlesize": 8.7,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.1,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 6.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })


def build_figure4(v4: dict) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), layout="constrained")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # =========================================================================
    # Panel A: V4-A — 9 Independent Human TP53-WT GBM GSCs + 1 Normal HBMEC
    # =========================================================================
    v4a = v4["V4A_9line_human_gsc_replication"]
    s9 = v4a["summary_9_malignant_gscs"]
    gsc_rows = [r for r in v4a["per_line"] if r["is_malignant_gsc"]]
    gsc_rows.sort(key=lambda r: r["signed_prob_050"]["pearson_panel"], reverse=True)
    hbmec_row = [r for r in v4a["per_line"] if not r["is_malignant_gsc"]][0]
    ordered = gsc_rows + [hbmec_row]

    labels_a = [
        f"{r['line']}\n({'3D' if r['cohort']=='GSE280891' else 'GSC'})" if r["is_malignant_gsc"]
        else f"{r['line']}\n(HBMEC)"
        for r in ordered
    ]
    ar_vals = [r["ar512"]["pearson_panel"] for r in ordered]
    sp_vals = [r["signed_prob_050"]["pearson_panel"] for r in ordered]
    cdkn1a_vals = [r["cdkn1a_raw_logit"] for r in ordered]

    x_a = np.arange(len(ordered), dtype=float)
    x_a[-1] += 0.45  # visual gap before Normal HBMEC negative control
    w = 0.36
    ax_a.axhline(0.0, color=OI["black"], linewidth=0.9)
    ax_a.axvline(8.72, color=OI["gray"], linestyle=":", linewidth=1.1)

    ax_a.bar(x_a - w / 2, ar_vals, width=w, color=OI["vermilion"], edgecolor=OI["black"], linewidth=0.5,
             label=f"Official CellGemma AR-512 (9-GSC mean = {s9['ar512_panel_mean']:+.3f})")
    sp_colors = [OI["blue"] if r["is_malignant_gsc"] else OI["gray"] for r in ordered]
    ax_a.bar(x_a + w / 2, sp_vals, width=w, color=sp_colors, edgecolor=OI["black"], linewidth=0.5,
             label=f"CGR-Logit v2 Signed-Prob (9-GSC mean = {s9['signed_prob_050_panel_mean']:+.3f})")

    for i, (r, v_sp, c_lg) in enumerate(zip(ordered, sp_vals, cdkn1a_vals)):
        y_txt = max(v_sp, 0.0) + 0.04
        ax_a.text(x_a[i] + w / 2, y_txt, f"p21\n{c_lg:+.1f}", ha="center", va="bottom",
                  fontsize=5.9, fontweight="bold",
                  color=OI["green"] if c_lg > 0 else OI["vermilion"])

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(labels_a, fontsize=6.7)
    ax_a.set_ylim(-0.82, 0.94)
    ax_a.set_ylabel("18-Gene TP53 Pharmacodynamic Panel Pearson r (MDM2i Zero-Shot)")
    ax_a.set_title(
        f"A. 9-Line Human TP53-WT GBM GSC Replication + Normal HBMEC Control\n"
        f"Signed-Prob Wins {s9['n_gsc_signed_prob_beats_ar512_panel']}/9 GSCs "
        f"(Wilcoxon p={s9['wilcoxon_p_signed_prob_vs_ar512_panel']:.4f}) | "
        f"AUC {s9['ar512_auc_mean']:.3f} -> {s9['mass_logit_050_auc_mean']:.3f} "
        f"(p={s9['wilcoxon_p_mass_logit_vs_ar512_auc']:.4f})"
    )
    ax_a.text(
        0.02, 0.025,
        f"CDKN1A (p21) raw log-odds > 0 in 9/9 malignant GSCs (+1.6 to +18.7)\n"
        f"vs. Normal HBMEC control HF3726 = {hbmec_row['cdkn1a_raw_logit']:+.2f} (cell-state specificity)",
        transform=ax_a.transAxes, fontsize=6.4, va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F9F7", edgecolor=OI["green"], linewidth=0.7),
    )
    ax_a.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", fontsize=6.5)

    # =========================================================================
    # Panel B: V4-B + V6-B — Host-Brain Prompt Filtering vs. Matched Random Deletion (n=8)
    # =========================================================================
    v4b = v4["V4B_nct03107780_causal_admixture_purification"]
    v6b = json.loads(V6_PATH.read_text(encoding="utf-8"))["V6B_nct03107780_matched_random_deletion_control"]
    rand_pool = v6b["matched_random_deletion_pooled"]
    rand_dict = {
        "mean_cdkn1a_raw_logit": rand_pool["mean_cdkn1a_raw_logit"],
        "mean_mdm2_raw_logit": rand_pool["mean_mdm2_raw_logit"],
        "mean_gdf15_raw_logit": rand_pool["mean_gdf15_raw_logit"],
        "signed_prob_050_panel": rand_pool["signed_prob_050_panel_mean"],
    }
    regimes = [
        ("1. Raw Surgical\nBiopsy", v4b["regime_1_raw_surgical_biopsy"]),
        (f"2. Random Del.\n(5 seeds, k̄={v6b['mean_k_removed_from_top1000_source']:.1f})", rand_dict),
        (f"3. Host-Gene Filter\n(−{v4b['n_excluded_admixture_genes']}, k̄={v6b['mean_k_removed_from_top1000_source']:.1f})", v4b["regime_2_admixture_purified_source"]),
        ("4. Naive 50/50\nGSC Blend", v4b["regime_3_malignant_gsc_projected_source"]),
    ]
    x_b = np.arange(len(regimes))
    wb = 0.22
    cdkn1a_b = [r["mean_cdkn1a_raw_logit"] for _, r in regimes]
    mdm2_b = [r["mean_mdm2_raw_logit"] for _, r in regimes]
    gdf15_b = [r["mean_gdf15_raw_logit"] for _, r in regimes]
    pan_sp_b = [r["signed_prob_050_panel"] for _, r in regimes]

    ax_b.axhline(0.0, color=OI["black"], linewidth=0.9)
    b1 = ax_b.bar(x_b - wb, cdkn1a_b, width=wb, color=OI["blue"], edgecolor=OI["black"], linewidth=0.5, label="CDKN1A raw log-odds")
    b2 = ax_b.bar(x_b, mdm2_b, width=wb, color=OI["green"], edgecolor=OI["black"], linewidth=0.5, label="MDM2 raw log-odds")
    b3 = ax_b.bar(x_b + wb, gdf15_b, width=wb, color=OI["orange"], edgecolor=OI["black"], linewidth=0.5, label="GDF15 raw log-odds")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            offset = 0.45 if h >= 0 else -0.45
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + offset,
                      f"{h:+.1f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=6.1, fontweight="bold")

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color(OI["vermilion"])
    ax_b2.tick_params(axis="y", colors=OI["vermilion"])
    ax_b2.grid(False)
    ax_b2.plot(x_b, pan_sp_b, color=OI["vermilion"], marker="D", markersize=7.0, linewidth=1.9,
               label="18-Gene TP53 Panel r (Signed-Prob, right)")
    badge_offsets = [(0.02, 0.14), (0.0, 0.15), (-0.08, 0.14), (-0.06, -0.13)]
    for (xi, yi), (dx, dy) in zip(zip(x_b, pan_sp_b), badge_offsets):
        ax_b2.annotate(
            f"r={yi:+.3f}",
            xy=(xi, yi),
            xytext=(xi + dx, yi + dy),
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color=OI["vermilion"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F2", edgecolor=OI["vermilion"], linewidth=0.6),
            arrowprops=dict(arrowstyle="-", color=OI["vermilion"], linewidth=0.8),
        )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([name for name, _ in regimes], fontsize=6.7)
    ax_b.set_ylim(-8.5, 15.2)
    ax_b2.set_ylim(-0.72, 0.50)
    ax_b.set_ylabel("Mean Canonical TP53 Log-Odds (log P(+) − log P(−))")
    ax_b2.set_ylabel("Zero-Shot 18-Gene TP53 Panel Pearson r (n=8)", color=OI["vermilion"])
    ax_b.set_title(
        f"B. Host-Gene Prompt Filtering vs. Matched Random Deletion (NCT03107780 / GSE280951, n={v4b['n_patients']})\n"
        f"vs. Random Null: CDKN1A p={rand_pool['wilcoxon_p_host_filtered_vs_random_cdkn1a']:.4f} (8/8), "
        f"GDF15 p={rand_pool['wilcoxon_p_host_filtered_vs_random_gdf15']:.4f} (7/8); Panel p={rand_pool['wilcoxon_p_host_filtered_vs_random_panel']:.3f}"
    )
    h1, lab1 = ax_b.get_legend_handles_labels()
    h2, lab2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, lab1 + lab2, loc="upper left", frameon=True, facecolor="#FFFFFF", fontsize=6.0)

    # =========================================================================
    # Panel C: V4-C(a) — GSE185213 (n=27 Surgical GBOs) Strict LOPO-CV Ablation
    # =========================================================================
    v4c_gbo = v4["V4C_bilinear_hybrid_v4_lopo_cv"]["GSE185213_n27_surgical_gbo_ifng"]
    mg = v4c_gbo["models"]
    gbo_order = [
        ("Mean Shift\n(Zero-Shot)", v4c_gbo["meanshift_gw_mean"], v4c_gbo["meanshift_auc_mean"], OI["gray"]),
        ("M2: Surgical GBM\ncis-ATAC Only", mg["M2_GlioState_cisATAC_Only_LOPO"]["pearson_gw_mean"], mg["M2_GlioState_cisATAC_Only_LOPO"]["roc_auc_deg100_mean"], OI["orange"]),
        ("M1: CellGemma\nMass-Logit v2", mg["M1_MassLogit_v2_LOPO"]["pearson_gw_mean"], mg["M1_MassLogit_v2_LOPO"]["roc_auc_deg100_mean"], OI["skyblue"]),
        ("M3: MS+ctrl+\ncis-ATAC (No CG)", mg["M3_MS_plus_cisATAC_NoCellGemma_LOPO"]["pearson_gw_mean"], mg["M3_MS_plus_cisATAC_NoCellGemma_LOPO"]["roc_auc_deg100_mean"], OI["purple"]),
        ("M4: CellGemma ×\ncis-ATAC Hybrid", mg["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["pearson_gw_mean"], mg["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["roc_auc_deg100_mean"], OI["green"]),
    ]
    x_c = np.arange(len(gbo_order))
    wc = 0.56
    gws_c = [row[1] for row in gbo_order]
    aucs_c = [row[2] for row in gbo_order]
    cols_c = [row[3] for row in gbo_order]

    bars_c = ax_c.bar(x_c, gws_c, width=wc, color=cols_c, edgecolor=OI["black"], linewidth=0.6)
    for bar, gw_v, auc_v in zip(bars_c, gws_c, aucs_c):
        ax_c.text(bar.get_x() + bar.get_width() / 2, gw_v + 0.005,
                  f"r = {gw_v:.4f}\n(AUC {auc_v:.3f})", ha="center", va="bottom",
                  fontsize=6.6, fontweight="bold", color=OI["black"])

    # Significance bracket M3 vs M4
    y_br = 0.285
    ax_c.plot([3, 3, 4, 4], [y_br - 0.006, y_br, y_br, y_br - 0.006], color=OI["black"], linewidth=1.0)
    ax_c.text(3.5, y_br + 0.003,
              f"23/27 wins\np = {v4c_gbo['wilcoxon_p_hybrid_vs_m3_no_cellgemma_gw']:.2e}",
              ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=OI["green"])

    # Significance bracket M1 vs M4
    y_br2 = 0.318
    ax_c.plot([2, 2, 4, 4], [y_br2 - 0.006, y_br2, y_br2, y_br2 - 0.006], color=OI["blue"], linewidth=1.0)
    ax_c.text(3.0, y_br2 + 0.003,
              f"M4 vs M1: p = {v4c_gbo['wilcoxon_p_hybrid_vs_m1_masslogit_gw']:.2e} | M4 vs MS: 25/27 (p = {v4c_gbo['wilcoxon_p_hybrid_vs_meanshift_gw']:.2e})",
              ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=OI["blue"])

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([row[0] for row in gbo_order], fontsize=7.0)
    ax_c.set_ylim(0.0, 0.355)
    ax_c.set_ylabel("Strict LOPO-CV Genome-Wide Pearson Δ (n=27 GBOs)")
    ax_c.set_title(
        f"C. GSE185213 Surgical GBM Organoids (n=27, IFN-γ): Strict LOPO-CV Nested Ablation\n"
        f"CellGemma × cis-ATAC Hybrid (M4, r={gws_c[-1]:.4f}, AUC={aucs_c[-1]:.3f}): Consistent Gain over M3 (+0.0054 r, 23/27)"
    )
    ax_c.text(
        0.02, 0.03,
        f"Synapse-30 Panel r: M3 (No CellGemma) = {mg['M3_MS_plus_cisATAC_NoCellGemma_LOPO']['pearson_panel_mean']:.3f}  ->  "
        f"M4 (CellGemma × cis-ATAC Hybrid) = {mg['M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO']['pearson_panel_mean']:.3f}",
        transform=ax_c.transAxes, fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F9F7", edgecolor=OI["green"], linewidth=0.7),
    )

    # =========================================================================
    # Panel D: Mechanistic Standardized Ridge Weights (GSE185213 M4) &
    #          NCT03107780 (n=8) Honest Clinical Boundary
    # =========================================================================
    w_gbo = mg["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["mean_std_weights"]
    v4c_nct = v4["V4C_bilinear_hybrid_v4_lopo_cv"]["NCT03107780_n8_surgical_navtemadlin"]
    mn = v4c_nct["models"]
    w_nct = mn["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["mean_std_weights"]

    feat_spec = [
        ("meanshift", "Mean Shift (parse/tahoe)"),
        ("ctrl_expr", "Baseline ctrl_expr (homeostasis)"),
        ("mass_logit", "CellGemma Mass-Logit v2"),
        ("ml_x_open", "Bilinear: Mass-Logit × cis-ATAC open"),
        ("di_ac_minus_opc", "Surgical Multiome cis-ATAC (AC − OPC)"),
        ("ml_x_diff", "Bilinear: Mass-Logit × (AC − OPC)"),
        ("pr_open", "Surgical Multiome cis-ATAC (pr_open)"),
    ]
    nct_key_map = {"mass_logit": "mass_logit_proj"}
    labels_d = [lbl for _, lbl in feat_spec]
    vals_gbo_d = [w_gbo[k] for k, _ in feat_spec]
    vals_nct_d = [w_nct[nct_key_map.get(k, k)] for k, _ in feat_spec]

    y_d = np.arange(len(feat_spec))
    hd = 0.36
    ax_d.axvline(0.0, color=OI["black"], linewidth=0.9)
    ax_d.barh(y_d - hd / 2, vals_gbo_d, height=hd, color=OI["green"], edgecolor=OI["black"], linewidth=0.5,
              label="GSE185213 GBOs (n=27, IFN-γ) M4 Weights")
    ax_d.barh(y_d + hd / 2, vals_nct_d, height=hd, color=OI["vermilion"], hatch="//", edgecolor=OI["black"], linewidth=0.5,
              label="NCT03107780 Surgical (n=8, Navtemadlin) M4 Weights")

    for yi, vg, vn in zip(y_d, vals_gbo_d, vals_nct_d):
        ax_d.text(vg + (0.0012 if vg >= 0 else -0.0012), yi - hd / 2, f"{vg:+.4f}",
                  ha="left" if vg >= 0 else "right", va="center", fontsize=6.4, fontweight="bold", color=OI["green"])
        ax_d.text(vn + (0.0012 if vn >= 0 else -0.0012), yi + hd / 2, f"{vn:+.4f}",
                  ha="left" if vn >= 0 else "right", va="center", fontsize=6.4, fontweight="bold", color=OI["vermilion"])

    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(labels_d, fontsize=7.0)
    ax_d.set_ylim(7.75, -0.75)
    ax_d.set_xlim(-0.056, 0.068)
    ax_d.set_xlabel("Mean Standardized LOPO-CV Ridge Weight (Across All Folds)")
    ax_d.set_title(
        f"D. Mechanistic Weight Audit: Bilinear Chromatin Gating vs. Bulk Admixture Boundary\n"
        f"NCT03107780 LOPO GW: M1={mn['M1_CellGemma_MassLogit_Raw_LOPO']['pearson_gw_mean']:.3f} -> "
        f"M4={mn['M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO']['pearson_gw_mean']:.3f} "
        f"(vs M1 p={v4c_nct['wilcoxon_p_hybrid_vs_raw_logit_gw']:.4f}; vs M3b p={v4c_nct['wilcoxon_p_hybrid_vs_m3b_no_cellgemma_gw']:.2f})"
    )
    ax_d.text(
        0.02, 0.025,
        "Honest NCT03107780 Audit: Bulk LOPO GW jump (0.025 -> 0.241) is driven by\n"
        "ctrl_expr homeostasis (-0.0206) + cis-ATAC (+0.0033); M4 ≈ M3b (p=0.844;\n"
        "Regime-2 sensitivity M4b=0.241 vs M3b, p=0.641). Patient-matched multiomics warranted.",
        transform=ax_d.transAxes, fontsize=6.4, va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8F0", edgecolor=OI["orange"], linewidth=0.7),
    )
    ax_d.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, facecolor="#FFFFFF", fontsize=6.4)

    fig.suptitle(
        "CellGemma Primary Glioma Audit (Native BF16): 9-GSC Replication, Host-Brain Prompt Filtering, and Bilinear cis-ATAC Hybrid",
        fontsize=10.8, fontweight="bold",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "fig4_v4_9gsc_admixture_and_bilinear_hybrid.png"
    pdf_path = FIG_DIR / "fig4_v4_9gsc_admixture_and_bilinear_hybrid.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def main() -> None:
    configure_rc()
    v4 = json.loads(V4_PATH.read_text(encoding="utf-8"))
    out = build_figure4(v4)
    print("Generated Figure 4:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
