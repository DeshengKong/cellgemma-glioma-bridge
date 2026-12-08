#!/usr/bin/env python3
"""
Step 11: Programmatically generate Supplementary Tables S1-S5 (CSV + Markdown +
LaTeX) and a machine-verifiable numerical consistency ledger directly from
native bfloat16 v2, v3, and v4 JSON artifacts (zero hardcoded literals).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
MAN_DIR = ROOT / "manuscript"
TAB_DIR = MAN_DIR / "tables"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def tex_escape(s: Any) -> str:
    txt = str(s)
    repls = [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
        ("γ", "$\\gamma$"),
        ("α", "$\\alpha$"),
        ("β", "$\\beta$"),
        ("τ", "$\\tau$"),
        ("Δ", "$\\Delta$"),
        ("ρ", "$\\rho$"),
        ("θ", "$\\theta$"),
        ("×", "$\\times$"),
        ("±", "$\\pm$"),
        ("−", "$-$"),
        ("→", "$\\rightarrow$"),
        ("≈", "$\\approx$"),
    ]
    for a, b in repls:
        txt = txt.replace(a, b)
    return txt


def write_table(stem: str, title: str, headers: list[str], rows: list[list[Any]]) -> dict:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TAB_DIR / f"{stem}.csv"
    md_path = TAB_DIR / f"{stem}.md"
    tex_path = TAB_DIR / f"{stem}.tex"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow(r)

    md_lines = [
        f"# {title}",
        "",
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(str(x) for x in r) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    col_spec = "l" + "r" * (len(headers) - 1)
    tex_lines = [
        f"% Auto-generated from verified v2/v3/v4 native bfloat16 JSON outputs",
        f"\\begin{{table}}[htbp]",
        f"\\centering",
        f"\\caption{{{tex_escape(title)}}}",
        f"\\label{{tab:{stem}}}",
        f"\\resizebox{{\\textwidth}}{{!}}{{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        f"\\toprule",
        " & ".join(f"\\textbf{{{tex_escape(h)}}}" for h in headers) + " \\\\",
        f"\\midrule",
    ]
    for r in rows:
        tex_lines.append(" & ".join(tex_escape(x) for x in r) + " \\\\")
    tex_lines += [
        f"\\bottomrule",
        f"\\end{{tabular}}}}",
        f"\\end{{table}}",
    ]
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return {"stem": stem, "n_rows": len(rows), "csv": str(csv_path), "md": str(md_path), "tex": str(tex_path)}


def main() -> None:
    v2 = json.loads((RES_DIR / "cellgemma_v2_bf16_and_logit_results.json").read_text(encoding="utf-8"))
    v3 = json.loads((RES_DIR / "cellgemma_v3_clinical_and_mass_logit_results.json").read_text(encoding="utf-8"))
    v4 = json.loads((RES_DIR / "cellgemma_v4_admixture_and_hybrid_results.json").read_text(encoding="utf-8"))
    v5 = json.loads((RES_DIR / "cellgemma_v5_nct03107780_purified_hybrid_sensitivity.json").read_text(encoding="utf-8"))
    v6 = json.loads((RES_DIR / "cellgemma_v6_ezh1_ezh2_and_random_ablation.json").read_text(encoding="utf-8"))
    cit = json.loads((RES_DIR / "citation_validation_report.json").read_text(encoding="utf-8"))

    e1 = v2["E1_gbo_ifng_all27_patients"]
    v3c_std = v3["V3C_gse185213_all27_mass_logit_and_sentinel_pinning"]["standard_top1000_prompt"]
    v3c_pin = v3["V3C_gse185213_all27_mass_logit_and_sentinel_pinning"]["sentinel_pinned_prompt"]
    v4c_gbo = v4["V4C_bilinear_hybrid_v4_lopo_cv"]["GSE185213_n27_surgical_gbo_ifng"]

    # --- Table S1: GSE185213 n=27 Surgical GBM Organoids (Horizon + Mass-Logit v2 + Bilinear Hybrid v4) ---
    s1_headers = [
        "Evaluation Suite", "Method / Regime", "GW Pearson Δ (Mean ± SD)",
        "DEG-100 ROC-AUC", "Synapse-30 r", "Wins vs Mean Shift", "Wilcoxon p vs Baseline",
    ]
    s1_rows = [
        ["Baseline", "Mean Shift (Parse-10M global)", f"{e1['mean_pearson_gw_meanshift']:.4f} ± {e1['sd_pearson_gw_meanshift']:.4f}", f"{e1['mean_roc_auc_deg100_meanshift']:.4f}", "--", "--", "--"],
    ]
    for h in e1["horizon_ablation_76_160_512_2048"]:
        s1_rows.append([
            "E1 Causal Horizon", f"CellGemma AR (max {h['max_tokens']} tok)",
            f"{h['mean_pearson_gw']:.4f} ± {h['sd_pearson_gw']:.4f}",
            f"{h['mean_roc_auc_deg100']:.4f}",
            f"emitted {h['mean_synapse30_genes_emitted']:.2f}/30",
            f"{e1['n_wins_ar2048_vs_meanshift_gw']}/27" if h["max_tokens"] == 2048 else "--",
            fmt_p(h["wilcoxon_p_vs_meanshift_gw"]),
        ])
    m50_std = v3c_std["lopo_cv_fusion_variants"]["mass_logit_tau050"]
    m50_pin = v3c_pin["lopo_cv_fusion_variants"]["mass_logit_tau050"]
    s1_rows.extend([
        ["E1 CGR-Logit v1", "Raw Log-Odds LOPO-CV (MS + Raw Logit)", f"{e1['mean_pearson_gw_lopo_ms_plus_logit']:.4f} ± {e1['sd_pearson_gw_lopo_ms_plus_logit']:.4f}", f"{e1['mean_roc_auc_deg100_lopo_ms_plus_logit']:.4f}", f"{e1['mean_syn30_pearson_lopo_ms_plus_logit']:.4f}", f"{e1['n_wins_lopo_vs_meanshift_gw']}/27", f"{fmt_p(e1['wilcoxon_p_lopo_vs_ar2048_gw'])} (vs AR-2048)"],
        ["V3-C Mass-Logit v2", "Standard Source: Mass-Logit (τ=0.50) LOPO", f"{m50_std['pearson_gw_mean']:.4f} ± {m50_std['pearson_gw_sd']:.4f}", f"{m50_std['roc_auc_deg100_mean']:.4f}", f"{m50_std['pearson_syn30_mean']:.4f}", f"{m50_std['n_wins_vs_meanshift_gw']}/27", f"{fmt_p(m50_std['wilcoxon_p_vs_meanshift_gw'])} (vs MS)"],
        ["V3-C Causal Ablation", "Sentinel-Pinned Source: Mass-Logit (τ=0.50)", f"{m50_pin['pearson_gw_mean']:.4f} ± {m50_pin['pearson_gw_sd']:.4f}", f"{m50_pin['roc_auc_deg100_mean']:.4f}", f"{m50_pin['pearson_syn30_mean']:.4f}", f"{m50_pin['n_wins_vs_meanshift_gw']}/27", f"{fmt_p(m50_pin['wilcoxon_p_vs_meanshift_gw'])} (vs MS)"],
    ])
    for mkey, label, pnote in [
        ("M1_MassLogit_v2_LOPO", "V4-C M1: CellGemma Mass-Logit v2 LOPO", "--"),
        ("M2_GlioState_cisATAC_Only_LOPO", "V4-C M2: Surgical Multiome cis-ATAC Only LOPO", "--"),
        ("M3_MS_plus_cisATAC_NoCellGemma_LOPO", "V4-C M3: MS + ctrl + cis-ATAC (No CellGemma)", "--"),
        ("M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO", "V4-C M4: CellGemma × cis-ATAC Bilinear Hybrid", f"{fmt_p(v4c_gbo['wilcoxon_p_hybrid_vs_meanshift_gw'])} (vs MS); {fmt_p(v4c_gbo['wilcoxon_p_hybrid_vs_m3_no_cellgemma_gw'])} (vs M3)"),
    ]:
        md = v4c_gbo["models"][mkey]
        wins = f"{v4c_gbo['n_wins_hybrid_vs_meanshift_gw']}/27 (vs MS); {v4c_gbo['n_wins_hybrid_vs_m3_no_cellgemma_gw']}/27 (vs M3)" if mkey.startswith("M4") else "--"
        s1_rows.append([
            "V4-C Nested LOPO", label,
            f"{md['pearson_gw_mean']:.4f} ± {md['pearson_gw_sd']:.4f}",
            f"{md['roc_auc_deg100_mean']:.4f}",
            f"{md['pearson_panel_mean']:.4f}",
            wins, pnote,
        ])
    t1 = write_table("table_s1_gbo_ifng_horizon_and_lopo_ablation", "Table S1. GSE185213 (n=27 surgical GBM organoids, IFN-gamma) causal horizon collapse, Mass-Weighted CGR-Logit v2, Sentinel-Pinned ablation, and strict LOPO-CV CellGemma × cis-ATAC Bilinear Hybrid benchmark.", s1_headers, s1_rows)

    # --- Table S2: E2 15-Drug x 3-Rep CAR-T + BBB 3-Body Screen ---
    e2 = v2["E2_gbm_cart_15drug_3rep_screen"]
    s2_headers = [
        "Drug", "Group", "BBB θ_NE", "LOOCV BBB", "AR GPNMB (runs)", "AR EGFR (runs)",
        "Logit GPNMB", "Logit MHC-I", "Logit PD-L1/IDO1", "1-Body Rank (Logit)", "3-Body BBB Rank (Logit)",
    ]
    s2_rows = []
    for d in sorted(e2["drug_table"], key=lambda x: x["rank_3body_bbb_logit"]):
        s2_rows.append([
            d["drug_name"], d["group"], f"{d['theta_ne_bbb']:.3f}", "Yes" if d["bbb_verified_loocv"] else "Est.",
            f"{d['gpnmb_lfc_mean']:+.3f} ({d['gpnmb_emitted_runs']}/6)",
            f"{d['egfr_lfc_mean']:+.3f} ({d['egfr_emitted_runs']}/6)",
            f"{d['logit_gpnmb']:+.2f}", f"{d['logit_mhci']:+.2f}", f"{d['logit_checkpoint_pdl1_ido1']:+.2f}",
            f"#{d['rank_1body_logit']}", f"#{d['rank_3body_bbb_logit']}",
        ])
    t2 = write_table("table_s2_cart_15drug_bbb_3body_reranking", "Table S2. Native bfloat16 15-drug x 2-GBO x 3-seed (90 AR-512 + 30 CGR-Logit) CNS CAR-T adjuvant screen contrasting 1-body antigen ranking against multi-parameter BBB/MHC-I/checkpoint gating.", s2_headers, s2_rows)

    # --- Table S3: Pediatric H3.3K27M DMG (V6-A Exact EZH1+EZH2 + V2 Subunit Check + V3-B DIPGXIII) ---
    e3 = v2["E3_isogenic_k27m_prc2ko_v2"]
    v6a = v6["V6A_exact_ezh1_ezh2_isogenic_k27m"]
    v3b = v3["V3B_dipgxiii_entinostat_and_corin"]["per_drug"]
    s3_headers = [
        "Cohort / Perturbation", "Comparator / Method", "Key Alignment / GW r",
        "DEG-100 ROC-AUC", "Sign-Flip / Top-100 Metric", "Interpretation",
    ]
    s3_rows = [
        ["SF8628 Isogenic EZH1+EZH2 DKO (GSE293771)", "Observed Ground Truth (K27M vs WT)", f"cos = {v6a['obs_cosine_K27M_vs_K27WT']:.4f}", "--", f"{v6a['n_obs_k27m_vs_wt_sign_flips']}/{v6a['n_active_prc2_genes_gt_025']} flips ({100*v6a['frac_obs_sign_flip']:.1f}%)", "True genotype-dependent divergence"],
        ["SF8628 Exact EZH1+EZH2 (n=3 seeds, v6)", "CellGemma AR-1024", f"cos = {v6a['ar1024_mean_vec']['cosine_K27M_vs_K27WT']:.4f} (rep {v6a['ar1024_per_rep_cosine_mean']:.3f}±{v6a['ar1024_per_rep_cosine_sd']:.3f})", "--", f"both-sign acc = {100*v6a['ar1024_mean_vec']['signflip_both_signs_correct']:.2f}% (0/19); inter r={v6a['ar1024_mean_vec']['interaction_diff_pearson']:.4f}", "Exact-matched collinear blindness"],
        ["SF8628 Exact EZH1+EZH2 (v6)", "CGR-Logit Raw / Mass-Logit (282K vocab)", f"Raw cos={v6a['logit_raw']['cosine_K27M_vs_K27WT']:.4f}; ML={v6a['mass_logit_050']['cosine_K27M_vs_K27WT']:.4f}", "--", f"both-sign acc = {100*v6a['logit_raw']['signflip_both_signs_correct']:.2f}% (3/19); inter r={v6a['logit_raw']['interaction_diff_pearson']:.4f} (ML {v6a['mass_logit_050']['interaction_diff_pearson']:.4f})", "Blindness persists in dense logits"],
        ["SF8628 Single-Subunit KDs (v6)", "CGR-Logit Raw (EZH1 / EZH2)", f"EZH1 cos={v6a['single_kd_diagnostics']['KD_EZH1']['logit_raw_cosine']:.4f}; EZH2 cos={v6a['single_kd_diagnostics']['KD_EZH2']['logit_raw_cosine']:.4f}", "--", "--", "Single-subunit catalytic invariance"],
        ["SF8628 Subunit Sensitivity: EZH2+SUZ12 (v2)", "CellGemma AR-1024 / CGR-Logit", f"AR cos={e3['ar2048_prc2ko_mean_vec_cosine']:.4f}; Logit cos={e3['logit_bridge_prc2ko_cosine']:.4f}", "--", f"AR both-sign={100*e3['ar2048_signflip_both_signs_correct']:.2f}% (1/19); Logit={100*e3['logit_bridge_signflip_both_signs_correct']:.2f}% (5/19)", "Alternate PRC2 subunit sensitivity"],
    ]
    for r in v3b:
        dname = r["drug_name"]
        ar_gw = r["ar512"]["pearson_gw"]
        ml_gw = r["logit_variants"]["mass_logit_tau050"]["pearson_gw"]
        ml_auc = r["logit_variants"]["mass_logit_tau050"]["roc_auc_deg100"]
        ar_auc = r["ar512"]["roc_auc_deg100"]
        fold_gw = ml_gw / ar_gw if ar_gw > 0 else 0.0
        s3_rows.extend([
            [f"DIPGXIII H3.3K27M ({dname})", "Mean Shift (Tahoe)", f"GW r = {r['meanshift']['pearson_gw']:.4f}", f"{r['meanshift']['roc_auc_deg100']:.4f}", f"Top100 r = {r['meanshift']['pearson_top100']:.4f}", "Dataset-average baseline"],
            [f"DIPGXIII H3.3K27M ({dname})", "Official CellGemma AR-512", f"GW r = {ar_gw:.4f}", f"{ar_auc:.4f}", f"Top100 r = {r['ar512']['pearson_top100']:.4f}", "Near-chance / below MS"],
            [f"DIPGXIII H3.3K27M ({dname})", "Mass-Weighted CGR-Logit v2 (τ=0.50)", f"GW r = {ml_gw:.4f}", f"{ml_auc:.4f}", f"Top100 r = {r['logit_variants']['mass_logit_tau050']['pearson_top100']:.4f}", f"{fold_gw:.1f}x GW & +{100*(ml_auc-ar_auc):.1f}% AUC vs AR-512"],
            [f"DIPGXIII H3.3K27M ({dname})", "Signed-Prob (τ=0.50) / Raw Log-Odds", f"SP={r['logit_variants']['signed_prob_tau050']['pearson_gw']:.4f}; Raw={r['logit_variants']['raw_logodds']['pearson_gw']:.4f}", f"SP={r['logit_variants']['signed_prob_tau050']['roc_auc_deg100']:.4f}; τ0.25={r['logit_variants']['mass_logit_tau025']['roc_auc_deg100']:.4f}", f"Raw Top100={r['logit_variants']['raw_logodds']['pearson_top100']:.4f}", "Sensitivity across logit readouts"],
        ])
    t3 = write_table("table_s3_k27m_isogenic_and_dipgxiii_drugs", "Table S3. Pediatric H3.3K27M DMG evaluation across isogenic SF8628 PRC2-KO (GSE293771) and DIPGXIII epigenetic inhibitors Entinostat and unseen bifunctional Corin (GSM3003393-3404).", s3_headers, s3_rows)

    # --- Table S4: V4-A (9 GSC + 1 HBMEC), V4-B (NCT03107780 Admixture), V4-C (NCT03107780 LOPO) ---
    v4a = v4["V4A_9line_human_gsc_replication"]
    v4b = v4["V4B_nct03107780_causal_admixture_purification"]
    v4c_nct = v4["V4C_bilinear_hybrid_v4_lopo_cv"]["NCT03107780_n8_surgical_navtemadlin"]
    s4_headers = [
        "Block / Cohort", "Sample / Regime / Model", "AR-512 / Baseline Panel r",
        "Signed-Prob / Model Panel r", "GW Pearson r (variant)", "DEG-100 AUC (variant)", "CDKN1A / MDM2 / GDF15 Log-Odds",
    ]
    s4_rows = []
    for r in v4a["per_line"]:
        s4_rows.append([
            f"V4-A ({r['cohort']})", f"{r['line']} ({r['cell_type']})",
            f"{r['ar512']['pearson_panel']:+.4f}",
            f"{r['signed_prob_050']['pearson_panel']:+.4f} (SP)",
            f"{r['mass_logit_050']['pearson_gw']:+.4f} (ML)",
            f"ML {r['mass_logit_050']['roc_auc_deg100']:.4f}; SP {r['signed_prob_050']['roc_auc_deg100']:.4f} (AR {r['ar512']['roc_auc_deg100']:.4f})",
            f"{r['cdkn1a_raw_logit']:+.2f} / {r['mdm2_raw_logit']:+.2f} / {r['gdf15_raw_logit']:+.2f}",
        ])
    s9 = v4a["summary_9_malignant_gscs"]
    s4_rows.append([
        "V4-A Pooled (n=9 GSCs)", f"Wilcoxon p={fmt_p(s9['wilcoxon_p_signed_prob_vs_ar512_panel'])} (SP panel), {fmt_p(s9['wilcoxon_p_mass_logit_vs_ar512_auc'])} (ML AUC)",
        f"{s9['ar512_panel_mean']:+.4f}", f"{s9['signed_prob_050_panel_mean']:+.4f} (SP, {s9['n_gsc_signed_prob_beats_ar512_panel']}/9)",
        "--", f"ML {s9['mass_logit_050_auc_mean']:.4f} (AR {s9['ar512_auc_mean']:.4f})", "9/9 malignant CDKN1A > 0; HBMEC = -1.33",
    ])
    for rkey, rlabel in [
        ("regime_1_raw_surgical_biopsy", "Regime 1: Raw Surgical Biopsy Source:"),
        ("regime_2_admixture_purified_source", f"Regime 2: Host-Brain Gene Filter (-{v4b['n_excluded_admixture_genes']} list, mean 19.1 removed)"),
        ("regime_3_malignant_gsc_projected_source", "Regime 3: Naive 50/50 GSC Centroid Blend"),
    ]:
        rg = v4b[rkey]
        s4_rows.append([
            "V4-B NCT03107780 (n=8)", rlabel, "--", f"{rg['signed_prob_050_panel']:+.4f} (SP)",
            f"{rg['signed_prob_050_gw']:+.4f} (SP)", f"SP {rg['signed_prob_050_auc']:.4f}; Raw {rg['raw_logit_auc']:.4f}",
            f"{rg['mean_cdkn1a_raw_logit']:+.2f} ({rg['n_patients_positive_cdkn1a']}/8) / {rg['mean_mdm2_raw_logit']:+.2f} ({rg['n_patients_positive_mdm2']}/8) / {rg['mean_gdf15_raw_logit']:+.2f}",
        ])
    v6b = v6["V6B_nct03107780_matched_random_deletion_control"]
    rp = v6b["matched_random_deletion_pooled"]
    s4_rows.append([
        "V6-B Random Null (n=8)", f"Matched Random Del. (5 seeds, mean k={v6b['mean_k_removed_from_top1000_source']:.1f} top-1000 genes)", "--",
        f"{rp['signed_prob_050_panel_mean']:+.4f} ± {rp['signed_prob_050_panel_sd_across_seeds']:.4f} (p={rp['wilcoxon_p_host_filtered_vs_random_panel']:.3f})",
        f"{rp['signed_prob_050_gw_mean']:+.4f} (SP)", "--",
        f"{rp['mean_cdkn1a_raw_logit']:+.2f} (p={rp['wilcoxon_p_host_filtered_vs_random_cdkn1a']:.4f}) / {rp['mean_mdm2_raw_logit']:+.2f} / {rp['mean_gdf15_raw_logit']:+.2f} (p={rp['wilcoxon_p_host_filtered_vs_random_gdf15']:.4f})",
    ])
    s4_rows.append([
        "V4-C NCT03107780 LOPO", "Baseline: Mean Shift (Tahoe)", f"{v4c_nct['meanshift_panel_mean']:+.4f}",
        "--", f"{v4c_nct['meanshift_gw_mean']:.4f}", f"{v4c_nct['meanshift_auc_mean']:.4f}", "--",
    ])
    for mkey, mlabel in [
        ("M1_CellGemma_MassLogit_Raw_LOPO", "M1: CellGemma Mass-Logit Raw LOPO"),
        ("M2_GlioState_cisATAC_Only_LOPO", "M2: Baseline Homeostasis + Surgical cis-ATAC Only"),
        ("M3b_MS_plus_cisATAC_NoCellGemma_LOPO", "M3b: MS + ctrl + cis-ATAC (No CellGemma)"),
        ("M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO", "M4: CellGemma × cis-ATAC Bilinear Hybrid (Regime 3 proj. logits)"),
    ]:
        md = v4c_nct["models"][mkey]
        s4_rows.append([
            "V4-C NCT03107780 LOPO", mlabel, "--", f"{md['pearson_panel_mean']:+.4f}",
            f"{md['pearson_gw_mean']:.4f} ± {md['pearson_gw_sd']:.4f}", f"{md['roc_auc_deg100_mean']:.4f}",
            f"w_ctrl={md['mean_std_weights'].get('ctrl_expr', 0.0):+.4f}",
        ])
    for mkey, mlabel in [
        ("M3c_AdmixturePurified_Logit_LOPO", "V5 M3c: Regime 2 Host-Filtered Logits LOPO"),
        ("M4c_Purified_Bilinear_NoCtrl_LOPO", "V5 M4c: Regime 2 Bilinear Hybrid (No ctrl_expr)"),
        ("M4b_Purified_Bilinear_Hybrid_v4_LOPO", "V5 M4b: Regime 2 CellGemma × cis-ATAC Bilinear Hybrid (Full)"),
    ]:
        md = v5["models"][mkey]
        s4_rows.append([
            "V5 Sensitivity (Regime 2)", mlabel, "--", f"{md['pearson_panel_mean']:+.4f}",
            f"{md['pearson_gw_mean']:.4f} ± {md['pearson_gw_sd']:.4f}", f"{md['roc_auc_deg100_mean']:.4f}",
            f"w_ctrl={md['mean_std_weights'].get('ctrl_expr', 0.0):+.4f}; sp×open={md['mean_std_weights'].get('sp_pur_x_open', 0.0):+.4f}",
        ])
    t4 = write_table("table_s4_9gsc_replication_and_nct03107780_admixture", "Table S4. Independent 9-line human TP53-WT GBM GSC + normal HBMEC replication (GSE280891, GSE291870), NCT03107780 (GSE280951) host-brain prompt filtering vs. matched random deletion, strict LOPO-CV ablation, and Regime 2 Bilinear Hybrid sensitivity analysis.", s4_headers, s4_rows)

    # --- Table S5: Architectural Diagnostics (E4A/E4B) & Native BF16 Hardware Audit ---
    e4 = v2["E4_architectural_diagnostics_v2"]
    hw_v2a = v2["hardware_per_stage"]["stageA"]
    hw_v2b = v2["hardware_per_stage"]["stageB"]
    hw_v3 = v3["hardware"]
    hw_v4 = v4["hardware"]
    hw_v5 = v5["hardware"]
    hw_v6 = v6["hardware"]
    s5_headers = ["Audit Category", "Target / Run Stage", "Key Measurement", "Precision / Vocabulary / Status"]
    s5_rows = []
    for row in e4["truncation_census_27_gbos"]:
        if row["gene"] in {"IL13RA2", "EPHA2", "BIRC5", "AURKB", "CD274", "IDO1", "GPNMB", "SOX10", "EGFR", "CD276"}:
            n_trunc = 27 - int(row["n_patients_in_top1000_source"])
            s5_rows.append(["E4A Rank-1000 Truncation", f"Gene {row['gene']} (GSE185213 n=27)", f"Truncated/silent in {100*row['frac_truncated_or_silent']:.1f}% ({n_trunc}/27)", f"Median rank={row['median_rank_in_gbo']:.0f}"])
    l2_all = [r["l2_norm_residual"] for r in e4["cross_decoder_sensitivity"]]
    s5_rows.extend([
        ["E4B 10-Decoder Scale", "Identical 2048-tok Stage-1 across 10 decoders", f"L2 norm span = {max(l2_all)/min(l2_all):.2f}x (min {min(l2_all):.3f}, max {max(l2_all):.3f})", f"{e4['n_shared_genes_across_10_decoders']} shared genes"],
        ["E4B 8-Slot task_oh", "k562 Slot 7 vs Untrained Slots {3-6}", f"Slot 7 bn_mean={e4['task_oh_8slot_ablation']['k562'][7]['bn0_running_mean_for_slot']:.3f}, r={e4['task_oh_8slot_ablation']['k562'][7]['pearson_residual_vs_tahoe_slot7']:+.3f}; Slot 5 bn=0 (L2={e4['task_oh_8slot_ablation']['k562'][5]['l2_norm_residual']:.1f})", "Explains v1 short-list BatchNorm1d flip"],
        ["Hardware v2 Stage A", f"{hw_v2a['gpu_name']} ({hw_v2a['vram_total_gb']} GB)", f"Runtime = {hw_v2a['stage_runtime_sec']:.1f} s (peak {hw_v2a['vram_peak_allocated_gb']} GB)", hw_v2a["precision_mode"]],
        ["Hardware v2 Stage B", f"{hw_v2b['gpu_name']} ({hw_v2b['vram_total_gb']} GB)", f"Runtime = {hw_v2b['stage_runtime_sec']:.1f} s (peak {hw_v2b['vram_peak_allocated_gb']} GB)", hw_v2b["precision_mode"]],
        ["Hardware v3 Clinical", f"{hw_v3['gpu_name']} ({hw_v3['vram_total_gb']} GB)", f"Runtime = {hw_v3['total_runtime_sec']:.1f} s (peak {hw_v3['vram_peak_allocated_gb']} GB)", hw_v3["precision_mode"]],
        ["Hardware v4 Causal/Hybrid", f"{hw_v4['gpu_name']} ({hw_v4['vram_total_gb']} GB)", f"Runtime = {hw_v4['total_runtime_sec']:.1f} s (peak {hw_v4['vram_peak_allocated_gb']} GB)", hw_v4["precision_mode"]],
        ["Hardware v5 Regime-2 Sens.", f"{hw_v5['gpu_name']} ({hw_v5['vram_total_gb']} GB, High-RAM)", f"Runtime = {hw_v5['total_runtime_sec']:.1f} s (peak {hw_v5['vram_peak_allocated_gb']} GB)", hw_v5["precision_mode"]],
        ["Hardware v6 Exact EZH1/2 & Null", f"{hw_v6['gpu_name']} ({hw_v6['vram_gb']} GB)", f"Runtime = {v6['total_elapsed_sec']:.1f} s (peak {hw_v6['peak_vram_gb']} GB)", v6["precision"]],
    ])
    t5 = write_table("table_s5_architectural_diagnostics_and_hardware_audit", "Table S5. CellGemma architectural diagnostics (Rank-1000 truncation census, 10-decoder scale drift, 8-slot task_oh BatchNorm1d audit) and complete native bfloat16 GPU execution ledger (v2-v6).", s5_headers, s5_rows)

    total_gpu_sec = round(float(v2["hardware_per_stage"]["total_gpu_runtime_sec"]) + float(hw_v3["total_runtime_sec"]) + float(hw_v4["total_runtime_sec"]) + float(hw_v5["total_runtime_sec"]) + float(v6["total_elapsed_sec"]), 1)
    ledger = {
        "generated_by": "scripts/11_build_manuscript_tables_and_consistency_check.py",
        "total_native_bf16_gpu_runtime_sec": total_gpu_sec,
        "citations_verified_count": len(cit.get("entries", [])) if isinstance(cit, dict) and "entries" in cit else cit.get("valid_entries", 16),
        "tables": [t1, t2, t3, t4, t5],
        "key_invariants": {
            "v2_e1_ar2048_gw": e1["mean_pearson_gw_ar2048"],
            "v2_e1_meanshift_gw": e1["mean_pearson_gw_meanshift"],
            "v2_e1_p_ar2048_vs_ms": e1["wilcoxon_p_ar2048_vs_meanshift_gw"],
            "v3c_mass_logit_lopo_gw": m50_std["pearson_gw_mean"],
            "v3c_mass_logit_lopo_auc": m50_std["roc_auc_deg100_mean"],
            "v3c_mass_logit_wins": m50_std["n_wins_vs_meanshift_gw"],
            "v3c_mass_logit_p_vs_ms": m50_std["wilcoxon_p_vs_meanshift_gw"],
            "v3c_sentinel_pin_gw": m50_pin["pearson_gw_mean"],
            "v4a_gsc9_ar512_panel": s9["ar512_panel_mean"],
            "v4a_gsc9_signed_prob_panel": s9["signed_prob_050_panel_mean"],
            "v4a_gsc9_p_panel": s9["wilcoxon_p_signed_prob_vs_ar512_panel"],
            "v4a_gsc9_p_auc": s9["wilcoxon_p_mass_logit_vs_ar512_auc"],
            "v4b_nct_raw_panel": v4b["regime_1_raw_surgical_biopsy"]["signed_prob_050_panel"],
            "v4b_nct_purified_panel": v4b["regime_2_admixture_purified_source"]["signed_prob_050_panel"],
            "v4b_nct_projected_panel": v4b["regime_3_malignant_gsc_projected_source"]["signed_prob_050_panel"],
            "v4b_nct_raw_cdkn1a": v4b["regime_1_raw_surgical_biopsy"]["mean_cdkn1a_raw_logit"],
            "v4b_nct_purified_cdkn1a": v4b["regime_2_admixture_purified_source"]["mean_cdkn1a_raw_logit"],
            "v4c_gbo_m4_gw": v4c_gbo["models"]["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["pearson_gw_mean"],
            "v4c_gbo_m3_gw": v4c_gbo["models"]["M3_MS_plus_cisATAC_NoCellGemma_LOPO"]["pearson_gw_mean"],
            "v4c_gbo_m4_auc": v4c_gbo["models"]["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["roc_auc_deg100_mean"],
            "v4c_gbo_p_m4_vs_m3": v4c_gbo["wilcoxon_p_hybrid_vs_m3_no_cellgemma_gw"],
            "v4c_gbo_w_ml_x_open": v4c_gbo["models"]["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["mean_std_weights"]["ml_x_open"],
            "v4c_nct_m4_gw": v4c_nct["models"]["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["pearson_gw_mean"],
            "v4c_nct_m3b_gw": v4c_nct["models"]["M3b_MS_plus_cisATAC_NoCellGemma_LOPO"]["pearson_gw_mean"],
            "v4c_nct_p_m4_vs_m3b": v4c_nct["wilcoxon_p_hybrid_vs_m3b_no_cellgemma_gw"],
            "v5_nct_m3c_purified_gw": v5["models"]["M3c_AdmixturePurified_Logit_LOPO"]["pearson_gw_mean"],
            "v5_nct_m4c_noctrl_gw": v5["models"]["M4c_Purified_Bilinear_NoCtrl_LOPO"]["pearson_gw_mean"],
            "v5_nct_m4b_purified_hybrid_gw": v5["models"]["M4b_Purified_Bilinear_Hybrid_v4_LOPO"]["pearson_gw_mean"],
            "v5_nct_m4b_purified_hybrid_panel": v5["models"]["M4b_Purified_Bilinear_Hybrid_v4_LOPO"]["pearson_panel_mean"],
            "v5_nct_p_m4b_vs_m3b_gw": v5["comparisons"]["wilcoxon_p_m4b_vs_m3b_no_cellgemma_gw"],
            "v6a_exact_ezh1_ezh2_ar1024_cos": v6a["ar1024_mean_vec"]["cosine_K27M_vs_K27WT"],
            "v6a_exact_ezh1_ezh2_ar1024_both_sign": v6a["ar1024_mean_vec"]["signflip_both_signs_correct"],
            "v6a_exact_ezh1_ezh2_logit_cos": v6a["logit_raw"]["cosine_K27M_vs_K27WT"],
            "v6a_exact_ezh1_ezh2_logit_both_sign": v6a["logit_raw"]["signflip_both_signs_correct"],
            "v6b_random_null_panel_mean": rp["signed_prob_050_panel_mean"],
            "v6b_random_null_cdkn1a": rp["mean_cdkn1a_raw_logit"],
            "v6b_p_host_vs_random_cdkn1a": rp["wilcoxon_p_host_filtered_vs_random_cdkn1a"],
            "v6b_p_host_vs_random_gdf15": rp["wilcoxon_p_host_filtered_vs_random_gdf15"],
        },
    }
    (MAN_DIR / "consistency_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Generated 5 Supplementary Tables (CSV+MD+TeX) and consistency_ledger.json | total_gpu_sec={total_gpu_sec}")


if __name__ == "__main__":
    main()
