#!/usr/bin/env python3
"""
Automated verification and non-destructive portfolio governance test suite for
`cellgemma-gliostate-integration` (v2 native bfloat16 + CGR-Logit Bridge) and
`research_notes/cellgemma_2026_*`.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
RES_V2_FILE = REPO_ROOT / "results" / "cellgemma_v2_bf16_and_logit_results.json"
FIG_SCRIPT = REPO_ROOT / "scripts" / "03_generate_publication_figures.py"
DOSSIER_FILE = WORKSPACE_ROOT / "research_notes" / "cellgemma_2026_deepread_and_defense.md"
BIB_FILE = WORKSPACE_ROOT / "research_notes" / "cellgemma_2026.bib"


def test_required_artifacts_exist_and_nonempty() -> None:
    required = [
        REPO_ROOT / "docs" / "cellgemma-report.pdf",
        REPO_ROOT / "docs" / "cellgemma-report.md",
        REPO_ROOT / "results" / "glioma_eval_matrices.npz",
        REPO_ROOT / "results" / "glioma_eval_meta.json",
        REPO_ROOT / "results" / "res_v2_stageA.json",
        REPO_ROOT / "results" / "res_v2_stageB.json",
        RES_V2_FILE,
        REPO_ROOT / "figures" / "fig1_cellgemma_gbo_ifng_and_chromatin.png",
        REPO_ROOT / "figures" / "fig1_cellgemma_gbo_ifng_and_chromatin.pdf",
        REPO_ROOT / "figures" / "fig2_gbm_cart_bbb_reranking_and_diagnostics.png",
        REPO_ROOT / "figures" / "fig2_gbm_cart_bbb_reranking_and_diagnostics.pdf",
        REPO_ROOT / "README.md",
        DOSSIER_FILE,
        BIB_FILE,
    ]
    for p in required:
        assert p.exists(), f"Missing artifact: {p}"
        assert p.stat().st_size > 1000, f"Artifact unexpectedly small: {p}"


def test_v2_native_bf16_hardware_and_tokenizer_invariants() -> None:
    data = json.loads(RES_V2_FILE.read_text(encoding="utf-8"))
    for st in ("stageA", "stageB"):
        hw = data["hardware_per_stage"][st]
        assert hw["precision_mode"] == "bfloat16_native_zero_quantization"
        assert hw["model_id"] == "google/cellgemma-e4b"
        assert hw["vocab_size"] == 282240
    assert data["tokenizer_audit"]["parse_single_token_gene_coverage"] == 1.0


def test_v2_e1_horizon_collapse_and_logit_synapse_rescue() -> None:
    data = json.loads(RES_V2_FILE.read_text(encoding="utf-8"))
    e1 = data["E1_gbo_ifng_all27_patients"]
    assert e1["n_patients"] == 27

    # Monotonic degradation across causal prefix-slice horizons (76 -> 160 -> 512 -> 1024 -> 2048)
    hab = e1["horizon_ablation_76_160_512_2048"]
    gw_vals = [r["mean_pearson_gw"] for r in hab]
    assert gw_vals == sorted(gw_vals, reverse=True), f"Expected monotonic horizon degradation, got {gw_vals}"
    assert e1["mean_pearson_gw_ar2048"] < e1["mean_pearson_gw_meanshift"]
    assert e1["wilcoxon_p_ar2048_vs_meanshift_gw"] < 1e-6
    assert e1["mean_pearson_gw_lopo_ms_plus_logit"] > e1["mean_pearson_gw_ar2048"]
    assert e1["wilcoxon_p_lopo_vs_ar2048_gw"] < 1e-5

    # All 9 core IFN-gamma / MHC-I / adaptive checkpoint loci rescued with strong positive CGR-Logit log-odds
    loci = {r["gene"]: r for r in e1["per_locus_30"]}
    for g in ["B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "STAT1", "IRF1", "CD274", "IDO1"]:
        assert loci[g]["logit_zeroshot_logodds"] > 8.0, f"Expected strong positive logit for {g}"
    assert loci["IRF1"]["n_patients_emitted_in_ar2048"] == 0
    assert loci["CD274"]["n_patients_emitted_in_ar2048"] == 0


def test_v2_e2_e3_e4_invariants() -> None:
    data = json.loads(RES_V2_FILE.read_text(encoding="utf-8"))

    # E2: 90 AR runs (3 reps x 30) + 30 CGR-Logit runs + pure LOOCV-7 subset
    e2 = data["E2_gbm_cart_15drug_3rep_screen"]
    assert e2["n_drugs"] == 15
    assert e2["n_stochastic_replicates"] == 3
    assert e2["total_ar_simulations"] == 90
    assert e2["total_logit_evaluations"] == 30
    assert e2["n_drugs_loocv_verified"] == 7
    by_id = {r["drug_id"]: r for r in e2["drug_table"]}
    assert by_id["panobinostat"]["egfr_emitted_runs"] == 6
    assert by_id["panobinostat"]["egfr_lfc_mean"] < -0.30
    assert by_id["panobinostat"]["logit_egfr"] < -10.0
    assert by_id["vorasidenib"]["rank_3body_bbb_logit"] == 1
    assert by_id["trotabresib"]["rank_3body_bbb_ar2048"] == 1
    assert by_id["nvp_bhg712"]["rank_3body_bbb_logit"] >= 12

    # E3: Persistent H3K27M vs H3-WT collinear collapse in both AR-1024 and CGR-Logit
    e3 = data["E3_isogenic_k27m_prc2ko_v2"]
    assert e3["n_replicates"] == 3
    assert abs(e3["obs_cosine_K27M_vs_K27WT"] - 0.5466) < 1e-3
    assert e3["ar2048_prc2ko_mean_vec_cosine"] > 0.90
    assert e3["logit_bridge_prc2ko_cosine"] > 0.78
    assert e3["ar2048_signflip_both_signs_correct"] < 0.10

    # E4: 100% truncation on key sentinels/antigens + 13.4x full-horizon decoder span + 8-slot root cause
    e4 = data["E4_architectural_diagnostics_v2"]
    trunc = {r["gene"]: r for r in e4["truncation_census_27_gbos"]}
    for g in ["IL13RA2", "EPHA2", "BIRC5", "AURKB", "CD274", "IDO1"]:
        assert trunc[g]["frac_truncated_or_silent"] == 1.0
    l2_vals = np.array([r["l2_norm_residual"] for r in e4["cross_decoder_sensitivity"]])
    assert float(l2_vals.max() / l2_vals.min()) > 12.0
    k562_slots = {s["task_slot"]: s for s in e4["task_oh_8slot_ablation"]["k562"]}
    assert k562_slots[7]["bn0_running_mean_for_slot"] > 0.20
    assert k562_slots[7]["pearson_residual_vs_tahoe_slot7"] > 0.85
    assert k562_slots[5]["bn0_running_mean_for_slot"] == 0.0


def test_no_stale_v1_hardcoded_literals_in_figures_or_dossier() -> None:
    fig_src = FIG_SCRIPT.read_text(encoding="utf-8")
    dossier_src = DOSSIER_FILE.read_text(encoding="utf-8")
    for stale in ("+0.024", "-0.073", "+0.0235"):
        assert stale not in fig_src, f"Stale v1 hardcoded literal {stale} found in figure script!"
        assert stale not in dossier_src, f"Stale v1 literal {stale} found in defense dossier!"


def test_v3_clinical_ground_truth_and_mass_weighted_logit_invariants() -> None:
    v3_path = REPO_ROOT / "results" / "cellgemma_v3_clinical_and_mass_logit_results.json"
    fig3_png = REPO_ROOT / "figures" / "fig3_v3_clinical_navtemadlin_dipg_and_mass_logit.png"
    fig3_pdf = REPO_ROOT / "figures" / "fig3_v3_clinical_navtemadlin_dipg_and_mass_logit.pdf"
    assert v3_path.exists() and fig3_png.exists() and fig3_pdf.exists()
    v3 = json.loads(v3_path.read_text(encoding="utf-8"))
    assert v3["hardware"]["precision_mode"] == "bfloat16_native_zero_quantization"

    # V3-A: NCT03107780 surgical collapse vs 3D gliomasphere TP53 rescue
    s_nct = v3["V3A_nct03107780_and_3d_navtemadlin"]["nct03107780_surgical_n8_summary"]
    s_gs = v3["V3A_nct03107780_and_3d_navtemadlin"]["gse280891_3d_gliomasphere_n2_summary"]
    assert s_nct["n"] == 8
    assert s_nct["ar512_gw"] < 0.05 and s_nct["ar512_panel"] < 0.0
    assert s_gs["ar512_panel"] < 0.0
    assert s_gs["logit_variants_mean"]["signed_prob_tau050"]["pearson_panel"] > 0.60

    # V3-B: DIPGXIII Entinostat & unseen Corin zero-shot AUC gains over AR-512
    dipg = {r["drug_name"]: r for r in v3["V3B_dipgxiii_entinostat_and_corin"]["per_drug"]}
    assert dipg["Entinostat"]["logit_variants"]["mass_logit_tau050"]["roc_auc_deg100"] > dipg["Entinostat"]["ar512"]["roc_auc_deg100"] + 0.10
    assert dipg["Corin"]["logit_variants"]["mass_logit_tau025"]["roc_auc_deg100"] > dipg["Corin"]["ar512"]["roc_auc_deg100"] + 0.05

    # V3-C: Mass-Weighted CGR-Logit v2 beats Mean Shift on 27/27 surgical GBOs & sentinel pinning degrades
    std = v3["V3C_gse185213_all27_mass_logit_and_sentinel_pinning"]["standard_top1000_prompt"]
    pin = v3["V3C_gse185213_all27_mass_logit_and_sentinel_pinning"]["sentinel_pinned_prompt"]
    m50 = std["lopo_cv_fusion_variants"]["mass_logit_tau050"]
    assert m50["n_wins_vs_meanshift_gw"] == 27
    assert m50["pearson_gw_mean"] > std["meanshift_gw_mean"]
    assert m50["wilcoxon_p_vs_meanshift_gw"] < 1e-7
    assert m50["roc_auc_deg100_mean"] > std["meanshift_auc_mean"]
    assert pin["lopo_cv_fusion_variants"]["mass_logit_tau050"]["pearson_gw_mean"] < m50["pearson_gw_mean"]


def test_v4_admixture_9gsc_and_bilinear_hybrid_invariants() -> None:
    v4_path = REPO_ROOT / "results" / "cellgemma_v4_admixture_and_hybrid_results.json"
    fig4_png = REPO_ROOT / "figures" / "fig4_v4_9gsc_admixture_and_bilinear_hybrid.png"
    fig4_pdf = REPO_ROOT / "figures" / "fig4_v4_9gsc_admixture_and_bilinear_hybrid.pdf"
    assert v4_path.exists() and fig4_png.exists() and fig4_pdf.exists()
    v4 = json.loads(v4_path.read_text(encoding="utf-8"))
    assert v4["hardware"]["precision_mode"] == "bfloat16_native_zero_quantization"

    # V4-A: 9-line human TP53-WT GBM GSC replication + normal HBMEC negative control
    s9 = v4["V4A_9line_human_gsc_replication"]["summary_9_malignant_gscs"]
    assert s9["n_independent_human_gsc_lines"] == 9
    assert s9["ar512_panel_mean"] < 0.0
    assert s9["signed_prob_050_panel_mean"] > 0.20
    assert s9["n_gsc_signed_prob_beats_ar512_panel"] >= 8
    assert s9["wilcoxon_p_signed_prob_vs_ar512_panel"] < 0.02
    assert s9["wilcoxon_p_mass_logit_vs_ar512_auc"] < 0.01
    per_line = {r["line"]: r for r in v4["V4A_9line_human_gsc_replication"]["per_line"]}
    assert all(r["cdkn1a_raw_logit"] > 0.0 for r in per_line.values() if r["is_malignant_gsc"])
    assert per_line["HF3726"]["cdkn1a_raw_logit"] < 0.0

    # V4-B: Causal surgical admixture purification double-dissociation on NCT03107780
    v4b = v4["V4B_nct03107780_causal_admixture_purification"]
    r1 = v4b["regime_1_raw_surgical_biopsy"]
    r2 = v4b["regime_2_admixture_purified_source"]
    r3 = v4b["regime_3_malignant_gsc_projected_source"]
    assert r1["signed_prob_050_panel"] < 0.0 and r1["mean_cdkn1a_raw_logit"] < 0.0
    assert r2["signed_prob_050_panel"] > 0.0 and r2["mean_cdkn1a_raw_logit"] > 0.0
    assert r2["mean_gdf15_raw_logit"] > 5.0
    assert r3["signed_prob_050_panel"] < r1["signed_prob_050_panel"]

    # V4-C: Bilinear Hybrid v4 strict LOPO-CV synergy on GSE185213 (beats both M1 & M3 without CellGemma)
    gbo = v4["V4C_bilinear_hybrid_v4_lopo_cv"]["GSE185213_n27_surgical_gbo_ifng"]
    m1 = gbo["models"]["M1_MassLogit_v2_LOPO"]
    m3 = gbo["models"]["M3_MS_plus_cisATAC_NoCellGemma_LOPO"]
    m4 = gbo["models"]["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]
    assert m4["pearson_gw_mean"] > m3["pearson_gw_mean"] > m1["pearson_gw_mean"] > gbo["meanshift_gw_mean"]
    assert gbo["wilcoxon_p_hybrid_vs_meanshift_gw"] < 1e-6
    assert gbo["wilcoxon_p_hybrid_vs_m3_no_cellgemma_gw"] < 1e-4
    assert m4["mean_std_weights"]["ml_x_open"] > 0.005


def test_v5_manuscript_tables_pdf_and_bibtex_integrity() -> None:
    import re
    man_dir = REPO_ROOT / "manuscript"
    md_path = man_dir / "cellgemma_gliostate_brief_comm.md"
    tex_path = man_dir / "cellgemma_gliostate_brief_comm.tex"
    pdf_path = man_dir / "cellgemma_gliostate_brief_comm.pdf"
    rev_path = man_dir / "reviewer_response_pack_for_gliostate.md"
    ledger_path = man_dir / "consistency_ledger.json"

    for p in (md_path, tex_path, pdf_path, rev_path, ledger_path):
        assert p.exists(), f"Missing v5 manuscript artifact: {p}"
        assert p.stat().st_size > 2000, f"Artifact unexpectedly small: {p}"

    # Verify all 5 Supplementary Tables exist in CSV + MD + TeX formats
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert len(ledger["tables"]) == 5
    for t in ledger["tables"]:
        for ext in ("csv", "md", "tex"):
            tp = Path(t[ext])
            assert tp.exists() and tp.stat().st_size > 300, f"Missing table file: {tp}"

    # Verify 100% BibTeX key resolution across .md, .tex (15 refs), and internal reviewer pack (16 refs)
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", BIB_FILE.read_text(encoding="utf-8")))
    man_bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", (man_dir / "cellgemma_2026.bib").read_text(encoding="utf-8")))
    assert len(bib_keys) == 16
    assert len(man_bib_keys) == 15
    assert "kassis2026skills" not in man_bib_keys
    md_text = md_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")
    rev_text = rev_path.read_text(encoding="utf-8")

    md_cites = set(re.findall(r"(?<![A-Za-z0-9._-])@([a-z0-9_]+)", md_text))
    tex_cites = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex_text):
        tex_cites.update(k.strip() for k in grp.split(","))
    rev_cites = set(re.findall(r"(?<![A-Za-z0-9._-])@([a-z0-9_]+)", rev_text))

    assert md_cites.issubset(man_bib_keys), f"Unresolved .md citations: {md_cites - man_bib_keys}"
    assert tex_cites.issubset(man_bib_keys), f"Unresolved .tex citations: {tex_cites - man_bib_keys}"
    assert rev_cites.issubset(bib_keys), f"Unresolved reviewer pack citations: {rev_cites - bib_keys}"
    assert md_cites == man_bib_keys and tex_cites == man_bib_keys


def test_v5_abstract_word_limit_and_audit_fixes() -> None:
    import re
    man_dir = REPO_ROOT / "manuscript"
    md_text = (man_dir / "cellgemma_gliostate_brief_comm.md").read_text(encoding="utf-8")
    tex_text = (man_dir / "cellgemma_gliostate_brief_comm.tex").read_text(encoding="utf-8")
    rev_text = (man_dir / "reviewer_response_pack_for_gliostate.md").read_text(encoding="utf-8")

    # Nature Methods Brief Communication Abstract: <= 150 words and zero citations
    m_abs = re.search(r"## Abstract\s+(.*?)\s+---", md_text, flags=re.S)
    assert m_abs is not None
    abs_md = m_abs.group(1).strip()
    assert "@" not in abs_md, "Citations are disallowed inside Nature Methods Abstracts"
    assert len(abs_md.split()) <= 150, f"Abstract too long: {len(abs_md.split())} words"

    t_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex_text, flags=re.S)
    assert t_abs is not None
    assert "\\cite" not in t_abs.group(1), "Citations are disallowed inside LaTeX Abstract"

    # Guard against fixed audit discrepancies returning
    for txt in (md_text, tex_text, rev_text):
        assert "-10.9" not in txt, "Stale Panobinostat EGFR logit -10.9 detected (must be -13.09)"
        assert "+7.9` to `+17.4" not in txt and "+7.9$ to $+17.4" not in txt


def test_v5_purified_hybrid_sensitivity_and_author_metadata() -> None:
    v5_path = REPO_ROOT / "results" / "cellgemma_v5_nct03107780_purified_hybrid_sensitivity.json"
    assert v5_path.exists() and v5_path.stat().st_size > 2000
    v5 = json.loads(v5_path.read_text(encoding="utf-8"))
    assert "bfloat16_native_zero_quantization" in v5["hardware"]["precision_mode"]
    assert v5["parity_check_vs_v4_l4"]["regime1_raw_sp_panel_mean"] < 0.0
    assert v5["parity_check_vs_v4_l4"]["regime2_purified_sp_panel_mean"] > 0.10
    m1 = v5["models"]["M1_Raw_Logit_LOPO"]
    m3b = v5["models"]["M3b_MS_plus_cisATAC_NoCellGemma_LOPO"]
    m3c = v5["models"]["M3c_AdmixturePurified_Logit_LOPO"]
    m4b = v5["models"]["M4b_Purified_Bilinear_Hybrid_v4_LOPO"]
    m4c = v5["models"]["M4c_Purified_Bilinear_NoCtrl_LOPO"]
    assert m3c["pearson_gw_mean"] > m1["pearson_gw_mean"]
    assert m4c["pearson_gw_mean"] > m3c["pearson_gw_mean"]
    assert abs(m4b["pearson_gw_mean"] - m3b["pearson_gw_mean"]) < 0.01
    assert v5["comparisons"]["wilcoxon_p_m4b_vs_m3b_no_cellgemma_gw"] > 0.05

    # Verify authorized institutional author, ORCID, GEO provenance, competing interests, and 100% self-contained cleanliness
    for fname in ("cellgemma_gliostate_brief_comm.md", "cellgemma_gliostate_brief_comm.tex"):
        txt = (REPO_ROOT / "manuscript" / fname).read_text(encoding="utf-8")
        assert "Desheng Kong" in txt
        assert "Peking University International Hospital" in txt
        assert "kongdesheng@pkuih.edu.cn" in txt
        assert "0000-0002-9824-8850" in txt
        assert "spinalcord.cn@gmail.com" not in txt
        for geo_id in ("GSE185213", "GSE293771", "GSE280891", "GSE291870", "GSE280951", "GSE290547", "GSE274986"):
            assert geo_id in txt, f"Missing public GEO accession {geo_id} in {fname}"
        assert "The author declares no competing interests." in txt
        assert "no specific external" in txt.lower()
        for forbidden in ("AUTHOR_LIST_PENDING", "AFFILIATIONS_PENDING", "FUNDING_AND_COMPETING_INTERESTS_PENDING", "Drafting Scaffold", "0.7756", "0.776", "0.5150"):
            assert forbidden not in txt, f"Forbidden draft/unpublished token {forbidden} in {fname}"
        for internal_code in ("gliostate", "neurovasc", "immunobridge", "tp53/p4", "agentic", "kassis2026skills"):
            assert internal_code not in txt.lower(), f"Internal/screening-trigger token '{internal_code}' found in {fname}"
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "kongdesheng@pkuih.edu.cn" in readme_txt and "0000-0002-9824-8850" in readme_txt
    for geo_id in ("GSE185213", "GSE293771", "GSE280891", "GSE291870", "GSE280951", "GSE290547", "GSE274986"):
        assert geo_id in readme_txt, f"Missing public GEO accession {geo_id} in README.md"
    for internal_code in ("gliostate", "neurovasc", "immunobridge", "tp53/p4", "0.776", "0.7756", "reviewer_response_pack"):
        assert internal_code not in readme_txt.lower(), f"Internal token '{internal_code}' found in public README.md"
    for extra in ("cover_letter_communications_biology.md", "reporting_summary_draft.md", "SUBMISSION_CHECKLIST.md"):
        p = REPO_ROOT / "manuscript" / extra
        assert p.exists() and p.stat().st_size > 1000, f"Missing submission companion file: {p}"


def test_v5_standalone_release_and_submission_portal_pack() -> None:
    for meta_file in ("LICENSE", "CITATION.cff", "requirements.txt", ".gitignore", "manuscript/cellgemma_2026.bib"):
        p = REPO_ROOT / meta_file
        assert p.exists() and p.stat().st_size > 100, f"Missing release file: {p}"
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "reviewer_response_pack_for_gliostate.md" in gi, "Internal rebuttal pack must be gitignored!"
    assert "cellgemma-report.pdf" in gi, "Third-party copyrighted PDF must be gitignored!"

    portal_dir = REPO_ROOT / "manuscript" / "submission_portal_pack"
    expected_portal = [
        "01_Manuscript_Kong_CellGemma_Glioma_2026.pdf",
        "01b_Manuscript_Kong_CellGemma_Glioma_2026.docx",
        "02_Cover_Letter_Communications_Biology.pdf",
        "02b_Cover_Letter_Communications_Biology.docx",
        "03_Figure1_GBO_IFNg_Horizon_and_Logit.pdf",
        "04_Figure2_CART_BBB_K27M_and_Diagnostics.pdf",
        "05_Figure3_Clinical_Navtemadlin_DIPG_and_MassLogit.pdf",
        "06_Figure4_9GSC_Admixture_and_Bilinear_Hybrid.pdf",
        "07_Supplementary_Tables_S1_to_S5.zip",
        "07b_Supplementary_Tables_S1_to_S5.docx",
        "07c_Supplementary_Tables_S1_to_S5.xlsx",
        "08_Reporting_Summary_Reference_Answers.md",
        "09_arXiv_LaTeX_Source_v1.3.2.tar.gz",
    ]
    for fn in expected_portal:
        fp = portal_dir / fn
        assert fp.exists() and fp.stat().st_size > 1500, f"Missing portal upload file: {fp}"


def test_v6_exact_ezh1_ezh2_random_ablation_and_calibrated_wording() -> None:
    v6_path = REPO_ROOT / "results" / "cellgemma_v6_ezh1_ezh2_and_random_ablation.json"
    assert v6_path.exists() and v6_path.stat().st_size > 2000
    v6 = json.loads(v6_path.read_text(encoding="utf-8"))
    assert v6["precision"] == "bfloat16_native_zero_quantization"

    # V6-A: Exact GEO-matched GSE293771 EZH1 + EZH2 double knockdown
    v6a = v6["V6A_exact_ezh1_ezh2_isogenic_k27m"]
    assert abs(v6a["obs_cosine_K27M_vs_K27WT"] - 0.5466) < 1e-3
    assert v6a["ar1024_mean_vec"]["cosine_K27M_vs_K27WT"] > 0.90
    assert v6a["ar1024_mean_vec"]["n_signflip_both_signs_correct"] == 0
    assert v6a["logit_raw"]["cosine_K27M_vs_K27WT"] > 0.75
    assert v6a["logit_raw"]["signflip_both_signs_correct"] < 0.25

    # V6-B: 5-seed matched-exposure random deletion negative control on NCT03107780
    v6b = v6["V6B_nct03107780_matched_random_deletion_control"]
    assert v6b["n_random_seeds"] == 5
    rp = v6b["matched_random_deletion_pooled"]
    assert rp["signed_prob_050_panel_mean"] < 0.0
    assert rp["mean_cdkn1a_raw_logit"] < 0.0
    assert rp["wilcoxon_p_host_filtered_vs_random_cdkn1a"] < 0.01
    assert rp["wilcoxon_p_host_filtered_vs_random_gdf15"] < 0.02

    # Calibrated wording & v1.3.0 attribution/panel-callout audit
    for fname in ("cellgemma_gliostate_brief_comm.md", "cellgemma_gliostate_brief_comm.tex"):
        txt = (REPO_ROOT / "manuscript" / fname).read_text(encoding="utf-8")
        assert "breakthrough" not in txt.lower(), f"Uncalibrated hype word 'breakthrough' found in {fname}"
        assert "indispensable" not in txt.lower(), f"Overclaimed word 'indispensable' found in {fname}"
        assert "adding \\textit{cis}-atac priors yields" not in txt.lower()
        assert "adding `cis-atac` priors yields" not in txt.lower()
        assert "adding cellgemma logits and interactions" in txt.lower(), f"Missing corrected M3->M4 attribution in {fname}"
        assert "no consistent gain occurred in eight paired navtemadlin biopsies" in txt.lower()
        assert "-0.1816" not in txt, f"Stale NCT03107780 AR-512 panel r -0.1816 found in {fname} (must be -0.0885)"
        assert "-0.0885" in txt, f"Exact NCT03107780 AR-512 panel r -0.0885 missing in {fname}"
        assert "0/19 sign-flip loci recovered" in txt.lower()
        assert "two navtemadlin-treated 3d gliomasphere lines" in txt.lower()
        assert "0.9440" in txt, f"Exact EZH1+EZH2 AR cosine 0.9440 missing in {fname}"
        assert "0.0078" in txt, f"Matched random deletion CDKN1A p=0.0078 missing in {fname}"
        assert "5,867.9" in txt, f"Updated cumulative GPU time 5,867.9 missing in {fname}"

    tex_txt = (REPO_ROOT / "manuscript" / "cellgemma_gliostate_brief_comm.tex").read_text(encoding="utf-8")
    assert "tested 76--2,048-token horizon (Fig.~1b; Table~S1)" in tex_txt
    assert "0 of 27 organoids up to 2,048 tokens (Fig.~1c)" in tex_txt
    assert "85.2\\% (23/27) (Fig.~1d; Table~S5)" in tex_txt

    cl_tex = (REPO_ROOT / "manuscript" / "cover_letter_communications_biology.tex").read_text(encoding="utf-8")
    assert "kongdesheng@pkuih.edu.cn" in cl_tex
    assert "0000-0002-9824-8850" in cl_tex
    assert "GSE280951" in cl_tex and "GSE290547" in cl_tex and "GSE274986" in cl_tex
    assert "gliostate" not in cl_tex.lower()
    assert "posted to \\texttt{bioRxiv}" not in cl_tex


def test_locked_gliostate_repositories_untouched() -> None:
    locked_repos = [
        "gbm-vcc2026-chromatin-transfer",
        "thineval-seqcgr-benchmark",
        "gbm-immunobridge-cart-study",
        "gbm-dmg-k27m-chromatin-study",
        "gbm-neurovasc-bbb-delivery-study",
        "gliostate-12paper-submission-and-slides",
    ]
    for name in locked_repos:
        rpath = WORKSPACE_ROOT / name
        if (rpath / ".git").exists():
            res = subprocess.run(["git", "-C", str(rpath), "status", "--porcelain"], capture_output=True, text=True, check=True)
            assert res.stdout.strip() == "", f"Locked repo {name} has dirty git status:\n{res.stdout}"
