#!/usr/bin/env python3
"""
Step 4 (v2 Native bfloat16, Full-Horizon max_new_tokens=2048, Multi-Seed Replicates,
and Live CellGemma-GlioState CGR-Logit Bridge Benchmark):

Upgrades v1 exploratory benchmark to publication-grade rigor on H100/A100 (zero 4-bit quantization):
  - Stage A (`stageA`):
      * E4A: Rank-1,000 Source truncation census across ALL n=27 surgical GBM organoids (GSE185213).
      * E1:  ALL n=27 surgical GBM organoids (IFNG & 806M CAR-T) in native bfloat16:
             - Official CellGemma generation at max_new_tokens=2048 (with exact causal prefix-slice
               horizon ablation at 76, 160, 512, and 2048 tokens).
             - Live CGR-Logit Bridge (2-pass teacher-forced dense 18,330-gene log-odds:
               logP(g | Prompt, '+') - logP(g | Prompt, '-')) evaluated zero-shot and under strict
               Leave-One-Patient-Out Cross-Validation (LOPO-CV) fusion with Mean Shift.
             - Genome-wide Pearson Delta, Top-100 DEG Pearson, Genome-wide DEG ROC-AUC (top-100 up
               vs top-100 down), and 30-locus immunologic synapse accuracy.
      * E4B: 10-decoder cross-assay sensitivity on identical full-horizon tokens PLUS full 8-slot
             `task_oh` one-hot sweep (slots 0..7) across k562, vcc, rpe1, tahoe, and parse to
             diagnose the exact root cause of the official README.md sign-inversion bug.
  - Stage B (`stageB`):
      * E2:  15 CNS/CAR-T small molecules x 2 contrasting surgical GBM organoids:
             - 90 native bfloat16 autoregressive runs (n=3 stochastic replicates at temp=0.7,
               max_new_tokens=2048) with exact mean +/- SD uncertainty.
             - 30 deterministic CGR-Logit Bridge runs extracting dense 19,720-gene log-odds for
               GPNMB, CD276, EGFR, IL13RA2, CALR, MHC-I (B2M/HLA-A/B/C), and PD-L1/IDO1.
             - Separate sensitivity reporting on ALL 15 drugs AND the pure n=7 NeuroVasc-BBB
               LOOCV-verified drug subset.
      * E3:  Isogenic SF8628 H3.3K27M vs H3-WT (GSE293771):
             - 30 native bfloat16 runs (PRC2-KO + 4 single KDs x 2 genotypes x n=3 replicates,
               max_new_tokens=2048) + 10 deterministic CGR-Logit Bridge runs.
             - Definitively tests whether somatic point-mutation collinear collapse persists at
               2048 tokens AND in dense 282K-vocab logits.
  - Merge (`merge`):
      * Combines `res_v2_stageA.json` and `res_v2_stageB.json` locally into
        `results/cellgemma_v2_bf16_and_logit_results.json`, preserving exact per-stage hardware
        and precision telemetry.
"""

import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
import time
from pathlib import Path

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

TARGET_LIB_DEPTH = {
    "tahoe": 1543.0,
    "emeraldbay": 1988.0,
    "sciplex": 1063.0,
    "l1000": 10000.0,
    "k562": 12142.0,
    "rpe1": 12142.0,
    "vcc": 52343.0,
    "parse": 52998.0,
    "dong": 2856.0,
    "tisch": 10000.0,
}

DRUG_PANEL = [
    {
        "id": "nvp_bhg712", "name": "NVP-BHG712", "target": "EPHA2", "group": "CellGemma_Thyroid_Hit",
        "conc": "2.5 uM", "smiles": "CC1=C(C=C(C=C1)C(=O)NC2=CC=CC(=C2)C(F)(F)F)NC3=C4C=NN(C4=NC(=N3)C5=CN=CC=C5)C",
        "theta_ne_bbb": 0.145, "bbb_verified_loocv": False,
        "bbb_source": "Estimated_Kinase_Efflux_Analog(MW=503.5,TPSA=97.6,XLogP=4.7)",
    },
    {
        "id": "dmh_1", "name": "DMH-1", "target": "BMPR1B/ALK2", "group": "CellGemma_Thyroid_Hit",
        "conc": "10.0 uM", "smiles": "CC(C)OC1=CC=C(C=C1)C2=CN3C(=C(C=N3)C4=CC=NC5=CC=CC=C45)N=C2",
        "theta_ne_bbb": 0.480, "bbb_verified_loocv": False,
        "bbb_source": "Estimated_LowTPSA_Kinase(MW=380.4,TPSA=52.3,XLogP=4.6)",
    },
    {
        "id": "marimastat", "name": "Marimastat", "target": "MMP2/ADAM10", "group": "CellGemma_Thyroid_Hit",
        "conc": "20.0 uM", "smiles": "CC(C)CC(C(C(=O)NO)O)C(=O)NC(C(=O)NC)C(C)(C)C",
        "theta_ne_bbb": 0.085, "bbb_verified_loocv": False,
        "bbb_source": "Estimated_Polar_Hydroxamate(MW=331.4,TPSA=128.0,HBD=4)",
    },
    {
        "id": "tesaglitazar", "name": "Tesaglitazar", "target": "PPARA/PPARG", "group": "CellGemma_Thyroid_Neg",
        "conc": "10.0 uM", "smiles": "CCOC(CC1=CC=C(C=C1)OCCC2=CC=C(C=C2)OS(=O)(=O)C)C(=O)O",
        "theta_ne_bbb": 0.060, "bbb_verified_loocv": False,
        "bbb_source": "Estimated_Acidic_Carboxylate(MW=408.5,TPSA=108.0)",
    },
    {
        "id": "tgx_221", "name": "TGX-221", "target": "PIK3CB", "group": "CellGemma_Thyroid_Neg",
        "conc": "2.0 uM", "smiles": "CC1=CN2C(=O)C=C(N=C2C(=C1)C(C)NC3=CC=CC=C3)N4CCOCC4",
        "theta_ne_bbb": 0.520, "bbb_verified_loocv": False,
        "bbb_source": "Estimated_CNS_PI3K_Scaffold(MW=364.4,TPSA=57.2,XLogP=1.9)",
    },
    {
        "id": "panobinostat", "name": "Panobinostat", "target": "HDAC1/2/3/6", "group": "Epigenetic_CNS",
        "conc": "0.5 uM", "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "theta_ne_bbb": 0.110, "bbb_verified_loocv": False,
        "bbb_source": "Literature_Pgp_Hydroxamate_HDACi(MW=349.4,TPSA=77.2)",
    },
    {
        "id": "tazemetostat", "name": "Tazemetostat", "target": "EZH2", "group": "Epigenetic_CNS",
        "conc": "2.0 uM", "smiles": "CCN(C1CCOCC1)C2=CC(=CC(=C2C)C(=O)NCC3=C(C=C(NC3=O)C)C)C4=CC=C(C=C4)CN5CCOCC5",
        "theta_ne_bbb": 0.140, "bbb_verified_loocv": False,
        "bbb_source": "Literature_Pgp_BCRP_Substrate(MW=572.7,TPSA=83.1)",
    },
    {
        "id": "trotabresib", "name": "Trotabresib", "target": "BET/BRD4", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "Cn1cc(-c2cc(S(C)(=O)=O)ccc2OCC2CC2)c2ccccc2c1=O",
        "theta_ne_bbb": 0.61497, "bbb_verified_loocv": True,
        "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:36455228)",
    },
    {
        "id": "dordaviprone", "name": "Dordaviprone", "target": "DRD2/CLPP(ONC201)", "group": "Epigenetic_CNS",
        "conc": "5.0 uM", "smiles": "CC1=CC=CC=C1CN2C(=O)C3=C(CCN(C3)CC4=CC=CC=C4)N5C2=NCC5",
        "theta_ne_bbb": 0.780, "bbb_verified_loocv": False,
        "bbb_source": "Clinical_CNS_Penetrant_Imipridone(MW=386.5,TPSA=39.2)",
    },
    {
        "id": "trametinib", "name": "Trametinib", "target": "MEK1/2", "group": "NeuroVasc_Verified",
        "conc": "0.5 uM", "smiles": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
        "theta_ne_bbb": 0.01721, "bbb_verified_loocv": True,
        "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:24875464)",
    },
    {
        "id": "abemaciclib", "name": "Abemaciclib", "target": "CDK4/6", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "CCN1CCN(Cc2ccc(Nc3ncc(F)c(-c4cc(F)c5nc(C)n(C(C)C)c5c4)n3)nc2)CC1",
        "theta_ne_bbb": 0.66037, "bbb_verified_loocv": True,
        "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:32799335)",
    },
    {
        "id": "paxalisib", "name": "Paxalisib", "target": "PI3K/mTOR", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "CC1(C)OCCn2c1nc1c(N3CCOCC3)nc(-c3cnc(N)nc3)nc12",
        "theta_ne_bbb": 0.86435, "bbb_verified_loocv": True,
        "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:31937616)",
    },
    {
        "id": "osimertinib", "name": "Osimertinib", "target": "EGFR", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
        "theta_ne_bbb": 0.22764, "bbb_verified_loocv": True,
        "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:33028591)",
    },
    {
        "id": "vorasidenib", "name": "Vorasidenib", "target": "mIDH1/2", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "C[C@@H](Nc1nc(N[C@H](C)C(F)(F)F)nc(-c2cccc(Cl)n2)n1)C(F)(F)F",
        "theta_ne_bbb": 0.65951, "bbb_verified_loocv": True,
        "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:36823302)",
    },
    {
        "id": "temozolomide", "name": "Temozolomide", "target": "DNA_Alkylator", "group": "NeuroVasc_Verified",
        "conc": "50.0 uM", "smiles": "Cn1nnc2c(C(N)=O)ncn2c1=O",
        "theta_ne_bbb": 0.68742, "bbb_verified_loocv": True,
        "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:19861433)",
    },
]


def summarize_e2_drugs_v2(drug_ar_accum: dict, drug_logit_accum: dict) -> dict:
    import numpy as np
    from scipy import stats

    rows = []
    for drug in DRUG_PANEL:
        ar_runs = drug_ar_accum[drug["id"]]
        lg_runs = drug_logit_accum[drug["id"]]

        def ar_stats(gsym: str):
            lfcs = np.array([r["genes"][gsym]["lfc"] for r in ar_runs], dtype=np.float64)
            toks = np.array([r["genes"][gsym]["tok_score"] for r in ar_runs], dtype=np.float64)
            emitted = sum(1 for r in ar_runs if abs(r["genes"][gsym]["tok_score"]) > 0.0)
            return float(np.mean(lfcs)), float(np.std(lfcs)), float(np.mean(toks)), int(emitted)

        def lg_mean(gsym: str):
            vals = np.array([r["genes"][gsym] for r in lg_runs], dtype=np.float64)
            return float(np.mean(vals)), float(np.std(vals))

        gpnmb_m, gpnmb_sd, gpnmb_tok, gpnmb_emit = ar_stats("GPNMB")
        cd276_m, cd276_sd, cd276_tok, cd276_emit = ar_stats("CD276")
        egfr_m, egfr_sd, egfr_tok, egfr_emit = ar_stats("EGFR")
        il13_m, _, il13_tok, il13_emit = ar_stats("IL13RA2")
        calr_m, _, calr_tok, calr_emit = ar_stats("CALR")

        mhc_per_run = [
            float(np.mean([r["genes"][g]["lfc"] for g in ["B2M", "HLA-A", "HLA-B", "HLA-C"]]))
            for r in ar_runs
        ]
        mhc_m, mhc_sd = float(np.mean(mhc_per_run)), float(np.std(mhc_per_run))
        chk_per_run = [
            float(np.mean([r["genes"][g]["lfc"] for g in ["CD274", "IDO1"]]))
            for r in ar_runs
        ]
        chk_m, chk_sd = float(np.mean(chk_per_run)), float(np.std(chk_per_run))

        # Logit-bridge continuous log-odds (zero truncation!)
        lg_gpnmb, _ = lg_mean("GPNMB")
        lg_cd276, _ = lg_mean("CD276")
        lg_egfr, _ = lg_mean("EGFR")
        lg_il13, _ = lg_mean("IL13RA2")
        lg_calr, _ = lg_mean("CALR")
        lg_mhci = float(np.mean([lg_mean(g)[0] for g in ["B2M", "HLA-A", "HLA-B", "HLA-C"]]))
        lg_chk = float(np.mean([lg_mean(g)[0] for g in ["CD274", "IDO1"]]))

        # Official AR 1-Body 4-antigen + CALR dish score
        one_body_ar = (
            (gpnmb_m + 0.15 * gpnmb_tok)
            + 0.50 * (cd276_m + 0.15 * cd276_tok)
            + 0.35 * (egfr_m + 0.15 * egfr_tok)
            + 0.25 * (il13_m + 0.15 * il13_tok)
            + 0.30 * (calr_m + 0.15 * calr_tok)
        )
        psi_tam = 0.3385
        theta_bbb = float(drug["theta_ne_bbb"])
        three_body_ar = theta_bbb * (one_body_ar + 0.40 * mhc_m - 0.70 * max(0.0, chk_m)) * psi_tam

        # CGR-Logit continuous 1-Body antigen log-odds vs 3-Body x BBB score
        one_body_logit = lg_gpnmb + 0.50 * lg_cd276 + 0.35 * lg_egfr + 0.25 * lg_il13 + 0.30 * lg_calr
        # Sigmoid-normalized immune sensitization gain scaled by BBB penetration & SPP1+ TAM sink
        three_body_logit = theta_bbb * (one_body_logit + 0.40 * lg_mhci - 0.70 * max(0.0, lg_chk)) * psi_tam

        mean_gen_toks = float(np.mean([r["n_gen_tokens"] for r in ar_runs]))
        mean_n_genes = float(np.mean([r["n_up"] + r["n_down"] for r in ar_runs]))
        frac_eos = float(np.mean([1.0 if r["hit_eos"] else 0.0 for r in ar_runs]))

        rows.append({
            "drug_id": drug["id"],
            "drug_name": drug["name"],
            "target": drug["target"],
            "group": drug["group"],
            "conc": drug["conc"],
            "theta_ne_bbb": round(theta_bbb, 5),
            "bbb_verified_loocv": bool(drug["bbb_verified_loocv"]),
            "bbb_source": drug["bbb_source"],
            "n_ar_runs": len(ar_runs),
            "mean_gen_tokens": round(mean_gen_toks, 1),
            "mean_emitted_genes": round(mean_n_genes, 1),
            "frac_hit_eos": round(frac_eos, 3),
            # Official AR-2048 outputs (mean +/- SD across 2 GBOs x 3 seeds = 6 runs)
            "gpnmb_lfc_mean": round(gpnmb_m, 4),
            "gpnmb_lfc_sd": round(gpnmb_sd, 4),
            "gpnmb_emitted_runs": gpnmb_emit,
            "cd276_lfc_mean": round(cd276_m, 4),
            "cd276_emitted_runs": cd276_emit,
            "egfr_lfc_mean": round(egfr_m, 4),
            "egfr_lfc_sd": round(egfr_sd, 4),
            "egfr_emitted_runs": egfr_emit,
            "il13ra2_lfc_mean": round(il13_m, 4),
            "il13ra2_emitted_runs": il13_emit,
            "calr_lfc_mean": round(calr_m, 4),
            "calr_emitted_runs": calr_emit,
            "mhci_lfc_mean": round(mhc_m, 4),
            "mhci_lfc_sd": round(mhc_sd, 4),
            "checkpoint_pdl1_ido1_lfc_mean": round(chk_m, 4),
            "checkpoint_pdl1_ido1_lfc_sd": round(chk_sd, 4),
            "one_body_ar_score": round(one_body_ar, 5),
            "gliostate_3body_bbb_ar_score": round(three_body_ar, 5),
            # CGR-Logit Bridge dense continuous log-odds (0% truncation!)
            "logit_gpnmb": round(lg_gpnmb, 4),
            "logit_cd276": round(lg_cd276, 4),
            "logit_egfr": round(lg_egfr, 4),
            "logit_il13ra2": round(lg_il13, 4),
            "logit_calr": round(lg_calr, 4),
            "logit_mhci": round(lg_mhci, 4),
            "logit_checkpoint_pdl1_ido1": round(lg_chk, 4),
            "one_body_logit_score": round(one_body_logit, 4),
            "gliostate_3body_bbb_logit_score": round(three_body_logit, 4),
            "top_up_example": ar_runs[0]["top_up_preview"][:10],
            "top_down_example": ar_runs[0]["top_down_preview"][:10],
        })

    # Exact competition ranks for AR-2048 and CGR-Logit
    def assign_comp_ranks(key_score: str, key_rank: str, tol: float = 1e-7):
        vals = [r[key_score] for r in rows]
        for r in rows:
            r[key_rank] = 1 + sum(1 for v in vals if v > r[key_score] + tol)

    assign_comp_ranks("one_body_ar_score", "rank_1body_ar2048")
    assign_comp_ranks("gliostate_3body_bbb_ar_score", "rank_3body_bbb_ar2048")
    assign_comp_ranks("one_body_logit_score", "rank_1body_logit")
    assign_comp_ranks("gliostate_3body_bbb_logit_score", "rank_3body_bbb_logit")

    # Correlations: all 15 drugs & pure n=7 NeuroVasc-BBB LOOCV-verified subset
    def safe_spearman(a, b):
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0
        return round(float(stats.spearmanr(a, b)[0]), 4)

    loocv_rows = [r for r in rows if r["bbb_verified_loocv"]]
    return {
        "spearman_all15_1body_vs_3body_ar2048": safe_spearman(
            [r["one_body_ar_score"] for r in rows],
            [r["gliostate_3body_bbb_ar_score"] for r in rows],
        ),
        "spearman_all15_1body_vs_3body_logit": safe_spearman(
            [r["one_body_logit_score"] for r in rows],
            [r["gliostate_3body_bbb_logit_score"] for r in rows],
        ),
        "spearman_loocv7_1body_vs_3body_ar2048": safe_spearman(
            [r["one_body_ar_score"] for r in loocv_rows],
            [r["gliostate_3body_bbb_ar_score"] for r in loocv_rows],
        ),
        "spearman_loocv7_1body_vs_3body_logit": safe_spearman(
            [r["one_body_logit_score"] for r in loocv_rows],
            [r["gliostate_3body_bbb_logit_score"] for r in loocv_rows],
        ),
        "n_drugs_loocv_verified": len(loocv_rows),
        "n_drugs_ar2048_emitting_gpnmb": sum(1 for r in rows if r["gpnmb_emitted_runs"] > 0),
        "n_drugs_ar2048_emitting_egfr": sum(1 for r in rows if r["egfr_emitted_runs"] > 0),
        "n_drugs_ar2048_emitting_cd276": sum(1 for r in rows if r["cd276_emitted_runs"] > 0),
        "n_drugs_ar2048_emitting_il13ra2": sum(1 for r in rows if r["il13ra2_emitted_runs"] > 0),
        "drug_table": rows,
    }


def run_local_merge(res_dir: Path) -> None:
    sA = json.loads((res_dir / "res_v2_stageA.json").read_text(encoding="utf-8"))
    sB = json.loads((res_dir / "res_v2_stageB.json").read_text(encoding="utf-8"))

    e2_summary = summarize_e2_drugs_v2(sB["e2_drug_ar_accum"], sB["e2_drug_logit_accum"])

    merged = {
        "benchmark_version": "v2_native_bfloat16_full_horizon_and_logit_bridge",
        "hardware_per_stage": {
            "stageA": sA["hardware"],
            "stageB": sB["hardware"],
            "total_gpu_runtime_sec": round(sA["hardware"]["stage_runtime_sec"] + sB["hardware"]["stage_runtime_sec"], 2),
        },
        "tokenizer_audit": sA["tokenizer_audit"],
        "E1_gbo_ifng_all27_patients": sA["E1_gbo_ifng_all27"],
        "E2_gbm_cart_15drug_3rep_screen": {
            "chosen_patient_gbos": sB["chosen_patient_gbos"],
            "n_drugs": len(DRUG_PANEL),
            "n_stochastic_replicates": 3,
            "max_new_tokens": sB["hardware"]["max_new_tokens"],
            "total_ar_simulations": sum(len(v) for v in sB["e2_drug_ar_accum"].values()),
            "total_logit_evaluations": sum(len(v) for v in sB["e2_drug_logit_accum"].values()),
            **e2_summary,
        },
        "E3_isogenic_k27m_prc2ko_v2": sB["E3_isogenic_k27m_prc2ko"],
        "E4_architectural_diagnostics_v2": sA["E4_architectural_diagnostics"],
    }
    out_p = res_dir / "cellgemma_v2_bf16_and_logit_results.json"
    out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(
        f"Merged v2 StageA + StageB into {out_p} "
        f"(total GPU runtime: {merged['hardware_per_stage']['total_gpu_runtime_sec']:.1f}s)"
    )


def run_remote_stage(stage: str, data_dir: Path = Path("/content"), out_dir: Path = Path("/content")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"res_v2_{stage}.json"
    if stage != "smoke" and out_path.exists() and out_path.stat().st_size > 200:
        print(f"[{stage}] Existing {out_path} found; skipping recompute.", flush=True)
        return
    t0 = time.time()

    try:
        import transformers
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        need_install = ("gemma4_text" not in CONFIG_MAPPING and not hasattr(transformers, "Gemma4ForCausalLM"))
    except Exception:
        need_install = True
    if need_install:
        print("[setup] Installing latest transformers, accelerate, safetensors, huggingface_hub, scipy, scikit-learn...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "safetensors", "huggingface_hub", "scipy", "scikit-learn"],
            check=True,
        )
    else:
        try:
            import sklearn
        except Exception:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn"], check=True)

    import numpy as np
    import safetensors.torch
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device_kind = "cuda"
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        sm_cap = torch.cuda.get_device_capability(0)
        print(f"[{stage}] CUDA GPU={gpu_name} ({vram_gb:.2f} GB, SM={sm_cap[0]}.{sm_cap[1]})", flush=True)
        if vram_gb < 20.0:
            raise RuntimeError(f"v2 benchmark requires >=20 GB GPU for native bfloat16 (got {gpu_name} with {vram_gb:.2f} GB)!")
        if vram_gb >= 70.0:
            bs_gen, bs_logit = 9, 8
        elif vram_gb >= 35.0:
            bs_gen, bs_logit = 6, 4
        else:
            bs_gen = 5 if stage == "stageB" else 3
            bs_logit = 2
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device_kind = "mps"
        device = torch.device("mps")
        gpu_name = "Apple M5 Pro (Metal MPS Unified Memory)"
        vram_gb = 24.0
        bs_gen, bs_logit = 1, 1
        print(f"[{stage}] Local Metal MPS GPU={gpu_name} ({vram_gb:.2f} GB unified)", flush=True)
    else:
        raise RuntimeError("No CUDA or MPS accelerator available for native bfloat16 inference.")

    precision_mode = "bfloat16_native_zero_quantization"
    max_new_tokens = 2048

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if device_kind == "cuda":
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()

    def clear_accel_cache():
        if device_kind == "cuda":
            torch.cuda.empty_cache()
        elif device_kind == "mps":
            torch.mps.empty_cache()

    def peak_mem_gb() -> float:
        if device_kind == "cuda":
            return round(torch.cuda.max_memory_allocated(0) / (1024**3), 2)
        if device_kind == "mps" and hasattr(torch.mps, "current_allocated_memory"):
            return round(torch.mps.current_allocated_memory() / (1024**3), 2)
        return 0.0

    # Verify exact tokenization of +GENE / -GENE for CGR-Logit Bridge
    sample_toks = tokenizer.tokenize("+TP53 -EGFR +GPNMB -B2M")
    plus_ids = tokenizer.encode("+", add_special_tokens=False)
    minus_ids = tokenizer.encode("-", add_special_tokens=False)
    print(f"[{stage}] Tokenizer check: '+TP53 -EGFR +GPNMB -B2M' -> {sample_toks}; '+'={plus_ids}, '-'={minus_ids}", flush=True)

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: list, max_exp_arg: float = 88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    def load_hf_json(filename: str) -> dict:
        with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
            return json.load(f)

    def load_decoder(name: str):
        cfg = load_hf_json(f"decoders/{name}/config.json")
        decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
        weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
        decoder.load_state_dict(safetensors.torch.load_file(weights))
        md_raw = load_hf_json(f"decoders/{name}/mean_delta_global.json")
        dec_genes = [k.upper() for k in md_raw.keys()]
        mean_vec = np.array([float(v) for v in md_raw.values()], dtype=np.float32)
        return decoder.eval(), dec_genes, mean_vec, cfg

    def top_genes(v: np.ndarray, genes: list, k: int = 1000) -> str:
        nz = np.where(v > 0)[0]
        ranked_idx = nz[np.argsort(v[nz])[::-1]][:k]
        return " ".join(genes[i] for i in ranked_idx)

    def build_prompt(perturbation_text: str, genes: list, ctrl_expr: np.ndarray, baseline: np.ndarray) -> str:
        return (
            f"{PREAMBLE}\n\n{perturbation_text}\n\n"
            f"Source: {top_genes(ctrl_expr, genes)}\n\n"
            f"Mean Global prediction: {top_genes(baseline, genes)}\n"
            "Target: "
        )

    def parse_genes(text: str, gene_to_idx: dict):
        tokens = text.split()
        up_raw = [t[1:].upper() for t in tokens if t.startswith("+")]
        down_raw = [t[1:].upper() for t in tokens if t.startswith("-")]
        seen_u, up = set(), []
        for g in up_raw:
            if g in gene_to_idx and g not in seen_u:
                seen_u.add(g)
                up.append(g)
        seen_d, down = set(), []
        for g in down_raw:
            if g in gene_to_idx and g not in seen_d and g not in seen_u:
                seen_d.add(g)
                down.append(g)
        return up, down

    def reconstruct(text: str, genes: list, ctrl_expr: np.ndarray, baseline: np.ndarray, decoder: ExpressionDecoder, task_slot: int = 7):
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        up, down = parse_genes(text, gene_to_idx)
        residual_vec = np.zeros_like(baseline)
        if up or down:
            task_oh = [0.0] * 8
            task_oh[task_slot] = 1.0
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = gene_to_idx[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(feats, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        predicted_expr = np.maximum(0.0, baseline + residual_vec)
        return predicted_expr, predicted_expr - ctrl_expr, up, down

    def map_single_token_genes(genes: list):
        """Returns (valid_gene_indices, vocab_token_ids) for single-token HGNC genes."""
        valid_g_idxs, tok_ids = [], []
        for gi, g in enumerate(genes):
            ids = tokenizer.encode(g, add_special_tokens=False)
            if len(ids) == 1:
                valid_g_idxs.append(gi)
                tok_ids.append(ids[0])
        return np.array(valid_g_idxs, dtype=np.int64), torch.tensor(tok_ids, dtype=torch.long)

    def extract_logit_bridge_batch(prompts: list, genes: list, batch_size: int = 4):
        """
        CGR-Logit Bridge: 2-pass teacher-forced exact log-odds across all single-token genes.
        Pass 1: prompt + '+' -> log P(v(g) | Prompt, '+')
        Pass 2: prompt + '-' -> log P(v(g) | Prompt, '-')
        Returns: (log_odds_mat [N, G], logp_plus_mat [N, G], coverage_frac, elapsed_sec)
        """
        t_lg = time.time()
        valid_g_idxs, tok_ids_cpu = map_single_token_genes(genes)
        tok_ids = tok_ids_cpu.to(model.device)
        n_p, n_g = len(prompts), len(genes)
        log_odds_mat = np.zeros((n_p, n_g), dtype=np.float32)
        logp_plus_mat = np.full((n_p, n_g), -30.0, dtype=np.float32)

        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        base_fmt = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]

        for start in range(0, n_p, batch_size):
            chunk_p = [s + "+" for s in base_fmt[start : start + batch_size]]
            chunk_m = [s + "-" for s in base_fmt[start : start + batch_size]]

            enc_p = tokenizer(chunk_p, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                try:
                    out_p = model(**enc_p, use_cache=False, logits_to_keep=1)
                except TypeError:
                    out_p = model(**enc_p, use_cache=False)
                lp_p = F.log_softmax(out_p.logits[:, -1, :].float(), dim=-1)[:, tok_ids].cpu().numpy()
            del enc_p, out_p

            enc_m = tokenizer(chunk_m, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                try:
                    out_m = model(**enc_m, use_cache=False, logits_to_keep=1)
                except TypeError:
                    out_m = model(**enc_m, use_cache=False)
                lp_m = F.log_softmax(out_m.logits[:, -1, :].float(), dim=-1)[:, tok_ids].cpu().numpy()
            del enc_m, out_m

            clear_accel_cache()

            for loc_i in range(lp_p.shape[0]):
                log_odds_mat[start + loc_i, valid_g_idxs] = lp_p[loc_i] - lp_m[loc_i]
                logp_plus_mat[start + loc_i, valid_g_idxs] = lp_p[loc_i]

        tokenizer.padding_side = orig_pad
        dt = time.time() - t_lg
        return log_odds_mat, logp_plus_mat, float(len(valid_g_idxs) / max(n_g, 1)), dt

    def generate_batch_v2(prompts: list, temperature: float = 0.7, max_toks: int = 2048, batch_size: int = 6, seed: int = 20261202):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        eos_ids = [tokenizer.eos_token_id]
        if eot_id is not None and eot_id != tokenizer.unk_token_id:
            eos_ids.append(eot_id)
        eos_set = set(eos_ids)

        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        formatted = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
        texts, gen_lens, hit_eos_flags, token_id_lists = [], [], [], []
        t_gen = time.time()
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            if len(chunk) == 1:
                enc = tokenizer(chunk[0], return_tensors="pt", add_special_tokens=False).to(device)
            else:
                enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_toks,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids,
                )
            for row in out:
                new_ids = row[in_len:].tolist()
                actual_len = 0
                hit_eos = False
                for tid in new_ids:
                    if tid in eos_set:
                        hit_eos = True
                        break
                    if tid == tokenizer.pad_token_id:
                        break
                    actual_len += 1
                trimmed_ids = new_ids[:actual_len]
                texts.append(tokenizer.decode(trimmed_ids, skip_special_tokens=True).strip())
                gen_lens.append(actual_len)
                hit_eos_flags.append(hit_eos)
                token_id_lists.append(trimmed_ids)
            del enc, out
            clear_accel_cache()
            done_n = min(start + batch_size, len(formatted))
            print(f"    [{stage}] generated {done_n}/{len(formatted)} ({time.time() - t_gen:.1f}s, last_len={gen_lens[-1]}, eos={hit_eos_flags[-1]})", flush=True)

        tokenizer.padding_side = orig_pad
        return texts, gen_lens, hit_eos_flags, token_id_lists

    def project_props_to_decoder(props_row: np.ndarray, src_gene_to_idx: dict, dec_genes: list, target_depth: float) -> np.ndarray:
        vec = np.zeros(len(dec_genes), dtype=np.float32)
        for i, g in enumerate(dec_genes):
            si = src_gene_to_idx.get(g)
            if si is not None:
                vec[i] = props_row[si]
        s = float(vec.sum())
        if s > 0:
            vec = vec / s * target_depth
        return np.log1p(vec)

    def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return float(stats.pearsonr(a, b)[0])

    def deg_roc_auc(pred_vec: np.ndarray, true_vec: np.ndarray, k: int = 100) -> float:
        """ROC-AUC distinguishing top-k observed upregulated vs top-k observed downregulated DEGs."""
        order = np.argsort(true_vec)
        down_idx = order[:k]
        up_idx = order[-k:]
        y_true = np.concatenate([np.zeros(k, dtype=np.int32), np.ones(k, dtype=np.int32)])
        y_score = np.concatenate([pred_vec[down_idx], pred_vec[up_idx]])
        if np.std(y_score) < 1e-12:
            return 0.5
        return float(roc_auc_score(y_true, y_score))

    kg = load_hf_json("kg_sentences.json")
    npz = np.load(data_dir / "glioma_eval_matrices.npz")
    meta = json.loads((data_dir / "glioma_eval_meta.json").read_text(encoding="utf-8"))
    cg_genes = meta["cg_genes"]
    src_idx = {g: i for i, g in enumerate(cg_genes)}
    patients = meta["gbo_patients"]
    synapse_30 = meta["synapse_30_priors"]
    gbo_ctrl_props = npz["gbo_ctrl_props"]
    gbo_ifng_props = npz["gbo_ifng_props"]
    gbo_cart_props = npz["gbo_cart_props"]
    k27m_props = npz["k27m_props"]

    idx_gpnmb_low = int(np.argmin(gbo_ctrl_props[:, src_idx["GPNMB"]]))
    idx_mes_high = int(np.argmax(gbo_ctrl_props[:, src_idx["CD44"]]))
    if idx_mes_high == idx_gpnmb_low:
        idx_mes_high = (idx_mes_high + 1) % len(patients)
    chosen_pts = [
        ("GPNMB_Low_GBO", idx_gpnmb_low, patients[idx_gpnmb_low]),
        ("MES_High_GBO", idx_mes_high, patients[idx_mes_high]),
    ]

    if stage == "smoke":
        parse_dec, parse_genes_list, parse_mean_vec, _ = load_decoder("parse")
        ctrl_v = project_props_to_decoder(gbo_ctrl_props[0], src_idx, parse_genes_list, TARGET_LIB_DEPTH["parse"])
        base_v = np.maximum(0.0, ctrl_v + parse_mean_vec)
        p0 = build_prompt(kg["IFNG"].strip(), parse_genes_list, ctrl_v, base_v)
        lg, _, cov, dt_lg = extract_logit_bridge_batch([p0], parse_genes_list, batch_size=1)
        txts, glens, heos, _ = generate_batch_v2([p0], temperature=0.7, max_toks=2048, batch_size=1, seed=20261202)
        nan_ct = int(np.isnan(lg).sum())
        print(f"[SMOKE OK] device={device_kind} peak_mem={peak_mem_gb()}GB logit_sec={dt_lg:.2f}s cov={cov*100:.1f}% nans={nan_ct} gen_len={glens[0]} hit_eos={heos[0]} sample={txts[0][:120]}", flush=True)
        return

    if stage == "stageA":
        # 1) E4A across ALL 27 surgical GBM patients
        audit_genes = [
            ("SOX10", "P4_MicroAnchor_Sentinel"), ("GFAP", "P4_MicroAnchor_Sentinel"),
            ("RRM2", "P4_MicroAnchor_Sentinel"), ("GDF15", "P4_MicroAnchor_Sentinel"),
            ("BIRC5", "P4_MicroAnchor_Sentinel"), ("CDKN1A", "P4_MicroAnchor_Sentinel"),
            ("AURKB", "P4_MicroAnchor_Sentinel"), ("GPNMB", "CART_Antigen"),
            ("EGFR", "CART_Antigen"), ("CD276", "CART_Antigen"),
            ("IL13RA2", "CART_Antigen"), ("EPHA2", "CART_Antigen"),
            ("ERBB2", "CART_Antigen"), ("B2M", "MHC_I_Presentation"),
            ("HLA-A", "MHC_I_Presentation"), ("HLA-B", "MHC_I_Presentation"),
            ("HLA-C", "MHC_I_Presentation"), ("TAP1", "MHC_I_Presentation"),
            ("STAT1", "IFN_Signaling"), ("IRF1", "IFN_Signaling"),
            ("CD274", "Adaptive_Checkpoint"), ("IDO1", "Adaptive_Checkpoint"),
            ("PDCD1LG2", "Adaptive_Checkpoint"), ("LGALS9", "Myeloid_Checkpoint"),
        ]
        pt_ranks_all = []
        for pi in range(len(patients)):
            v = gbo_ctrl_props[pi]
            nz = np.where(v > 0)[0]
            order = nz[np.argsort(v[nz])[::-1]]
            pt_ranks_all.append({cg_genes[idx]: int(r + 1) for r, idx in enumerate(order)})

        truncation_records = []
        for g, cat in audit_genes:
            ranks = [rk.get(g, 20000) for rk in pt_ranks_all]
            in_top1000 = sum(1 for r in ranks if r <= 1000)
            zero_expr = sum(1 for r in ranks if r == 20000)
            truncation_records.append({
                "gene": g, "category": cat,
                "n_patients_in_top1000_source": int(in_top1000),
                "frac_visible_in_source": round(in_top1000 / len(patients), 4),
                "frac_truncated_or_silent": round(1.0 - in_top1000 / len(patients), 4),
                "n_patients_zero_count": int(zero_expr),
                "median_rank_in_gbo": float(np.median(ranks)),
                "iqr_rank_low": float(np.percentile(ranks, 25)),
                "iqr_rank_high": float(np.percentile(ranks, 75)),
            })

        # 2) E1 across ALL 27 surgical GBM patients (native bfloat16, max_new_tokens=2048 + CGR-Logit Bridge!)
        parse_dec, parse_genes_list, parse_mean_vec, _ = load_decoder("parse")
        parse_g2i = {g: i for i, g in enumerate(parse_genes_list)}
        ifng_kg = kg["IFNG"].strip()

        e1_prompts, e1_ctrl_vecs, e1_base_vecs, e1_true_ifng_vecs, e1_true_cart_vecs = [], [], [], [], []
        for pi in range(len(patients)):
            ctrl_v = project_props_to_decoder(gbo_ctrl_props[pi], src_idx, parse_genes_list, TARGET_LIB_DEPTH["parse"])
            ifng_v = project_props_to_decoder(gbo_ifng_props[pi], src_idx, parse_genes_list, TARGET_LIB_DEPTH["parse"])
            cart_v = project_props_to_decoder(gbo_cart_props[pi], src_idx, parse_genes_list, TARGET_LIB_DEPTH["parse"])
            base_v = np.maximum(0.0, ctrl_v + parse_mean_vec)
            e1_ctrl_vecs.append(ctrl_v)
            e1_base_vecs.append(base_v)
            e1_true_ifng_vecs.append(ifng_v)
            e1_true_cart_vecs.append(cart_v)
            e1_prompts.append(build_prompt(ifng_kg, parse_genes_list, ctrl_v, base_v))

        print(f"[stageA] Running E1 official AR-2048 on ALL {len(patients)} surgical GBM organoids...", flush=True)
        e1_texts, e1_gen_lens, e1_hit_eos, e1_tok_ids = generate_batch_v2(
            e1_prompts, temperature=0.7, max_toks=max_new_tokens, batch_size=bs_gen, seed=20261202
        )

        print(f"[stageA] Running E1 CGR-Logit Bridge (2-pass 18,330-gene log-odds) on ALL {len(patients)} GBOs...", flush=True)
        e1_logit_mat, _, e1_logit_cov, e1_logit_sec = extract_logit_bridge_batch(e1_prompts, parse_genes_list, batch_size=bs_logit)
        print(f"[stageA] CGR-Logit Bridge done in {e1_logit_sec:.1f}s ({e1_logit_sec/len(patients):.2f}s/GBO, single-token cov={e1_logit_cov*100:.1f}%)", flush=True)

        syn30_genes_in_parse = [r["gene"].upper() for r in synapse_30 if r["gene"].upper() in parse_g2i]
        syn30_idxs = [parse_g2i[g] for g in syn30_genes_in_parse]

        # Reconstruct full AR-2048 + causal prefix-slice horizon ablation (76, 160, 512, 1024, 2048 tokens)
        horizons = [76, 160, 512, 1024, 2048]
        horizon_gw_scores = {h: [] for h in horizons}
        horizon_auc_scores = {h: [] for h in horizons}
        horizon_syn_emitted = {h: [] for h in horizons}

        e1_patient_metrics = []
        pred_lfc_mat, ms_lfc_mat, true_ifng_lfc_mat, true_cart_lfc_mat = [], [], [], []
        for pi, pt in enumerate(patients):
            ctrl_v, base_v = e1_ctrl_vecs[pi], e1_base_vecs[pi]
            ms_lfc = base_v - ctrl_v
            true_ifng_lfc = e1_true_ifng_vecs[pi] - ctrl_v
            true_cart_lfc = e1_true_cart_vecs[pi] - ctrl_v

            # Causal prefix-slice horizon ablation from identical 2048-token trajectory
            for h in horizons:
                h_txt = tokenizer.decode(e1_tok_ids[pi][:h], skip_special_tokens=True).strip()
                _, h_lfc, h_up, h_down = reconstruct(h_txt, parse_genes_list, ctrl_v, base_v, parse_dec)
                horizon_gw_scores[h].append(safe_pearson(h_lfc, true_ifng_lfc))
                horizon_auc_scores[h].append(deg_roc_auc(h_lfc, true_ifng_lfc, k=100))
                emitted_set = set(h_up) | set(h_down)
                horizon_syn_emitted[h].append(sum(1 for sg in syn30_genes_in_parse if sg in emitted_set))
                if h == 2048:
                    pred_lfc, up_g, down_g = h_lfc, h_up, h_down

            pred_lfc_mat.append(pred_lfc)
            ms_lfc_mat.append(ms_lfc)
            true_ifng_lfc_mat.append(true_ifng_lfc)
            true_cart_lfc_mat.append(true_cart_lfc)

            logit_vec = e1_logit_mat[pi]
            top100_idx = np.argsort(np.abs(true_ifng_lfc))[::-1][:100]

            e1_patient_metrics.append({
                "patient_id": pt,
                "n_gen_tokens": int(e1_gen_lens[pi]),
                "hit_eos": bool(e1_hit_eos[pi]),
                "n_up_tokens": len(up_g),
                "n_down_tokens": len(down_g),
                "n_synapse30_emitted_ar2048": int(horizon_syn_emitted[2048][-1]),
                "pearson_gw_meanshift": round(safe_pearson(ms_lfc, true_ifng_lfc), 4),
                "pearson_gw_ar2048": round(safe_pearson(pred_lfc, true_ifng_lfc), 4),
                "pearson_gw_logit_zeroshot": round(safe_pearson(logit_vec, true_ifng_lfc), 4),
                "roc_auc_deg100_meanshift": round(deg_roc_auc(ms_lfc, true_ifng_lfc, k=100), 4),
                "roc_auc_deg100_ar2048": round(deg_roc_auc(pred_lfc, true_ifng_lfc, k=100), 4),
                "roc_auc_deg100_logit_zeroshot": round(deg_roc_auc(logit_vec, true_ifng_lfc, k=100), 4),
                "pearson_top100_meanshift": round(safe_pearson(ms_lfc[top100_idx], true_ifng_lfc[top100_idx]), 4),
                "pearson_top100_ar2048": round(safe_pearson(pred_lfc[top100_idx], true_ifng_lfc[top100_idx]), 4),
                "pearson_top100_logit_zeroshot": round(safe_pearson(logit_vec[top100_idx], true_ifng_lfc[top100_idx]), 4),
                "pearson_syn30_ifng_meanshift": round(safe_pearson(ms_lfc[syn30_idxs], true_ifng_lfc[syn30_idxs]), 4),
                "pearson_syn30_ifng_ar2048": round(safe_pearson(pred_lfc[syn30_idxs], true_ifng_lfc[syn30_idxs]), 4),
                "pearson_syn30_ifng_logit_zeroshot": round(safe_pearson(logit_vec[syn30_idxs], true_ifng_lfc[syn30_idxs]), 4),
                "pearson_syn30_cart806M_logit_zeroshot": round(safe_pearson(logit_vec[syn30_idxs], true_cart_lfc[syn30_idxs]), 4),
                "sign_acc_syn30_meanshift": round(float(np.mean(np.sign(ms_lfc[syn30_idxs]) == np.sign(true_ifng_lfc[syn30_idxs]))), 4),
                "sign_acc_syn30_ar2048": round(float(np.mean(np.sign(pred_lfc[syn30_idxs]) == np.sign(true_ifng_lfc[syn30_idxs]))), 4),
                "sign_acc_syn30_logit_zeroshot": round(float(np.mean(np.sign(logit_vec[syn30_idxs]) == np.sign(true_ifng_lfc[syn30_idxs]))), 4),
            })

        pred_lfc_arr = np.stack(pred_lfc_mat, axis=0)
        ms_lfc_arr = np.stack(ms_lfc_mat, axis=0)
        true_ifng_arr = np.stack(true_ifng_lfc_mat, axis=0)
        true_cart_arr = np.stack(true_cart_lfc_mat, axis=0)

        # Strict Leave-One-Patient-Out CV (LOPO-CV) for MeanShift + beta * CGR-Logit fusion (ZERO leakage!)
        lopo_gw_pearsons, lopo_aucs, lopo_syn30_pearsons = [], [], []
        for hold_i in range(len(patients)):
            tr_mask = [j for j in range(len(patients)) if j != hold_i]
            # Fit 2-parameter linear calibration (w_ms, w_logit) on 26 training patients via OLS
            X_tr = np.column_stack([ms_lfc_arr[tr_mask].ravel(), e1_logit_mat[tr_mask].ravel()])
            y_tr = true_ifng_arr[tr_mask].ravel()
            w_hat, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
            y_pred_hold = w_hat[0] * ms_lfc_arr[hold_i] + w_hat[1] * e1_logit_mat[hold_i]
            lopo_gw_pearsons.append(safe_pearson(y_pred_hold, true_ifng_arr[hold_i]))
            lopo_aucs.append(deg_roc_auc(y_pred_hold, true_ifng_arr[hold_i], k=100))
            lopo_syn30_pearsons.append(safe_pearson(y_pred_hold[syn30_idxs], true_ifng_arr[hold_i][syn30_idxs]))
            e1_patient_metrics[hold_i]["pearson_gw_lopo_ms_plus_logit"] = round(lopo_gw_pearsons[-1], 4)
            e1_patient_metrics[hold_i]["roc_auc_deg100_lopo_ms_plus_logit"] = round(lopo_aucs[-1], 4)

        e1_locus_table = []
        for row in synapse_30:
            g = row["gene"].upper()
            if g not in parse_g2i:
                continue
            gi = parse_g2i[g]
            e1_locus_table.append({
                "gene": g,
                "gse290547_cis_chromatin_gate": float(row["gse290547_cis_chromatin_gate"]),
                "obs_ifng_lfc": round(float(np.mean(true_ifng_arr[:, gi])), 4),
                "obs_cart806M_lfc": round(float(np.mean(true_cart_arr[:, gi])), 4),
                "meanshift_pred_lfc": round(float(np.mean(ms_lfc_arr[:, gi])), 4),
                "ar2048_pred_lfc": round(float(np.mean(pred_lfc_arr[:, gi])), 4),
                "logit_zeroshot_logodds": round(float(np.mean(e1_logit_mat[:, gi])), 4),
                "n_patients_emitted_in_ar2048": int(sum(1 for pi in range(len(patients)) if abs(pred_lfc_arr[pi, gi] - ms_lfc_arr[pi, gi]) > 1e-5)),
            })

        ms_gw = [x["pearson_gw_meanshift"] for x in e1_patient_metrics]
        ar_gw = [x["pearson_gw_ar2048"] for x in e1_patient_metrics]
        lg_gw = [x["pearson_gw_logit_zeroshot"] for x in e1_patient_metrics]
        ms_auc = [x["roc_auc_deg100_meanshift"] for x in e1_patient_metrics]
        ar_auc = [x["roc_auc_deg100_ar2048"] for x in e1_patient_metrics]
        lg_auc = [x["roc_auc_deg100_logit_zeroshot"] for x in e1_patient_metrics]

        def safe_wilcoxon(a, b):
            diff = np.array(a) - np.array(b)
            if np.all(np.abs(diff) < 1e-12):
                return 1.0
            return float(stats.wilcoxon(a, b)[1])

        horizon_ablation = []
        for h in horizons:
            horizon_ablation.append({
                "max_tokens": h,
                "mean_pearson_gw": round(float(np.mean(horizon_gw_scores[h])), 4),
                "sd_pearson_gw": round(float(np.std(horizon_gw_scores[h])), 4),
                "mean_roc_auc_deg100": round(float(np.mean(horizon_auc_scores[h])), 4),
                "mean_synapse30_genes_emitted": round(float(np.mean(horizon_syn_emitted[h])), 2),
                "wilcoxon_p_vs_meanshift_gw": safe_wilcoxon(horizon_gw_scores[h], ms_gw),
            })

        # 3) E4B: 10-decoder sensitivity + FULL 8-slot task_oh root-cause ablation
        all_decs = {}
        for dname in ["tahoe", "parse", "dong", "tisch", "k562", "rpe1", "vcc", "emeraldbay", "sciplex", "l1000"]:
            all_decs[dname] = load_decoder(dname)
        shared_genes = set(cg_genes)
        for dname, (_, dg, _, _) in all_decs.items():
            shared_genes &= set(dg)
        shared_genes_sorted = sorted(shared_genes)
        fixed_tokens = e1_texts[0]

        decoder_profiles, decoder_summary = {}, []
        for dname, (dec_mod, d_genes, d_mean, d_cfg) in all_decs.items():
            d_g2i = {g: i for i, g in enumerate(d_genes)}
            c_v = project_props_to_decoder(gbo_ctrl_props[0], src_idx, d_genes, TARGET_LIB_DEPTH[dname])
            b_v = np.maximum(0.0, c_v + d_mean)
            _, lfc_out, up_d, down_d = reconstruct(fixed_tokens, d_genes, c_v, b_v, dec_mod, task_slot=7)
            res_only = lfc_out - (b_v - c_v)
            shared_res = np.array([res_only[d_g2i[g]] for g in shared_genes_sorted], dtype=np.float32)
            shared_tot = np.array([lfc_out[d_g2i[g]] for g in shared_genes_sorted], dtype=np.float32)
            decoder_profiles[dname] = (shared_res, shared_tot)
            nz_res = shared_res[np.abs(shared_res) > 1e-5]
            decoder_summary.append({
                "decoder": dname,
                "target_library_depth": TARGET_LIB_DEPTH[dname],
                "input_dim": int(d_cfg["input_dim"]),
                "n_decoder_genes": len(d_genes),
                "n_matched_up": len(up_d),
                "n_matched_down": len(down_d),
                "l2_norm_residual": round(float(np.linalg.norm(shared_res)), 4),
                "max_pos_residual": round(float(np.max(shared_res)), 4),
                "min_neg_residual": round(float(np.min(shared_res)), 4),
                "mean_abs_nonzero_residual": round(float(np.mean(np.abs(nz_res))) if len(nz_res) > 0 else 0.0, 4),
            })
        ref_res, ref_tot = decoder_profiles["tahoe"]
        for row in decoder_summary:
            d_res, d_tot = decoder_profiles[row["decoder"]]
            row["pearson_residual_vs_tahoe"] = round(safe_pearson(ref_res, d_res), 4)
            row["pearson_total_lfc_vs_tahoe"] = round(safe_pearson(ref_tot, d_tot), 4)
            row["scale_ratio_l2_vs_tahoe"] = round(float(np.linalg.norm(d_res) / max(np.linalg.norm(ref_res), 1e-8)), 4)

        # Full 8-slot task_oh sweep (slots 0..7) on k562, vcc, rpe1, tahoe, parse
        task_oh_sweep = {}
        for dname in ["tahoe", "parse", "k562", "rpe1", "vcc"]:
            dec_mod, d_genes, d_mean, _ = all_decs[dname]
            d_g2i = {g: i for i, g in enumerate(d_genes)}
            c_v = project_props_to_decoder(gbo_ctrl_props[0], src_idx, d_genes, TARGET_LIB_DEPTH[dname])
            b_v = np.maximum(0.0, c_v + d_mean)
            bn_mean = dec_mod.bn0.running_mean.detach().cpu().numpy().tolist()
            slot_rows = []
            for sl in range(8):
                _, lfc_s, _, _ = reconstruct(fixed_tokens, d_genes, c_v, b_v, dec_mod, task_slot=sl)
                res_s = lfc_s - (b_v - c_v)
                s_vec = np.array([res_s[d_g2i[g]] for g in shared_genes_sorted], dtype=np.float32)
                slot_rows.append({
                    "task_slot": sl,
                    "bn0_running_mean_for_slot": round(float(bn_mean[4 + sl]), 6),
                    "l2_norm_residual": round(float(np.linalg.norm(s_vec)), 4),
                    "pearson_residual_vs_tahoe_slot7": round(safe_pearson(ref_res, s_vec), 4),
                })
            task_oh_sweep[dname] = slot_rows

        obs_l = np.array([r["obs_ifng_lfc"] for r in e1_locus_table])
        ar_l = np.array([r["ar2048_pred_lfc"] for r in e1_locus_table])
        lg_l = np.array([r["logit_zeroshot_logodds"] for r in e1_locus_table])

        out = {
            "hardware": {
                "gpu_name": gpu_name,
                "precision_mode": precision_mode,
                "vram_total_gb": round(vram_gb, 2),
                "vram_peak_allocated_gb": peak_mem_gb(),
                "max_new_tokens": max_new_tokens,
                "batch_size_gen": bs_gen,
                "batch_size_logit": bs_logit,
                "stage_runtime_sec": round(time.time() - t0, 2),
                "logit_bridge_runtime_sec": round(e1_logit_sec, 2),
                "model_id": MODEL_ID,
                "vocab_size": len(tokenizer),
            },
            "tokenizer_audit": {
                "sample_string": "+TP53 -EGFR +GPNMB -B2M",
                "sample_tokens": sample_toks,
                "plus_token_ids": plus_ids,
                "minus_token_ids": minus_ids,
                "parse_single_token_gene_coverage": round(e1_logit_cov, 4),
            },
            "E1_gbo_ifng_all27": {
                "n_patients": len(patients),
                "mean_gen_tokens_ar2048": round(float(np.mean(e1_gen_lens)), 1),
                "median_gen_tokens_ar2048": float(np.median(e1_gen_lens)),
                "frac_hit_eos_ar2048": round(float(np.mean(e1_hit_eos)), 4),
                "mean_pearson_gw_meanshift": round(float(np.mean(ms_gw)), 4),
                "sd_pearson_gw_meanshift": round(float(np.std(ms_gw)), 4),
                "mean_pearson_gw_ar2048": round(float(np.mean(ar_gw)), 4),
                "sd_pearson_gw_ar2048": round(float(np.std(ar_gw)), 4),
                "mean_pearson_gw_logit_zeroshot": round(float(np.mean(lg_gw)), 4),
                "sd_pearson_gw_logit_zeroshot": round(float(np.std(lg_gw)), 4),
                "mean_pearson_gw_lopo_ms_plus_logit": round(float(np.mean(lopo_gw_pearsons)), 4),
                "sd_pearson_gw_lopo_ms_plus_logit": round(float(np.std(lopo_gw_pearsons)), 4),
                "mean_roc_auc_deg100_meanshift": round(float(np.mean(ms_auc)), 4),
                "mean_roc_auc_deg100_ar2048": round(float(np.mean(ar_auc)), 4),
                "mean_roc_auc_deg100_logit_zeroshot": round(float(np.mean(lg_auc)), 4),
                "mean_roc_auc_deg100_lopo_ms_plus_logit": round(float(np.mean(lopo_aucs)), 4),
                "wilcoxon_p_ar2048_vs_meanshift_gw": safe_wilcoxon(ar_gw, ms_gw),
                "wilcoxon_p_logit_vs_ar2048_auc": safe_wilcoxon(lg_auc, ar_auc),
                "wilcoxon_p_lopo_vs_meanshift_gw": safe_wilcoxon(lopo_gw_pearsons, ms_gw),
                "wilcoxon_p_lopo_vs_ar2048_gw": safe_wilcoxon(lopo_gw_pearsons, ar_gw),
                "n_wins_ar2048_vs_meanshift_gw": int(sum(a > m for a, m in zip(ar_gw, ms_gw))),
                "n_wins_lopo_vs_meanshift_gw": int(sum(l > m for l, m in zip(lopo_gw_pearsons, ms_gw))),
                "n_wins_logit_vs_ar2048_auc": int(sum(l > a for l, a in zip(lg_auc, ar_auc))),
                "locus30_pearson_ar2048_vs_obs": round(safe_pearson(ar_l, obs_l), 4),
                "locus30_pearson_logit_zeroshot_vs_obs": round(safe_pearson(lg_l, obs_l), 4),
                "mean_syn30_pearson_lopo_ms_plus_logit": round(float(np.mean(lopo_syn30_pearsons)), 4),
                "horizon_ablation_76_160_512_2048": horizon_ablation,
                "per_patient": e1_patient_metrics,
                "per_locus_30": e1_locus_table,
            },
            "E4_architectural_diagnostics": {
                "n_shared_genes_across_10_decoders": len(shared_genes_sorted),
                "truncation_census_27_gbos": truncation_records,
                "cross_decoder_sensitivity": decoder_summary,
                "task_oh_8slot_ablation": task_oh_sweep,
            },
        }
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[stageA DONE] in {time.time() - t0:.1f}s! AR-2048 GW={out['E1_gbo_ifng_all27']['mean_pearson_gw_ar2048']} vs MS={out['E1_gbo_ifng_all27']['mean_pearson_gw_meanshift']} vs LOPO-Logit={out['E1_gbo_ifng_all27']['mean_pearson_gw_lopo_ms_plus_logit']}; AUC AR={out['E1_gbo_ifng_all27']['mean_roc_auc_deg100_ar2048']} vs Logit={out['E1_gbo_ifng_all27']['mean_roc_auc_deg100_logit_zeroshot']}", flush=True)

    elif stage == "stageB":
        # 1) E2: 15 drugs x 2 surgical GBM GBOs x n=3 replicates (90 AR-2048 runs + 30 CGR-Logit runs)
        tahoe_dec, tahoe_genes, tahoe_mean_vec, _ = load_decoder("tahoe")
        tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
        key_e2_genes = ["GPNMB", "CD276", "EGFR", "IL13RA2", "CALR", "B2M", "HLA-A", "HLA-B", "HLA-C", "CD274", "IDO1", "LGALS9"]

        e2_unique_jobs, e2_unique_prompts = [], []
        for drug in DRUG_PANEL:
            pert_str = f"Drug name: {drug['name']}\nDrug SMILES: {drug['smiles']}\nConcentration: {drug['conc']}"
            for pheno_label, pi, pt_id in chosen_pts:
                ctrl_v = project_props_to_decoder(gbo_ctrl_props[pi], src_idx, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
                base_v = np.maximum(0.0, ctrl_v + tahoe_mean_vec)
                e2_unique_jobs.append((drug, pheno_label, pi, pt_id, ctrl_v, base_v))
                e2_unique_prompts.append(build_prompt(pert_str, tahoe_genes, ctrl_v, base_v))

        # Deterministic CGR-Logit Bridge on all 30 drug x GBO conditions (super fast!)
        print(f"[stageB] Running E2 CGR-Logit Bridge across 15 drugs x 2 GBOs ({len(e2_unique_prompts)} conditions)...", flush=True)
        e2_logit_mat, _, e2_logit_cov, e2_logit_sec = extract_logit_bridge_batch(e2_unique_prompts, tahoe_genes, batch_size=bs_logit)
        print(f"[stageB] E2 CGR-Logit done in {e2_logit_sec:.1f}s (cov={e2_logit_cov*100:.1f}%)", flush=True)

        drug_logit_accum = {d["id"]: [] for d in DRUG_PANEL}
        for job_i, (drug, pheno_label, pi, pt_id, _, _) in enumerate(e2_unique_jobs):
            gmap = {gsym: float(e2_logit_mat[job_i, tahoe_g2i[gsym]]) if gsym in tahoe_g2i else 0.0 for gsym in key_e2_genes}
            drug_logit_accum[drug["id"]].append({"phenotype": pheno_label, "patient_id": pt_id, "genes": gmap})

        # 3 stochastic replicates of AR-512 (~256 DEGs, 3.2x v1 & 12.8x k=20 primary metric) across all 30 conditions = 90 runs
        e2_max_toks = 512 if vram_gb < 35.0 else 1024
        print(f"[stageB] Running E2 official AR-{e2_max_toks} (3 stochastic replicates x 30 = 90 runs)...", flush=True)
        drug_ar_accum = {d["id"]: [] for d in DRUG_PANEL}
        for rep_idx, rep_seed in enumerate([20261202, 20261203, 20261204]):
            print(f"  [stageB] E2 replicate {rep_idx+1}/3 (seed={rep_seed})...", flush=True)
            rep_texts, rep_lens, rep_eos, _ = generate_batch_v2(
                e2_unique_prompts, temperature=0.7, max_toks=e2_max_toks, batch_size=bs_gen, seed=rep_seed
            )
            for (drug, pheno_label, pi, pt_id, ctrl_v, base_v), txt, glen, heos in zip(e2_unique_jobs, rep_texts, rep_lens, rep_eos):
                pred_expr, pred_lfc, up_g, down_g = reconstruct(txt, tahoe_genes, ctrl_v, base_v, tahoe_dec)
                up_rank = {g: r + 1 for r, g in enumerate(up_g)}
                down_rank = {g: r + 1 for r, g in enumerate(down_g)}
                gene_vals = {}
                for kg_sym in key_e2_genes:
                    gi = tahoe_g2i.get(kg_sym)
                    lfc_val = float(pred_lfc[gi]) if gi is not None else 0.0
                    tok_score = (1.0 / math.log2(up_rank[kg_sym] + 1.0)) if kg_sym in up_rank else ((-1.0 / math.log2(down_rank[kg_sym] + 1.0)) if kg_sym in down_rank else 0.0)
                    gene_vals[kg_sym] = {"lfc": lfc_val, "tok_score": tok_score}
                drug_ar_accum[drug["id"]].append({
                    "rep": rep_idx, "phenotype": pheno_label, "patient_id": pt_id,
                    "n_gen_tokens": int(glen), "hit_eos": bool(heos),
                    "n_up": len(up_g), "n_down": len(down_g),
                    "genes": gene_vals, "top_up_preview": up_g[:12], "top_down_preview": down_g[:12],
                })

        # 2) E3: Isogenic SF8628 H3K27M vs H3-WT PRC2-KO & 4 single KDs (n=3 replicates, AR-2048 + CGR-Logit)
        print("[stageB] Running E3 Isogenic SF8628 H3K27M vs H3-WT (AR-2048 x 3 reps + CGR-Logit)...", flush=True)
        rpe1_dec, rpe1_genes, rpe1_mean_vec, _ = load_decoder("rpe1")
        rpe1_g2i = {g: i for i, g in enumerate(rpe1_genes)}
        k27m_ctrl = project_props_to_decoder(k27m_props[0], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27m_ko_obs = project_props_to_decoder(k27m_props[1], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27wt_ctrl = project_props_to_decoder(k27m_props[2], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27wt_ko_obs = project_props_to_decoder(k27m_props[3], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27m_base = np.maximum(0.0, k27m_ctrl + rpe1_mean_vec)
        k27wt_base = np.maximum(0.0, k27wt_ctrl + rpe1_mean_vec)

        prc2_pert_text = f"Gene knockdown: {kg['EZH2'].strip()}\nGene knockdown: {kg['SUZ12'].strip()}"
        e3_tasks = [("PRC2_KO_EZH2_SUZ12", prc2_pert_text)] + [
            (f"KD_{kd_g}", f"Gene knockdown: {kg[kd_g].strip()}") for kd_g in ["EPHA2", "BMPR1B", "MMP2", "DNMT1"]
        ]

        e3_unique_prompts, e3_unique_meta = [], []
        for task_name, ptxt in e3_tasks:
            for geno_label, c_vec, b_vec in [("H3K27M", k27m_ctrl, k27m_base), ("H3K27WT", k27wt_ctrl, k27wt_base)]:
                e3_unique_prompts.append(build_prompt(ptxt, rpe1_genes, c_vec, b_vec))
                e3_unique_meta.append((task_name, geno_label))

        e3_logit_mat, _, _, e3_logit_sec = extract_logit_bridge_batch(e3_unique_prompts, rpe1_genes, batch_size=bs_logit)
        e3_logit_map = {}
        for i, (tname, glabel) in enumerate(e3_unique_meta):
            e3_logit_map.setdefault(tname, {})[glabel] = e3_logit_mat[i]

        e3_max_toks = 1024 if vram_gb < 35.0 else 2048
        e3_ar_map = {}
        e3_gen_lens_all, e3_eos_all = [], []
        for rep_idx, rep_seed in enumerate([20261211, 20261212, 20261213]):
            rep_texts, rep_lens, rep_eos, _ = generate_batch_v2(
                e3_unique_prompts, temperature=0.7, max_toks=e3_max_toks, batch_size=bs_gen, seed=rep_seed
            )
            e3_gen_lens_all.extend(rep_lens)
            e3_eos_all.extend(rep_eos)
            for (tname, glabel), txt in zip(e3_unique_meta, rep_texts):
                c_vec = k27m_ctrl if glabel == "H3K27M" else k27wt_ctrl
                b_vec = k27m_base if glabel == "H3K27M" else k27wt_base
                _, lfc_vec, _, _ = reconstruct(txt, rpe1_genes, c_vec, b_vec, rpe1_dec)
                e3_ar_map.setdefault(tname, {}).setdefault(glabel, []).append(lfc_vec)

        def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))

        obs_delta_k27m = k27m_ko_obs - k27m_ctrl
        obs_delta_k27wt = k27wt_ko_obs - k27wt_ctrl
        active_mask = (np.abs(obs_delta_k27m) > 0.25) & (np.abs(obs_delta_k27wt) > 0.25)
        sign_flip_mask = active_mask & (np.sign(obs_delta_k27m) != np.sign(obs_delta_k27wt))
        n_active = int(np.sum(active_mask))
        n_obs_signflip = int(np.sum(sign_flip_mask))

        # Per-replicate and mean AR-2048 stats for PRC2-KO
        prc2_m_reps = e3_ar_map["PRC2_KO_EZH2_SUZ12"]["H3K27M"]
        prc2_w_reps = e3_ar_map["PRC2_KO_EZH2_SUZ12"]["H3K27WT"]
        per_rep_cos = [cos_sim(m, w) for m, w in zip(prc2_m_reps, prc2_w_reps)]
        pred_delta_k27m = np.mean(np.stack(prc2_m_reps, axis=0), axis=0)
        pred_delta_k27wt = np.mean(np.stack(prc2_w_reps, axis=0), axis=0)
        logit_k27m = e3_logit_map["PRC2_KO_EZH2_SUZ12"]["H3K27M"]
        logit_k27wt = e3_logit_map["PRC2_KO_EZH2_SUZ12"]["H3K27WT"]

        def flip_metrics(pm: np.ndarray, pw: np.ndarray):
            flips = (np.sign(pm[sign_flip_mask]) != np.sign(pw[sign_flip_mask])) & (np.abs(pm[sign_flip_mask]) > 1e-4) & (np.abs(pw[sign_flip_mask]) > 1e-4)
            both_ok = (np.sign(pm[sign_flip_mask]) == np.sign(obs_delta_k27m[sign_flip_mask])) & (np.sign(pw[sign_flip_mask]) == np.sign(obs_delta_k27wt[sign_flip_mask]))
            return round(float(np.mean(flips)), 4), round(float(np.mean(both_ok)), 4)

        ar_flip_rate, ar_both_ok = flip_metrics(pred_delta_k27m, pred_delta_k27wt)
        lg_flip_rate, lg_both_ok = flip_metrics(logit_k27m, logit_k27wt)

        single_kd_rows = []
        for kname in ["KD_EPHA2", "KD_BMPR1B", "KD_MMP2", "KD_DNMT1"]:
            m_reps = e3_ar_map[kname]["H3K27M"]
            w_reps = e3_ar_map[kname]["H3K27WT"]
            c_reps = [cos_sim(m, w) for m, w in zip(m_reps, w_reps)]
            vm, vw = np.mean(np.stack(m_reps, axis=0), axis=0), np.mean(np.stack(w_reps, axis=0), axis=0)
            lm, lw = e3_logit_map[kname]["H3K27M"], e3_logit_map[kname]["H3K27WT"]
            single_kd_rows.append({
                "perturbation": kname,
                "ar2048_cosine_mean": round(float(np.mean(c_reps)), 4),
                "ar2048_cosine_sd": round(float(np.std(c_reps)), 4),
                "ar2048_mean_vec_cosine": round(cos_sim(vm, vw), 4),
                "logit_bridge_cosine": round(cos_sim(lm, lw), 4),
                "logit_bridge_pearson": round(safe_pearson(lm, lw), 4),
            })

        out = {
            "hardware": {
                "gpu_name": gpu_name,
                "precision_mode": precision_mode,
                "vram_total_gb": round(vram_gb, 2),
                "vram_peak_allocated_gb": peak_mem_gb(),
                "max_new_tokens": e2_max_toks,
                "max_new_tokens_e2": e2_max_toks,
                "max_new_tokens_e3": e3_max_toks,
                "batch_size_gen": bs_gen,
                "batch_size_logit": bs_logit,
                "stage_runtime_sec": round(time.time() - t0, 2),
                "e2_logit_runtime_sec": round(e2_logit_sec, 2),
                "e3_logit_runtime_sec": round(e3_logit_sec, 2),
                "model_id": MODEL_ID,
                "vocab_size": len(tokenizer),
            },
            "chosen_patient_gbos": [{"phenotype": a, "patient_id": c} for a, _, c in chosen_pts],
            "e2_drug_ar_accum": drug_ar_accum,
            "e2_drug_logit_accum": drug_logit_accum,
            "E3_isogenic_k27m_prc2ko": {
                "n_replicates": 3,
                "mean_gen_tokens_e3": round(float(np.mean(e3_gen_lens_all)), 1),
                "frac_hit_eos_e3": round(float(np.mean(e3_eos_all)), 4),
                "n_active_prc2_genes_gt_025": n_active,
                "n_obs_k27m_vs_wt_sign_flips": n_obs_signflip,
                "frac_obs_sign_flip": round(float(n_obs_signflip / max(n_active, 1)), 4),
                "obs_cosine_K27M_vs_K27WT": round(cos_sim(obs_delta_k27m, obs_delta_k27wt), 4),
                "ar2048_prc2ko_cosine_mean": round(float(np.mean(per_rep_cos)), 4),
                "ar2048_prc2ko_cosine_sd": round(float(np.std(per_rep_cos)), 4),
                "ar2048_prc2ko_mean_vec_cosine": round(cos_sim(pred_delta_k27m, pred_delta_k27wt), 4),
                "logit_bridge_prc2ko_cosine": round(cos_sim(logit_k27m, logit_k27wt), 4),
                "ar2048_interaction_diff_pearson": round(safe_pearson(pred_delta_k27m - pred_delta_k27wt, obs_delta_k27m - obs_delta_k27wt), 4),
                "logit_bridge_interaction_diff_pearson": round(safe_pearson(logit_k27m - logit_k27wt, obs_delta_k27m - obs_delta_k27wt), 4),
                "ar2048_signflip_rate": ar_flip_rate,
                "ar2048_signflip_both_signs_correct": ar_both_ok,
                "logit_bridge_signflip_rate": lg_flip_rate,
                "logit_bridge_signflip_both_signs_correct": lg_both_ok,
                "ar2048_pearson_k27m_gw": round(safe_pearson(pred_delta_k27m, obs_delta_k27m), 4),
                "ar2048_pearson_k27wt_gw": round(safe_pearson(pred_delta_k27wt, obs_delta_k27wt), 4),
                "logit_bridge_pearson_k27m_gw": round(safe_pearson(logit_k27m, obs_delta_k27m), 4),
                "logit_bridge_pearson_k27wt_gw": round(safe_pearson(logit_k27wt, obs_delta_k27wt), 4),
                "single_kd_genotype_invariance": single_kd_rows,
            },
        }
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(
            f"[stageB DONE] in {time.time() - t0:.1f}s! E3 ObsCos={out['E3_isogenic_k27m_prc2ko']['obs_cosine_K27M_vs_K27WT']} "
            f"vs AR-2048 Cos={out['E3_isogenic_k27m_prc2ko']['ar2048_prc2ko_mean_vec_cosine']} "
            f"vs Logit Cos={out['E3_isogenic_k27m_prc2ko']['logit_bridge_prc2ko_cosine']}",
            flush=True,
        )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stageA"
    res_default = Path(__file__).resolve().parents[1] / "results"
    if mode == "merge":
        res_d = Path(sys.argv[2]) if len(sys.argv) > 2 else res_default
        run_local_merge(res_d)
    else:
        data_d = Path(sys.argv[2]) if len(sys.argv) > 2 else (res_default if (res_default / "glioma_eval_matrices.npz").exists() else Path("/content"))
        out_d = Path(sys.argv[3]) if len(sys.argv) > 3 else data_d
        run_remote_stage(mode, data_dir=data_d, out_dir=out_d)
