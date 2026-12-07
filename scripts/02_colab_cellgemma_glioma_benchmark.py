#!/usr/bin/env python3
"""
Step 2 (Modular Multi-Stage Colab GPU Benchmark + Local Merger):
Live Empirical Evaluation of Google DeepMind's `google/cellgemma-e4b` Across:
  - Stage 1 (`stage1`): E4A Rank-1,000 Source Truncation Census (all n=27 surgical GBM GBOs),
                        E1 Zero-Shot IFNG Cytokine Prediction (15 quantile-stratified surgical GBOs, GSE185213)
                        + GSE290547 Multiome cis-ATAC Gate, and E4B 10-Decoder Cross-Assay Sensitivity.
  - Stage 2 (`stage2`): E2 Part A (First 9 drugs x 2 surgical GBM GBO phenotypes = 18 virtual screens).
  - Stage 3 (`stage3`): E2 Part B (Remaining 6 drugs x 2 surgical GBM GBO phenotypes = 12 virtual screens)
                        + E3 Isogenic H3K27M vs H3-WT DIPG (SF8628, GSE293771) PRC2-KO & Single-KD Sign-Flip Audit (12 runs).
  - Merge (`merge`):    Locally combines `res_stage1.json`, `res_stage2.json`, `res_stage3.json` into
                        `cellgemma_glioma_benchmark_results.json`.

Each remote stage executes in ~4-6 minutes (resetting Colab's kernel-activity timer and checkpointing immediately).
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
        "theta_ne_bbb": 0.145, "bbb_source": "Estimated_Kinase_Efflux_Analog(MW=503.5,TPSA=97.6,XLogP=4.7)",
    },
    {
        "id": "dmh_1", "name": "DMH-1", "target": "BMPR1B/ALK2", "group": "CellGemma_Thyroid_Hit",
        "conc": "10.0 uM", "smiles": "CC(C)OC1=CC=C(C=C1)C2=CN3C(=C(C=N3)C4=CC=NC5=CC=CC=C45)N=C2",
        "theta_ne_bbb": 0.480, "bbb_source": "Estimated_LowTPSA_Kinase(MW=380.4,TPSA=52.3,XLogP=4.6)",
    },
    {
        "id": "marimastat", "name": "Marimastat", "target": "MMP2/ADAM10", "group": "CellGemma_Thyroid_Hit",
        "conc": "20.0 uM", "smiles": "CC(C)CC(C(C(=O)NO)O)C(=O)NC(C(=O)NC)C(C)(C)C",
        "theta_ne_bbb": 0.085, "bbb_source": "Estimated_Polar_Hydroxamate(MW=331.4,TPSA=128.0,HBD=4)",
    },
    {
        "id": "tesaglitazar", "name": "Tesaglitazar", "target": "PPARA/PPARG", "group": "CellGemma_Thyroid_Neg",
        "conc": "10.0 uM", "smiles": "CCOC(CC1=CC=C(C=C1)OCCC2=CC=C(C=C2)OS(=O)(=O)C)C(=O)O",
        "theta_ne_bbb": 0.060, "bbb_source": "Estimated_Acidic_Carboxylate(MW=408.5,TPSA=108.0)",
    },
    {
        "id": "tgx_221", "name": "TGX-221", "target": "PIK3CB", "group": "CellGemma_Thyroid_Neg",
        "conc": "2.0 uM", "smiles": "CC1=CN2C(=O)C=C(N=C2C(=C1)C(C)NC3=CC=CC=C3)N4CCOCC4",
        "theta_ne_bbb": 0.520, "bbb_source": "Estimated_CNS_PI3K_Scaffold(MW=364.4,TPSA=57.2,XLogP=1.9)",
    },
    {
        "id": "panobinostat", "name": "Panobinostat", "target": "HDAC1/2/3/6", "group": "Epigenetic_CNS",
        "conc": "0.5 uM", "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "theta_ne_bbb": 0.110, "bbb_source": "Literature_Pgp_Hydroxamate_HDACi(MW=349.4,TPSA=77.2)",
    },
    {
        "id": "tazemetostat", "name": "Tazemetostat", "target": "EZH2", "group": "Epigenetic_CNS",
        "conc": "2.0 uM", "smiles": "CCN(C1CCOCC1)C2=CC(=CC(=C2C)C(=O)NCC3=C(C=C(NC3=O)C)C)C4=CC=C(C=C4)CN5CCOCC5",
        "theta_ne_bbb": 0.140, "bbb_source": "Literature_Pgp_BCRP_Substrate(MW=572.7,TPSA=83.1)",
    },
    {
        "id": "trotabresib", "name": "Trotabresib", "target": "BET/BRD4", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "Cn1cc(-c2cc(S(C)(=O)=O)ccc2OCC2CC2)c2ccccc2c1=O",
        "theta_ne_bbb": 0.61497, "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:36455228)",
    },
    {
        "id": "dordaviprone", "name": "Dordaviprone", "target": "DRD2/CLPP(ONC201)", "group": "Epigenetic_CNS",
        "conc": "5.0 uM", "smiles": "CC1=CC=CC=C1CN2C(=O)C3=C(CCN(C3)CC4=CC=CC=C4)N5C2=NCC5",
        "theta_ne_bbb": 0.780, "bbb_source": "Clinical_CNS_Penetrant_Imipridone(MW=386.5,TPSA=39.2)",
    },
    {
        "id": "trametinib", "name": "Trametinib", "target": "MEK1/2", "group": "NeuroVasc_Verified",
        "conc": "0.5 uM", "smiles": "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
        "theta_ne_bbb": 0.01721, "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:24875464)",
    },
    {
        "id": "abemaciclib", "name": "Abemaciclib", "target": "CDK4/6", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "CCN1CCN(Cc2ccc(Nc3ncc(F)c(-c4cc(F)c5nc(C)n(C(C)C)c5c4)n3)nc2)CC1",
        "theta_ne_bbb": 0.66037, "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:32799335)",
    },
    {
        "id": "paxalisib", "name": "Paxalisib", "target": "PI3K/mTOR", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "CC1(C)OCCn2c1nc1c(N3CCOCC3)nc(-c3cnc(N)nc3)nc12",
        "theta_ne_bbb": 0.86435, "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:31937616)",
    },
    {
        "id": "osimertinib", "name": "Osimertinib", "target": "EGFR", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
        "theta_ne_bbb": 0.22764, "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:33028591)",
    },
    {
        "id": "vorasidenib", "name": "Vorasidenib", "target": "mIDH1/2", "group": "NeuroVasc_Verified",
        "conc": "1.0 uM", "smiles": "C[C@@H](Nc1nc(N[C@H](C)C(F)(F)F)nc(-c2cccc(Cl)n2)n1)C(F)(F)F",
        "theta_ne_bbb": 0.65951, "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:36823302)",
    },
    {
        "id": "temozolomide", "name": "Temozolomide", "target": "DNA_Alkylator", "group": "NeuroVasc_Verified",
        "conc": "50.0 uM", "smiles": "Cn1nnc2c(C(N)=O)ncn2c1=O",
        "theta_ne_bbb": 0.68742, "bbb_source": "NeuroVasc_BBB_LOOCV_Verified(PMID:19861433)",
    },
]


def summarize_e2_drugs(drug_accum: dict) -> list:
    e2_summary_table = []
    import numpy as np
    for drug in DRUG_PANEL:
        runs = drug_accum[drug["id"]]
        def mean_std_lfc(gsym: str):
            arr = np.array([r["genes"][gsym]["lfc"] for r in runs], dtype=np.float64)
            tarr = np.array([r["genes"][gsym]["tok_score"] for r in runs], dtype=np.float64)
            return float(np.mean(arr)), float(np.std(arr)), float(np.mean(tarr))

        gpnmb_m, gpnmb_sd, gpnmb_tok = mean_std_lfc("GPNMB")
        cd276_m, _, cd276_tok = mean_std_lfc("CD276")
        egfr_m, _, egfr_tok = mean_std_lfc("EGFR")
        il13_m, _, il13_tok = mean_std_lfc("IL13RA2")
        calr_m, _, calr_tok = mean_std_lfc("CALR")
        mhc_m = float(np.mean([mean_std_lfc(g)[0] for g in ["B2M", "HLA-A", "HLA-B", "HLA-C"]]))
        chk_m = float(np.mean([mean_std_lfc(g)[0] for g in ["CD274", "IDO1"]]))

        a0_gpnmb = float(np.mean([r["genes"]["GPNMB"]["ctrl_expr"] for r in runs]))
        a1_gpnmb = max(0.01, a0_gpnmb + gpnmb_m)
        theta0 = (a0_gpnmb ** 1.5) / (1.0 + (a0_gpnmb ** 1.5))
        theta1 = (a1_gpnmb ** 1.5) / (1.0 + (a1_gpnmb ** 1.5))

        g_pres = max(0.2, 1.0 + 0.5 * mhc_m + 0.25 * calr_m)
        r_adapt = max(0.0, 0.5 + max(0.0, chk_m))
        phi_t = 0.54
        psi_tam = 0.3385
        k_3body_dish = theta1 * phi_t * (g_pres / (1.0 + 0.70 * r_adapt)) * psi_tam
        k_3body_ctrl = theta0 * phi_t * (1.0 / (1.0 + 0.70 * 0.5)) * psi_tam
        delta_k_dish = k_3body_dish - k_3body_ctrl

        theta_bbb = float(drug["theta_ne_bbb"])
        k_3body_in_vivo_ne = k_3body_ctrl + theta_bbb * delta_k_dish

        # 4-antigen clinical GBM CAR-T dish score (GPNMB, B7-H3/CD276, EGFR, IL13RA2 + CALR eat-me)
        one_body_antigen_score = (
            (gpnmb_m + 0.15 * gpnmb_tok)
            + 0.50 * (cd276_m + 0.15 * cd276_tok)
            + 0.35 * (egfr_m + 0.15 * egfr_tok)
            + 0.25 * (il13_m + 0.15 * il13_tok)
            + 0.30 * (calr_m + 0.15 * calr_tok)
        )
        gliostate_3body_bbb_score = theta_bbb * (one_body_antigen_score + 0.40 * mhc_m - 0.70 * max(0.0, chk_m)) * psi_tam

        e2_summary_table.append({
            "drug_id": drug["id"],
            "drug_name": drug["name"],
            "target": drug["target"],
            "group": drug["group"],
            "conc": drug["conc"],
            "theta_ne_bbb": round(theta_bbb, 4),
            "bbb_source": drug["bbb_source"],
            "gpnmb_lfc_mean": round(gpnmb_m, 4),
            "gpnmb_lfc_sd": round(gpnmb_sd, 4),
            "gpnmb_token_score": round(gpnmb_tok, 4),
            "cd276_lfc_mean": round(cd276_m, 4),
            "egfr_lfc_mean": round(egfr_m, 4),
            "il13ra2_lfc_mean": round(il13_m, 4),
            "calr_lfc_mean": round(calr_m, 4),
            "mhci_lfc_mean": round(mhc_m, 4),
            "checkpoint_pdl1_ido1_lfc_mean": round(chk_m, 4),
            "one_body_antigen_score": round(one_body_antigen_score, 5),
            "k_3body_dish": round(k_3body_dish, 5),
            "k_3body_in_vivo_ne": round(k_3body_in_vivo_ne, 5),
            "gliostate_3body_bbb_score": round(gliostate_3body_bbb_score, 5),
            "top_up_example": runs[0]["top_up_preview"][:8],
            "top_down_example": runs[0]["top_down_preview"][:8],
        })

    # Compute exact competition ranks (preserving honest ties when sparse tokens collapse onto global mean shift)
    scores_1b = [r["one_body_antigen_score"] for r in e2_summary_table]
    for row in e2_summary_table:
        row["rank_1body_cellgemma"] = 1 + sum(1 for s in scores_1b if s > row["one_body_antigen_score"] + 1e-7)
    by_gs = sorted(e2_summary_table, key=lambda x: x["gliostate_3body_bbb_score"], reverse=True)
    for rk, row in enumerate(by_gs, 1):
        row["rank_3body_bbb_gliostate"] = rk
    return e2_summary_table


def run_local_merge(res_dir: Path) -> None:
    import numpy as np
    from scipy import stats

    s1 = json.loads((res_dir / "res_stage1.json").read_text(encoding="utf-8"))
    s2 = json.loads((res_dir / "res_stage2.json").read_text(encoding="utf-8"))
    s3 = json.loads((res_dir / "res_stage3.json").read_text(encoding="utf-8"))

    drug_accum = {}
    drug_accum.update(s2["drug_accum"])
    drug_accum.update(s3["drug_accum"])
    e2_summary_table = summarize_e2_drugs(drug_accum)

    a_arr = np.array([r["one_body_antigen_score"] for r in e2_summary_table])
    b_arr = np.array([r["gliostate_3body_bbb_score"] for r in e2_summary_table])
    sp_rho = float(stats.spearmanr(a_arr, b_arr)[0]) if np.std(a_arr) > 1e-9 and np.std(b_arr) > 1e-9 else 0.0

    total_sec = s1["hardware"]["stage_runtime_sec"] + s2["stage_runtime_sec"] + s3["stage_runtime_sec"]
    hw = dict(s1["hardware"])
    hw["total_runtime_sec"] = round(total_sec, 2)

    merged = {
        "hardware": hw,
        "E1_gbo_ifng_27patients": s1["E1_gbo_ifng"],
        "E2_gbm_cart_drug_screen": {
            "chosen_patient_gbos": s2["chosen_patient_gbos"],
            "n_drugs": len(DRUG_PANEL),
            "n_repeats_per_condition": 1,
            "total_simulations": sum(len(v) for v in drug_accum.values()),
            "spearman_rank_1body_vs_3body_bbb": round(sp_rho, 4),
            "drug_table": e2_summary_table,
        },
        "E3_isogenic_k27m_prc2ko": s3["E3_isogenic_k27m_prc2ko"],
        "E4_architectural_diagnostics": s1["E4_architectural_diagnostics"],
    }
    out_p = res_dir / "cellgemma_glioma_benchmark_results.json"
    out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Merged all 3 stages into {out_p} (total GPU runtime: {total_sec:.1f}s)")


def run_remote_stage(stage: str) -> None:
    if Path(f"/content/res_{stage}.json").exists() and Path(f"/content/res_{stage}.json").stat().st_size > 100:
        print(f"[{stage}] Existing /content/res_{stage}.json found; skipping recompute.", flush=True)
        return
    t0 = time.time()
    # Install dependencies if needed
    try:
        import transformers
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        need_install = ("gemma4_text" not in CONFIG_MAPPING and not hasattr(transformers, "Gemma4ForCausalLM"))
    except Exception:
        need_install = True
    if need_install:
        print("[setup] Installing latest transformers, accelerate, safetensors, huggingface_hub, bitsandbytes, scipy...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "safetensors", "huggingface_hub", "bitsandbytes", "scipy"],
            check=True,
        )

    import numpy as np
    import safetensors.torch
    import torch
    from huggingface_hub import hf_hub_download
    from scipy import stats
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
        return decoder.eval(), dec_genes, mean_vec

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

    def reconstruct(text: str, genes: list, ctrl_expr: np.ndarray, baseline: np.ndarray, decoder: ExpressionDecoder):
        gene_to_idx = {g: i for i, g in enumerate(genes)}
        up, down = parse_genes(text, gene_to_idx)
        residual_vec = np.zeros_like(baseline)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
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

    def generate_batch(model, tokenizer, prompts: list, temperature: float = 0.7, max_new_tokens: int = 80, batch_size: int = 1) -> list:
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        eos_ids = [tokenizer.eos_token_id]
        if eot_id is not None and eot_id != tokenizer.unk_token_id:
            eos_ids.append(eot_id)
        orig_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        formatted = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
        results = []
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            if len(chunk) == 1:
                enc = tokenizer(chunk[0], return_tensors="pt", add_special_tokens=False).to(model.device)
            else:
                enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature if temperature > 0.0 else None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=eos_ids,
                )
            for row in out:
                results.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
            del enc, out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            done_n = min(start + batch_size, len(formatted))
            if done_n == 1 or done_n % 5 == 0 or done_n == len(formatted):
                print(f"    [{stage}] {done_n}/{len(formatted)} generated ({time.time() - t0:.1f}s elapsed)", flush=True)
        tokenizer.padding_side = orig_padding_side
        return results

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

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    sm_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    print(f"[{stage}] GPU={gpu_name} ({vram_gb:.2f} GB, SM={sm_major})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if vram_gb >= 20.0:
        precision_mode = "bfloat16_native"
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
        bs_run = 8
        gen_toks = 160
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True)
        from transformers import BitsAndBytesConfig
        precision_mode = "nf4_4bit_bfloat16_compute_verified"
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", quantization_config=qcfg).eval()
        bs_run = 1
        gen_toks = 76  # ~38 top signed residual DEGs (nearly 2x primary k=20 DEG R2 metric!)

    kg = load_hf_json("kg_sentences.json")
    npz = np.load("/content/glioma_eval_matrices.npz")
    meta = json.loads(Path("/content/glioma_eval_meta.json").read_text(encoding="utf-8"))
    cg_genes = meta["cg_genes"]
    src_idx = {g: i for i, g in enumerate(cg_genes)}
    patients = meta["gbo_patients"]
    synapse_30 = meta["synapse_30_priors"]
    gbo_ctrl_props = npz["gbo_ctrl_props"]
    gbo_ifng_props = npz["gbo_ifng_props"]
    gbo_cart_props = npz["gbo_cart_props"]
    k27m_props = npz["k27m_props"]

    # Chosen 2 contrasting surgical GBM patient GBOs for E2
    idx_gpnmb_low = int(np.argmin(gbo_ctrl_props[:, src_idx["GPNMB"]]))
    idx_mes_high = int(np.argmax(gbo_ctrl_props[:, src_idx["CD44"]]))
    if idx_mes_high == idx_gpnmb_low:
        idx_mes_high = (idx_mes_high + 1) % len(patients)
    chosen_pts = [
        ("GPNMB_Low_GBO", idx_gpnmb_low, patients[idx_gpnmb_low]),
        ("MES_High_GBO", idx_mes_high, patients[idx_mes_high]),
    ]

    if stage == "stage1":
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

        # 2) E1 across 14 quantile-stratified surgical GBM patients spanning full GPNMB spectrum (if L4/A100, run all 27!)
        if vram_gb >= 20.0:
            eval_pis = list(range(len(patients)))
        else:
            order_gpnmb = np.argsort(gbo_ctrl_props[:, src_idx["GPNMB"]])
            eval_pis = sorted([int(order_gpnmb[i]) for i in np.linspace(0, len(patients) - 1, 14, dtype=int)])

        parse_dec, parse_genes_list, parse_mean_vec = load_decoder("parse")
        parse_g2i = {g: i for i, g in enumerate(parse_genes_list)}
        ifng_kg = kg["IFNG"].strip()

        e1_prompts, e1_ctrl_vecs, e1_base_vecs, e1_true_ifng_vecs, e1_true_cart_vecs = [], [], [], [], []
        for pi in eval_pis:
            ctrl_v = project_props_to_decoder(gbo_ctrl_props[pi], src_idx, parse_genes_list, TARGET_LIB_DEPTH["parse"])
            ifng_v = project_props_to_decoder(gbo_ifng_props[pi], src_idx, parse_genes_list, TARGET_LIB_DEPTH["parse"])
            cart_v = project_props_to_decoder(gbo_cart_props[pi], src_idx, parse_genes_list, TARGET_LIB_DEPTH["parse"])
            base_v = np.maximum(0.0, ctrl_v + parse_mean_vec)
            e1_ctrl_vecs.append(ctrl_v)
            e1_base_vecs.append(base_v)
            e1_true_ifng_vecs.append(ifng_v)
            e1_true_cart_vecs.append(cart_v)
            e1_prompts.append(build_prompt(ifng_kg, parse_genes_list, ctrl_v, base_v))

        e1_texts = generate_batch(model, tokenizer, e1_prompts, temperature=0.7, max_new_tokens=gen_toks, batch_size=bs_run)

        syn30_genes_in_parse = [r["gene"].upper() for r in synapse_30 if r["gene"].upper() in parse_g2i]
        syn30_idxs = [parse_g2i[g] for g in syn30_genes_in_parse]

        e1_patient_metrics, pred_lfc_mat, ms_lfc_mat, true_ifng_lfc_mat, true_cart_lfc_mat = [], [], [], [], []
        for idx_local, pi in enumerate(eval_pis):
            pt = patients[pi]
            pred_expr, pred_lfc, up_g, down_g = reconstruct(e1_texts[idx_local], parse_genes_list, e1_ctrl_vecs[idx_local], e1_base_vecs[idx_local], parse_dec)
            ms_lfc = e1_base_vecs[idx_local] - e1_ctrl_vecs[idx_local]
            true_ifng_lfc = e1_true_ifng_vecs[idx_local] - e1_ctrl_vecs[idx_local]
            true_cart_lfc = e1_true_cart_vecs[idx_local] - e1_ctrl_vecs[idx_local]
            pred_lfc_mat.append(pred_lfc)
            ms_lfc_mat.append(ms_lfc)
            true_ifng_lfc_mat.append(true_ifng_lfc)
            true_cart_lfc_mat.append(true_cart_lfc)
            top100_idx = np.argsort(np.abs(true_ifng_lfc))[::-1][:100]
            e1_patient_metrics.append({
                "patient_id": pt,
                "n_up_tokens": len(up_g),
                "n_down_tokens": len(down_g),
                "pearson_delta_genomewide_cellgemma": round(safe_pearson(pred_lfc, true_ifng_lfc), 4),
                "pearson_delta_genomewide_meanshift": round(safe_pearson(ms_lfc, true_ifng_lfc), 4),
                "pearson_top100deg_cellgemma": round(safe_pearson(pred_lfc[top100_idx], true_ifng_lfc[top100_idx]), 4),
                "pearson_top100deg_meanshift": round(safe_pearson(ms_lfc[top100_idx], true_ifng_lfc[top100_idx]), 4),
                "pearson_synapse30_ifng_cellgemma": round(safe_pearson(pred_lfc[syn30_idxs], true_ifng_lfc[syn30_idxs]), 4),
                "pearson_synapse30_ifng_meanshift": round(safe_pearson(ms_lfc[syn30_idxs], true_ifng_lfc[syn30_idxs]), 4),
                "pearson_synapse30_cart806M_cellgemma": round(safe_pearson(pred_lfc[syn30_idxs], true_cart_lfc[syn30_idxs]), 4),
                "sign_acc_top100deg_cellgemma": round(float(np.mean(np.sign(pred_lfc[top100_idx]) == np.sign(true_ifng_lfc[top100_idx]))), 4),
                "sign_acc_top100deg_meanshift": round(float(np.mean(np.sign(ms_lfc[top100_idx]) == np.sign(true_ifng_lfc[top100_idx]))), 4),
                "sample_tokens": " ".join(e1_texts[idx_local].split()[:24]),
            })

        pred_lfc_arr = np.stack(pred_lfc_mat, axis=0)
        ms_lfc_arr = np.stack(ms_lfc_mat, axis=0)
        true_ifng_arr = np.stack(true_ifng_lfc_mat, axis=0)
        true_cart_arr = np.stack(true_cart_lfc_mat, axis=0)

        e1_locus_table = []
        for row in synapse_30:
            g = row["gene"].upper()
            if g not in parse_g2i:
                continue
            gi = parse_g2i[g]
            obs_ifng_mean = float(np.mean(true_ifng_arr[:, gi]))
            obs_cart_mean = float(np.mean(true_cart_arr[:, gi]))
            cg_pred_mean = float(np.mean(pred_lfc_arr[:, gi]))
            ms_pred_mean = float(np.mean(ms_lfc_arr[:, gi]))
            cis_gate = float(row["gse290547_cis_chromatin_gate"])
            gate_factor = cis_gate / (cis_gate + 0.35)
            cgr_hybrid = cg_pred_mean * gate_factor if cg_pred_mean > 0 else cg_pred_mean
            e1_locus_table.append({
                "gene": g,
                "gse290547_cis_chromatin_gate": cis_gate,
                "obs_ifng_lfc": round(obs_ifng_mean, 4),
                "obs_cart806M_lfc": round(obs_cart_mean, 4),
                "cellgemma_pred_lfc": round(cg_pred_mean, 4),
                "meanshift_pred_lfc": round(ms_pred_mean, 4),
                "cellgemma_plus_cisATAC_gate_lfc": round(cgr_hybrid, 4),
                "abs_err_cellgemma": round(abs(cg_pred_mean - obs_ifng_mean), 4),
                "abs_err_cgr_hybrid": round(abs(cgr_hybrid - obs_ifng_mean), 4),
            })

        e1_cg_gw = [x["pearson_delta_genomewide_cellgemma"] for x in e1_patient_metrics]
        e1_ms_gw = [x["pearson_delta_genomewide_meanshift"] for x in e1_patient_metrics]
        e1_cg_syn = [x["pearson_synapse30_ifng_cellgemma"] for x in e1_patient_metrics]
        e1_ms_syn = [x["pearson_synapse30_ifng_meanshift"] for x in e1_patient_metrics]
        _, w_p_gw = stats.wilcoxon(e1_cg_gw, e1_ms_gw)
        _, w_p_syn = stats.wilcoxon(e1_cg_syn, e1_ms_syn)
        obs_vals = np.array([r["obs_ifng_lfc"] for r in e1_locus_table])
        cg_vals = np.array([r["cellgemma_pred_lfc"] for r in e1_locus_table])
        hyb_vals = np.array([r["cellgemma_plus_cisATAC_gate_lfc"] for r in e1_locus_table])

        # 3) E4B across all 10 pretrained decoders on fixed Stage-1 token sequence
        all_decs = {}
        for dname in ["tahoe", "parse", "dong", "tisch", "k562", "rpe1", "vcc", "emeraldbay", "sciplex", "l1000"]:
            all_decs[dname] = load_decoder(dname)
        shared_genes = set(cg_genes)
        for dname, (_, dg, _) in all_decs.items():
            shared_genes &= set(dg)
        shared_genes_sorted = sorted(shared_genes)
        fixed_tokens = e1_texts[0]
        decoder_profiles, decoder_summary = {}, []
        for dname, (dec_mod, d_genes, d_mean) in all_decs.items():
            d_g2i = {g: i for i, g in enumerate(d_genes)}
            c_v = project_props_to_decoder(gbo_ctrl_props[eval_pis[0]], src_idx, d_genes, TARGET_LIB_DEPTH[dname])
            b_v = np.maximum(0.0, c_v + d_mean)
            _, lfc_out, up_d, down_d = reconstruct(fixed_tokens, d_genes, c_v, b_v, dec_mod)
            res_only = lfc_out - (b_v - c_v)
            shared_res = np.array([res_only[d_g2i[g]] for g in shared_genes_sorted], dtype=np.float32)
            shared_tot = np.array([lfc_out[d_g2i[g]] for g in shared_genes_sorted], dtype=np.float32)
            decoder_profiles[dname] = (shared_res, shared_tot)
            nz_res = shared_res[np.abs(shared_res) > 1e-5]
            decoder_summary.append({
                "decoder": dname,
                "target_library_depth": TARGET_LIB_DEPTH[dname],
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

        out = {
            "hardware": {
                "gpu_name": gpu_name,
                "precision_mode": precision_mode,
                "vram_total_gb": round(vram_gb, 2),
                "vram_peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0, 2),
                "stage_runtime_sec": round(time.time() - t0, 2),
                "model_id": MODEL_ID,
                "vocab_size": len(tokenizer),
            },
            "E1_gbo_ifng": {
                "n_patients_total_cohort": len(patients),
                "n_patients": len(eval_pis),
                "mean_pearson_genomewide_cellgemma": round(float(np.mean(e1_cg_gw)), 4),
                "sd_pearson_genomewide_cellgemma": round(float(np.std(e1_cg_gw)), 4),
                "mean_pearson_genomewide_meanshift": round(float(np.mean(e1_ms_gw)), 4),
                "wilcoxon_p_genomewide_vs_meanshift": float(w_p_gw),
                "n_patients_cellgemma_beats_meanshift_gw": int(sum(c > m for c, m in zip(e1_cg_gw, e1_ms_gw))),
                "mean_pearson_synapse30_cellgemma": round(float(np.mean(e1_cg_syn)), 4),
                "mean_pearson_synapse30_meanshift": round(float(np.mean(e1_ms_syn)), 4),
                "wilcoxon_p_synapse30_vs_meanshift": float(w_p_syn),
                "n_patients_cellgemma_beats_meanshift_syn30": int(sum(c > m for c, m in zip(e1_cg_syn, e1_ms_syn))),
                "locus30_pearson_cellgemma_vs_obs": round(safe_pearson(cg_vals, obs_vals), 4),
                "locus30_pearson_cgr_hybrid_vs_obs": round(safe_pearson(hyb_vals, obs_vals), 4),
                "locus30_mae_cellgemma": round(float(np.mean(np.abs(cg_vals - obs_vals))), 4),
                "locus30_mae_cgr_hybrid": round(float(np.mean(np.abs(hyb_vals - obs_vals))), 4),
                "per_patient": e1_patient_metrics,
                "per_locus_30": e1_locus_table,
            },
            "E4_architectural_diagnostics": {
                "n_shared_genes_across_10_decoders": len(shared_genes_sorted),
                "truncation_census_27_gbos": truncation_records,
                "cross_decoder_sensitivity": decoder_summary,
            },
        }
        Path("/content/res_stage1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[stage1 DONE] in {time.time() - t0:.1f}s!", flush=True)

    elif stage == "stage2":
        tahoe_dec, tahoe_genes, tahoe_mean_vec = load_decoder("tahoe")
        tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
        subset_drugs = DRUG_PANEL[:9]
        e2_jobs, e2_prompts = [], []
        for drug in subset_drugs:
            pert_str = f"Drug name: {drug['name']}\nDrug SMILES: {drug['smiles']}\nConcentration: {drug['conc']}"
            for pheno_label, pi, pt_id in chosen_pts:
                ctrl_v = project_props_to_decoder(gbo_ctrl_props[pi], src_idx, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
                base_v = np.maximum(0.0, ctrl_v + tahoe_mean_vec)
                e2_jobs.append((drug, pheno_label, pi, pt_id, ctrl_v, base_v))
                e2_prompts.append(build_prompt(pert_str, tahoe_genes, ctrl_v, base_v))

        e2_texts = generate_batch(model, tokenizer, e2_prompts, temperature=0.7, max_new_tokens=gen_toks, batch_size=bs_run)
        key_e2_genes = ["GPNMB", "CD276", "EGFR", "IL13RA2", "CALR", "B2M", "HLA-A", "HLA-B", "HLA-C", "CD274", "IDO1", "LGALS9"]
        drug_accum = {d["id"]: [] for d in subset_drugs}
        for (drug, pheno_label, pi, pt_id, ctrl_v, base_v), txt in zip(e2_jobs, e2_texts):
            pred_expr, pred_lfc, up_g, down_g = reconstruct(txt, tahoe_genes, ctrl_v, base_v, tahoe_dec)
            up_rank = {g: r + 1 for r, g in enumerate(up_g)}
            down_rank = {g: r + 1 for r, g in enumerate(down_g)}
            gene_vals = {}
            for kg_sym in key_e2_genes:
                gi = tahoe_g2i.get(kg_sym)
                lfc_val = float(pred_lfc[gi]) if gi is not None else 0.0
                tok_score = (1.0 / math.log2(up_rank[kg_sym] + 1.0)) if kg_sym in up_rank else ((-1.0 / math.log2(down_rank[kg_sym] + 1.0)) if kg_sym in down_rank else 0.0)
                gene_vals[kg_sym] = {"lfc": lfc_val, "tok_score": tok_score, "pred_expr": float(pred_expr[gi]) if gi is not None else 0.0, "ctrl_expr": float(ctrl_v[gi]) if gi is not None else 0.0}
            drug_accum[drug["id"]].append({
                "phenotype": pheno_label, "patient_id": pt_id, "n_up": len(up_g), "n_down": len(down_g),
                "genes": gene_vals, "top_up_preview": up_g[:12], "top_down_preview": down_g[:12],
            })
        out = {
            "stage_runtime_sec": round(time.time() - t0, 2),
            "chosen_patient_gbos": [{"phenotype": a, "patient_id": c} for a, _, c in chosen_pts],
            "drug_accum": drug_accum,
        }
        Path("/content/res_stage2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[stage2 DONE] in {time.time() - t0:.1f}s!", flush=True)

    elif stage == "stage3":
        tahoe_dec, tahoe_genes, tahoe_mean_vec = load_decoder("tahoe")
        tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
        subset_drugs = DRUG_PANEL[9:]
        e2_jobs, e2_prompts = [], []
        for drug in subset_drugs:
            pert_str = f"Drug name: {drug['name']}\nDrug SMILES: {drug['smiles']}\nConcentration: {drug['conc']}"
            for pheno_label, pi, pt_id in chosen_pts:
                ctrl_v = project_props_to_decoder(gbo_ctrl_props[pi], src_idx, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
                base_v = np.maximum(0.0, ctrl_v + tahoe_mean_vec)
                e2_jobs.append((drug, pheno_label, pi, pt_id, ctrl_v, base_v))
                e2_prompts.append(build_prompt(pert_str, tahoe_genes, ctrl_v, base_v))

        e2_texts = generate_batch(model, tokenizer, e2_prompts, temperature=0.7, max_new_tokens=gen_toks, batch_size=bs_run)
        key_e2_genes = ["GPNMB", "CD276", "EGFR", "IL13RA2", "CALR", "B2M", "HLA-A", "HLA-B", "HLA-C", "CD274", "IDO1", "LGALS9"]
        drug_accum = {d["id"]: [] for d in subset_drugs}
        for (drug, pheno_label, pi, pt_id, ctrl_v, base_v), txt in zip(e2_jobs, e2_texts):
            pred_expr, pred_lfc, up_g, down_g = reconstruct(txt, tahoe_genes, ctrl_v, base_v, tahoe_dec)
            up_rank = {g: r + 1 for r, g in enumerate(up_g)}
            down_rank = {g: r + 1 for r, g in enumerate(down_g)}
            gene_vals = {}
            for kg_sym in key_e2_genes:
                gi = tahoe_g2i.get(kg_sym)
                lfc_val = float(pred_lfc[gi]) if gi is not None else 0.0
                tok_score = (1.0 / math.log2(up_rank[kg_sym] + 1.0)) if kg_sym in up_rank else ((-1.0 / math.log2(down_rank[kg_sym] + 1.0)) if kg_sym in down_rank else 0.0)
                gene_vals[kg_sym] = {"lfc": lfc_val, "tok_score": tok_score, "pred_expr": float(pred_expr[gi]) if gi is not None else 0.0, "ctrl_expr": float(ctrl_v[gi]) if gi is not None else 0.0}
            drug_accum[drug["id"]].append({
                "phenotype": pheno_label, "patient_id": pt_id, "n_up": len(up_g), "n_down": len(down_g),
                "genes": gene_vals, "top_up_preview": up_g[:12], "top_down_preview": down_g[:12],
            })

        # E3: Isogenic SF8628 H3K27M vs H3-WT PRC2-KO & Single-KD Sign-Flip Audit (GSE293771)
        rpe1_dec, rpe1_genes, rpe1_mean_vec = load_decoder("rpe1")
        rpe1_g2i = {g: i for i, g in enumerate(rpe1_genes)}
        k27m_ctrl = project_props_to_decoder(k27m_props[0], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27m_ko_obs = project_props_to_decoder(k27m_props[1], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27wt_ctrl = project_props_to_decoder(k27m_props[2], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27wt_ko_obs = project_props_to_decoder(k27m_props[3], src_idx, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
        k27m_base = np.maximum(0.0, k27m_ctrl + rpe1_mean_vec)
        k27wt_base = np.maximum(0.0, k27wt_ctrl + rpe1_mean_vec)

        prc2_pert_text = f"Gene knockdown: {kg['EZH2'].strip()}\nGene knockdown: {kg['SUZ12'].strip()}"
        e3_prompts, e3_meta = [], []
        for geno_label, c_vec, b_vec in [("H3K27M", k27m_ctrl, k27m_base), ("H3K27WT", k27wt_ctrl, k27wt_base)]:
            for rep in range(2):
                e3_prompts.append(build_prompt(prc2_pert_text, rpe1_genes, c_vec, b_vec))
                e3_meta.append(("PRC2_KO_EZH2_SUZ12", geno_label, rep))
            for kd_g in ["EPHA2", "BMPR1B", "MMP2", "DNMT1"]:
                e3_prompts.append(build_prompt(f"Gene knockdown: {kg[kd_g].strip()}", rpe1_genes, c_vec, b_vec))
                e3_meta.append((f"KD_{kd_g}", geno_label, 0))

        e3_texts = generate_batch(model, tokenizer, e3_prompts, temperature=0.7, max_new_tokens=gen_toks, batch_size=bs_run)
        k27m_pred_lfcs, k27wt_pred_lfcs, kd_geno_comparison = [], [], {}
        for (task_name, geno_label, rep), txt in zip(e3_meta, e3_texts):
            c_vec = k27m_ctrl if geno_label == "H3K27M" else k27wt_ctrl
            b_vec = k27m_base if geno_label == "H3K27M" else k27wt_base
            _, lfc_vec, _, _ = reconstruct(txt, rpe1_genes, c_vec, b_vec, rpe1_dec)
            if task_name == "PRC2_KO_EZH2_SUZ12":
                (k27m_pred_lfcs if geno_label == "H3K27M" else k27wt_pred_lfcs).append(lfc_vec)
            else:
                kd_geno_comparison.setdefault(task_name, {})[geno_label] = lfc_vec

        pred_delta_k27m = np.mean(np.stack(k27m_pred_lfcs, axis=0), axis=0)
        pred_delta_k27wt = np.mean(np.stack(k27wt_pred_lfcs, axis=0), axis=0)
        obs_delta_k27m = k27m_ko_obs - k27m_ctrl
        obs_delta_k27wt = k27wt_ko_obs - k27wt_ctrl

        active_mask = (np.abs(obs_delta_k27m) > 0.25) & (np.abs(obs_delta_k27wt) > 0.25)
        sign_flip_mask = active_mask & (np.sign(obs_delta_k27m) != np.sign(obs_delta_k27wt))
        n_active = int(np.sum(active_mask))
        n_obs_signflip = int(np.sum(sign_flip_mask))
        pred_flips_on_obs_flips = (
            (np.sign(pred_delta_k27m[sign_flip_mask]) != np.sign(pred_delta_k27wt[sign_flip_mask]))
            & (np.abs(pred_delta_k27m[sign_flip_mask]) > 1e-4) & (np.abs(pred_delta_k27wt[sign_flip_mask]) > 1e-4)
        )
        correct_both_signs = (
            (np.sign(pred_delta_k27m[sign_flip_mask]) == np.sign(obs_delta_k27m[sign_flip_mask]))
            & (np.sign(pred_delta_k27wt[sign_flip_mask]) == np.sign(obs_delta_k27wt[sign_flip_mask]))
        )
        cos_pred = float(np.dot(pred_delta_k27m, pred_delta_k27wt) / max(np.linalg.norm(pred_delta_k27m) * np.linalg.norm(pred_delta_k27wt), 1e-8))
        cos_obs = float(np.dot(obs_delta_k27m, obs_delta_k27wt) / max(np.linalg.norm(obs_delta_k27m) * np.linalg.norm(obs_delta_k27wt), 1e-8))

        single_kd_collinearity = []
        for kname, dmap in kd_geno_comparison.items():
            v_m, v_w = dmap["H3K27M"], dmap["H3K27WT"]
            cos_val = float(np.dot(v_m, v_w) / max(np.linalg.norm(v_m) * np.linalg.norm(v_w), 1e-8))
            gpnmb_i = rpe1_g2i.get("GPNMB")
            single_kd_collinearity.append({
                "perturbation": kname,
                "cosine_pred_K27M_vs_K27WT": round(cos_val, 4),
                "pearson_pred_K27M_vs_K27WT": round(safe_pearson(v_m, v_w), 4),
                "pred_gpnmb_lfc_K27M": round(float(v_m[gpnmb_i]) if gpnmb_i is not None else 0.0, 4),
                "pred_gpnmb_lfc_K27WT": round(float(v_w[gpnmb_i]) if gpnmb_i is not None else 0.0, 4),
            })

        out = {
            "stage_runtime_sec": round(time.time() - t0, 2),
            "drug_accum": drug_accum,
            "E3_isogenic_k27m_prc2ko": {
                "n_active_prc2_genes_gt_025": n_active,
                "n_obs_k27m_vs_wt_sign_flips": n_obs_signflip,
                "frac_obs_sign_flip": round(float(n_obs_signflip / max(n_active, 1)), 4),
                "obs_cosine_K27M_vs_K27WT": round(cos_obs, 4),
                "cellgemma_pred_cosine_K27M_vs_K27WT": round(cos_pred, 4),
                "pearson_interaction_diff_pred_vs_obs": round(safe_pearson(pred_delta_k27m - pred_delta_k27wt, obs_delta_k27m - obs_delta_k27wt), 4),
                "frac_signflip_genes_where_cellgemma_flips_sign": round(float(np.mean(pred_flips_on_obs_flips)) if n_obs_signflip > 0 else 0.0, 4),
                "frac_signflip_genes_both_signs_correct": round(float(np.mean(correct_both_signs)) if n_obs_signflip > 0 else 0.0, 4),
                "pearson_k27m_prc2ko_genomewide": round(safe_pearson(pred_delta_k27m, obs_delta_k27m), 4),
                "pearson_k27wt_prc2ko_genomewide": round(safe_pearson(pred_delta_k27wt, obs_delta_k27wt), 4),
                "single_kd_genotype_invariance": single_kd_collinearity,
            },
        }
        Path("/content/res_stage3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[stage3 DONE] in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stage1"
    if mode == "merge":
        res_d = Path(sys.argv[2]) if len(sys.argv) > 2 else (Path(__file__).resolve().parents[1] / "results")
        run_local_merge(res_d)
    else:
        run_remote_stage(mode)
