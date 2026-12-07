#!/usr/bin/env python3
"""
Step 12 (v5 Audit #5 Closure — Native bfloat16 Sensitivity Analysis on NCT03107780):
Directly tests Regime 2 (Admixture-Purified, -113 host-brain genes) CellGemma logits
inside the CellGemma-GlioState Bilinear Hybrid v4 operator under strict Leave-One-Patient-Out
CV (0% leakage) on all n=8 clinical surgical GBM biopsies (NCT03107780, oral Navtemadlin):
  - M1_Raw_Logit_LOPO:               [MS, ml_raw]
  - M2_GlioState_cisATAC_Only_LOPO:  [ctrl_expr, pr_open, di_diff]
  - M3b_MS_plus_cisATAC_NoCG_LOPO:   [MS, ctrl_expr, pr_open, di_diff]
  - M3c_Purified_Logit_LOPO:         [MS, ml_pur, sp_pur]
  - M4b_Purified_Bilinear_Hybrid:    [MS, ctrl_expr, ml_pur, sp_pur, pr_open, di_diff,
                                      ml_pur*pr_open, sp_pur*pr_open, ml_pur*di_diff]
  - M4c_Purified_Bilinear_NoCtrl:    [MS, ml_pur, sp_pur, pr_open, di_diff,
                                      ml_pur*pr_open, sp_pur*pr_open, ml_pur*di_diff]
"""
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
import time
from pathlib import Path

MODEL_ID = "google/cellgemma-e4b"
TARGET_LIB_DEPTH_TAHOE = 1543.0
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)
TP53_P4_PANEL = [
    "CDKN1A", "MDM2", "GDF15", "BBC3", "BAX", "DDB2", "FDXR", "RPS27L",
    "BTG2", "PHLDA3", "SOX10", "GFAP", "RRM2", "BIRC5", "AURKB", "TOP2A", "MKI67", "CDK1",
]


def run_v5(data_dir: Path = Path("/content"), out_dir: Path = Path("/content")) -> None:
    t0 = time.time()
    try:
        import transformers
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
        need_install = ("gemma4_text" not in CONFIG_MAPPING and not hasattr(transformers, "Gemma4ForCausalLM"))
    except Exception:
        need_install = True
    if need_install:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "safetensors", "huggingface_hub", "scipy", "scikit-learn"],
            check=True,
        )

    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[v5] GPU={gpu_name} ({vram_gb:.2f} GB)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if vram_gb < 20.0:
        os.makedirs("/tmp/cg_offload", exist_ok=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map="auto",
            max_memory={0: "12GiB", "cpu": "36GiB"},
            offload_folder="/tmp/cg_offload",
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).eval()
        bs_logit = 1
        prec_mode = "bfloat16_native_zero_quantization_cpu_offload"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, device_map="auto", dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).eval()
        bs_logit = 2
        prec_mode = "bfloat16_native_zero_quantization"

    with open(hf_hub_download(MODEL_ID, "decoders/tahoe/mean_delta_global.json"), encoding="utf-8") as f:
        md_raw = json.load(f)
    tahoe_genes = [k.upper() for k in md_raw.keys()]
    tahoe_mean = np.array([float(v) for v in md_raw.values()], dtype=np.float32)
    tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}

    v4_npz = np.load(data_dir / "v4_admixture_and_hybrid_matrices.npz")
    v4_meta = json.loads((data_dir / "v4_admixture_and_hybrid_meta.json").read_text(encoding="utf-8"))
    v3_npz = np.load(data_dir / "v3_clinical_drug_matrices.npz")
    v3_meta = json.loads((data_dir / "v3_clinical_drug_meta.json").read_text(encoding="utf-8"))

    cg_genes = v4_meta["cg_genes"]
    src_g2i = {g: i for i, g in enumerate(cg_genes)}
    admix_exclude = set(v4_meta["admixture_exclusion_genes"])
    tp53_idxs = [tahoe_g2i[g] for g in TP53_P4_PANEL if g in tahoe_g2i]

    def project_props(props_row: np.ndarray) -> np.ndarray:
        vec = np.zeros(len(tahoe_genes), dtype=np.float32)
        for i, g in enumerate(tahoe_genes):
            si = src_g2i.get(g)
            if si is not None:
                vec[i] = props_row[si]
        s = float(vec.sum())
        if s > 0:
            vec = vec / s * TARGET_LIB_DEPTH_TAHOE
        return np.log1p(vec)

    def top_genes(v: np.ndarray, k: int = 1000, exclude_set: set = None) -> str:
        nz = np.where(v > 0)[0]
        order = nz[np.argsort(v[nz])[::-1]]
        out_g = []
        for idx in order:
            g = tahoe_genes[idx]
            if exclude_set and g in exclude_set:
                continue
            out_g.append(g)
            if len(out_g) >= k:
                break
        return " ".join(out_g)

    nav_info = v3_meta["pubchem_verified_drugs"]["Navtemadlin"]
    nav_pert = f"Drug name: Navtemadlin\nDrug SMILES: {nav_info['smiles']}\nConcentration: {nav_info['conc']}"

    def build_prompt(ctrl_expr: np.ndarray, baseline: np.ndarray, exclude_set: set = None) -> str:
        return (
            f"{PREAMBLE}\n\n{nav_pert}\n\n"
            f"Source: {top_genes(ctrl_expr, k=1000, exclude_set=exclude_set)}\n\n"
            f"Mean Global prediction: {top_genes(baseline, k=1000, exclude_set=exclude_set)}\n"
            "Target: "
        )

    valid_g_idxs, tok_ids = [], []
    for gi, g in enumerate(tahoe_genes):
        ids = tokenizer.encode(g, add_special_tokens=False)
        if len(ids) == 1:
            valid_g_idxs.append(gi)
            tok_ids.append(ids[0])
    valid_g_idxs = np.array(valid_g_idxs, dtype=np.int64)
    first_dev = next(model.parameters()).device
    tok_ids_cpu = torch.tensor(tok_ids, dtype=torch.long)

    def extract_lp(prompts: list, batch_size: int = 1):
        n_p, n_g = len(prompts), len(tahoe_genes)
        lpp = np.full((n_p, n_g), -30.0, dtype=np.float32)
        lpm = np.full((n_p, n_g), -30.0, dtype=np.float32)
        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        base_fmt = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
        for start in range(0, n_p, batch_size):
            for sign, mat in (("+", lpp), ("-", lpm)):
                chunk = [s + sign for s in base_fmt[start : start + batch_size]]
                enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(first_dev)
                with torch.no_grad():
                    out = model(**enc, use_cache=False, logits_to_keep=1)
                    logits_f = out.logits[:, -1, :].float().cpu()
                    lp = F.log_softmax(logits_f, dim=-1)[:, tok_ids_cpu].numpy()
                del enc, out, logits_f
                torch.cuda.empty_cache()
                for li in range(lp.shape[0]):
                    mat[start + li, valid_g_idxs] = lp[li]
            print(f"    [v5-logit] {min(start+batch_size, n_p)}/{n_p}", flush=True)
        tokenizer.padding_side = orig_pad
        return lpp, lpm

    nct_patients = v3_meta["nct03107780_patients"]
    raw_prompts, pur_prompts = [], []
    ctrl_list, true_list, ms_list = [], [], []
    for pi in range(len(nct_patients)):
        cv = project_props(v3_npz["nct_pre_props"][pi])
        tv = project_props(v3_npz["nct_ont_props"][pi])
        bv = np.maximum(0.0, cv + tahoe_mean)
        ctrl_list.append(cv)
        true_list.append(tv - cv)
        ms_list.append(bv - cv)
        raw_prompts.append(build_prompt(cv, bv, exclude_set=None))
        pur_prompts.append(build_prompt(cv, bv, exclude_set=admix_exclude))

    t_lg = time.time()
    raw_lpp, raw_lpm = extract_lp(raw_prompts, batch_size=bs_logit)
    pur_lpp, pur_lpm = extract_lp(pur_prompts, batch_size=bs_logit)
    logit_sec = round(time.time() - t_lg, 2)
    print(f"[v5] Extracted Raw + Purified logits for 8 NCT03107780 patients in {logit_sec}s", flush=True)

    def mass_logit(lpp, lpm, tau=0.50):
        return (lpp - lpm) * np.exp(tau * np.maximum(lpp, lpm))

    def signed_prob(lpp, lpm, tau=0.50):
        return np.exp(tau * lpp) - np.exp(tau * lpm)

    def safe_pearson(a, b):
        if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return float(stats.pearsonr(a, b)[0])

    def deg_auc(pred_v, true_v, k=100):
        order = np.argsort(true_v)
        y_true = np.concatenate([np.zeros(k, dtype=np.int32), np.ones(k, dtype=np.int32)])
        y_score = np.concatenate([pred_v[order[:k]], pred_v[order[-k:]]])
        return 0.5 if np.std(y_score) < 1e-12 else float(roc_auc_score(y_true, y_score))

    def ridge_lopo(feature_mats, true_mat, l2_reg, feature_names):
        n_pts, n_g = true_mat.shape
        k_feat = len(feature_mats)
        gws, aucs, panels, weights = [], [], [], []
        per_pt = []
        for hi in range(n_pts):
            tr = [j for j in range(n_pts) if j != hi]
            X_tr_cols, X_te_cols = [], []
            for fm in feature_mats:
                tr_v = fm[tr].ravel().astype(np.float64)
                mu, sd = float(np.mean(tr_v)), float(np.std(tr_v))
                sd = sd if sd > 1e-8 else 1.0
                X_tr_cols.append((tr_v - mu) / sd)
                X_te_cols.append((fm[hi].astype(np.float64) - mu) / sd)
            X_tr = np.column_stack(X_tr_cols + [np.ones_like(X_tr_cols[0])])
            X_te = np.column_stack(X_te_cols + [np.ones(n_g, dtype=np.float64)])
            y_tr = true_mat[tr].ravel().astype(np.float64)
            reg = np.eye(k_feat + 1, dtype=np.float64) * l2_reg
            reg[-1, -1] = 0.0
            w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
            weights.append(w[:-1])
            y_hat = (X_te @ w).astype(np.float32)
            rgw, rauc, rpan = safe_pearson(y_hat, true_mat[hi]), deg_auc(y_hat, true_mat[hi]), safe_pearson(y_hat[tp53_idxs], true_mat[hi][tp53_idxs])
            gws.append(rgw)
            aucs.append(rauc)
            panels.append(rpan)
            per_pt.append({"pearson_gw": round(rgw, 4), "roc_auc_deg100": round(rauc, 4), "pearson_panel": round(rpan, 4)})
        w_m = np.mean(np.stack(weights, axis=0), axis=0)
        return {
            "pearson_gw_mean": round(float(np.mean(gws)), 4),
            "pearson_gw_sd": round(float(np.std(gws)), 4),
            "roc_auc_deg100_mean": round(float(np.mean(aucs)), 4),
            "pearson_panel_mean": round(float(np.mean(panels)), 4),
            "mean_std_weights": {n: round(float(v), 5) for n, v in zip(feature_names, w_m)},
            "per_patient": per_pt,
            "_gws": gws,
            "_panels": panels,
        }

    # Map cis-ATAC priors to tahoe_genes
    pr_open = np.zeros(len(tahoe_genes), dtype=np.float32)
    di_diff = np.zeros(len(tahoe_genes), dtype=np.float32)
    for i, g in enumerate(tahoe_genes):
        si = src_g2i.get(g)
        if si is not None:
            pr_open[i] = v4_npz["cis_atac_pr_open"][si]
            di_diff[i] = v4_npz["cis_atac_di_ac_minus_opc"][si]

    n_nct = len(nct_patients)
    true_mat = np.stack(true_list, axis=0)
    ms_mat = np.stack(ms_list, axis=0)
    ctrl_mat = np.stack(ctrl_list, axis=0)
    ml_raw = np.stack([mass_logit(raw_lpp[i], raw_lpm[i], 0.50) for i in range(n_nct)], axis=0)
    ml_pur = np.stack([mass_logit(pur_lpp[i], pur_lpm[i], 0.50) for i in range(n_nct)], axis=0)
    sp_pur = np.stack([signed_prob(pur_lpp[i], pur_lpm[i], 0.50) for i in range(n_nct)], axis=0)
    open_mat = np.broadcast_to(pr_open[None, :], (n_nct, len(tahoe_genes))).copy()
    diff_mat = np.broadcast_to(di_diff[None, :], (n_nct, len(tahoe_genes))).copy()

    models = {
        "M1_Raw_Logit_LOPO": ridge_lopo([ms_mat, ml_raw], true_mat, 10.0, ["meanshift", "mass_logit_raw"]),
        "M3b_MS_plus_cisATAC_NoCellGemma_LOPO": ridge_lopo([ms_mat, ctrl_mat, open_mat, diff_mat], true_mat, 10.0, ["meanshift", "ctrl_expr", "pr_open", "di_ac_minus_opc"]),
        "M3c_AdmixturePurified_Logit_LOPO": ridge_lopo([ms_mat, ml_pur, sp_pur], true_mat, 10.0, ["meanshift", "mass_logit_pur", "signed_prob_pur"]),
        "M4b_Purified_Bilinear_Hybrid_v4_LOPO": ridge_lopo(
            [ms_mat, ctrl_mat, ml_pur, sp_pur, open_mat, diff_mat, ml_pur * open_mat, sp_pur * open_mat, ml_pur * diff_mat],
            true_mat, 25.0,
            ["meanshift", "ctrl_expr", "mass_logit_pur", "signed_prob_pur", "pr_open", "di_ac_minus_opc", "ml_pur_x_open", "sp_pur_x_open", "ml_pur_x_diff"],
        ),
        "M4c_Purified_Bilinear_NoCtrl_LOPO": ridge_lopo(
            [ms_mat, ml_pur, sp_pur, open_mat, diff_mat, ml_pur * open_mat, sp_pur * open_mat, ml_pur * diff_mat],
            true_mat, 25.0,
            ["meanshift", "mass_logit_pur", "signed_prob_pur", "pr_open", "di_ac_minus_opc", "ml_pur_x_open", "sp_pur_x_open", "ml_pur_x_diff"],
        ),
    }

    _, p_m4b_vs_m1_gw = stats.wilcoxon(models["M4b_Purified_Bilinear_Hybrid_v4_LOPO"]["_gws"], models["M1_Raw_Logit_LOPO"]["_gws"])
    _, p_m4b_vs_m3b_gw = stats.wilcoxon(models["M4b_Purified_Bilinear_Hybrid_v4_LOPO"]["_gws"], models["M3b_MS_plus_cisATAC_NoCellGemma_LOPO"]["_gws"])
    _, p_m4b_vs_m3b_panel = stats.wilcoxon(models["M4b_Purified_Bilinear_Hybrid_v4_LOPO"]["_panels"], models["M3b_MS_plus_cisATAC_NoCellGemma_LOPO"]["_panels"])
    _, p_m4c_vs_m1_gw = stats.wilcoxon(models["M4c_Purified_Bilinear_NoCtrl_LOPO"]["_gws"], models["M1_Raw_Logit_LOPO"]["_gws"])
    _, p_m3c_vs_m1_gw = stats.wilcoxon(models["M3c_AdmixturePurified_Logit_LOPO"]["_gws"], models["M1_Raw_Logit_LOPO"]["_gws"])

    sp_raw_panels = [safe_pearson(signed_prob(raw_lpp[i], raw_lpm[i], 0.50)[tp53_idxs], true_mat[i][tp53_idxs]) for i in range(n_nct)]
    sp_pur_panels = [safe_pearson(sp_pur[i][tp53_idxs], true_mat[i][tp53_idxs]) for i in range(n_nct)]
    parity_check = {
        "regime1_raw_sp_panel_mean": round(float(np.mean(sp_raw_panels)), 4),
        "regime2_purified_sp_panel_mean": round(float(np.mean(sp_pur_panels)), 4),
        "v4_l4_reference_regime1": -0.1891,
        "v4_l4_reference_regime2": 0.1227,
    }
    print("  Parity check vs v4 L4:", parity_check, flush=True)

    out = {
        "benchmark_version": "v5_nct03107780_purified_regime2_bilinear_sensitivity",
        "hardware": {
            "gpu_name": gpu_name,
            "precision_mode": prec_mode,
            "vram_total_gb": round(vram_gb, 2),
            "vram_peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
            "logit_runtime_sec": logit_sec,
            "total_runtime_sec": round(time.time() - t0, 2),
            "model_id": MODEL_ID,
        },
        "parity_check_vs_v4_l4": parity_check,
        "n_patients": n_nct,
        "models": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in models.items()},
        "comparisons": {
            "wilcoxon_p_m4b_vs_m1_gw": float(p_m4b_vs_m1_gw),
            "wilcoxon_p_m4b_vs_m3b_no_cellgemma_gw": float(p_m4b_vs_m3b_gw),
            "wilcoxon_p_m4b_vs_m3b_no_cellgemma_panel": float(p_m4b_vs_m3b_panel),
            "wilcoxon_p_m4c_noctrl_vs_m1_gw": float(p_m4c_vs_m1_gw),
            "wilcoxon_p_m3c_purified_vs_m1_raw_gw": float(p_m3c_vs_m1_gw),
            "n_wins_m4b_vs_m3b_gw": int(sum(a > b for a, b in zip(models["M4b_Purified_Bilinear_Hybrid_v4_LOPO"]["_gws"], models["M3b_MS_plus_cisATAC_NoCellGemma_LOPO"]["_gws"]))),
            "n_wins_m4c_vs_m1_gw": int(sum(a > b for a, b in zip(models["M4c_Purified_Bilinear_NoCtrl_LOPO"]["_gws"], models["M1_Raw_Logit_LOPO"]["_gws"]))),
        },
    }
    out_path = out_dir / "cellgemma_v5_nct03107780_purified_hybrid_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[v5 DONE] in {time.time()-t0:.1f}s -> {out_path}", flush=True)
    for k, v in out["models"].items():
        print(f"  {k}: GW={v['pearson_gw_mean']:.4f}  AUC={v['roc_auc_deg100_mean']:.4f}  Panel={v['pearson_panel_mean']:+.4f}", flush=True)
    print("  Comparisons:", out["comparisons"], flush=True)


if __name__ == "__main__":
    run_v5(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content"), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/content"))
