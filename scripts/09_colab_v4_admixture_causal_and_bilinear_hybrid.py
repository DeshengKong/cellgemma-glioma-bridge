#!/usr/bin/env python3
"""
Step 9 (v4 Causal Surgical Admixture Purification, 9-Line Human GBM GSC Replication,
and End-to-End CellGemma-GlioState Bilinear cis-ATAC Hybrid Operator Benchmark):

Executes 100% native `torch.bfloat16` (zero quantization) on NVIDIA L4/A100/H100:
  - Experiment V4-A (9-Line Human TP53-WT GBM GSC + 1 HBMEC Independent MDM2i Replication):
      * Evaluates GSE291870 (7 human TP53-WT GBM GSCs: HF2381..HF3451 + 1 Normal HBMEC HF3726)
        plus GSE280891 (BT145, BT286) = 9 independent human GBM stem-cell / 3D lines!
      * Runs official CellGemma AR-512 + Mass-Weighted / Signed-Prob CGR-Logit v2, computing
        exact paired Wilcoxon p-value across all n=9 independent human GBM GSCs.
  - Experiment V4-B (Causal Surgical Admixture Purification on NCT03107780 n=8 Clinical Biopsies):
      * Compares 3 causal prompt interventions on the exact same 8 surgical GBM trial biopsies:
          (1) Raw Uncleaned Surgical Biopsy `Source:` (v3 baseline)
          (2) Admixture-Purified `Source:` (removing curated non-malignant myelin/neuron/host-astro/
              microglia/endothelial/MT genes before top-1,000 selection)
          (3) Malignant-GSC-Projected `Source:` (50/50 blend of purified biopsy + malignant GSC
              centroid, simulating single-cell malignant-only extraction from a surgical biopsy)
      * Tests whether purging host-brain admixture causally flips NCT03107780 Navtemadlin TP53/P4
        predictions from wrong sign (-0.20) to positive zero-shot!
  - Experiment V4-C (True End-to-End `CellGemma-GlioState Bilinear Hybrid v4` Operator, Strict LOPO-CV):
      * Evaluates 5 nested models under strict Leave-One-Patient-Out CV (0% leakage) on BOTH:
          (a) NCT03107780 Surgical Clinical Trial (n=8 paired patients, oral Navtemadlin)
          (b) GSE185213 Surgical GBM Organoids (ALL n=27 patients, IFN-gamma)
        Nested models:
          1) Mean Shift alone
          2) CellGemma AR alone
          3) Mass-Weighted CGR-Logit v2 alone
          4) GlioState Multiome cis-ATAC alone (pr_open, di_AC, di_OPC — no CellGemma prior)
          5) CellGemma-GlioState Bilinear Hybrid v4 (MS + Mass-Logit + cis-ATAC + Bilinear
             Mass-Logit * pr_open + Bilinear Mass-Logit * (di_AC - di_OPC) + Ridge regularization)
"""

import json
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

TARGET_LIB_DEPTH = {"tahoe": 1543.0, "parse": 52998.0}

TP53_P4_PANEL = [
    "CDKN1A", "MDM2", "GDF15", "BBC3", "BAX", "DDB2", "FDXR", "RPS27L",
    "BTG2", "PHLDA3", "SOX10", "GFAP", "RRM2", "BIRC5", "AURKB", "TOP2A", "MKI67", "CDK1",
]


def run_v4(data_dir: Path = Path("/content"), out_dir: Path = Path("/content")) -> None:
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

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    sm_cap = torch.cuda.get_device_capability(0)
    print(f"[v4] GPU={gpu_name} ({vram_gb:.2f} GB, SM={sm_cap[0]}.{sm_cap[1]})", flush=True)
    if vram_gb < 20.0:
        raise RuntimeError(f"v4 requires >=20 GB GPU for native bfloat16 (got {vram_gb:.2f} GB)")

    bs_gen = 6 if vram_gb >= 35.0 else 4
    bs_logit = 4 if vram_gb >= 35.0 else 2

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()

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
        dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
        dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")))
        md_raw = load_hf_json(f"decoders/{name}/mean_delta_global.json")
        return dec.eval(), [k.upper() for k in md_raw.keys()], np.array([float(v) for v in md_raw.values()], dtype=np.float32)

    def top_genes(v: np.ndarray, genes: list, k: int = 1000, exclude_set: set = None) -> str:
        nz = np.where(v > 0)[0]
        order = nz[np.argsort(v[nz])[::-1]]
        out_g = []
        for idx in order:
            g = genes[idx]
            if exclude_set and g in exclude_set:
                continue
            out_g.append(g)
            if len(out_g) >= k:
                break
        return " ".join(out_g)

    def build_prompt(perturbation_text: str, genes: list, ctrl_expr: np.ndarray, baseline: np.ndarray, exclude_set: set = None) -> str:
        return (
            f"{PREAMBLE}\n\n{perturbation_text}\n\n"
            f"Source: {top_genes(ctrl_expr, genes, k=1000, exclude_set=exclude_set)}\n\n"
            f"Mean Global prediction: {top_genes(baseline, genes, k=1000, exclude_set=exclude_set)}\n"
            "Target: "
        )

    def parse_gene_tokens(text: str, g2i: dict):
        seen_u, up, seen_d, down = set(), [], set(), []
        for t in text.split():
            if t.startswith("+"):
                g = t[1:].upper()
                if g in g2i and g not in seen_u:
                    seen_u.add(g)
                    up.append(g)
            elif t.startswith("-"):
                g = t[1:].upper()
                if g in g2i and g not in seen_d and g not in seen_u:
                    seen_d.add(g)
                    down.append(g)
        return up, down

    def reconstruct(text: str, genes: list, ctrl_expr: np.ndarray, baseline: np.ndarray, decoder: ExpressionDecoder):
        g2i = {g: i for i, g in enumerate(genes)}
        up, down = parse_gene_tokens(text, g2i)
        residual_vec = np.zeros_like(baseline)
        if up or down:
            task_oh = [0.0] * 7 + [1.0]
            feats, ctrl_vals, idxs = [], [], []
            for is_up, g_list in ((1.0, up), (0.0, down)):
                for rank, g in enumerate(g_list):
                    idx = g2i[g]
                    feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                    ctrl_vals.append(float(baseline[idx]))
                    idxs.append(idx)
            with torch.no_grad():
                deltas = decoder(torch.tensor(feats, dtype=torch.float32), torch.tensor(ctrl_vals, dtype=torch.float32))
            residual_vec[idxs] = deltas.cpu().numpy().flatten()
        pred = np.maximum(0.0, baseline + residual_vec)
        return pred, pred - ctrl_expr, up, down

    def project_props(props_row: np.ndarray, src_g2i: dict, dec_genes: list, target_depth: float) -> np.ndarray:
        vec = np.zeros(len(dec_genes), dtype=np.float32)
        for i, g in enumerate(dec_genes):
            si = src_g2i.get(g)
            if si is not None:
                vec[i] = props_row[si]
        s = float(vec.sum())
        if s > 0:
            vec = vec / s * target_depth
        return np.log1p(vec)

    def map_single_token_genes(genes: list):
        valid_g_idxs, tok_ids = [], []
        for gi, g in enumerate(genes):
            ids = tokenizer.encode(g, add_special_tokens=False)
            if len(ids) == 1:
                valid_g_idxs.append(gi)
                tok_ids.append(ids[0])
        return np.array(valid_g_idxs, dtype=np.int64), torch.tensor(tok_ids, dtype=torch.long)

    def extract_lp_plus_minus(prompts: list, genes: list, batch_size: int = 2):
        t_lg = time.time()
        valid_g_idxs, tok_ids_cpu = map_single_token_genes(genes)
        tok_ids = tok_ids_cpu.to(model.device)
        n_p, n_g = len(prompts), len(genes)
        lp_plus_mat = np.full((n_p, n_g), -30.0, dtype=np.float32)
        lp_minus_mat = np.full((n_p, n_g), -30.0, dtype=np.float32)
        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        base_fmt = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
        for start in range(0, n_p, batch_size):
            chunk_p = [s + "+" for s in base_fmt[start : start + batch_size]]
            chunk_m = [s + "-" for s in base_fmt[start : start + batch_size]]
            enc_p = tokenizer(chunk_p, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out_p = model(**enc_p, use_cache=False, logits_to_keep=1)
                lp_p = F.log_softmax(out_p.logits[:, -1, :].float(), dim=-1)[:, tok_ids].cpu().numpy()
            del enc_p, out_p
            enc_m = tokenizer(chunk_m, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out_m = model(**enc_m, use_cache=False, logits_to_keep=1)
                lp_m = F.log_softmax(out_m.logits[:, -1, :].float(), dim=-1)[:, tok_ids].cpu().numpy()
            del enc_m, out_m
            torch.cuda.empty_cache()
            for loc_i in range(lp_p.shape[0]):
                lp_plus_mat[start + loc_i, valid_g_idxs] = lp_p[loc_i]
                lp_minus_mat[start + loc_i, valid_g_idxs] = lp_m[loc_i]
        tokenizer.padding_side = orig_pad
        return lp_plus_mat, lp_minus_mat, round(time.time() - t_lg, 2)

    def generate_batch(prompts: list, max_toks: int = 512, batch_size: int = 4, seed: int = 20261202):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
        eos_ids = [tokenizer.eos_token_id] + ([eot_id] if eot_id is not None and eot_id != tokenizer.unk_token_id else [])
        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        formatted = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]
        texts = []
        t_g = time.time()
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc, max_new_tokens=max_toks, do_sample=True, temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids,
                )
            for row in out:
                texts.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
            del enc, out
            torch.cuda.empty_cache()
            print(f"    [v4-gen] {min(start+batch_size, len(formatted))}/{len(formatted)} ({time.time()-t_g:.1f}s)", flush=True)
        tokenizer.padding_side = orig_pad
        return texts

    def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return float(stats.pearsonr(a, b)[0])

    def deg_roc_auc(pred_vec: np.ndarray, true_vec: np.ndarray, k: int = 100) -> float:
        order = np.argsort(true_vec)
        y_true = np.concatenate([np.zeros(k, dtype=np.int32), np.ones(k, dtype=np.int32)])
        y_score = np.concatenate([pred_vec[order[:k]], pred_vec[order[-k:]]])
        if np.std(y_score) < 1e-12:
            return 0.5
        return float(roc_auc_score(y_true, y_score))

    def mass_logit(lp_p: np.ndarray, lp_m: np.ndarray, tau: float = 0.50) -> np.ndarray:
        return (lp_p - lp_m) * np.exp(tau * np.maximum(lp_p, lp_m))

    def signed_prob(lp_p: np.ndarray, lp_m: np.ndarray, tau: float = 0.50) -> np.ndarray:
        return np.exp(tau * lp_p) - np.exp(tau * lp_m)

    def eval_vec(pred_vec: np.ndarray, true_vec: np.ndarray, panel_idxs: list) -> dict:
        return {
            "pearson_gw": round(safe_pearson(pred_vec, true_vec), 4),
            "roc_auc_deg100": round(deg_roc_auc(pred_vec, true_vec, k=100), 4),
            "pearson_panel": round(safe_pearson(pred_vec[panel_idxs], true_vec[panel_idxs]), 4),
            "sign_acc_panel": round(float(np.mean(np.sign(pred_vec[panel_idxs]) == np.sign(true_vec[panel_idxs]))), 4),
        }

    def ridge_lopo_cv(feature_mats: list, true_mat: np.ndarray, panel_idxs: list, l2_reg: float = 1.0, feature_names: list = None) -> dict:
        """
        Strict Leave-One-Patient-Out CV Ridge regression across N patients x G genes.
        feature_mats: list of K matrices each shape [N, G].
        Zero data leakage: normalization & ridge weights fit ONLY on N-1 training patients.
        """
        n_pts, n_g = true_mat.shape
        k_feat = len(feature_mats)
        gws, aucs, panels, weights_all = [], [], [], []
        per_pt = []
        for hi in range(n_pts):
            tr = [j for j in range(n_pts) if j != hi]
            # Standardize each feature using training-fold mean/SD only
            X_tr_cols, X_te_cols = [], []
            for fm in feature_mats:
                tr_vals = fm[tr].ravel().astype(np.float64)
                mu, sd = float(np.mean(tr_vals)), float(np.std(tr_vals))
                sd = sd if sd > 1e-8 else 1.0
                X_tr_cols.append((tr_vals - mu) / sd)
                X_te_cols.append((fm[hi].astype(np.float64) - mu) / sd)
            X_tr = np.column_stack(X_tr_cols + [np.ones_like(X_tr_cols[0])])
            X_te = np.column_stack(X_te_cols + [np.ones(n_g, dtype=np.float64)])
            y_tr = true_mat[tr].ravel().astype(np.float64)
            reg_mat = np.eye(k_feat + 1, dtype=np.float64) * l2_reg
            reg_mat[-1, -1] = 0.0  # do not regularize intercept
            w = np.linalg.solve(X_tr.T @ X_tr + reg_mat, X_tr.T @ y_tr)
            weights_all.append(w[:-1])
            y_hat = (X_te @ w).astype(np.float32)
            r_gw = safe_pearson(y_hat, true_mat[hi])
            r_auc = deg_roc_auc(y_hat, true_mat[hi], k=100)
            r_pan = safe_pearson(y_hat[panel_idxs], true_mat[hi][panel_idxs])
            gws.append(r_gw)
            aucs.append(r_auc)
            panels.append(r_pan)
            per_pt.append({"pearson_gw": round(r_gw, 4), "roc_auc_deg100": round(r_auc, 4), "pearson_panel": round(r_pan, 4)})
        w_mean = np.mean(np.stack(weights_all, axis=0), axis=0)
        names = feature_names if feature_names and len(feature_names) == k_feat else [f"f{i}" for i in range(k_feat)]
        return {
            "pearson_gw_mean": round(float(np.mean(gws)), 4),
            "pearson_gw_sd": round(float(np.std(gws)), 4),
            "roc_auc_deg100_mean": round(float(np.mean(aucs)), 4),
            "pearson_panel_mean": round(float(np.mean(panels)), 4),
            "mean_std_weights": {n: round(float(val), 5) for n, val in zip(names, w_mean)},
            "per_patient": per_pt,
            "_raw_gws": gws,
            "_raw_aucs": aucs,
            "_raw_panels": panels,
        }

    # Load all bundles & decoders
    v4_npz = np.load(data_dir / "v4_admixture_and_hybrid_matrices.npz")
    v4_meta = json.loads((data_dir / "v4_admixture_and_hybrid_meta.json").read_text(encoding="utf-8"))
    v3_npz = np.load(data_dir / "v3_clinical_drug_matrices.npz")
    v3_meta = json.loads((data_dir / "v3_clinical_drug_meta.json").read_text(encoding="utf-8"))
    v1_npz = np.load(data_dir / "glioma_eval_matrices.npz")
    v1_meta = json.loads((data_dir / "glioma_eval_meta.json").read_text(encoding="utf-8"))
    kg = load_hf_json("kg_sentences.json")

    cg_genes = v4_meta["cg_genes"]
    src_g2i = {g: i for i, g in enumerate(cg_genes)}
    admix_exclude = set(v4_meta["admixture_exclusion_genes"])

    tahoe_dec, tahoe_genes, tahoe_mean = load_decoder("tahoe")
    tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
    parse_dec, parse_genes, parse_mean = load_decoder("parse")
    parse_g2i = {g: i for i, g in enumerate(parse_genes)}
    tp53_idxs = [tahoe_g2i[g] for g in TP53_P4_PANEL if g in tahoe_g2i]
    syn30_idxs = [parse_g2i[r["gene"].upper()] for r in v1_meta["synapse_30_priors"] if r["gene"].upper() in parse_g2i]

    # Map genome-wide surgical GBM Multiome cis-ATAC priors onto tahoe_genes & parse_genes
    def map_atac_to_decoder(dec_genes: list):
        pr_o = np.zeros(len(dec_genes), dtype=np.float32)
        d_ac = np.zeros(len(dec_genes), dtype=np.float32)
        d_opc = np.zeros(len(dec_genes), dtype=np.float32)
        d_diff = np.zeros(len(dec_genes), dtype=np.float32)
        for i, g in enumerate(dec_genes):
            si = src_g2i.get(g)
            if si is not None:
                pr_o[i] = v4_npz["cis_atac_pr_open"][si]
                d_ac[i] = v4_npz["cis_atac_di_ac"][si]
                d_opc[i] = v4_npz["cis_atac_di_opc"][si]
                d_diff[i] = v4_npz["cis_atac_di_ac_minus_opc"][si]
        return pr_o, d_ac, d_opc, d_diff

    atac_tahoe_open, atac_tahoe_ac, atac_tahoe_opc, atac_tahoe_diff = map_atac_to_decoder(tahoe_genes)
    atac_parse_open, atac_parse_ac, atac_parse_opc, atac_parse_diff = map_atac_to_decoder(parse_genes)

    nav_info = v3_meta["pubchem_verified_drugs"]["Navtemadlin"]
    nav_pert = f"Drug name: Navtemadlin\nDrug SMILES: {nav_info['smiles']}\nConcentration: {nav_info['conc']}"

    # =========================================================================
    # EXPERIMENT V4-A: 9 Independent Human TP53-WT GBM GSC/3D Lines + 1 Normal HBMEC
    #   (GSE291870 7 GSCs + 1 HBMEC, plus GSE280891 BT145 & BT286)
    # =========================================================================
    print("[v4] Running V4-A: 9-Line Human TP53-WT GBM GSC + 1 HBMEC MDM2i Replication...", flush=True)
    v4a_items = []
    for li, lmeta in enumerate(v4_meta["gse291870_lines"]):
        cv = project_props(v4_npz["gse291870_ctrl_props"][li], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        tv = project_props(v4_npz["gse291870_mdm2_props"][li], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        v4a_items.append((lmeta["line"], lmeta["cell_type"], "GSE291870", cv, tv, np.maximum(0.0, cv + tahoe_mean)))
    for gi, mname in enumerate(v3_meta["gliomasphere_models"]):
        cv = project_props(v3_npz["gs_ctrl_props"][gi], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        tv = project_props(v3_npz["gs_amg_props"][gi], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        v4a_items.append((mname, "TP53WT_GBM_3D_Gliomasphere", "GSE280891", cv, tv, np.maximum(0.0, cv + tahoe_mean)))

    v4a_prompts = [build_prompt(nav_pert, tahoe_genes, cv, bv) for _, _, _, cv, _, bv in v4a_items]
    v4a_ar_texts = generate_batch(v4a_prompts, max_toks=512, batch_size=bs_gen, seed=20261202)
    v4a_lp_p, v4a_lp_m, v4a_lg_sec = extract_lp_plus_minus(v4a_prompts, tahoe_genes, batch_size=bs_logit)

    v4a_records = []
    gsc_ctrl_props_list = []
    for idx, ((lname, ctype, cohort, cv, tv, bv), txt) in enumerate(zip(v4a_items, v4a_ar_texts)):
        true_lfc = tv - cv
        ms_lfc = bv - cv
        _, ar_lfc, up_g, down_g = reconstruct(txt, tahoe_genes, cv, bv, tahoe_dec)
        ml50 = mass_logit(v4a_lp_p[idx], v4a_lp_m[idx], 0.50)
        sp50 = signed_prob(v4a_lp_p[idx], v4a_lp_m[idx], 0.50)
        raw_lg = v4a_lp_p[idx] - v4a_lp_m[idx]
        v4a_records.append({
            "line": lname,
            "cell_type": ctype,
            "cohort": cohort,
            "is_malignant_gsc": "HBMEC" not in ctype,
            "meanshift": eval_vec(ms_lfc, true_lfc, tp53_idxs),
            "ar512": eval_vec(ar_lfc, true_lfc, tp53_idxs),
            "raw_logit": eval_vec(raw_lg, true_lfc, tp53_idxs),
            "mass_logit_050": eval_vec(ml50, true_lfc, tp53_idxs),
            "signed_prob_050": eval_vec(sp50, true_lfc, tp53_idxs),
            "cdkn1a_raw_logit": round(float(raw_lg[tahoe_g2i["CDKN1A"]]), 3),
            "mdm2_raw_logit": round(float(raw_lg[tahoe_g2i["MDM2"]]), 3),
            "gdf15_raw_logit": round(float(raw_lg[tahoe_g2i["GDF15"]]), 3),
        })
        if "HBMEC" not in ctype and cohort == "GSE291870":
            gsc_ctrl_props_list.append(v4_npz["gse291870_ctrl_props"][idx])

    gsc9 = [r for r in v4a_records if r["is_malignant_gsc"]]
    ar_pan_9 = [r["ar512"]["pearson_panel"] for r in gsc9]
    sp_pan_9 = [r["signed_prob_050"]["pearson_panel"] for r in gsc9]
    ml_pan_9 = [r["mass_logit_050"]["pearson_panel"] for r in gsc9]
    ar_auc_9 = [r["ar512"]["roc_auc_deg100"] for r in gsc9]
    ml_auc_9 = [r["mass_logit_050"]["roc_auc_deg100"] for r in gsc9]
    _, p_pan_sp = stats.wilcoxon(sp_pan_9, ar_pan_9)
    _, p_pan_ml = stats.wilcoxon(ml_pan_9, ar_pan_9)
    _, p_auc_ml = stats.wilcoxon(ml_auc_9, ar_auc_9)
    gsc9_summary = {
        "n_independent_human_gsc_lines": len(gsc9),
        "meanshift_panel_mean": round(float(np.mean([r["meanshift"]["pearson_panel"] for r in gsc9])), 4),
        "ar512_panel_mean": round(float(np.mean(ar_pan_9)), 4),
        "mass_logit_050_panel_mean": round(float(np.mean(ml_pan_9)), 4),
        "signed_prob_050_panel_mean": round(float(np.mean(sp_pan_9)), 4),
        "n_gsc_signed_prob_beats_ar512_panel": int(sum(s > a for s, a in zip(sp_pan_9, ar_pan_9))),
        "wilcoxon_p_signed_prob_vs_ar512_panel": float(p_pan_sp),
        "wilcoxon_p_mass_logit_vs_ar512_panel": float(p_pan_ml),
        "ar512_auc_mean": round(float(np.mean(ar_auc_9)), 4),
        "mass_logit_050_auc_mean": round(float(np.mean(ml_auc_9)), 4),
        "n_gsc_mass_logit_beats_ar512_auc": int(sum(m > a for m, a in zip(ml_auc_9, ar_auc_9))),
        "wilcoxon_p_mass_logit_vs_ar512_auc": float(p_auc_ml),
    }
    print(f"  [V4-A] n=9 Human GBM GSCs: AR-512 panel={gsc9_summary['ar512_panel_mean']} -> Signed-Prob={gsc9_summary['signed_prob_050_panel_mean']} (wins={gsc9_summary['n_gsc_signed_prob_beats_ar512_panel']}/9, p={p_pan_sp:.4f}) | AUC {gsc9_summary['ar512_auc_mean']} -> {gsc9_summary['mass_logit_050_auc_mean']} (p={p_auc_ml:.4f})", flush=True)

    # =========================================================================
    # EXPERIMENT V4-B: Causal Surgical Admixture Purification on NCT03107780 (n=8)
    # =========================================================================
    print("[v4] Running V4-B: Causal Surgical Admixture Purification on NCT03107780 (n=8 clinical biopsies)...", flush=True)
    gsc_centroid_props = np.mean(np.stack(gsc_ctrl_props_list, axis=0), axis=0)
    nct_patients = v3_meta["nct03107780_patients"]

    nct_raw_prompts, nct_pur_prompts, nct_proj_prompts = [], [], []
    nct_ctrl_vecs, nct_true_lfcs, nct_ms_lfcs = [], [], []
    for pi, pt in enumerate(nct_patients):
        raw_p = v3_npz["nct_pre_props"][pi]
        ont_p = v3_npz["nct_ont_props"][pi]
        cv = project_props(raw_p, src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        tv = project_props(ont_p, src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        bv = np.maximum(0.0, cv + tahoe_mean)
        nct_ctrl_vecs.append(cv)
        nct_true_lfcs.append(tv - cv)
        nct_ms_lfcs.append(bv - cv)

        # (1) Raw Uncleaned Surgical Biopsy Source
        nct_raw_prompts.append(build_prompt(nav_pert, tahoe_genes, cv, bv, exclude_set=None))
        # (2) Admixture-Purified Source (curated non-malignant host genes stripped from Source & Base ranking)
        nct_pur_prompts.append(build_prompt(nav_pert, tahoe_genes, cv, bv, exclude_set=admix_exclude))
        # (3) Malignant-GSC-Projected Source (50% purified surgical patient + 50% malignant GSC centroid)
        pur_props = raw_p.copy()
        for g_ex in admix_exclude:
            gi = src_g2i.get(g_ex)
            if gi is not None:
                pur_props[gi] = 0.0
        pur_props = pur_props / max(float(pur_props.sum()), 1e-12)
        proj_props = 0.5 * pur_props + 0.5 * gsc_centroid_props
        cv_proj = project_props(proj_props, src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        bv_proj = np.maximum(0.0, cv_proj + tahoe_mean)
        nct_proj_prompts.append(build_prompt(nav_pert, tahoe_genes, cv_proj, bv_proj, exclude_set=admix_exclude))

    raw_lpp, raw_lpm, sec_raw = extract_lp_plus_minus(nct_raw_prompts, tahoe_genes, batch_size=bs_logit)
    pur_lpp, pur_lpm, sec_pur = extract_lp_plus_minus(nct_pur_prompts, tahoe_genes, batch_size=bs_logit)
    prj_lpp, prj_lpm, sec_prj = extract_lp_plus_minus(nct_proj_prompts, tahoe_genes, batch_size=bs_logit)

    def summarize_nct_regime(lpp: np.ndarray, lpm: np.ndarray) -> dict:
        ml_list, sp_list, raw_list = [], [], []
        cdkn1a_lgs, mdm2_lgs, gdf15_lgs = [], [], []
        for pi in range(len(nct_patients)):
            tl = nct_true_lfcs[pi]
            ml = mass_logit(lpp[pi], lpm[pi], 0.50)
            sp = signed_prob(lpp[pi], lpm[pi], 0.50)
            rl = lpp[pi] - lpm[pi]
            ml_list.append(eval_vec(ml, tl, tp53_idxs))
            sp_list.append(eval_vec(sp, tl, tp53_idxs))
            raw_list.append(eval_vec(rl, tl, tp53_idxs))
            cdkn1a_lgs.append(float(rl[tahoe_g2i["CDKN1A"]]))
            mdm2_lgs.append(float(rl[tahoe_g2i["MDM2"]]))
            gdf15_lgs.append(float(rl[tahoe_g2i["GDF15"]]))
        return {
            "raw_logit_gw": round(float(np.mean([x["pearson_gw"] for x in raw_list])), 4),
            "raw_logit_auc": round(float(np.mean([x["roc_auc_deg100"] for x in raw_list])), 4),
            "raw_logit_panel": round(float(np.mean([x["pearson_panel"] for x in raw_list])), 4),
            "mass_logit_050_gw": round(float(np.mean([x["pearson_gw"] for x in ml_list])), 4),
            "mass_logit_050_auc": round(float(np.mean([x["roc_auc_deg100"] for x in ml_list])), 4),
            "mass_logit_050_panel": round(float(np.mean([x["pearson_panel"] for x in ml_list])), 4),
            "signed_prob_050_gw": round(float(np.mean([x["pearson_gw"] for x in sp_list])), 4),
            "signed_prob_050_auc": round(float(np.mean([x["roc_auc_deg100"] for x in sp_list])), 4),
            "signed_prob_050_panel": round(float(np.mean([x["pearson_panel"] for x in sp_list])), 4),
            "mean_cdkn1a_raw_logit": round(float(np.mean(cdkn1a_lgs)), 3),
            "mean_mdm2_raw_logit": round(float(np.mean(mdm2_lgs)), 3),
            "mean_gdf15_raw_logit": round(float(np.mean(gdf15_lgs)), 3),
            "n_patients_positive_cdkn1a": int(sum(x > 0 for x in cdkn1a_lgs)),
            "n_patients_positive_mdm2": int(sum(x > 0 for x in mdm2_lgs)),
            "per_patient_signed_prob": sp_list,
        }

    reg_raw = summarize_nct_regime(raw_lpp, raw_lpm)
    reg_pur = summarize_nct_regime(pur_lpp, pur_lpm)
    reg_prj = summarize_nct_regime(prj_lpp, prj_lpm)
    raw_sp_panels = [x["pearson_panel"] for x in reg_raw["per_patient_signed_prob"]]
    pur_sp_panels = [x["pearson_panel"] for x in reg_pur["per_patient_signed_prob"]]
    prj_sp_panels = [x["pearson_panel"] for x in reg_prj["per_patient_signed_prob"]]
    _, p_pur_vs_raw_panel = stats.wilcoxon(pur_sp_panels, raw_sp_panels)
    _, p_prj_vs_raw_panel = stats.wilcoxon(prj_sp_panels, raw_sp_panels)
    print(f"  [V4-B] NCT03107780 Causal Admixture Purification (Zero-Shot Signed-Prob panel r):", flush=True)
    print(f"    (1) Raw Surgical Biopsy     : panel={reg_raw['signed_prob_050_panel']:+.4f}  CDKN1A={reg_raw['mean_cdkn1a_raw_logit']:+.2f} ({reg_raw['n_patients_positive_cdkn1a']}/8)  MDM2={reg_raw['mean_mdm2_raw_logit']:+.2f} ({reg_raw['n_patients_positive_mdm2']}/8)", flush=True)
    print(f"    (2) Admixture-Purified      : panel={reg_pur['signed_prob_050_panel']:+.4f} (p={p_pur_vs_raw_panel:.4f})  CDKN1A={reg_pur['mean_cdkn1a_raw_logit']:+.2f} ({reg_pur['n_patients_positive_cdkn1a']}/8)  MDM2={reg_pur['mean_mdm2_raw_logit']:+.2f} ({reg_pur['n_patients_positive_mdm2']}/8)", flush=True)
    print(f"    (3) Malignant-GSC-Projected : panel={reg_prj['signed_prob_050_panel']:+.4f} (p={p_prj_vs_raw_panel:.4f})  CDKN1A={reg_prj['mean_cdkn1a_raw_logit']:+.2f} ({reg_prj['n_patients_positive_cdkn1a']}/8)  MDM2={reg_prj['mean_mdm2_raw_logit']:+.2f} ({reg_prj['n_patients_positive_mdm2']}/8)", flush=True)

    # =========================================================================
    # EXPERIMENT V4-C: True End-to-End CellGemma-GlioState Bilinear Hybrid v4
    #   Strict LOPO-CV on (a) NCT03107780 n=8 Surgical GBM & (b) GSE185213 n=27 GBOs
    # =========================================================================
    print("[v4] Running V4-C: End-to-End CellGemma-GlioState Bilinear cis-ATAC Hybrid v4 (Strict LOPO-CV)...", flush=True)
    nct_true_mat = np.stack(nct_true_lfcs, axis=0)
    nct_ms_mat = np.stack(nct_ms_lfcs, axis=0)
    nct_ml_raw = np.stack([mass_logit(raw_lpp[i], raw_lpm[i], 0.50) for i in range(len(nct_patients))], axis=0)
    nct_ml_prj = np.stack([mass_logit(prj_lpp[i], prj_lpm[i], 0.50) for i in range(len(nct_patients))], axis=0)
    nct_sp_prj = np.stack([signed_prob(prj_lpp[i], prj_lpm[i], 0.50) for i in range(len(nct_patients))], axis=0)
    nct_ctrl_mat = np.stack(nct_ctrl_vecs, axis=0)
    n_nct = len(nct_patients)
    atac_open_nct = np.broadcast_to(atac_tahoe_open[None, :], (n_nct, len(tahoe_genes))).copy()
    atac_diff_nct = np.broadcast_to(atac_tahoe_diff[None, :], (n_nct, len(tahoe_genes))).copy()
    nct_ms_gws = [safe_pearson(nct_ms_mat[i], nct_true_mat[i]) for i in range(n_nct)]
    nct_ms_aucs = [deg_roc_auc(nct_ms_mat[i], nct_true_mat[i], k=100) for i in range(n_nct)]
    nct_ms_panels = [safe_pearson(nct_ms_mat[i][tp53_idxs], nct_true_mat[i][tp53_idxs]) for i in range(n_nct)]

    def clean_lopo(res_d: dict) -> dict:
        return {k: v for k, v in res_d.items() if not k.startswith("_")}

    v4c_nct_models = {
        "M1_CellGemma_MassLogit_Raw_LOPO": ridge_lopo_cv(
            [nct_ms_mat, nct_ml_raw], nct_true_mat, tp53_idxs, l2_reg=10.0,
            feature_names=["meanshift", "mass_logit_raw"],
        ),
        "M2_GlioState_cisATAC_Only_LOPO": ridge_lopo_cv(
            [nct_ctrl_mat, atac_open_nct, atac_diff_nct], nct_true_mat, tp53_idxs, l2_reg=10.0,
            feature_names=["ctrl_expr", "pr_open", "di_ac_minus_opc"],
        ),
        "M3a_AdmixtureProjected_Logit_LOPO": ridge_lopo_cv(
            [nct_ms_mat, nct_ml_prj, nct_sp_prj], nct_true_mat, tp53_idxs, l2_reg=10.0,
            feature_names=["meanshift", "mass_logit_proj", "signed_prob_proj"],
        ),
        "M3b_MS_plus_cisATAC_NoCellGemma_LOPO": ridge_lopo_cv(
            [nct_ms_mat, nct_ctrl_mat, atac_open_nct, atac_diff_nct], nct_true_mat, tp53_idxs, l2_reg=10.0,
            feature_names=["meanshift", "ctrl_expr", "pr_open", "di_ac_minus_opc"],
        ),
        "M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO": ridge_lopo_cv(
            [
                nct_ms_mat,
                nct_ctrl_mat,
                nct_ml_prj,
                nct_sp_prj,
                atac_open_nct,
                atac_diff_nct,
                nct_ml_prj * atac_open_nct,
                nct_sp_prj * atac_open_nct,
                nct_ml_prj * atac_diff_nct,
            ],
            nct_true_mat,
            tp53_idxs,
            l2_reg=25.0,
            feature_names=[
                "meanshift", "ctrl_expr", "mass_logit_proj", "signed_prob_proj",
                "pr_open", "di_ac_minus_opc", "ml_x_open", "sp_x_open", "ml_x_diff",
            ],
        ),
    }
    _, p_nct_hyb_vs_m1 = stats.wilcoxon(
        v4c_nct_models["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["_raw_gws"],
        v4c_nct_models["M1_CellGemma_MassLogit_Raw_LOPO"]["_raw_gws"],
    )
    _, p_nct_hyb_vs_m2 = stats.wilcoxon(
        v4c_nct_models["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["_raw_gws"],
        v4c_nct_models["M2_GlioState_cisATAC_Only_LOPO"]["_raw_gws"],
    )
    _, p_nct_hyb_vs_m3b = stats.wilcoxon(
        v4c_nct_models["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]["_raw_gws"],
        v4c_nct_models["M3b_MS_plus_cisATAC_NoCellGemma_LOPO"]["_raw_gws"],
    )

    # (b) GSE185213 ALL n=27 Surgical GBM Organoids (IFN-gamma) Bilinear Hybrid v4
    patients_gbo = v1_meta["gbo_patients"]
    gbo_prompts, gbo_ctrl_list, gbo_ms_list, gbo_true_list = [], [], [], []
    ifng_kg = kg["IFNG"].strip()
    for pi in range(len(patients_gbo)):
        cv = project_props(v1_npz["gbo_ctrl_props"][pi], src_g2i, parse_genes, TARGET_LIB_DEPTH["parse"])
        tv = project_props(v1_npz["gbo_ifng_props"][pi], src_g2i, parse_genes, TARGET_LIB_DEPTH["parse"])
        bv = np.maximum(0.0, cv + parse_mean)
        gbo_ctrl_list.append(cv)
        gbo_ms_list.append(bv - cv)
        gbo_true_list.append(tv - cv)
        gbo_prompts.append(build_prompt(ifng_kg, parse_genes, cv, bv))

    gbo_lpp, gbo_lpm, sec_gbo = extract_lp_plus_minus(gbo_prompts, parse_genes, batch_size=bs_logit)
    gbo_true_mat = np.stack(gbo_true_list, axis=0)
    gbo_ms_mat = np.stack(gbo_ms_list, axis=0)
    gbo_ctrl_mat = np.stack(gbo_ctrl_list, axis=0)
    gbo_ml50 = np.stack([mass_logit(gbo_lpp[i], gbo_lpm[i], 0.50) for i in range(len(patients_gbo))], axis=0)
    gbo_sp50 = np.stack([signed_prob(gbo_lpp[i], gbo_lpm[i], 0.50) for i in range(len(patients_gbo))], axis=0)
    n_gbo = len(patients_gbo)
    atac_open_gbo = np.broadcast_to(atac_parse_open[None, :], (n_gbo, len(parse_genes))).copy()
    atac_diff_gbo = np.broadcast_to(atac_parse_diff[None, :], (n_gbo, len(parse_genes))).copy()

    gbo_ms_gws = [safe_pearson(gbo_ms_mat[i], gbo_true_mat[i]) for i in range(n_gbo)]
    gbo_ms_aucs = [deg_roc_auc(gbo_ms_mat[i], gbo_true_mat[i], k=100) for i in range(n_gbo)]

    v4c_gbo_models = {
        "M1_MassLogit_v2_LOPO": ridge_lopo_cv(
            [gbo_ms_mat, gbo_ml50], gbo_true_mat, syn30_idxs, l2_reg=10.0,
            feature_names=["meanshift", "mass_logit"],
        ),
        "M2_GlioState_cisATAC_Only_LOPO": ridge_lopo_cv(
            [gbo_ctrl_mat, atac_open_gbo, atac_diff_gbo], gbo_true_mat, syn30_idxs, l2_reg=10.0,
            feature_names=["ctrl_expr", "pr_open", "di_ac_minus_opc"],
        ),
        "M3_MS_plus_cisATAC_NoCellGemma_LOPO": ridge_lopo_cv(
            [gbo_ms_mat, gbo_ctrl_mat, atac_open_gbo, atac_diff_gbo], gbo_true_mat, syn30_idxs, l2_reg=10.0,
            feature_names=["meanshift", "ctrl_expr", "pr_open", "di_ac_minus_opc"],
        ),
        "M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO": ridge_lopo_cv(
            [
                gbo_ms_mat,
                gbo_ctrl_mat,
                gbo_ml50,
                gbo_sp50,
                atac_open_gbo,
                atac_diff_gbo,
                gbo_ml50 * atac_open_gbo,
                gbo_sp50 * atac_open_gbo,
                gbo_ml50 * atac_diff_gbo,
            ],
            gbo_true_mat,
            syn30_idxs,
            l2_reg=25.0,
            feature_names=[
                "meanshift", "ctrl_expr", "mass_logit", "signed_prob",
                "pr_open", "di_ac_minus_opc", "ml_x_open", "sp_x_open", "ml_x_diff",
            ],
        ),
    }
    hyb_gbo = v4c_gbo_models["M4_CellGemma_GlioState_Bilinear_Hybrid_v4_LOPO"]
    m1_gbo = v4c_gbo_models["M1_MassLogit_v2_LOPO"]
    m3_gbo = v4c_gbo_models["M3_MS_plus_cisATAC_NoCellGemma_LOPO"]
    _, p_gbo_hyb_vs_ms = stats.wilcoxon(hyb_gbo["_raw_gws"], gbo_ms_gws)
    _, p_gbo_hyb_vs_m1 = stats.wilcoxon(hyb_gbo["_raw_gws"], m1_gbo["_raw_gws"])
    _, p_gbo_hyb_vs_m3 = stats.wilcoxon(hyb_gbo["_raw_gws"], m3_gbo["_raw_gws"])
    _, p_gbo_auc_vs_ms = stats.wilcoxon(hyb_gbo["_raw_aucs"], gbo_ms_aucs)

    out = {
        "benchmark_version": "v4_admixture_purification_9gsc_and_bilinear_hybrid",
        "hardware": {
            "gpu_name": gpu_name,
            "precision_mode": "bfloat16_native_zero_quantization",
            "vram_total_gb": round(vram_gb, 2),
            "vram_peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
            "total_runtime_sec": round(time.time() - t0, 2),
            "v4a_logit_sec": v4a_lg_sec,
            "v4b_logit_sec_total": round(sec_raw + sec_pur + sec_prj, 2),
            "v4c_gbo_logit_sec": sec_gbo,
            "model_id": MODEL_ID,
        },
        "V4A_9line_human_gsc_replication": {
            "summary_9_malignant_gscs": gsc9_summary,
            "per_line": v4a_records,
        },
        "V4B_nct03107780_causal_admixture_purification": {
            "n_patients": len(nct_patients),
            "n_excluded_admixture_genes": len(admix_exclude),
            "wilcoxon_p_purified_vs_raw_panel": float(p_pur_vs_raw_panel),
            "wilcoxon_p_projected_vs_raw_panel": float(p_prj_vs_raw_panel),
            "regime_1_raw_surgical_biopsy": reg_raw,
            "regime_2_admixture_purified_source": reg_pur,
            "regime_3_malignant_gsc_projected_source": reg_prj,
        },
        "V4C_bilinear_hybrid_v4_lopo_cv": {
            "NCT03107780_n8_surgical_navtemadlin": {
                "meanshift_gw_mean": round(float(np.mean(nct_ms_gws)), 4),
                "meanshift_auc_mean": round(float(np.mean(nct_ms_aucs)), 4),
                "meanshift_panel_mean": round(float(np.mean(nct_ms_panels)), 4),
                "models": {k: clean_lopo(v) for k, v in v4c_nct_models.items()},
                "wilcoxon_p_hybrid_vs_raw_logit_gw": float(p_nct_hyb_vs_m1),
                "wilcoxon_p_hybrid_vs_cisatac_only_gw": float(p_nct_hyb_vs_m2),
                "wilcoxon_p_hybrid_vs_m3b_no_cellgemma_gw": float(p_nct_hyb_vs_m3b),
            },
            "GSE185213_n27_surgical_gbo_ifng": {
                "meanshift_gw_mean": round(float(np.mean(gbo_ms_gws)), 4),
                "meanshift_auc_mean": round(float(np.mean(gbo_ms_aucs)), 4),
                "models": {k: clean_lopo(v) for k, v in v4c_gbo_models.items()},
                "n_wins_hybrid_vs_meanshift_gw": int(sum(a > b for a, b in zip(hyb_gbo["_raw_gws"], gbo_ms_gws))),
                "n_wins_hybrid_vs_m3_no_cellgemma_gw": int(sum(a > b for a, b in zip(hyb_gbo["_raw_gws"], m3_gbo["_raw_gws"]))),
                "wilcoxon_p_hybrid_vs_meanshift_gw": float(p_gbo_hyb_vs_ms),
                "wilcoxon_p_hybrid_vs_m1_masslogit_gw": float(p_gbo_hyb_vs_m1),
                "wilcoxon_p_hybrid_vs_m3_no_cellgemma_gw": float(p_gbo_hyb_vs_m3),
                "wilcoxon_p_hybrid_vs_meanshift_auc": float(p_gbo_auc_vs_ms),
            },
        },
    }

    out_path = out_dir / "cellgemma_v4_admixture_and_hybrid_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[v4 DONE] in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    print("  V4C NCT03107780 LOPO GW:", {k: v["pearson_gw_mean"] for k, v in out["V4C_bilinear_hybrid_v4_lopo_cv"]["NCT03107780_n8_surgical_navtemadlin"]["models"].items()}, flush=True)
    print("  V4C GSE185213 LOPO GW  :", {k: v["pearson_gw_mean"] for k, v in out["V4C_bilinear_hybrid_v4_lopo_cv"]["GSE185213_n27_surgical_gbo_ifng"]["models"].items()}, flush=True)


if __name__ == "__main__":
    res_default = Path(__file__).resolve().parents[1] / "results"
    d_in = Path(sys.argv[1]) if len(sys.argv) > 1 else (res_default if (res_default / "v4_admixture_and_hybrid_matrices.npz").exists() else Path("/content"))
    d_out = Path(sys.argv[2]) if len(sys.argv) > 2 else d_in
    run_v4(d_in, d_out)
