#!/usr/bin/env python3
"""
Step 6 (v3 Clinical Ground-Truth Drug Validation + Mass-Weighted CGR-Logit v2 + Sentinel-Pinned Ablation):
Executes 100% native `torch.bfloat16` (zero quantization) on NVIDIA L4/A100/H100 across:
  - Suite V3-A: NCT03107780 Clinical Surgical GBM Trial (n=8 paired TP53-WT patients, pre vs onT oral
                Navtemadlin / AMG-232) + GSE280891 3D Patient-Derived Gliomaspheres (BT145, BT286).
                Compares Mean Shift vs Official CellGemma AR-512 vs Raw CGR-Logit v1 vs
                Zero-Shot Mass-Weighted CGR-Logit v2 (`(lp+ - lp-) * exp(tau * max(lp+, lp-))`)
                and Signed Tempered Probability (`p+^tau - p-^tau`), plus exact TP53/P4 sentinel accuracy.
  - Suite V3-B: Human Pediatric H3.3K27M DIPGXIII DMG (GSM3003393-3404) treated with known HDACi
                Entinostat vs novel unseen bifunctional HDAC1/LSD1i Corin (PubChem-verified SMILES).
  - Suite V3-C: ALL n=27 Surgical Human GBM Organoids (GSE185213, IFN-gamma):
                1) Full Mass-Weighted CGR-Logit v2 zero-shot & LOPO-CV calibration against Mean Shift (0.1820)
                   and v2 AR-2048 (0.0693), testing whether marginal-probability gating breaks through Mean Shift!
                2) Causal `Sentinel-Pinned Source:` ablation (pinning GlioState's 24 truncated clinical sentinels,
                   CAR-T antigens, and adaptive checkpoints into `Source:` when non-zero) measuring exact causal delta
                   on genome-wide Pearson, DEG-100 ROC-AUC, and 30-locus immunologic synapse log-odds.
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

SENTINEL_PIN_GENES = [
    "SOX10", "GFAP", "RRM2", "GDF15", "BIRC5", "CDKN1A", "AURKB",
    "GPNMB", "EGFR", "CD276", "IL13RA2", "EPHA2", "ERBB2",
    "B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "STAT1", "IRF1",
    "CD274", "IDO1", "PDCD1LG2", "LGALS9",
]

TP53_P4_PANEL = [
    "CDKN1A", "MDM2", "GDF15", "BBC3", "BAX", "DDB2", "FDXR", "RPS27L",
    "BTG2", "PHLDA3", "SOX10", "GFAP", "RRM2", "BIRC5", "AURKB", "TOP2A", "MKI67", "CDK1",
]


def run_v3(data_dir: Path = Path("/content"), out_dir: Path = Path("/content")) -> None:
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
    print(f"[v3] GPU={gpu_name} ({vram_gb:.2f} GB, SM={sm_cap[0]}.{sm_cap[1]})", flush=True)
    if vram_gb < 20.0:
        raise RuntimeError(f"v3 requires >=20 GB GPU for native bfloat16 (got {vram_gb:.2f} GB)")

    bs_gen = 6 if vram_gb >= 35.0 else 5
    bs_logit = 4 if vram_gb >= 35.0 else 2
    max_toks_ar = 512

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

    def top_genes(v: np.ndarray, genes: list, k: int = 1000, pin_genes: list = None) -> str:
        nz = np.where(v > 0)[0]
        ranked_idx = nz[np.argsort(v[nz])[::-1]]
        ranked_names = [genes[i] for i in ranked_idx[:k]]
        if pin_genes:
            g2i = {g: i for i, g in enumerate(genes)}
            existing = set(ranked_names)
            to_add = [g for g in pin_genes if g in g2i and v[g2i[g]] > 0 and g not in existing]
            if to_add:
                # Replace the bottom tail of top-1000 so total prompt length remains strictly 1,000 genes!
                keep_n = max(0, k - len(to_add))
                ranked_names = ranked_names[:keep_n] + to_add
        return " ".join(ranked_names)

    def build_prompt(perturbation_text: str, genes: list, ctrl_expr: np.ndarray, baseline: np.ndarray, pin_genes: list = None) -> str:
        return (
            f"{PREAMBLE}\n\n{perturbation_text}\n\n"
            f"Source: {top_genes(ctrl_expr, genes, k=1000, pin_genes=pin_genes)}\n\n"
            f"Mean Global prediction: {top_genes(baseline, genes, k=1000, pin_genes=pin_genes)}\n"
            "Target: "
        )

    def parse_gene_tokens(text: str, gene_to_idx: dict):
        tokens = text.split()
        seen_u, up = set(), []
        for t in tokens:
            if t.startswith("+"):
                g = t[1:].upper()
                if g in gene_to_idx and g not in seen_u:
                    seen_u.add(g)
                    up.append(g)
        seen_d, down = set(), []
        for t in tokens:
            if t.startswith("-"):
                g = t[1:].upper()
                if g in gene_to_idx and g not in seen_d and g not in seen_u:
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

    def generate_batch(prompts: list, max_toks: int = 512, batch_size: int = 5, seed: int = 20261202):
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
            print(f"    [v3-gen] {min(start+batch_size, len(formatted))}/{len(formatted)} ({time.time()-t_g:.1f}s)", flush=True)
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

    def compute_mass_logit_variants(lp_p: np.ndarray, lp_m: np.ndarray) -> dict:
        """
        Zero-shot (0 fitted parameters!) marginal-probability-gated CGR-Logit v2 scores:
          - raw_logodds: lp+ - lp-
          - mass_weighted_tau: (lp+ - lp-) * exp(tau * max(lp+, lp-))  for tau in {0.25, 0.50, 0.75, 1.00}
          - signed_prob_tau: exp(tau * lp+) - exp(tau * lp-)           for tau in {0.25, 0.50, 1.00}
        """
        diff = lp_p - lp_m
        max_lp = np.maximum(lp_p, lp_m)
        variants = {"raw_logodds": diff}
        for tau in (0.25, 0.50, 0.75, 1.00):
            variants[f"mass_logit_tau{int(tau*100):03d}"] = diff * np.exp(tau * max_lp)
        for tau in (0.25, 0.50, 1.00):
            variants[f"signed_prob_tau{int(tau*100):03d}"] = np.exp(tau * lp_p) - np.exp(tau * lp_m)
        return variants

    def eval_predictor_vec(pred_vec: np.ndarray, true_vec: np.ndarray, panel_idxs: list = None) -> dict:
        top100 = np.argsort(np.abs(true_vec))[::-1][:100]
        res = {
            "pearson_gw": round(safe_pearson(pred_vec, true_vec), 4),
            "pearson_top100": round(safe_pearson(pred_vec[top100], true_vec[top100]), 4),
            "roc_auc_deg100": round(deg_roc_auc(pred_vec, true_vec, k=100), 4),
            "sign_acc_top100": round(float(np.mean(np.sign(pred_vec[top100]) == np.sign(true_vec[top100]))), 4),
        }
        if panel_idxs:
            res["pearson_panel"] = round(safe_pearson(pred_vec[panel_idxs], true_vec[panel_idxs]), 4)
            res["sign_acc_panel"] = round(float(np.mean(np.sign(pred_vec[panel_idxs]) == np.sign(true_vec[panel_idxs]))), 4)
        return res

    # Load bundles & decoders
    v3_npz = np.load(data_dir / "v3_clinical_drug_matrices.npz")
    v3_meta = json.loads((data_dir / "v3_clinical_drug_meta.json").read_text(encoding="utf-8"))
    v1_npz = np.load(data_dir / "glioma_eval_matrices.npz")
    v1_meta = json.loads((data_dir / "glioma_eval_meta.json").read_text(encoding="utf-8"))
    kg = load_hf_json("kg_sentences.json")

    cg_genes = v3_meta["cg_genes"]
    src_g2i = {g: i for i, g in enumerate(cg_genes)}
    tahoe_dec, tahoe_genes, tahoe_mean = load_decoder("tahoe")
    tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
    parse_dec, parse_genes, parse_mean = load_decoder("parse")
    parse_g2i = {g: i for i, g in enumerate(parse_genes)}

    # =========================================================================
    # SUITE V3-A: NCT03107780 (8 surgical GBM patients) + GSE280891 (BT145, BT286)
    #             Real Clinical Navtemadlin (AMG-232, MDM2i) Ground Truth!
    # =========================================================================
    print("[v3] Running Suite V3-A: NCT03107780 (8 surgical GBM) + BT145/BT286 (Navtemadlin/AMG-232)...", flush=True)
    nav_info = v3_meta["pubchem_verified_drugs"]["Navtemadlin"]
    nav_pert = f"Drug name: Navtemadlin\nDrug SMILES: {nav_info['smiles']}\nConcentration: {nav_info['conc']}"
    tp53_idxs = [tahoe_g2i[g] for g in TP53_P4_PANEL if g in tahoe_g2i]

    nct_patients = v3_meta["nct03107780_patients"]
    v3a_samples = []  # (label, cohort, ctrl_v, true_v, base_v)
    for pi, pt in enumerate(nct_patients):
        cv = project_props(v3_npz["nct_pre_props"][pi], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        tv = project_props(v3_npz["nct_ont_props"][pi], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        v3a_samples.append((f"NCT_{pt}", "NCT03107780_Surgical_GBM", cv, tv, np.maximum(0.0, cv + tahoe_mean)))
    for gi, mname in enumerate(v3_meta["gliomasphere_models"]):
        cv = project_props(v3_npz["gs_ctrl_props"][gi], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        tv = project_props(v3_npz["gs_amg_props"][gi], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        v3a_samples.append((mname, "GSE280891_3D_Gliomasphere", cv, tv, np.maximum(0.0, cv + tahoe_mean)))

    v3a_prompts = [build_prompt(nav_pert, tahoe_genes, cv, bv) for _, _, cv, _, bv in v3a_samples]
    v3a_ar_texts = generate_batch(v3a_prompts, max_toks=max_toks_ar, batch_size=bs_gen, seed=20261202)
    v3a_lp_p, v3a_lp_m, v3a_lg_sec = extract_lp_plus_minus(v3a_prompts, tahoe_genes, batch_size=bs_logit)

    v3a_records = []
    nct_ms_mat, nct_ar_mat, nct_mass050_mat, nct_true_mat = [], [], [], []
    for si, ((sid, cohort, cv, tv, bv), txt) in enumerate(zip(v3a_samples, v3a_ar_texts)):
        true_lfc = tv - cv
        ms_lfc = bv - cv
        _, ar_lfc, up_g, down_g = reconstruct(txt, tahoe_genes, cv, bv, tahoe_dec)
        variants = compute_mass_logit_variants(v3a_lp_p[si], v3a_lp_m[si])

        # Key TP53 / P4 clinical sentinel trajectories
        sentinel_detail = {}
        for g in ["CDKN1A", "MDM2", "GDF15", "BBC3", "BAX", "FDXR", "SOX10", "RRM2", "BIRC5", "AURKB", "TOP2A", "MKI67"]:
            if g in tahoe_g2i:
                idx = tahoe_g2i[g]
                sentinel_detail[g] = {
                    "obs_lfc": round(float(true_lfc[idx]), 4),
                    "ar512_lfc": round(float(ar_lfc[idx]), 4),
                    "raw_logit": round(float(variants["raw_logodds"][idx]), 4),
                    "mass_logit_050": round(float(variants["mass_logit_tau050"][idx]), 4),
                }

        rec = {
            "sample_id": sid,
            "cohort": cohort,
            "n_up_ar512": len(up_g),
            "n_down_ar512": len(down_g),
            "top_up_preview": up_g[:10],
            "top_down_preview": down_g[:10],
            "meanshift": eval_predictor_vec(ms_lfc, true_lfc, tp53_idxs),
            "ar512": eval_predictor_vec(ar_lfc, true_lfc, tp53_idxs),
            "logit_variants": {k: eval_predictor_vec(v, true_lfc, tp53_idxs) for k, v in variants.items()},
            "sentinel_detail": sentinel_detail,
        }
        v3a_records.append(rec)
        if cohort == "NCT03107780_Surgical_GBM":
            nct_ms_mat.append(ms_lfc)
            nct_ar_mat.append(ar_lfc)
            nct_mass050_mat.append(variants["mass_logit_tau050"])
            nct_true_mat.append(true_lfc)

    # Aggregate NCT03107780 (n=8 surgical patients)
    nct_recs = [r for r in v3a_records if r["cohort"] == "NCT03107780_Surgical_GBM"]
    gs_recs = [r for r in v3a_records if r["cohort"] == "GSE280891_3D_Gliomasphere"]

    def agg_v3a(recs: list) -> dict:
        out_agg = {
            "n": len(recs),
            "meanshift_gw": round(float(np.mean([r["meanshift"]["pearson_gw"] for r in recs])), 4),
            "meanshift_auc": round(float(np.mean([r["meanshift"]["roc_auc_deg100"] for r in recs])), 4),
            "meanshift_panel": round(float(np.mean([r["meanshift"]["pearson_panel"] for r in recs])), 4),
            "ar512_gw": round(float(np.mean([r["ar512"]["pearson_gw"] for r in recs])), 4),
            "ar512_auc": round(float(np.mean([r["ar512"]["roc_auc_deg100"] for r in recs])), 4),
            "ar512_panel": round(float(np.mean([r["ar512"]["pearson_panel"] for r in recs])), 4),
            "ar512_sign_panel": round(float(np.mean([r["ar512"]["sign_acc_panel"] for r in recs])), 4),
            "logit_variants_mean": {},
        }
        for vk in recs[0]["logit_variants"].keys():
            out_agg["logit_variants_mean"][vk] = {
                "pearson_gw": round(float(np.mean([r["logit_variants"][vk]["pearson_gw"] for r in recs])), 4),
                "roc_auc_deg100": round(float(np.mean([r["logit_variants"][vk]["roc_auc_deg100"] for r in recs])), 4),
                "pearson_panel": round(float(np.mean([r["logit_variants"][vk]["pearson_panel"] for r in recs])), 4),
                "sign_acc_panel": round(float(np.mean([r["logit_variants"][vk]["sign_acc_panel"] for r in recs])), 4),
            }
        return out_agg

    # =========================================================================
    # SUITE V3-B: DIPGXIII Pediatric H3.3K27M DMG (Entinostat vs Unseen Corin)
    # =========================================================================
    print("[v3] Running Suite V3-B: DIPGXIII H3.3K27M DMG (Entinostat vs Unseen Bifunctional Corin)...", flush=True)
    dipg_ctrl = project_props(v3_npz["dipg_dmso_props"], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
    dipg_base = np.maximum(0.0, dipg_ctrl + tahoe_mean)
    dipg_jobs = [
        ("Entinostat", project_props(v3_npz["dipg_entinostat_props"], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])),
        ("Corin", project_props(v3_npz["dipg_corin_props"], src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])),
    ]
    v3b_prompts = []
    for dname, _ in dipg_jobs:
        dinfo = v3_meta["pubchem_verified_drugs"][dname]
        ptxt = f"Drug name: {dname}\nDrug SMILES: {dinfo['smiles']}\nConcentration: {dinfo['conc']}"
        v3b_prompts.append(build_prompt(ptxt, tahoe_genes, dipg_ctrl, dipg_base))

    v3b_ar_texts = generate_batch(v3b_prompts, max_toks=max_toks_ar, batch_size=2, seed=20261202)
    v3b_lp_p, v3b_lp_m, v3b_lg_sec = extract_lp_plus_minus(v3b_prompts, tahoe_genes, batch_size=2)
    v3b_records = []
    for di, ((dname, true_v), txt) in enumerate(zip(dipg_jobs, v3b_ar_texts)):
        true_lfc = true_v - dipg_ctrl
        ms_lfc = dipg_base - dipg_ctrl
        _, ar_lfc, up_g, down_g = reconstruct(txt, tahoe_genes, dipg_ctrl, dipg_base, tahoe_dec)
        variants = compute_mass_logit_variants(v3b_lp_p[di], v3b_lp_m[di])
        v3b_records.append({
            "drug_name": dname,
            "target": v3_meta["pubchem_verified_drugs"][dname]["target"],
            "n_up_ar512": len(up_g),
            "n_down_ar512": len(down_g),
            "top_up_preview": up_g[:10],
            "top_down_preview": down_g[:10],
            "meanshift": eval_predictor_vec(ms_lfc, true_lfc),
            "ar512": eval_predictor_vec(ar_lfc, true_lfc),
            "logit_variants": {k: eval_predictor_vec(v, true_lfc) for k, v in variants.items()},
        })

    # =========================================================================
    # SUITE V3-C: GSE185213 ALL n=27 Surgical GBM Organoids (IFN-gamma)
    #   1) Mass-Weighted CGR-Logit v2 (Zero-Shot & LOPO-CV vs Mean Shift 0.1820)
    #   2) Causal `Sentinel-Pinned Source:` Prompt Ablation
    # =========================================================================
    print("[v3] Running Suite V3-C: ALL 27 Surgical GBM Organoids (Standard vs Sentinel-Pinned + Mass-Weighted Logit v2)...", flush=True)
    patients_gbo = v1_meta["gbo_patients"]
    synapse_30 = v1_meta["synapse_30_priors"]
    syn30_idxs = [parse_g2i[r["gene"].upper()] for r in synapse_30 if r["gene"].upper() in parse_g2i]
    gbo_ctrl_props = v1_npz["gbo_ctrl_props"]
    gbo_ifng_props = v1_npz["gbo_ifng_props"]
    ifng_kg = kg["IFNG"].strip()

    std_prompts, pin_prompts = [], []
    gbo_ms_arr, gbo_true_arr = [], []
    for pi in range(len(patients_gbo)):
        cv = project_props(gbo_ctrl_props[pi], src_g2i, parse_genes, TARGET_LIB_DEPTH["parse"])
        tv = project_props(gbo_ifng_props[pi], src_g2i, parse_genes, TARGET_LIB_DEPTH["parse"])
        bv = np.maximum(0.0, cv + parse_mean)
        gbo_ms_arr.append(bv - cv)
        gbo_true_arr.append(tv - cv)
        std_prompts.append(build_prompt(ifng_kg, parse_genes, cv, bv, pin_genes=None))
        pin_prompts.append(build_prompt(ifng_kg, parse_genes, cv, bv, pin_genes=SENTINEL_PIN_GENES))

    gbo_ms_arr = np.stack(gbo_ms_arr, axis=0)
    gbo_true_arr = np.stack(gbo_true_arr, axis=0)

    std_lp_p, std_lp_m, std_sec = extract_lp_plus_minus(std_prompts, parse_genes, batch_size=bs_logit)
    pin_lp_p, pin_lp_m, pin_sec = extract_lp_plus_minus(pin_prompts, parse_genes, batch_size=bs_logit)

    def evaluate_gbo_logit_suite(lp_p_mat: np.ndarray, lp_m_mat: np.ndarray) -> dict:
        variant_names = list(compute_mass_logit_variants(lp_p_mat[0], lp_m_mat[0]).keys())
        v_mats = {vn: np.zeros_like(lp_p_mat) for vn in variant_names}
        for pi in range(len(patients_gbo)):
            vs = compute_mass_logit_variants(lp_p_mat[pi], lp_m_mat[pi])
            for vn, vec in vs.items():
                v_mats[vn][pi] = vec

        ms_gws = [safe_pearson(gbo_ms_arr[i], gbo_true_arr[i]) for i in range(len(patients_gbo))]
        ms_aucs = [deg_roc_auc(gbo_ms_arr[i], gbo_true_arr[i], k=100) for i in range(len(patients_gbo))]
        ms_syns = [safe_pearson(gbo_ms_arr[i][syn30_idxs], gbo_true_arr[i][syn30_idxs]) for i in range(len(patients_gbo))]

        summary = {
            "meanshift_gw_mean": round(float(np.mean(ms_gws)), 4),
            "meanshift_auc_mean": round(float(np.mean(ms_aucs)), 4),
            "meanshift_syn30_mean": round(float(np.mean(ms_syns)), 4),
            "zero_shot_variants": {},
            "lopo_cv_fusion_variants": {},
            "synapse_core9_logodds": {},
        }
        for vn, vmat in v_mats.items():
            gws = [safe_pearson(vmat[i], gbo_true_arr[i]) for i in range(len(patients_gbo))]
            aucs = [deg_roc_auc(vmat[i], gbo_true_arr[i], k=100) for i in range(len(patients_gbo))]
            syns = [safe_pearson(vmat[i][syn30_idxs], gbo_true_arr[i][syn30_idxs]) for i in range(len(patients_gbo))]
            _, p_gw = stats.wilcoxon(gws, ms_gws)
            _, p_auc = stats.wilcoxon(aucs, ms_aucs)
            summary["zero_shot_variants"][vn] = {
                "pearson_gw_mean": round(float(np.mean(gws)), 4),
                "pearson_gw_sd": round(float(np.std(gws)), 4),
                "roc_auc_deg100_mean": round(float(np.mean(aucs)), 4),
                "pearson_syn30_mean": round(float(np.mean(syns)), 4),
                "n_wins_vs_meanshift_gw": int(sum(a > b for a, b in zip(gws, ms_gws))),
                "wilcoxon_p_vs_meanshift_gw": float(p_gw),
                "wilcoxon_p_vs_meanshift_auc": float(p_auc),
            }

            # Strict LOPO-CV 2-param fusion: w_ms * MS + w_lg * vmat
            lopo_gws, lopo_aucs, lopo_syns = [], [], []
            for hi in range(len(patients_gbo)):
                tr = [j for j in range(len(patients_gbo)) if j != hi]
                X_tr = np.column_stack([gbo_ms_arr[tr].ravel(), vmat[tr].ravel()])
                y_tr = gbo_true_arr[tr].ravel()
                w, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
                yp = w[0] * gbo_ms_arr[hi] + w[1] * vmat[hi]
                lopo_gws.append(safe_pearson(yp, gbo_true_arr[hi]))
                lopo_aucs.append(deg_roc_auc(yp, gbo_true_arr[hi], k=100))
                lopo_syns.append(safe_pearson(yp[syn30_idxs], gbo_true_arr[hi][syn30_idxs]))
            _, p_lopo_gw = stats.wilcoxon(lopo_gws, ms_gws)
            _, p_lopo_auc = stats.wilcoxon(lopo_aucs, ms_aucs)
            summary["lopo_cv_fusion_variants"][vn] = {
                "pearson_gw_mean": round(float(np.mean(lopo_gws)), 4),
                "pearson_gw_sd": round(float(np.std(lopo_gws)), 4),
                "roc_auc_deg100_mean": round(float(np.mean(lopo_aucs)), 4),
                "pearson_syn30_mean": round(float(np.mean(lopo_syns)), 4),
                "n_wins_vs_meanshift_gw": int(sum(a > b for a, b in zip(lopo_gws, ms_gws))),
                "wilcoxon_p_vs_meanshift_gw": float(p_lopo_gw),
                "wilcoxon_p_vs_meanshift_auc": float(p_lopo_auc),
            }

        for g in ["B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "STAT1", "IRF1", "CD274", "IDO1", "EPHA2", "GPNMB", "IL13RA2"]:
            if g in parse_g2i:
                gi = parse_g2i[g]
                summary["synapse_core9_logodds"][g] = {
                    "raw_logodds": round(float(np.mean(v_mats["raw_logodds"][:, gi])), 4),
                    "mass_logit_tau050": round(float(np.mean(v_mats["mass_logit_tau050"][:, gi])), 4),
                    "signed_prob_tau050": round(float(np.mean(v_mats["signed_prob_tau050"][:, gi])), 5),
                    "max_logp_mean": round(float(np.mean(np.maximum(lp_p_mat[:, gi], lp_m_mat[:, gi]))), 3),
                }
        return summary

    std_summary = evaluate_gbo_logit_suite(std_lp_p, std_lp_m)
    pin_summary = evaluate_gbo_logit_suite(pin_lp_p, pin_lp_m)

    out = {
        "benchmark_version": "v3_clinical_ground_truth_and_mass_weighted_logit",
        "hardware": {
            "gpu_name": gpu_name,
            "precision_mode": "bfloat16_native_zero_quantization",
            "vram_total_gb": round(vram_gb, 2),
            "vram_peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
            "total_runtime_sec": round(time.time() - t0, 2),
            "v3a_logit_sec": v3a_lg_sec,
            "v3b_logit_sec": v3b_lg_sec,
            "v3c_std_logit_sec": std_sec,
            "v3c_pin_logit_sec": pin_sec,
            "model_id": MODEL_ID,
        },
        "V3A_nct03107780_and_3d_navtemadlin": {
            "nct03107780_surgical_n8_summary": agg_v3a(nct_recs),
            "gse280891_3d_gliomasphere_n2_summary": agg_v3a(gs_recs),
            "per_sample": v3a_records,
        },
        "V3B_dipgxiii_entinostat_and_corin": {
            "per_drug": v3b_records,
        },
        "V3C_gse185213_all27_mass_logit_and_sentinel_pinning": {
            "standard_top1000_prompt": std_summary,
            "sentinel_pinned_prompt": pin_summary,
        },
    }

    out_path = out_dir / "cellgemma_v3_clinical_and_mass_logit_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[v3 DONE] in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    print("  NCT03107780 (n=8 surgical Navtemadlin):", out["V3A_nct03107780_and_3d_navtemadlin"]["nct03107780_surgical_n8_summary"], flush=True)
    print("  V3C std best LOPO GW:", {k: v["pearson_gw_mean"] for k, v in std_summary["lopo_cv_fusion_variants"].items()}, flush=True)


if __name__ == "__main__":
    res_default = Path(__file__).resolve().parents[1] / "results"
    d_in = Path(sys.argv[1]) if len(sys.argv) > 1 else (res_default if (res_default / "v3_clinical_drug_matrices.npz").exists() else Path("/content"))
    d_out = Path(sys.argv[2]) if len(sys.argv) > 2 else d_in
    run_v3(d_in, d_out)
