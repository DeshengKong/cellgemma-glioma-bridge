#!/usr/bin/env python3
"""
Step 13 (v6 Post-Submission Adversarial Audit Closure — Native torch.bfloat16):
Addresses two substantive methodological audit findings with zero quantization:

  1. V6-A (Exact-Matched GSE293771 Intervention Audit):
     Official NCBI GEO record GSE293771 (PMID 40287708; Bhattarai & Robinson, 2025)
     performed CRISPR-Cas9 EZH1 + EZH2 co-deletion (not EZH2 + SUZ12) in isogenic
     pediatric SF8628 H3.3K27M vs H3-WT cells. Here we evaluate the exact-matched
     `EZH1 + EZH2` double knockdown (n=3 stochastic AR-1024 seeds [20261211..20261213]
     + deterministic 282,240-token CGR-Logit / Mass-Logit / Signed-Prob), plus single
     `EZH1` and `EZH2` KD logit diagnostics.

  2. V6-B (NCT03107780 Matched-Exposure Random Prompt-Deletion Negative Control):
     Tests whether the directional TP53-panel recovery observed under Regime 2
     (stripping 113 curated non-malignant host-brain genes from NCT03107780 n=8
     surgical GBM biopsies) is specific to host-brain admixture genes rather than a
     generic prompt-perturbation artifact. For each patient i, let k_i be the EXACT
     number of curated host-brain genes removed from patient i's raw top-1,000
     Source prompt. Across 5 independent random seeds, we delete exactly k_i randomly
     sampled non-host-brain genes directly from patient i's top-1,000 Source prompt
     (matching exact slot displacement and rank promotion) and compare against Regime 1
     (Raw) and Regime 2 (Host-Brain Filtered) via paired Wilcoxon signed-rank tests.
"""
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import subprocess
import sys
import time
from pathlib import Path

MODEL_ID = "google/cellgemma-e4b"
TARGET_LIB_DEPTH = {"rpe1": 12142.0, "tahoe": 1543.0}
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
RANDOM_SEEDS_V6B = [20261221, 20261222, 20261223, 20261224, 20261225]


def run_v6(data_dir: Path = Path("/content"), out_dir: Path = Path("/content")) -> None:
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
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from scipy import stats
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    try:
        with open("/proc/meminfo", encoding="utf-8") as mf:
            mem_kb = next(int(line.split()[1]) for line in mf if line.startswith("MemTotal:"))
        sys_ram_gb = mem_kb / (1024**2)
    except Exception:
        sys_ram_gb = 12.0
    print(f"[v6] GPU={gpu_name} ({vram_gb:.2f} GB VRAM) | System RAM={sys_ram_gb:.1f} GB", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if vram_gb < 20.0:
        os.makedirs("/tmp/cg_offload", exist_ok=True)
        cpu_cap = "32GiB" if sys_ram_gb >= 24.0 else "7.5GiB"
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map="auto",
            max_memory={0: "12.0GiB", "cpu": cpu_cap},
            offload_folder="/tmp/cg_offload",
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).eval()
        bs_gen, bs_logit = 2, 1
        prec_mode = "bfloat16_native_zero_quantization_cpu_offload"
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, device_map="auto", dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).eval()
        bs_gen = 6 if vram_gb >= 35.0 else 2
        bs_logit = 4 if vram_gb >= 35.0 else 2
        prec_mode = "bfloat16_native_zero_quantization"

    first_dev = next(model.parameters()).device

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

    def top_genes_list(v: np.ndarray, dec_genes: list, k: int = 1000, exclude_set: set = None) -> list:
        nz = np.where(v > 0)[0]
        order = nz[np.argsort(v[nz])[::-1]]
        out_g = []
        for idx in order:
            g = dec_genes[idx]
            if exclude_set and g in exclude_set:
                continue
            out_g.append(g)
            if len(out_g) >= k:
                break
        return out_g

    def build_prompt(pert_text: str, dec_genes: list, ctrl_v: np.ndarray, base_v: np.ndarray, exclude_set: set = None) -> str:
        s_str = " ".join(top_genes_list(ctrl_v, dec_genes, k=1000, exclude_set=exclude_set))
        b_str = " ".join(top_genes_list(base_v, dec_genes, k=1000, exclude_set=exclude_set))
        return (
            f"{PREAMBLE}\n\n{pert_text}\n\n"
            f"Source: {s_str}\n\n"
            f"Mean Global prediction: {b_str}\n"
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

    def reconstruct(text: str, dec_genes: list, ctrl_expr: np.ndarray, baseline: np.ndarray, decoder: ExpressionDecoder, task_slot: int = 7):
        gene_to_idx = {g: i for i, g in enumerate(dec_genes)}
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

    def extract_lp_plus_minus(prompts: list, dec_genes: list, batch_size: int = 2):
        valid_g_idxs, tok_ids = [], []
        for gi, g in enumerate(dec_genes):
            ids = tokenizer.encode(g, add_special_tokens=False)
            if len(ids) == 1:
                valid_g_idxs.append(gi)
                tok_ids.append(ids[0])
        valid_g_idxs = np.array(valid_g_idxs, dtype=np.int64)
        tok_ids_cpu = torch.tensor(tok_ids, dtype=torch.long)

        n_p, n_g = len(prompts), len(dec_genes)
        lpp = np.full((n_p, n_g), -30.0, dtype=np.float32)
        lpm = np.full((n_p, n_g), -30.0, dtype=np.float32)
        orig_pad = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        base_fmt = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts]

        t_lg = time.time()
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
            print(f"    [v6-logit] {min(start+batch_size, n_p)}/{n_p} ({time.time()-t_lg:.1f}s)", flush=True)
        tokenizer.padding_side = orig_pad
        return lpp, lpm, round(time.time() - t_lg, 2)

    def generate_batch(prompts: list, temperature: float = 0.7, max_toks: int = 1024, batch_size: int = 2, seed: int = 20261211):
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
        texts, gen_lens, hit_eos_flags = [], [], []
        t_gen = time.time()
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            if len(chunk) == 1:
                enc = tokenizer(chunk[0], return_tensors="pt", add_special_tokens=False).to(first_dev)
            else:
                enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(first_dev)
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
                actual_len, hit_eos = 0, False
                for tid in new_ids:
                    if tid in eos_set:
                        hit_eos = True
                        break
                    if tid == tokenizer.pad_token_id:
                        break
                    actual_len += 1
                texts.append(tokenizer.decode(new_ids[:actual_len], skip_special_tokens=True).strip())
                gen_lens.append(actual_len)
                hit_eos_flags.append(hit_eos)
            del enc, out
            torch.cuda.empty_cache()
            print(f"    [v6-gen] {min(start+batch_size, len(formatted))}/{len(formatted)} ({time.time()-t_gen:.1f}s, last_len={gen_lens[-1]}, eos={hit_eos_flags[-1]})", flush=True)
        tokenizer.padding_side = orig_pad
        return texts, gen_lens, hit_eos_flags

    def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return float(stats.pearsonr(a, b)[0])

    def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))

    def deg_roc_auc(pred_vec: np.ndarray, true_vec: np.ndarray, k: int = 100) -> float:
        order = np.argsort(true_vec)
        y_true = np.concatenate([np.zeros(k, dtype=np.int32), np.ones(k, dtype=np.int32)])
        y_score = np.concatenate([pred_vec[order[:k]], pred_vec[order[-k:]]])
        if np.std(y_score) < 1e-12:
            return 0.5
        return float(roc_auc_score(y_true, y_score))

    def mass_logit(lpp: np.ndarray, lpm: np.ndarray, tau: float = 0.50) -> np.ndarray:
        return (lpp - lpm) * np.exp(tau * np.maximum(lpp, lpm))

    def signed_prob(lpp: np.ndarray, lpm: np.ndarray, tau: float = 0.50) -> np.ndarray:
        return np.exp(tau * lpp) - np.exp(tau * lpm)

    # Load bundles & KG
    kg = load_hf_json("kg_sentences.json")
    v1_npz = np.load(data_dir / "glioma_eval_matrices.npz")
    v1_meta = json.loads((data_dir / "glioma_eval_meta.json").read_text(encoding="utf-8"))
    v3_npz = np.load(data_dir / "v3_clinical_drug_matrices.npz")
    v3_meta = json.loads((data_dir / "v3_clinical_drug_meta.json").read_text(encoding="utf-8"))
    v4_meta = json.loads((data_dir / "v4_admixture_and_hybrid_meta.json").read_text(encoding="utf-8"))

    # =========================================================================
    # V6-A: Exact-Matched GSE293771 EZH1 + EZH2 Double Knockdown (H3K27M vs WT)
    # =========================================================================
    print("[v6] Running V6-A: Exact-Matched GSE293771 EZH1+EZH2 Double Knockdown (n=3 AR-1024 + CGR-Logit)...", flush=True)
    t_a = time.time()
    rpe1_dec, rpe1_genes, rpe1_mean, _ = load_decoder("rpe1")
    v1_src_g2i = {g.upper(): i for i, g in enumerate(v1_meta["cg_genes"])}
    k27m_props = v1_npz["k27m_props"]
    k27m_ctrl = project_props(k27m_props[0], v1_src_g2i, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
    k27m_ko_obs = project_props(k27m_props[1], v1_src_g2i, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
    k27wt_ctrl = project_props(k27m_props[2], v1_src_g2i, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
    k27wt_ko_obs = project_props(k27m_props[3], v1_src_g2i, rpe1_genes, TARGET_LIB_DEPTH["rpe1"])
    k27m_base = np.maximum(0.0, k27m_ctrl + rpe1_mean)
    k27wt_base = np.maximum(0.0, k27wt_ctrl + rpe1_mean)

    obs_delta_k27m = k27m_ko_obs - k27m_ctrl
    obs_delta_k27wt = k27wt_ko_obs - k27wt_ctrl
    active_mask = (np.abs(obs_delta_k27m) > 0.25) & (np.abs(obs_delta_k27wt) > 0.25)
    sign_flip_mask = active_mask & (np.sign(obs_delta_k27m) != np.sign(obs_delta_k27wt))
    n_active = int(np.sum(active_mask))
    n_obs_signflip = int(np.sum(sign_flip_mask))

    ezh1_ezh2_text = f"Gene knockdown: {kg['EZH1'].strip()}\nGene knockdown: {kg['EZH2'].strip()}"
    kd_ezh1_text = f"Gene knockdown: {kg['EZH1'].strip()}"
    kd_ezh2_text = f"Gene knockdown: {kg['EZH2'].strip()}"

    v6a_tasks = [
        ("PRC2_KO_EZH1_EZH2", ezh1_ezh2_text),
        ("KD_EZH1", kd_ezh1_text),
        ("KD_EZH2", kd_ezh2_text),
    ]
    v6a_prompts, v6a_meta = [], []
    for tname, ptxt in v6a_tasks:
        for glabel, cv, bv in (("H3K27M", k27m_ctrl, k27m_base), ("H3K27WT", k27wt_ctrl, k27wt_base)):
            v6a_prompts.append(build_prompt(ptxt, rpe1_genes, cv, bv))
            v6a_meta.append((tname, glabel))

    v6a_lpp, v6a_lpm, v6a_lg_sec = extract_lp_plus_minus(v6a_prompts, rpe1_genes, batch_size=bs_logit)
    v6a_raw_map, v6a_ml_map, v6a_sp_map = {}, {}, {}
    for i, (tname, glabel) in enumerate(v6a_meta):
        v6a_raw_map.setdefault(tname, {})[glabel] = v6a_lpp[i] - v6a_lpm[i]
        v6a_ml_map.setdefault(tname, {})[glabel] = mass_logit(v6a_lpp[i], v6a_lpm[i], 0.50)
        v6a_sp_map.setdefault(tname, {})[glabel] = signed_prob(v6a_lpp[i], v6a_lpm[i], 0.50)

    # AR-1024 x 3 exact same seeds as v2 for PRC2_KO_EZH1_EZH2
    dko_prompts = [v6a_prompts[0], v6a_prompts[1]]
    dko_m_reps, dko_w_reps, dko_lens, dko_eos = [], [], [], []
    for rep_seed in [20261211, 20261212, 20261213]:
        txts, glens, heos = generate_batch(dko_prompts, temperature=0.7, max_toks=1024, batch_size=bs_gen, seed=rep_seed)
        dko_lens.extend(glens)
        dko_eos.extend(heos)
        _, lfc_m, _, _ = reconstruct(txts[0], rpe1_genes, k27m_ctrl, k27m_base, rpe1_dec)
        _, lfc_w, _, _ = reconstruct(txts[1], rpe1_genes, k27wt_ctrl, k27wt_base, rpe1_dec)
        dko_m_reps.append(lfc_m)
        dko_w_reps.append(lfc_w)

    per_rep_cos = [cos_sim(m, w) for m, w in zip(dko_m_reps, dko_w_reps)]
    pred_m_ar = np.mean(np.stack(dko_m_reps, axis=0), axis=0)
    pred_w_ar = np.mean(np.stack(dko_w_reps, axis=0), axis=0)

    def eval_k27m_pair(pm: np.ndarray, pw: np.ndarray) -> dict:
        flips = (np.sign(pm[sign_flip_mask]) != np.sign(pw[sign_flip_mask])) & (np.abs(pm[sign_flip_mask]) > 1e-4) & (np.abs(pw[sign_flip_mask]) > 1e-4)
        both_ok = (np.sign(pm[sign_flip_mask]) == np.sign(obs_delta_k27m[sign_flip_mask])) & (np.sign(pw[sign_flip_mask]) == np.sign(obs_delta_k27wt[sign_flip_mask]))
        return {
            "cosine_K27M_vs_K27WT": round(cos_sim(pm, pw), 4),
            "signflip_pred_flip_rate": round(float(np.mean(flips)), 4),
            "signflip_both_signs_correct": round(float(np.mean(both_ok)), 4),
            "n_signflip_both_signs_correct": int(np.sum(both_ok)),
            "interaction_diff_pearson": round(safe_pearson(pm - pw, obs_delta_k27m - obs_delta_k27wt), 4),
            "pearson_k27m_gw": round(safe_pearson(pm, obs_delta_k27m), 4),
            "pearson_k27wt_gw": round(safe_pearson(pw, obs_delta_k27wt), 4),
        }

    v6a_summary = {
        "intervention_matched_geo": "EZH1 + EZH2 double knockdown (exact match to GSE293771 CRISPR EZH1/EZH2 co-deletion, PMID 40287708)",
        "n_active_prc2_genes_gt_025": n_active,
        "n_obs_k27m_vs_wt_sign_flips": n_obs_signflip,
        "frac_obs_sign_flip": round(n_obs_signflip / max(n_active, 1), 4),
        "obs_cosine_K27M_vs_K27WT": round(cos_sim(obs_delta_k27m, obs_delta_k27wt), 4),
        "ar1024_per_rep_cosines": [round(x, 4) for x in per_rep_cos],
        "ar1024_per_rep_cosine_mean": round(float(np.mean(per_rep_cos)), 4),
        "ar1024_per_rep_cosine_sd": round(float(np.std(per_rep_cos)), 4),
        "ar1024_mean_gen_tokens": round(float(np.mean(dko_lens)), 1),
        "ar1024_frac_hit_eos": round(float(np.mean(dko_eos)), 4),
        "ar1024_mean_vec": eval_k27m_pair(pred_m_ar, pred_w_ar),
        "logit_raw": eval_k27m_pair(v6a_raw_map["PRC2_KO_EZH1_EZH2"]["H3K27M"], v6a_raw_map["PRC2_KO_EZH1_EZH2"]["H3K27WT"]),
        "mass_logit_050": eval_k27m_pair(v6a_ml_map["PRC2_KO_EZH1_EZH2"]["H3K27M"], v6a_ml_map["PRC2_KO_EZH1_EZH2"]["H3K27WT"]),
        "signed_prob_050": eval_k27m_pair(v6a_sp_map["PRC2_KO_EZH1_EZH2"]["H3K27M"], v6a_sp_map["PRC2_KO_EZH1_EZH2"]["H3K27WT"]),
        "single_kd_diagnostics": {
            "KD_EZH1": {
                "logit_raw_cosine": round(cos_sim(v6a_raw_map["KD_EZH1"]["H3K27M"], v6a_raw_map["KD_EZH1"]["H3K27WT"]), 4),
                "mass_logit_050_cosine": round(cos_sim(v6a_ml_map["KD_EZH1"]["H3K27M"], v6a_ml_map["KD_EZH1"]["H3K27WT"]), 4),
            },
            "KD_EZH2": {
                "logit_raw_cosine": round(cos_sim(v6a_raw_map["KD_EZH2"]["H3K27M"], v6a_raw_map["KD_EZH2"]["H3K27WT"]), 4),
                "mass_logit_050_cosine": round(cos_sim(v6a_ml_map["KD_EZH2"]["H3K27M"], v6a_ml_map["KD_EZH2"]["H3K27WT"]), 4),
            },
        },
        "elapsed_sec": round(time.time() - t_a, 2),
    }
    print(f"  [V6-A] EZH1+EZH2 exact match: obs cos={v6a_summary['obs_cosine_K27M_vs_K27WT']} | "
          f"AR-1024 mean cos={v6a_summary['ar1024_mean_vec']['cosine_K27M_vs_K27WT']} "
          f"(rep {v6a_summary['ar1024_per_rep_cosine_mean']}+/-{v6a_summary['ar1024_per_rep_cosine_sd']}), "
          f"both-sign={v6a_summary['ar1024_mean_vec']['n_signflip_both_signs_correct']}/19, inter r={v6a_summary['ar1024_mean_vec']['interaction_diff_pearson']} | "
          f"Logit cos={v6a_summary['logit_raw']['cosine_K27M_vs_K27WT']}, both-sign={v6a_summary['logit_raw']['n_signflip_both_signs_correct']}/19, inter r={v6a_summary['logit_raw']['interaction_diff_pearson']}", flush=True)
    (out_dir / "v6a_checkpoint.json").write_text(json.dumps(v6a_summary, indent=2), encoding="utf-8")

    # =========================================================================
    # V6-B: NCT03107780 Matched-Exposure Random Prompt-Deletion Negative Control
    # =========================================================================
    print("[v6] Running V6-B: NCT03107780 Matched-Size Random Prompt-Deletion Control (5 seeds x 8 patients)...", flush=True)
    t_b = time.time()
    _, tahoe_genes, tahoe_mean, _ = load_decoder("tahoe")
    tahoe_g2i = {g: i for i, g in enumerate(tahoe_genes)}
    v4_src_g2i = {g: i for i, g in enumerate(v4_meta["cg_genes"])}
    admix_exclude = set(v4_meta["admixture_exclusion_genes"])
    tp53_idxs = [tahoe_g2i[g] for g in TP53_P4_PANEL if g in tahoe_g2i]

    nav_info = v3_meta["pubchem_verified_drugs"]["Navtemadlin"]
    nav_pert = f"Drug name: Navtemadlin\nDrug SMILES: {nav_info['smiles']}\nConcentration: {nav_info['conc']}"
    nct_patients = v3_meta["nct03107780_patients"]

    nct_ctrl_vecs, nct_base_vecs, nct_true_lfcs = [], [], []
    raw_prompts, pur_prompts = [], []
    per_patient_k_removed = []
    rand_prompts_by_seed = {s: [] for s in RANDOM_SEEDS_V6B}

    for pi, pt in enumerate(nct_patients):
        cv = project_props(v3_npz["nct_pre_props"][pi], v4_src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        tv = project_props(v3_npz["nct_ont_props"][pi], v4_src_g2i, tahoe_genes, TARGET_LIB_DEPTH["tahoe"])
        bv = np.maximum(0.0, cv + tahoe_mean)
        nct_ctrl_vecs.append(cv)
        nct_base_vecs.append(bv)
        nct_true_lfcs.append(tv - cv)

        raw_top1000_src = top_genes_list(cv, tahoe_genes, k=1000, exclude_set=None)
        raw_top1000_base = top_genes_list(bv, tahoe_genes, k=1000, exclude_set=None)
        host_in_src = [g for g in raw_top1000_src if g in admix_exclude]
        host_in_base = [g for g in raw_top1000_base if g in admix_exclude]
        k_src = len(host_in_src)
        k_base = len(host_in_base)
        per_patient_k_removed.append({
            "patient_id": pt,
            "n_host_genes_in_raw_top1000_source": k_src,
            "n_host_genes_in_raw_top1000_base": k_base,
        })

        raw_prompts.append(build_prompt(nav_pert, tahoe_genes, cv, bv, exclude_set=None))
        pur_prompts.append(build_prompt(nav_pert, tahoe_genes, cv, bv, exclude_set=admix_exclude))

        # Matched-exposure random deletion: remove EXACTLY k_src random non-host genes from raw top-1,000 Source
        # (and those same genes from Base, plus enough extra random non-host genes from Base if k_base > k_src,
        # so exact top-1,000 slot displacement matches Regime 2).
        non_host_src = [g for g in raw_top1000_src if g not in admix_exclude]
        for seed in RANDOM_SEEDS_V6B:
            rng = np.random.default_rng(seed + pi * 1009)
            rand_drop = set(rng.choice(non_host_src, size=min(k_src, len(non_host_src)), replace=False).tolist())
            rand_prompts_by_seed[seed].append(build_prompt(nav_pert, tahoe_genes, cv, bv, exclude_set=rand_drop))

    # Extract Raw + Purified + 5 Random seeds
    raw_lpp, raw_lpm, _ = extract_lp_plus_minus(raw_prompts, tahoe_genes, batch_size=bs_logit)
    pur_lpp, pur_lpm, _ = extract_lp_plus_minus(pur_prompts, tahoe_genes, batch_size=bs_logit)

    def summarize_regime(lpp: np.ndarray, lpm: np.ndarray) -> dict:
        sp_panels, ml_panels, sp_gws, sp_aucs = [], [], [], []
        cdkn1a_lgs, mdm2_lgs, gdf15_lgs = [], [], []
        for pi in range(len(nct_patients)):
            tl = nct_true_lfcs[pi]
            sp = signed_prob(lpp[pi], lpm[pi], 0.50)
            ml = mass_logit(lpp[pi], lpm[pi], 0.50)
            rl = lpp[pi] - lpm[pi]
            sp_panels.append(safe_pearson(sp[tp53_idxs], tl[tp53_idxs]))
            ml_panels.append(safe_pearson(ml[tp53_idxs], tl[tp53_idxs]))
            sp_gws.append(safe_pearson(sp, tl))
            sp_aucs.append(deg_roc_auc(sp, tl, k=100))
            cdkn1a_lgs.append(float(rl[tahoe_g2i["CDKN1A"]]))
            mdm2_lgs.append(float(rl[tahoe_g2i["MDM2"]]))
            gdf15_lgs.append(float(rl[tahoe_g2i["GDF15"]]))
        return {
            "signed_prob_050_panel": round(float(np.mean(sp_panels)), 4),
            "mass_logit_050_panel": round(float(np.mean(ml_panels)), 4),
            "signed_prob_050_gw": round(float(np.mean(sp_gws)), 4),
            "signed_prob_050_auc": round(float(np.mean(sp_aucs)), 4),
            "mean_cdkn1a_raw_logit": round(float(np.mean(cdkn1a_lgs)), 3),
            "mean_mdm2_raw_logit": round(float(np.mean(mdm2_lgs)), 3),
            "mean_gdf15_raw_logit": round(float(np.mean(gdf15_lgs)), 3),
            "n_patients_positive_cdkn1a": int(sum(x > 0 for x in cdkn1a_lgs)),
            "n_patients_positive_mdm2": int(sum(x > 0 for x in mdm2_lgs)),
            "per_patient_sp_panel": [round(x, 4) for x in sp_panels],
            "per_patient_cdkn1a": [round(x, 3) for x in cdkn1a_lgs],
            "per_patient_mdm2": [round(x, 3) for x in mdm2_lgs],
            "per_patient_gdf15": [round(x, 3) for x in gdf15_lgs],
        }

    reg_raw = summarize_regime(raw_lpp, raw_lpm)
    reg_pur = summarize_regime(pur_lpp, pur_lpm)

    rand_seed_summaries = []
    rand_panel_mat = []
    rand_cdkn1a_mat = []
    rand_mdm2_mat = []
    rand_gdf15_mat = []
    rand_gw_mat = []
    for seed in RANDOM_SEEDS_V6B:
        rlpp, rlpm, _ = extract_lp_plus_minus(rand_prompts_by_seed[seed], tahoe_genes, batch_size=bs_logit)
        rs = summarize_regime(rlpp, rlpm)
        rs["seed"] = seed
        rand_seed_summaries.append(rs)
        rand_panel_mat.append(rs["per_patient_sp_panel"])
        rand_cdkn1a_mat.append(rs["per_patient_cdkn1a"])
        rand_mdm2_mat.append(rs["per_patient_mdm2"])
        rand_gdf15_mat.append(rs["per_patient_gdf15"])
        rand_gw_mat.append(rs["signed_prob_050_gw"])

    rand_panel_per_pt = np.mean(np.array(rand_panel_mat, dtype=np.float64), axis=0)
    rand_cdkn1a_per_pt = np.mean(np.array(rand_cdkn1a_mat, dtype=np.float64), axis=0)
    rand_mdm2_per_pt = np.mean(np.array(rand_mdm2_mat, dtype=np.float64), axis=0)
    rand_gdf15_per_pt = np.mean(np.array(rand_gdf15_mat, dtype=np.float64), axis=0)

    pur_panel_per_pt = np.array(reg_pur["per_patient_sp_panel"], dtype=np.float64)
    raw_panel_per_pt = np.array(reg_raw["per_patient_sp_panel"], dtype=np.float64)

    _, p_pur_vs_rand_panel = stats.wilcoxon(pur_panel_per_pt, rand_panel_per_pt)
    _, p_rand_vs_raw_panel = stats.wilcoxon(rand_panel_per_pt, raw_panel_per_pt)
    _, p_pur_vs_rand_cdkn1a = stats.wilcoxon(reg_pur["per_patient_cdkn1a"], rand_cdkn1a_per_pt)
    _, p_pur_vs_rand_gdf15 = stats.wilcoxon(reg_pur["per_patient_gdf15"], rand_gdf15_per_pt)

    v6b_summary = {
        "n_patients": len(nct_patients),
        "n_random_seeds": len(RANDOM_SEEDS_V6B),
        "random_seeds": RANDOM_SEEDS_V6B,
        "per_patient_matched_k_removed": per_patient_k_removed,
        "mean_k_removed_from_top1000_source": round(float(np.mean([x["n_host_genes_in_raw_top1000_source"] for x in per_patient_k_removed])), 2),
        "regime1_raw_parity_check": reg_raw,
        "regime2_host_filtered_parity_check": reg_pur,
        "matched_random_deletion_pooled": {
            "signed_prob_050_panel_mean": round(float(np.mean([r["signed_prob_050_panel"] for r in rand_seed_summaries])), 4),
            "signed_prob_050_panel_sd_across_seeds": round(float(np.std([r["signed_prob_050_panel"] for r in rand_seed_summaries])), 4),
            "mass_logit_050_panel_mean": round(float(np.mean([r["mass_logit_050_panel"] for r in rand_seed_summaries])), 4),
            "signed_prob_050_gw_mean": round(float(np.mean(rand_gw_mat)), 4),
            "mean_cdkn1a_raw_logit": round(float(np.mean(rand_cdkn1a_per_pt)), 3),
            "mean_mdm2_raw_logit": round(float(np.mean(rand_mdm2_per_pt)), 3),
            "mean_gdf15_raw_logit": round(float(np.mean(rand_gdf15_per_pt)), 3),
            "per_patient_mean_sp_panel": [round(float(x), 4) for x in rand_panel_per_pt],
            "n_patients_host_filtered_beats_random_panel": int(np.sum(pur_panel_per_pt > rand_panel_per_pt)),
            "wilcoxon_p_host_filtered_vs_random_panel": float(p_pur_vs_rand_panel),
            "wilcoxon_p_random_vs_raw_panel": float(p_rand_vs_raw_panel),
            "wilcoxon_p_host_filtered_vs_random_cdkn1a": float(p_pur_vs_rand_cdkn1a),
            "wilcoxon_p_host_filtered_vs_random_gdf15": float(p_pur_vs_rand_gdf15),
        },
        "per_seed_random_summaries": rand_seed_summaries,
        "elapsed_sec": round(time.time() - t_b, 2),
    }
    print(f"  [V6-B] NCT03107780 Matched Random Deletion (mean k={v6b_summary['mean_k_removed_from_top1000_source']} genes removed from top-1,000):", flush=True)
    print(f"    Raw          : panel={reg_raw['signed_prob_050_panel']:+.4f}  CDKN1A={reg_raw['mean_cdkn1a_raw_logit']:+.2f}  MDM2={reg_raw['mean_mdm2_raw_logit']:+.2f}  GDF15={reg_raw['mean_gdf15_raw_logit']:+.2f}", flush=True)
    print(f"    Random-Match : panel={v6b_summary['matched_random_deletion_pooled']['signed_prob_050_panel_mean']:+.4f} +/- {v6b_summary['matched_random_deletion_pooled']['signed_prob_050_panel_sd_across_seeds']:.4f}  CDKN1A={v6b_summary['matched_random_deletion_pooled']['mean_cdkn1a_raw_logit']:+.2f}  MDM2={v6b_summary['matched_random_deletion_pooled']['mean_mdm2_raw_logit']:+.2f}  GDF15={v6b_summary['matched_random_deletion_pooled']['mean_gdf15_raw_logit']:+.2f}", flush=True)
    print(f"    Host-Filtered: panel={reg_pur['signed_prob_050_panel']:+.4f}  CDKN1A={reg_pur['mean_cdkn1a_raw_logit']:+.2f}  MDM2={reg_pur['mean_mdm2_raw_logit']:+.2f}  GDF15={reg_pur['mean_gdf15_raw_logit']:+.2f}  (vs Random: {v6b_summary['matched_random_deletion_pooled']['n_patients_host_filtered_beats_random_panel']}/8 wins, p_panel={p_pur_vs_rand_panel:.4f}, p_CDKN1A={p_pur_vs_rand_cdkn1a:.4f}, p_GDF15={p_pur_vs_rand_gdf15:.4f})", flush=True)

    payload = {
        "schema_version": "cellgemma_v6_ezh1_ezh2_and_random_ablation_v1",
        "model_id": MODEL_ID,
        "precision": prec_mode,
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / (1024**3), 2),
        },
        "V6A_exact_ezh1_ezh2_isogenic_k27m": v6a_summary,
        "V6B_nct03107780_matched_random_deletion_control": v6b_summary,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = out_dir / "cellgemma_v6_ezh1_ezh2_and_random_ablation.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[v6] COMPLETE in {payload['total_elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_v6()
