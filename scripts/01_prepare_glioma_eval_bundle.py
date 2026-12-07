#!/usr/bin/env python3
"""
Step 1: Read-only extraction of real human glioma baseline & paired post-perturbation
transcriptomic profiles from locked GlioState caches, aligned to CellGemma's canonical
protein-coding HGNC vocabulary so Colab GPU inference can apply exact Table M.4
library-size normalization + log1p per decoder.
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GLIO_ROOT = ROOT.parent
NPZ_PATH = ROOT / "results" / "glioma_eval_matrices.npz"
META_PATH = ROOT / "results" / "glioma_eval_meta.json"


def main() -> None:
    NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    tahoe_md = json.loads((ROOT / "docs" / "tahoe_mean_delta_global.json").read_text(encoding="utf-8"))
    cg_genes = [g.upper() for g in tahoe_md.keys()]
    cg_idx = {g: i for i, g in enumerate(cg_genes)}
    n_cg = len(cg_genes)

    # 1. Load GSE185213 (27 human surgical GBM organoid patients x 5 conditions = 135 samples)
    fp_gbo = GLIO_ROOT / "gbm-immunobridge-cart-study" / "raw_cache" / "GSE185213_RNAseq_counts.txt.gz"
    with gzip.open(fp_gbo, "rt", encoding="utf-8") as f:
        raw_header = f.readline().rstrip("\r\n").split("\t")
        header = raw_header[1:] if raw_header[0] == "" else raw_header
        n_samples = len(header)
        gbo_counts = np.zeros((n_cg, n_samples), dtype=np.float32)
        matched_gbo = 0
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != n_samples + 1:
                continue
            g = parts[0].strip().upper()
            idx = cg_idx.get(g)
            if idx is not None:
                gbo_counts[idx] += np.array([float(x) for x in parts[1:]], dtype=np.float32)
                matched_gbo += 1

    col_map = {c: i for i, c in enumerate(header)}
    patients = sorted({c.split(".")[0] for c in header if f"{c.split('.')[0]}.CD19M" in col_map and f"{c.split('.')[0]}.IFNg" in col_map})

    gbo_ctrl_props = np.zeros((len(patients), n_cg), dtype=np.float32)
    gbo_ifng_props = np.zeros((len(patients), n_cg), dtype=np.float32)
    gbo_cart_props = np.zeros((len(patients), n_cg), dtype=np.float32)
    gbo_anti_props = np.zeros((len(patients), n_cg), dtype=np.float32)

    for pi, pt in enumerate(patients):
        for cond, dst in [
            ("CD19M", gbo_ctrl_props),
            ("IFNg", gbo_ifng_props),
            ("806M", gbo_cart_props),
            ("antiIFNg", gbo_anti_props),
        ]:
            v = gbo_counts[:, col_map[f"{pt}.{cond}"]]
            s = float(v.sum())
            dst[pi] = v / max(s, 1.0)

    # 2. Load GSE293771 (isogenic SF8628_K27M vs SF8628_K27WT +/- PRC2KO)
    fp_k27m = GLIO_ROOT / "dmg-h3k27m-virtualcell-study" / "raw_cache" / "GSE293771_AverageTPMcounts_afterScaling_allGenes.csv.gz"
    with gzip.open(fp_k27m, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        k_header = next(reader)[1:]
        k_counts = np.zeros((n_cg, len(k_header)), dtype=np.float32)
        matched_k = 0
        for row in reader:
            if not row:
                continue
            g = row[0].strip().upper()
            idx = cg_idx.get(g)
            if idx is not None:
                k_counts[idx] += np.array([float(x) for x in row[1:]], dtype=np.float32)
                matched_k += 1

    k_col_map = {c: i for i, c in enumerate(k_header)}
    k_names = ["SF8628_K27M", "SF8628_K27M_PRC2KO", "SF8628_K27WT", "SF8628-K27WT_PRC2KO"]
    k27m_props = np.zeros((len(k_names), n_cg), dtype=np.float32)
    for ki, cname in enumerate(k_names):
        v = k_counts[:, k_col_map[cname]]
        k27m_props[ki] = v / max(float(v.sum()), 1.0)

    # 3. Load 30-locus GSE290547 Multiome cis-chromatin priors & NeuroVasc-BBB 26 drugs
    synapse_csv = GLIO_ROOT / "gbm-immunobridge-cart-study" / "results" / "E3A_gse185213_locus_chromatin_vs_inducibility.csv"
    synapse_30 = list(csv.DictReader(synapse_csv.open(encoding="utf-8")))

    bbb_csv = GLIO_ROOT / "gbm-neurovasc-bbb-study" / "results" / "E3_krogh_radial_penetration_26drugs.csv"
    bbb_26 = list(csv.DictReader(bbb_csv.open(encoding="utf-8")))

    enh_csv = GLIO_ROOT / "gbm-vcc2026-chromatin-transfer" / "results" / "M2_u87mg_vs_patient_gbm_enhancer_coverage.csv"
    enh_cov = list(csv.DictReader(enh_csv.open(encoding="utf-8")))

    np.savez_compressed(
        NPZ_PATH,
        gbo_ctrl_props=gbo_ctrl_props,
        gbo_ifng_props=gbo_ifng_props,
        gbo_cart_props=gbo_cart_props,
        gbo_anti_props=gbo_anti_props,
        k27m_props=k27m_props,
    )

    meta = {
        "cg_genes": cg_genes,
        "gbo_patients": patients,
        "k27m_conditions": k_names,
        "matched_gbo_rows": matched_gbo,
        "matched_k27m_rows": matched_k,
        "synapse_30_priors": synapse_30,
        "neurovasc_bbb_26drugs": bbb_26,
        "p4_enhancer_coverage": enh_cov,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Saved {NPZ_PATH} ({NPZ_PATH.stat().st_size / 1e6:.2f} MB) and {META_PATH} ({META_PATH.stat().st_size / 1e6:.2f} MB)")
    print(f"  Canonical CellGemma genes: {n_cg} (matched {matched_gbo} in GSE185213, {matched_k} in GSE293771)")
    print(f"  GSE185213 paired patients: {len(patients)}")


if __name__ == "__main__":
    main()
