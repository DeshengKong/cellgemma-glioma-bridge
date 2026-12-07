#!/usr/bin/env python3
"""
Step 8: Read-only preparation of the v4 causal admixture-purification, 7-GSC + 1-HBMEC
independent MDM2i replication (GSE291870), and genome-wide surgical GBM Multiome
cis-ATAC chromatin prior bundle aligned to CellGemma's 19,720 canonical HGNC genes.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GLIO_ROOT = ROOT.parent
OUT_NPZ = ROOT / "results" / "v4_admixture_and_hybrid_matrices.npz"
OUT_META = ROOT / "results" / "v4_admixture_and_hybrid_meta.json"


def normalize_props(vec: np.ndarray) -> np.ndarray:
    v = np.maximum(vec, 0.0)
    s = float(v.sum())
    return (v / max(s, 1e-12)).astype(np.float32)


def main() -> None:
    tahoe_md = json.loads((ROOT / "docs" / "tahoe_mean_delta_global.json").read_text(encoding="utf-8"))
    cg_genes = [g.upper() for g in tahoe_md.keys()]
    cg_idx = {g: i for i, g in enumerate(cg_genes)}
    n_cg = len(cg_genes)

    # 1. GSE291870: 7 independent human TP53-WT GBM GSCs + 1 normal HBMEC endothelial line (DMSO vs MDM2i)
    p_rb = GLIO_ROOT / "gbm-refugebreak-p53-study" / "raw_cache"
    meta_df = pd.read_csv(p_rb / "gse291870_sample_meta.csv")
    expr_df = pd.read_parquet(p_rb / "gse291870_log2cpm.parquet")
    expr_df.index = [str(g).strip().upper() for g in expr_df.index]
    # Convert log2(CPM+1) back to linear CPM for exact CellGemma library-size projection
    cpm_df = np.maximum(0.0, np.power(2.0, expr_df.to_numpy(dtype=np.float64)) - 1.0)
    col_to_i = {c: i for i, c in enumerate(expr_df.columns)}

    lines_info = []
    for line_name, grp in meta_df.groupby("donor_line", sort=False):
        dmso_cols = [col_to_i[s] for s in grp[grp["condition"] == "DMSO"]["sample_id"] if s in col_to_i]
        mdm2_cols = [col_to_i[s] for s in grp[grp["condition"] == "MDM2i"]["sample_id"] if s in col_to_i]
        ctype = str(grp["cell_type"].iloc[0])
        lines_info.append((line_name, ctype, dmso_cols, mdm2_cols))

    gse291870_ctrl = np.zeros((len(lines_info), n_cg), dtype=np.float32)
    gse291870_mdm2 = np.zeros((len(lines_info), n_cg), dtype=np.float32)
    matched_291870 = 0
    for row_i, gsym in enumerate(expr_df.index):
        gi = cg_idx.get(gsym)
        if gi is None:
            continue
        matched_291870 += 1
        row_vals = cpm_df[row_i]
        for li, (_, _, dcols, mcols) in enumerate(lines_info):
            gse291870_ctrl[li, gi] += float(np.mean(row_vals[dcols]))
            gse291870_mdm2[li, gi] += float(np.mean(row_vals[mcols]))
    for li in range(len(lines_info)):
        gse291870_ctrl[li] = normalize_props(gse291870_ctrl[li])
        gse291870_mdm2[li] = normalize_props(gse291870_mdm2[li])

    # 2. Genome-wide Surgical GBM Multiome cis-ATAC Chromatin Priors (V5_discovery_gene_chromatin_priors.csv)
    p_v5 = GLIO_ROOT / "gbm-p53-admixture-chromatin-v5" / "results"
    pr_open = np.zeros(n_cg, dtype=np.float32)
    di_ac = np.zeros(n_cg, dtype=np.float32)
    di_opc = np.zeros(n_cg, dtype=np.float32)
    di_ac_minus_opc = np.zeros(n_cg, dtype=np.float32)
    matched_atac = 0
    with (p_v5 / "V5_discovery_gene_chromatin_priors.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gi = cg_idx.get(row["gene"].strip().upper())
            if gi is None:
                continue
            pr_open[gi] = float(row["pr_open_strict_cnv"])
            di_ac[gi] = float(row["di_AC_strict_cnv"])
            di_opc[gi] = float(row["di_OPC_strict_cnv"])
            di_ac_minus_opc[gi] = float(row["di_AC_minus_OPC_strict_cnv"])
            matched_atac += 1

    # 3. Curated Non-Malignant Host-Brain Admixture Exclusion Panel from V5_M1_executed_gene_sets_manifest.csv
    admix_genes = set()
    with (p_v5 / "V5_M1_executed_gene_sets_manifest.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["gene_set_name"] in {
                "Mature_Euploid_Myelin",
                "Host_Candidate_Astrocyte_Panel",
                "Cortical_Neuron_Panel",
            }:
                for g in row["executed_genes_GSE280951"].split(";"):
                    if g.strip():
                        admix_genes.add(g.strip().upper())
    # Add canonical non-malignant CNS immune/microglia/vascular/erythroid surgical contaminants
    admix_genes.update([
        "C1QA", "C1QB", "C1QC", "CSF1R", "CX3CR1", "CD68", "CD74", "TREM2", "TYROBP", "AIF1", "PTPRC",
        "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "HLA-DQA1", "HLA-DQB1", "ITGAM", "P2RY12", "TMEM119",
        "CLDN5", "PECAM1", "VWF", "FLT1", "KDR", "ESAM", "CDH5", "TIE1", "ENG", "ACTA2", "PDGFRB", "RGS5",
        "HBA1", "HBA2", "HBB", "HBD", "CD3D", "CD3E", "CD8A", "MS4A1", "LYZ", "S100A8", "S100A9", "FCER1G",
        "LAPTM5", "SPI1", "CD14", "CD163", "MRC1", "MSR1", "VSIG4", "C3", "C1R", "C1S", "APOE", "SPP1",
        "PLP1", "MBP", "MOG", "MOBP", "MAG", "CNP", "CLDN11", "OPALIN", "MYRF", "ERMN", "FA2H", "TF",
        "SNAP25", "SYT1", "RBFOX3", "SLC17A7", "CAMK2A", "NRGN", "SYN1", "SYN2", "GAD1", "GAD2", "NEFL", "NEFM",
        "NEFH", "GRIN1", "GRIN2A", "GRIN2B", "SLC1A2", "AQP4", "ALDH1L1", "GLUL", "GJA1", "GFAP", "S100B",
        "MALAT1", "MT-CO1", "MT-CO2", "MT-CO3", "MT-ND1", "MT-ND2", "MT-ND3", "MT-ND4", "MT-ND4L", "MT-ND5",
        "MT-ND6", "MT-CYB", "MT-ATP6", "MT-ATP8",
    ])

    # 4. Per-patient NCT03107780 observed admixture shift metadata
    nct_shifts = list(csv.DictReader((p_v5 / "V5_M1_nct03107780_8pair_patient_shifts.csv").open(encoding="utf-8")))

    np.savez_compressed(
        OUT_NPZ,
        gse291870_ctrl_props=gse291870_ctrl,
        gse291870_mdm2_props=gse291870_mdm2,
        cis_atac_pr_open=pr_open,
        cis_atac_di_ac=di_ac,
        cis_atac_di_opc=di_opc,
        cis_atac_di_ac_minus_opc=di_ac_minus_opc,
    )

    meta = {
        "cg_genes": cg_genes,
        "gse291870_lines": [{"line": a, "cell_type": b} for a, b, _, _ in lines_info],
        "matched_gse291870_genes": matched_291870,
        "matched_cis_atac_genes": matched_atac,
        "admixture_exclusion_genes": sorted(admix_genes),
        "nct03107780_patient_shifts": nct_shifts,
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.2f} MB) and {OUT_META}")
    print(f"  GSE291870 lines: {len(lines_info)} ({sum(1 for _, c, _, _ in lines_info if 'GSC' in c)} TP53-WT GBM GSCs + 1 HBMEC), matched {matched_291870}/{n_cg} genes")
    print(f"  Genome-wide surgical GBM Multiome cis-ATAC matched: {matched_atac}/{n_cg} genes")
    print(f"  Curated non-malignant surgical admixture exclusion genes: {len(admix_genes)}")


if __name__ == "__main__":
    main()
