#!/usr/bin/env python3
"""
Step 5: Read-only extraction of real human clinical/ex-vivo glioma drug-perturbation
cohorts aligned to CellGemma's canonical 19,720 HGNC gene vocabulary:
  1. NCT03107780 Clinical Surgical GBM Trial (GSE280951): 8 paired TP53-WT patients
     (pre-treatment vs on-treatment oral Navtemadlin / AMG-232, MDM2 inhibitor).
  2. GSE280891 3D Patient-Derived Gliomaspheres (BT145 & BT286): DMSO vs Navtemadlin (n=3 reps).
  3. DIPGXIII Pediatric H3.3K27M DMG (GSM3003393-3404): DMSO vs Entinostat (HDAC1/3i)
     vs Corin (novel bifunctional HDAC1/LSD1i) (n=3 reps each).
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GLIO_ROOT = ROOT.parent
OUT_NPZ = ROOT / "results" / "v3_clinical_drug_matrices.npz"
OUT_META = ROOT / "results" / "v3_clinical_drug_meta.json"


def normalize_props(vec: np.ndarray) -> np.ndarray:
    s = float(np.sum(np.maximum(vec, 0.0)))
    return np.maximum(vec, 0.0) / max(s, 1e-12)


def main() -> None:
    tahoe_md = json.loads((ROOT / "docs" / "tahoe_mean_delta_global.json").read_text(encoding="utf-8"))
    cg_genes = [g.upper() for g in tahoe_md.keys()]
    cg_idx = {g: i for i, g in enumerate(cg_genes)}
    n_cg = len(cg_genes)

    # 1. GSE280951: 8 paired TP53-WT surgical GBM patients (pre vs onT oral Navtemadlin / AMG-232)
    p_p53 = GLIO_ROOT / "gbm-p53-admixture-chromatin-v5" / "inputs_frozen"
    f_nct = p_p53 / "GSE280951_normalizedcounts_AMG232_batches12and3_filteredbyp53wtpairs.csv.gz"
    nct_pairs = [
        ("6714", "6714pre", "6714onT"),
        ("7059", "7059pre", "7059onT"),
        ("7259", "7259pre", "7259onT"),
        ("8420", "8420pre", "8420onT"),
        ("0762", "0762pre", "0762onT"),
        ("0120", "0120Apre", "0120onT"),
        ("0121", "0121Apre", "0121onT"),
        ("0059", "0059pre", "0059onT"),
    ]
    with gzip.open(f_nct, "rt", encoding="utf-8") as f:
        r = csv.reader(f)
        hdr = next(r)
        col = {c: i for i, c in enumerate(hdr)}
        nct_pre = np.zeros((len(nct_pairs), n_cg), dtype=np.float32)
        nct_ont = np.zeros((len(nct_pairs), n_cg), dtype=np.float32)
        matched_nct = 0
        for row in r:
            if not row:
                continue
            gi = cg_idx.get(row[0].strip().upper())
            if gi is None:
                continue
            matched_nct += 1
            for pi, (_, c_pre, c_ont) in enumerate(nct_pairs):
                nct_pre[pi, gi] += float(row[col[c_pre]])
                nct_ont[pi, gi] += float(row[col[c_ont]])
    for pi in range(len(nct_pairs)):
        nct_pre[pi] = normalize_props(nct_pre[pi])
        nct_ont[pi] = normalize_props(nct_ont[pi])

    # 2. GSE280891: 3D gliomaspheres BT145 & BT286 (DMSO vs AMG-232, mean of 3 replicates)
    gs_names = ["BT145", "BT286"]
    gs_ctrl = np.zeros((2, n_cg), dtype=np.float32)
    gs_amg = np.zeros((2, n_cg), dtype=np.float32)
    matched_gs = {}
    for gi_idx, model_name in enumerate(gs_names):
        fn = p_p53 / f"GSE280891_normalizedfilteredcounts_AMG232_{model_name}.csv.gz"
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            r = csv.reader(f)
            hdr = next(r)
            dmso_cols = [i for i, c in enumerate(hdr) if "DMSO" in c]
            amg_cols = [i for i, c in enumerate(hdr) if "AMG" in c]
            m_cnt = 0
            for row in r:
                if not row:
                    continue
                idx = cg_idx.get(row[0].strip().upper())
                if idx is None:
                    continue
                m_cnt += 1
                gs_ctrl[gi_idx, idx] += float(np.mean([float(row[c]) for c in dmso_cols]))
                gs_amg[gi_idx, idx] += float(np.mean([float(row[c]) for c in amg_cols]))
        gs_ctrl[gi_idx] = normalize_props(gs_ctrl[gi_idx])
        gs_amg[gi_idx] = normalize_props(gs_amg[gi_idx])
        matched_gs[model_name] = m_cnt

    # 3. DIPGXIII Pediatric H3.3K27M DMG: DMSO vs Entinostat vs Corin (3 replicates each)
    p_dmg = GLIO_ROOT / "dmg-h3k27m-virtualcell-study" / "raw_cache"
    dmg_groups = {
        "DMSO": [
            "GSM3003393_DIPGXIIII_DMSO_A_rawcounts.txt.gz",
            "GSM3003394_DIPGXIIII_DMSO_B_rawcounts.txt.gz",
            "GSM3003395_DIPGXIIII_DMSO_C_rawcounts.txt.gz",
        ],
        "Entinostat": [
            "GSM3003399_DIPGXIIII_entinostat_A_rawcounts.txt.gz",
            "GSM3003400_DIPGXIIII_entinostat_B_rawcounts.txt.gz",
            "GSM3003401_DIPGXIIII_entinostat_C_rawcounts.txt.gz",
        ],
        "Corin": [
            "GSM3003402_DIPGXIIII_CORIN_A_rawcounts.txt.gz",
            "GSM3003403_DIPGXIIII_CORIN_B_rawcounts.txt.gz",
            "GSM3003404_DIPGXIIII_CORIN_C_rawcounts.txt.gz",
        ],
    }
    dmg_props = {}
    matched_dmg = {}
    for grp, fnames in dmg_groups.items():
        acc = np.zeros(n_cg, dtype=np.float64)
        for fn in fnames:
            rep_v = np.zeros(n_cg, dtype=np.float64)
            m_cnt = 0
            with gzip.open(p_dmg / fn, "rt", encoding="utf-8") as f:
                _ = f.readline()  # header line (e.g. DMSO_A)
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 2:
                        continue
                    idx = cg_idx.get(parts[0].strip().upper())
                    if idx is not None:
                        rep_v[idx] += float(parts[1])
                        m_cnt += 1
            acc += normalize_props(rep_v)
            matched_dmg[grp] = m_cnt
        dmg_props[grp] = (acc / len(fnames)).astype(np.float32)

    np.savez_compressed(
        OUT_NPZ,
        nct_pre_props=nct_pre,
        nct_ont_props=nct_ont,
        gs_ctrl_props=gs_ctrl,
        gs_amg_props=gs_amg,
        dipg_dmso_props=dmg_props["DMSO"],
        dipg_entinostat_props=dmg_props["Entinostat"],
        dipg_corin_props=dmg_props["Corin"],
    )

    meta = {
        "cg_genes": cg_genes,
        "nct03107780_patients": [p[0] for p in nct_pairs],
        "matched_nct_genes": matched_nct,
        "gliomasphere_models": gs_names,
        "matched_gs_genes": matched_gs,
        "dipgxiii_conditions": ["DMSO", "Entinostat", "Corin"],
        "matched_dipg_genes": matched_dmg,
        "pubchem_verified_drugs": {
            "Navtemadlin": {
                "cid": 58573469,
                "smiles": "CC(C)C(CS(=O)(=O)C(C)C)N1C(C(CC(C1=O)(C)CC(=O)O)C2=CC(=CC=C2)Cl)C3=CC=C(C=C3)Cl",
                "conc": "1.0 uM",
                "target": "MDM2",
            },
            "Entinostat": {
                "cid": 4261,
                "smiles": "C1=CC=C(C(=C1)N)NC(=O)C2=CC=C(C=C2)CNC(=O)OCC3=CN=CC=C3",
                "conc": "1.0 uM",
                "target": "HDAC1/3",
            },
            "Corin": {
                "cid": 134828251,
                "smiles": "C1C(C1N)C2=CC=C(C=C2)NC(=O)CCCC3=CC=C(C=C3)C(=O)NC4=CC=CC=C4N",
                "conc": "1.0 uM",
                "target": "HDAC1/LSD1_Dual_Unseen",
            },
        },
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.2f} MB) and {OUT_META}")
    print(f"  NCT03107780 paired surgical GBM patients: {len(nct_pairs)} (matched {matched_nct}/{n_cg} genes)")
    print(f"  GSE280891 3D gliomaspheres: {gs_names} (matched {matched_gs})")
    print(f"  DIPGXIII H3.3K27M DMG: {matched_dmg}")


if __name__ == "__main__":
    main()
