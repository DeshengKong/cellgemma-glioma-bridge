# Failure Modes, Logit Distillation Recovery, and Clinical Generalization Boundaries of CellGemma in Primary Human Glioma

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.3.2-success.svg)](https://github.com/DeshengKong/cellgemma-glioma-bridge/releases/tag/v1.3.2)

**Author:** Desheng Kong  
**Affiliation:** Department of Neurosurgery, Peking University International Hospital, Beijing 102206, China  
**Correspondence:** `kongdesheng@pkuih.edu.cn` · **ORCID:** [0000-0002-9824-8850](https://orcid.org/0000-0002-9824-8850)

---

## Overview

This standalone repository contains the complete reproducible evaluation code, aligned public datasets, native `torch.bfloat16` GPU inference outputs (`5,867.9 s` cumulative runtime across `v2–v6`, zero quantization), dynamically generated publication figures, programmatic Supplementary Tables S1–S5, and automated `pytest` verification suite auditing **`CellGemma`** (`google/cellgemma-e4b`) across primary human glioblastoma (GBM) and pediatric `H3.3K27M` diffuse midline glioma (DMG).

---

## Public Datasets & Source Accessions

Every transcriptomic cohort, chemical structure, and chromatin accessibility prior evaluated in this study derives from publicly archived repositories:

| Cohort / Resource | Public Accession / Identifier | Sample Size & Experimental Design |
| :--- | :--- | :--- |
| **Surgical GBM Organoids (`IFN-γ`)** | **GEO: `GSE185213`** | `n = 27` patient-derived primary surgical GBM organoids (untreated control vs. `IFN-γ`) |
| **Isogenic Pediatric `H3.3K27M` DMG** | **GEO: `GSE293771`** (PMID `40287708`) | Isogenic `SF8628` `H3.3K27M` vs. `H3-WT` under CRISPR `EZH1 + EZH2` double deletion |
| **Pediatric `H3.3K27M` `DIPGXIII` Drugs** | **GEO: `GSM3003393–GSM3003404`** | `DIPGXIII` treated with `Entinostat` (PubChem CID `4261`) or bifunctional `Corin` (CID `134828251`) |
| **3D Human `TP53-WT` Gliomaspheres** | **GEO: `GSE280891`** | `BT145` and `BT286` 3D gliomasphere lines treated with `Navtemadlin` (`AMG-232`, CID `58573469`) |
| **Human `TP53-WT` GSCs + Normal `HBMEC`** | **GEO: `GSE291870`** | `n = 7` primary human `TP53-WT` GBM stem-like cell lines + `1` normal `HBMEC` control (`HF3726`) under MDM2 inhibition |
| **Paired Clinical `Navtemadlin` Biopsies** | **GEO: `GSE280951`** (`NCT03107780`) | `n = 8` paired pre-treatment vs. on-treatment surgical GBM biopsies from patients receiving oral `Navtemadlin` |
| **Surgical GBM Multiome `cis-ATAC` Priors** | **GEO: `GSE290547`, `GSE274986`** | Genome-wide CNV-controlled promoter/enhancer `cis-ATAC` accessibility priors (`pr_open_strict_cnv`, `di_AC_strict_cnv`, `di_OPC_strict_cnv`, `19,258/19,720` genes; bundled in `results/v4_admixture_and_hybrid_matrices.npz`) derived from `52,698` paired snRNA-seq + snATAC-seq nuclei across `n = 8` primary human surgical GBM resections |
| **Foundation Model & References** | **Hugging Face: `google/cellgemma-e4b`** | Official 4.5B effective-parameter checkpoint, `Stage2ResidualDecoder` heads, `STRING v12` PPI prompts (`docs/kg_sentences.json`), and `Tahoe-100M` global mean shift (`docs/tahoe_mean_delta_global.json`) |

---

## Summary of Native `torch.bfloat16` Empirical Findings (`v2–v6`)

| Benchmark Suite | Primary Cohort & Protocol | Official Autoregressive (`AR`) Result | Single-Pass Logit Readout (`CGR-Logit`) / Hybrid Result | Calibrated Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **`E1` & `E4A`: Causal Horizon Degradation & Rank-1,000 Truncation** | `GSE185213` (`n = 27` surgical GBOs, `IFN-γ`), causal prefix slice (`76 -> 2,048` tokens) | Mean genome-wide `Pearson Δ` declines monotonically from `0.1723` (`76` tok) to `0.0693` (`2,048` tok; `1/27` > `Mean Shift = 0.1820`, Wilcoxon `p = 1.49e-7`); `IRF1` & `CD274` emitted in `0/27`; `100%` (`27/27`) truncate `IL13RA2`, `EPHA2`, `BIRC5`, `AURKB`, `CD274`, `IDO1` from top-1,000 `Source:` | **`CGR-Logit` (`3.68 s/GBO`, `19.1×` faster)** scores all `18,225` gene tokens in one prefill pass, recovering positive log-odds (`+8.6` to `+17.9`) across `9/9` core `IFN-γ`/`MHC-I`/checkpoint loci | Extending autoregressive generation degrades correlation across the tested `76–2,048`-token range (`18.5%` natural `EOS` at `2,048`). |
| **`V3-C`: `Mass-Logit v2` & Sentinel-Pinning Ablation** | `GSE185213` (`n = 27` GBOs), strict LOPO-CV (`Standard` vs. `24`-gene `Sentinel-Pinned` `Source:`) | `AR-2048` GW `r = 0.0693`, `DEG-100 ROC-AUC = 0.7673` | **`Mass-Logit v2 (τ = 0.50)` LOPO-CV**: `GW r = 0.1850` vs. `Mean Shift 0.1820` (`+0.0030`, `27/27` patients, `p = 1.49e-8`), `AUC = 0.7920` (`p = 1.37e-5`); pinning `24` low-abundance sentinels slightly lowers `GW r` to `0.1834` | Probability-mass weighting suppresses low-mass tail noise to modestly but consistently exceed `Mean Shift`; naive prompt stuffing does not fix input truncation. |
| **`E2`: 15-Drug × 3-Seed CNS CAR-T & BBB Screen** | `15` CNS/epigenetic agents (`n = 7` published human CNS-PK verified) × `2` GBOs × `3` seeds (`90` `AR-512` + `30` `CGR-Logit`) | `AR-512` emits `GPNMB` in `1/15` and `IL13RA2` in `0/15` drugs (`LOOCV-7` 1-body vs. multi-parameter `ρ = -0.267`); `Panobinostat` downregulates `EGFR` in `6/6` runs (`-0.368`, logit `-13.09`) | **`CGR-Logit`** eliminates sparse ties (`All-15 ρ = +0.550`, `LOOCV-7 ρ = +0.571`); BBB/MHC-I/checkpoint gating demotes efflux-limited `Tazemetostat` (`#1 -> #7`) and `Panobinostat` (`#7 -> #11`) while promoting CNS-penetrant `Vorasidenib` (`#1`) | In-dish antigen scores diverge substantially from multi-parameter CNS rankings incorporating non-enhancing BBB delivery (`θ_NE`) and `MHC-I`/checkpoint balance. |
| **`V6-A` & `E3`: Isogenic `H3.3K27M` vs. `H3-WT` Audit** | `GSE293771` `SF8628` exact-matched `EZH1 + EZH2` DKO (`n = 3` seeds) + `EZH2 + SUZ12` & `4` single KDs | Exact `EZH1 + EZH2` `AR-1024` mean-vector `cos = 0.9440` (vs. observed `0.5466`, `19/297` true sign flips), **`0.00%` (`0/19`) both-sign accuracy**, interaction `r = 0.0855` | Dense `282,240`-token raw log-odds `cos = 0.7743`, **`15.79%` (`3/19`) both-sign accuracy**, interaction `r = 0.0358` (`Mass-Logit v2`: `3/19`, interaction `r = 0.0400`) | Because somatic histone point mutations are unrepresented in rank-ordered `Source:` prompts, both `AR` and dense logits predict near-collinear shifts across `H3.3K27M` and `H3-WT`. |
| **`V3-B`: Pediatric `H3.3K27M` `DIPGXIII` Epigenetic Drugs** | `GSM3003393–3404` (`Entinostat` vs. unseen bifunctional `Corin`) | `AR-512`: `Entinostat AUC = 0.5035`; unseen `Corin GW r = 0.0230`, `AUC = 0.5924` | **Zero-shot `Mass-Logit v2`**: `Entinostat AUC = 0.6238` (`GW r = 0.0470`); unseen `Corin AUC = 0.6552` (`τ = 0.25`; `0.6512` at `τ = 0.50`, `GW r = 0.0672`) | Zero-shot probability-mass distillation improves `DEG-100 ROC-AUC` on both known-class and unseen SMILES scaffolds in `DIPGXIII`. |
| **`E4B`: 10-Decoder Scale & 8-Slot `task_oh` Audit** | Identical `2,048`-token Stage-1 output decoded across all `10` official Stage-2 heads (`9,237` shared genes) | Residual `L2` norms span **`13.4×`** (`9.3×` across scRNA-seq heads); `slots {0,1,2,7}` trained (`bn ≈ 0.25`, `k562 r = +0.897`), `slots {3–6}` untrained (`bn = 0.00`, `rpe1 slot 5 L2 = 1,725`) | At `76` tokens (`19` parsed genes), `k562` `BatchNorm1d` running-mean subtraction inverts correlation vs. `tahoe` (`r = -0.92`) | Cross-decoder output scale varies by an order of magnitude, and short-sequence outputs trigger `BatchNorm1d` out-of-distribution sign inversion. |
| **`V3-A` & `V4-A`: 9-Line `TP53-WT` GSC Replication + `HBMEC` Control** | `GSE280891` (`BT145`, `BT286`) + `GSE291870` (`7` GSCs + `HF3726` normal `HBMEC`), zero-shot MDM2i | `AR-512` 9-GSC 18-gene `TP53` panel mean `r = -0.2898`, `DEG-100 AUC = 0.4361` | **Zero-shot `Signed-Prob v2 (τ = 0.50)`**: 9-GSC panel mean `r = +0.2311` (`8/9` GSCs improved, Wilcoxon `p = 0.0117`), `Mass-Logit AUC = 0.5453` (`8/9`, `p = 0.0078`); `CDKN1A` log-odds `> 0` in `9/9` GSCs vs. `-1.33` in normal `HBMEC` | Zero-shot logit readout recovers canonical `TP53` pharmacodynamics across purified ex vivo glioma stem-like cultures while preserving endothelial specificity. |
| **`V4-B` & `V6-B`: Surgical Biopsy Failure & Random-Deletion Control** | `GSE280951` / `NCT03107780` (`n = 8` paired oral `Navtemadlin` biopsies): `Raw` vs. `-113` host-brain filter (`mean k = 19.1` removed) vs. 5-seed matched random deletion | `Raw` zero-shot panel `r = -0.0885` (`AR-512`) and `-0.1891` (`Signed-Prob`; `CDKN1A = -3.02`, `GDF15 = -5.28`); 5-seed matched random deletion remains negative (`panel = -0.1232 ± 0.0786`, `CDKN1A = -3.15`) | Excluding `113` host-brain markers elevates **`CDKN1A` (`+3.52` vs. `-3.15`, `8/8` patients, `p = 0.0078`)** and **`GDF15` (`+9.16` vs. `-4.95`, `7/8`, `p = 0.0156`)** over matched random deletion, whereas 18-gene panel shift (`+0.1227`, `6/8`) does not reach significance at `n = 8` (`p = 0.1953`) | High-abundance non-malignant brain transcripts in bulk surgical prompts specifically suppress canonical `TP53` target logits (`CDKN1A`, `GDF15`), though cohort-wide panel rescue remains underpowered at `n = 8`. |
| **`V4-C` & `V5`: `CellGemma × cis-ATAC` Bilinear Hybrid (Strict LOPO-CV)** | Nested LOPO-CV ridge ablation (`0%` patient leakage) on `GSE185213` (`n = 27`) and `GSE280951` (`n = 8`) | `GSE185213` non-CellGemma `cis-ATAC` baseline `M3`: `GW r = 0.2415`, `AUC = 0.8763`; `GSE280951` `M3b`: `GW r = 0.2404` | Adding `CellGemma` logits and bilinear `logit × cis-ATAC` interactions (`M4`) yields **`GW r = 0.2469` (`+0.0054`, `23/27` patients, `p = 1.59e-5`, `AUC = 0.8790`)** in `GSE185213`, but **no consistent gain in `GSE280951` surgical biopsies** (`M4 = 0.2408`, `p = 0.844`; host-filtered `M4b = 0.2409`, `4/8`, `p = 0.641`) | Chromatin-gated `CellGemma` features provide a modest, reproducible increment in purified surgical organoids (`IFN-γ`), whereas bulk clinical biopsy regression (`Navtemadlin`) is dominated by baseline homeostasis (`ctrl_expr`). |

---

## Repository Structure

```text
.
├── CITATION.cff                                            # Software & study citation metadata (ORCID + institutional email)
├── LICENSE                                                 # MIT License
├── requirements.txt                                        # Reproducible Python dependencies
├── docs/
│   ├── cellgemma-report.md                                 # Text extraction of public CellGemma technical report
│   ├── hf_README.md / inference.txt / model-card.txt       # Official google/cellgemma-e4b documentation & decoder reference
│   ├── kg_sentences.json                                   # STRING v12 top-20 PPI prompt descriptions
│   └── tahoe_mean_delta_global.json                        # Global Tahoe-100M mean shift baseline (19,720 genes)
├── scripts/
│   ├── 01_prepare_glioma_eval_bundle.py                    # Prepares GSE185213 (n=27 GBOs) & GSE293771 (SF8628) bundle
│   ├── 02_colab_cellgemma_glioma_benchmark.py              # Initial exploratory benchmark (archived for provenance)
│   ├── 03_generate_publication_figures.py                  # Dynamically bound Figures 1 & 2 (300-DPI PNG + vector PDF)
│   ├── 04_colab_cellgemma_bf16_full_and_logit_bridge.py    # v2 native bfloat16 horizon, 15-drug, K27M & 10-decoder audit
│   ├── 05_prepare_v3_clinical_drug_bundle.py               # Prepares GSE280951/NCT03107780, GSE280891 & DIPGXIII bundle
│   ├── 06_colab_v3_clinical_drugs_and_mass_logit.py        # v3 native bfloat16 clinical drug & Mass-Logit v2 evaluation
│   ├── 07_generate_v3_clinical_figure.py                   # Dynamically bound Figure 3
│   ├── 08_prepare_v4_admixture_and_hybrid_bundle.py        # Prepares GSE291870, cis-ATAC priors (GSE290547/GSE274986) & 113 host genes
│   ├── 09_colab_v4_admixture_causal_and_bilinear_hybrid.py # v4 native bfloat16 9-GSC, host-gene filtering & LOPO Bilinear Hybrid
│   ├── 10_generate_v4_hybrid_figure.py                     # Dynamically bound Figure 4
│   ├── 11_build_manuscript_tables_and_consistency_check.py # Programmatic Supplementary Tables S1-S5 (CSV/MD/TeX) & ledger
│   ├── 12_colab_v5_nct03107780_purified_hybrid_sensitivity.py # v5 Regime 2 host-filtered Bilinear Hybrid sensitivity audit
│   └── 13_colab_v6_ezh1_ezh2_and_random_ablation.py        # v6 exact EZH1+EZH2 GSE293771 audit & 5-seed random deletion control
├── results/
│   ├── cellgemma_v2_bf16_and_logit_results.json            # v2 native bfloat16 outputs (4,002.3 s)
│   ├── cellgemma_v3_clinical_and_mass_logit_results.json   # v3 native bfloat16 outputs (434.5 s)
│   ├── cellgemma_v4_admixture_and_hybrid_results.json      # v4 native bfloat16 outputs (476.9 s)
│   ├── cellgemma_v5_nct03107780_purified_hybrid_sensitivity.json # v5 native bfloat16 sensitivity outputs (550.7 s)
│   ├── cellgemma_v6_ezh1_ezh2_and_random_ablation.json     # v6 native bfloat16 exact EZH1+EZH2 & random null outputs (403.5 s)
│   └── *.npz / *.json                                      # Bundled public evaluation matrices & metadata
├── figures/
│   ├── fig1_cellgemma_gbo_ifng_and_chromatin.{png,pdf}
│   ├── fig2_gbm_cart_bbb_reranking_and_diagnostics.{png,pdf}
│   ├── fig3_v3_clinical_navtemadlin_dipg_and_mass_logit.{png,pdf}
│   └── fig4_v4_9gsc_admixture_and_bilinear_hybrid.{png,pdf}
├── manuscript/
│   ├── *.md / *.tex / *.pdf                                # Main manuscript source (Markdown, LaTeX) & compiled PDF
│   ├── cellgemma_2026.bib                                  # Verified BibTeX bibliography
│   ├── consistency_ledger.json                             # Machine-verifiable numerical invariant ledger
│   └── tables/table_s1..s5.{csv,md,tex}                    # Supplementary Tables S1–S5
└── tests/
    └── test_cellgemma_integration_audit.py                 # Automated pytest audit verifying numerical & manuscript consistency
```

---

## Reproducing Figures, Supplementary Tables, and Verification Tests Locally

All downstream statistical aggregations, publication figures (Figures 1–4), Supplementary Tables S1–S5, and numerical consistency checks run deterministically in seconds from the archived native `torch.bfloat16` JSON outputs:

```bash
# 1. Regenerate Figures 1–4 (300-DPI PNG + embedded-font vector PDF)
uv run --with numpy --with scipy --with matplotlib python3 scripts/03_generate_publication_figures.py
uv run --with numpy --with scipy --with matplotlib python3 scripts/07_generate_v3_clinical_figure.py
uv run --with numpy --with scipy --with matplotlib python3 scripts/10_generate_v4_hybrid_figure.py

# 2. Rebuild Supplementary Tables S1–S5 (CSV, Markdown, LaTeX) and consistency_ledger.json
uv run --with numpy python3 scripts/11_build_manuscript_tables_and_consistency_check.py

# 3. Execute the automated pytest numerical & manuscript verification suite
uv run --with pytest --with numpy python3 -m pytest tests/test_cellgemma_integration_audit.py -v
```

To re-execute native `torch.bfloat16` GPU inference from scratch (`scripts/04`, `06`, `09`, `12`, `13`), authenticate with Hugging Face (`google/cellgemma-e4b`) on a `>= 24 GB` VRAM CUDA GPU (`NVIDIA L4` or `A100`) with `transformers`, `torch`, and `scipy`.
