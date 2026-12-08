# Nature Portfolio Reporting Summary — Verified Reference Answers (v1.3.2)

> Use these verified entries to fill the official PDF **Nature Portfolio Reporting Summary** form during *Communications Biology* submission or revision.

- **Corresponding Author:** Desheng Kong (`kongdesheng@pkuih.edu.cn`; ORCID: `0000-0002-9824-8850`), Department of Neurosurgery, Peking University International Hospital, Beijing 102206, China
- **Study Type:** Computational benchmarking & methodological evaluation on public de-identified human glioma transcriptomic and Multiome chromatin datasets (no new human subjects, no animal experiments, no new clinical trial enrollment).

### Statistics
- **Exact Sample Sizes ($n$):**
  - `GSE185213`: $n = 27$ independent patient-derived surgical glioblastoma organoids (paired control vs. IFN-$\gamma$).
  - `GSE293771` (PMID `40287708`): isogenic pediatric `SF8628` `H3.3K27M` vs. `H3-WT` CRISPR `EZH1`/`EZH2` co-deletion (exact-matched `EZH1 + EZH2` double knockdown in `v6`, $n = 3$ stochastic decoding seeds `AR-1024` + `CGR-Logit`, plus single `EZH1`/`EZH2` KDs, alternate `EZH2 + SUZ12` subunit check, and 4 single KDs in `v2`).
  - 15-drug CNS CAR-T screen: $15$ small molecules ($7$ published human CNS-PK-verified BBB agents + $8$ physicochemical comparators) $\times$ $2$ primary surgical GBM organoids $\times$ $3$ stochastic seeds (`90 AR-512` + `30 CGR-Logit` runs).
  - `GSM3003393–3404`: pediatric `DIPGXIII` (`H3.3K27M`) treated with `Entinostat` or `Corin` ($n = 3$ biological replicates per condition).
  - `GSE291870` + `GSE280891`: $n = 9$ independent human `TP53-WT` GBM stem-cell / 3D gliomasphere lines (`HF2381`, `HF2587`, `HF2927`, `HF3035`, `HF3055`, `HF3178`, `HF3451`, `BT145`, `BT286`) + $n = 1$ normal brain microvascular endothelial negative control (`HF3726 HBMEC`).
  - `NCT03107780` (GEO: `GSE280951`): $n = 8$ paired pre- vs. on-treatment surgical GBM patient biopsies (oral `Navtemadlin` / `AMG-232`), plus 5-seed matched-exposure random deletion negative control (`v6`, `CDKN1A` $p = 0.0078$, `GDF15` $p = 0.0156$, 18-gene panel $p = 0.195$).
  - `GSE290547` + `GSE274986`: $n = 8$ primary surgical GBM donors (`52,698` quality-controlled paired snRNA-seq + snATAC-seq nuclei) supplying the genome-wide CNV-controlled surgical Multiome `cis-ATAC` chromatin priors (`pr_open_strict_cnv`, `di_AC_strict_cnv`, `di_OPC_strict_cnv`, `19,258/19,720` matched genes).
- **Statistical Tests:** Exact two-sided Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) for all paired patient/line comparisons (no parametric normality assumptions). Pearson correlation ($r$) for genome-wide and gene-panel concordance; Spearman rank correlation ($\rho$) for drug priority reranking; `DEG-100 ROC-AUC` (`sklearn.metrics.roc_auc_score`) for top-100 up vs. top-100 down differential expression ranking. Exact $p$-values reported throughout, including non-significant results (`V4-B` / `V6-B` panel $p = 0.195$; `V4-C` `NCT03107780` `M4` vs. `M3b` $p = 0.844$; `V5` `M4b` vs. `M3b` $p = 0.641$).
- **Cross-Validation Leakage Control:** Strict Leave-One-Patient-Out CV (LOPO-CV); all feature means, standard deviations, and Ridge weights fit exclusively on the $N-1$ training patients inside each fold (`0%` leakage).

### Software & Code
- **Foundation Model:** `google/cellgemma-e4b` (`vocab_size = 282,240`, Hugging Face, native `torch.bfloat16`, zero quantization, 5,867.9 cumulative GPU-seconds across `L4`/`T4`/`A100`).
- **Key Software:** Python 3.13 / 3.12 (Colab), `torch`, `transformers`, `accelerate`, `safetensors`, `huggingface_hub`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `pytest` (9.2.0).
- **Reproducibility & Verification:** End-to-end scripts `scripts/01`–`scripts/13` + 13 automated invariant checks (`tests/test_cellgemma_integration_audit.py`, 13/13 passed), publicly archived at `https://github.com/DeshengKong/cellgemma-glioma-bridge` (MIT License, release `v1.3.2`).

### Data & Ethics
- **Public Accessions:** NCBI GEO `GSE185213`, `GSE293771`, `GSM3003393–3404`, `GSE280891`, `GSE291870`, `GSE280951` (ClinicalTrials.gov `NCT03107780`), `GSE290547`, and `GSE274986`; PubChem CIDs `58573469` (`Navtemadlin`), `4261` (`Entinostat`), `134828251` (`Corin`).
- **Human Subjects / Ethics:** Not applicable for new recruitment; exclusively secondary analysis of previously published, de-identified public datasets.
- **Funding & Competing Interests:** No external grant funding; the author declares no competing interests.
