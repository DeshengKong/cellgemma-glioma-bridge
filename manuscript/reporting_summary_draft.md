# Nature Portfolio Reporting Summary — Working Draft Answers

> Use these verified entries to fill the official PDF **Nature Portfolio Reporting Summary** form during *Communications Biology* (or *Nature Communications* / *npj Precision Oncology*) submission.

- **Corresponding Author:** Desheng Kong (`spinalcord.cn@gmail.com`), Department of Neurosurgery, Peking University International Hospital, Beijing, China
- **Study Type:** Computational benchmarking & methodological development on public de-identified human glioma transcriptomic and Multiome chromatin datasets (no new human subjects, no animal experiments, no clinical trial enrollment).

### Statistics
- **Exact Sample Sizes ($n$):**
  - `GSE185213`: $n = 27$ independent patient-derived surgical glioblastoma organoids (paired control vs. IFN-$\gamma$).
  - `GSE293771`: isogenic pediatric `SF8628` `H3.3K27M` vs. `H3-WT` `PRC2-KO` and 4 single KDs; $n = 3$ independent stochastic generation seeds per condition (30 `AR-1024` runs + 10 `CGR-Logit` runs).
  - 15-drug CNS CAR-T screen: $15$ small molecules ($7$ LOOCV-verified BBB + $8$ physicochemical controls) $\times$ $2$ primary surgical GBM organoids $\times$ $3$ stochastic seeds (`90 AR-512` + `30 CGR-Logit` runs).
  - `GSM3003393–3404`: pediatric `DIPGXIII` (`H3.3K27M`) treated with `Entinostat` or `Corin` ($n = 3$ biological replicates per condition).
  - `GSE291870` + `GSE280891`: $n = 9$ independent human `TP53-WT` GBM stem-cell / 3D gliomasphere lines (`HF2381`, `HF2587`, `HF2927`, `HF3035`, `HF3055`, `HF3178`, `HF3451`, `BT145`, `BT286`) + $n = 1$ normal brain microvascular endothelial negative control (`HF3726 HBMEC`).
  - `NCT03107780`: $n = 8$ paired pre- vs. on-treatment surgical GBM patient biopsies (oral `Navtemadlin` / `AMG-232`).
- **Statistical Tests:** Exact two-sided Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) for all paired patient/line comparisons (no parametric normality assumptions). Pearson correlation ($r$) for genome-wide and gene-panel concordance; Spearman rank correlation ($\rho$) for drug priority reranking; `DEG-100 ROC-AUC` (`sklearn.metrics.roc_auc_score`) for top-100 up vs. top-100 down differential expression ranking. Exact $p$-values reported throughout, including non-significant results (`V4-B` $p = 0.195$; `V4-C` `NCT03107780` `M4` vs. `M3b` $p = 0.844$; `V5` `M4b` vs. `M3b` $p = 0.641$).
- **Cross-Validation Leakage Control:** Strict Leave-One-Patient-Out CV (LOPO-CV); all feature means, standard deviations, and Ridge weights fit exclusively on the $N-1$ training patients inside each fold (`0%` leakage).

### Software & Code
- **Foundation Model:** `google/cellgemma-e4b` (`vocab_size = 282,240`, Hugging Face, native `torch.bfloat16`, zero quantization).
- **Key Software:** Python 3.13 / 3.12 (Colab), `torch`, `transformers`, `accelerate`, `safetensors`, `huggingface_hub`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `pytest` (9.2.0).
- **Reproducibility & Verification:** End-to-end scripts `scripts/01`–`scripts/12` + 12 automated invariant & governance checks (`tests/test_cellgemma_integration_audit.py`, 12/12 passed), publicly archived at `https://github.com/DeshengKong/cellgemma-glioma-bridge` (MIT License, release `v1.0.0`).

### Data & Ethics
- **Public Accessions:** GEO `GSE185213`, `GSE293771`, `GSM3003393–3404`, `GSE280891`, `GSE291870`; ClinicalTrials.gov `NCT03107780`; PubChem CIDs `58573469` (`Navtemadlin`), `4261` (`Entinostat`), `134828251` (`Corin`).
- **Human Subjects / Ethics:** Not applicable for new recruitment; exclusively secondary analysis of previously published, de-identified public datasets.
- **Funding & Competing Interests:** No external grant funding; the author declares no competing interests.
