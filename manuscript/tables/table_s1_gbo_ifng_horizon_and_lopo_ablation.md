# Table S1. GSE185213 (n=27 surgical GBM organoids, IFN-gamma) causal horizon collapse, Mass-Weighted CGR-Logit v2, Sentinel-Pinned ablation, and strict LOPO-CV CellGemma × cis-ATAC Bilinear Hybrid benchmark.

| Evaluation Suite | Method / Regime | GW Pearson Δ (Mean ± SD) | DEG-100 ROC-AUC | Synapse-30 r | Wins vs Mean Shift | Wilcoxon p vs Baseline |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | Mean Shift (Parse-10M global) | 0.1820 ± 0.0543 | 0.7868 | -- | -- | -- |
| E1 Causal Horizon | CellGemma AR (max 76 tok) | 0.1723 ± 0.0539 | 0.7874 | emitted 0.26/30 | -- | 0.0002 |
| E1 Causal Horizon | CellGemma AR (max 160 tok) | 0.1550 ± 0.0500 | 0.7872 | emitted 0.56/30 | -- | 1.31e-06 |
| E1 Causal Horizon | CellGemma AR (max 512 tok) | 0.0963 ± 0.0501 | 0.7839 | emitted 0.85/30 | -- | 1.49e-07 |
| E1 Causal Horizon | CellGemma AR (max 1024 tok) | 0.0772 ± 0.0553 | 0.7759 | emitted 1.26/30 | -- | 1.49e-07 |
| E1 Causal Horizon | CellGemma AR (max 2048 tok) | 0.0693 ± 0.0579 | 0.7673 | emitted 2.78/30 | 1/27 | 1.49e-07 |
| E1 CGR-Logit v1 | Raw Log-Odds LOPO-CV (MS + Raw Logit) | 0.1590 ± 0.0511 | 0.7560 | 0.3026 | 0/27 | 3.77e-06 (vs AR-2048) |
| V3-C Mass-Logit v2 | Standard Source: Mass-Logit (τ=0.50) LOPO | 0.1850 ± 0.0544 | 0.7920 | 0.3723 | 27/27 | 1.49e-08 (vs MS) |
| V3-C Causal Ablation | Sentinel-Pinned Source: Mass-Logit (τ=0.50) | 0.1834 ± 0.0543 | 0.7891 | 0.3601 | 26/27 | 2.98e-08 (vs MS) |
| V4-C Nested LOPO | V4-C M1: CellGemma Mass-Logit v2 LOPO | 0.1879 ± 0.0537 | 0.7986 | 0.4173 | -- | -- |
| V4-C Nested LOPO | V4-C M2: Surgical Multiome cis-ATAC Only LOPO | 0.1313 ± 0.0556 | 0.7837 | -0.0784 | -- | -- |
| V4-C Nested LOPO | V4-C M3: MS + ctrl + cis-ATAC (No CellGemma) | 0.2415 ± 0.0455 | 0.8763 | 0.2318 | -- | -- |
| V4-C Nested LOPO | V4-C M4: CellGemma × cis-ATAC Bilinear Hybrid | 0.2469 ± 0.0454 | 0.8790 | 0.2925 | 25/27 (vs MS); 23/27 (vs M3) | 7.45e-08 (vs MS); 1.59e-05 (vs M3) |
