# Table S3. Pediatric H3.3K27M DMG evaluation across isogenic SF8628 PRC2-KO (GSE293771) and DIPGXIII epigenetic inhibitors Entinostat and unseen bifunctional Corin (GSM3003393-3404).

| Cohort / Perturbation | Comparator / Method | Key Alignment / GW r | DEG-100 ROC-AUC | Sign-Flip / Top-100 Metric | Interpretation |
| --- | --- | --- | --- | --- | --- |
| SF8628 Isogenic EZH1+EZH2 DKO (GSE293771) | Observed Ground Truth (K27M vs WT) | cos = 0.5466 | -- | 19/297 flips (6.4%) | True genotype-dependent divergence |
| SF8628 Exact EZH1+EZH2 (n=3 seeds, v6) | CellGemma AR-1024 | cos = 0.9440 (rep 0.869±0.005) | -- | both-sign acc = 0.00% (0/19); inter r=0.0855 | Exact-matched collinear blindness |
| SF8628 Exact EZH1+EZH2 (v6) | CGR-Logit Raw / Mass-Logit (282K vocab) | Raw cos=0.7743; ML=0.3484 | -- | both-sign acc = 15.79% (3/19); inter r=0.0358 (ML 0.0400) | Blindness persists in dense logits |
| SF8628 Single-Subunit KDs (v6) | CGR-Logit Raw (EZH1 / EZH2) | EZH1 cos=0.9405; EZH2 cos=0.7491 | -- | -- | Single-subunit catalytic invariance |
| SF8628 Subunit Sensitivity: EZH2+SUZ12 (v2) | CellGemma AR-1024 / CGR-Logit | AR cos=0.9246; Logit cos=0.8096 | -- | AR both-sign=5.26% (1/19); Logit=26.32% (5/19) | Alternate PRC2 subunit sensitivity |
| DIPGXIII H3.3K27M (Entinostat) | Mean Shift (Tahoe) | GW r = 0.0114 | 0.5036 | Top100 r = 0.1100 | Dataset-average baseline |
| DIPGXIII H3.3K27M (Entinostat) | Official CellGemma AR-512 | GW r = 0.0118 | 0.5036 | Top100 r = 0.1100 | Near-chance / below MS |
| DIPGXIII H3.3K27M (Entinostat) | Mass-Weighted CGR-Logit v2 (τ=0.50) | GW r = 0.0393 | 0.6237 | Top100 r = 0.0195 | 3.3x GW & +12.0% AUC vs AR-512 |
| DIPGXIII H3.3K27M (Entinostat) | Signed-Prob (τ=0.50) / Raw Log-Odds | SP=0.0474; Raw=0.0225 | SP=0.6223; τ0.25=0.6211 | Raw Top100=-0.0291 | Sensitivity across logit readouts |
| DIPGXIII H3.3K27M (Corin) | Mean Shift (Tahoe) | GW r = 0.0328 | 0.5957 | Top100 r = 0.1406 | Dataset-average baseline |
| DIPGXIII H3.3K27M (Corin) | Official CellGemma AR-512 | GW r = 0.0233 | 0.5923 | Top100 r = 0.1243 | Near-chance / below MS |
| DIPGXIII H3.3K27M (Corin) | Mass-Weighted CGR-Logit v2 (τ=0.50) | GW r = 0.0457 | 0.6510 | Top100 r = 0.0856 | 2.0x GW & +5.9% AUC vs AR-512 |
| DIPGXIII H3.3K27M (Corin) | Signed-Prob (τ=0.50) / Raw Log-Odds | SP=0.0532; Raw=0.0672 | SP=0.6366; τ0.25=0.6551 | Raw Top100=0.2770 | Sensitivity across logit readouts |
