# Table S4. Independent 9-line human TP53-WT GBM GSC + normal HBMEC replication (GSE280891, GSE291870), NCT03107780 (GSE280951) host-brain prompt filtering vs. matched random deletion, strict LOPO-CV ablation, and Regime 2 Bilinear Hybrid sensitivity analysis.

| Block / Cohort | Sample / Regime / Model | AR-512 / Baseline Panel r | Signed-Prob / Model Panel r | GW Pearson r (variant) | DEG-100 AUC (variant) | CDKN1A / MDM2 / GDF15 Log-Odds |
| --- | --- | --- | --- | --- | --- | --- |
| V4-A (GSE291870) | HF2381 (TP53WT_GBM_GSC) | +0.0051 | -0.1557 (SP) | +0.0265 (ML) | ML 0.5986; SP 0.5830 (AR 0.5252) | +18.67 / -3.55 / +20.50 |
| V4-A (GSE291870) | HF2587 (TP53WT_GBM_GSC) | -0.4482 | +0.2718 (SP) | +0.0194 (ML) | ML 0.5443; SP 0.5439 (AR 0.3109) | +16.66 / +9.35 / +23.10 |
| V4-A (GSE291870) | HF2927 (TP53WT_GBM_GSC) | -0.5577 | +0.0430 (SP) | -0.0053 (ML) | ML 0.5816; SP 0.5819 (AR 0.4412) | +1.62 / +2.21 / +13.81 |
| V4-A (GSE291870) | HF3035 (TP53WT_GBM_GSC) | -0.4780 | -0.0113 (SP) | -0.0069 (ML) | ML 0.4985; SP 0.4966 (AR 0.3721) | +9.36 / +0.26 / +9.38 |
| V4-A (GSE291870) | HF3055 (TP53WT_GBM_GSC) | +0.1601 | +0.2224 (SP) | -0.0259 (ML) | ML 0.5033; SP 0.5287 (AR 0.5693) | +8.02 / +2.33 / +9.52 |
| V4-A (GSE291870) | HF3178 (TP53WT_GBM_GSC) | -0.3096 | +0.3977 (SP) | +0.0189 (ML) | ML 0.6166; SP 0.6066 (AR 0.5154) | +8.32 / +4.92 / +12.20 |
| V4-A (GSE291870) | HF3451 (TP53WT_GBM_GSC) | -0.4019 | +0.0571 (SP) | -0.0158 (ML) | ML 0.4826; SP 0.4927 (AR 0.3524) | +4.36 / +7.83 / +11.99 |
| V4-A (GSE291870) | HF3726 (Normal_HBMEC_Endothelial) | -0.1504 | +0.2046 (SP) | -0.0330 (ML) | ML 0.5327; SP 0.5343 (AR 0.4347) | -1.33 / +2.11 / +18.98 |
| V4-A (GSE280891) | BT145 (TP53WT_GBM_3D_Gliomasphere) | -0.2627 | +0.6382 (SP) | +0.0086 (ML) | ML 0.5185; SP 0.5137 (AR 0.3937) | +15.64 / +9.11 / +14.29 |
| V4-A (GSE280891) | BT286 (TP53WT_GBM_3D_Gliomasphere) | -0.3150 | +0.6171 (SP) | +0.0333 (ML) | ML 0.5633; SP 0.5436 (AR 0.4448) | +18.30 / +7.05 / +16.05 |
| V4-A Pooled (n=9 GSCs) | Wilcoxon p=0.0117 (SP panel), 0.0078 (ML AUC) | -0.2898 | +0.2311 (SP, 8/9) | -- | ML 0.5453 (AR 0.4361) | 9/9 malignant CDKN1A > 0; HBMEC = -1.33 |
| V4-B NCT03107780 (n=8) | Regime 1: Raw Surgical Biopsy Source: | -- | -0.1891 (SP) | +0.0284 (SP) | SP 0.5823; Raw 0.5683 | -3.02 (1/8) / +0.25 (4/8) / -5.28 |
| V4-B NCT03107780 (n=8) | Regime 2: Host-Brain Gene Filter (-113 list, mean 19.1 removed) | -- | +0.1227 (SP) | +0.0426 (SP) | SP 0.5792; Raw 0.6004 | +3.52 (4/8) / +3.53 (5/8) / +9.16 |
| V4-B NCT03107780 (n=8) | Regime 3: Naive 50/50 GSC Centroid Blend | -- | -0.4745 (SP) | +0.0244 (SP) | SP 0.5507; Raw 0.5604 | -0.22 (4/8) / +0.89 (5/8) / +10.52 |
| V6-B Random Null (n=8) | Matched Random Del. (5 seeds, mean k=19.1 top-1000 genes) | -- | -0.1232 ± 0.0786 (p=0.195) | +0.0253 (SP) | -- | -3.15 (p=0.0078) / +0.81 / -4.95 (p=0.0156) |
| V4-C NCT03107780 LOPO | Baseline: Mean Shift (Tahoe) | -0.0885 | -- | 0.0120 | 0.5315 | -- |
| V4-C NCT03107780 LOPO | M1: CellGemma Mass-Logit Raw LOPO | -- | -0.1338 | 0.0252 ± 0.0274 | 0.5414 | w_ctrl=+0.0000 |
| V4-C NCT03107780 LOPO | M2: Baseline Homeostasis + Surgical cis-ATAC Only | -- | -0.0955 | 0.2393 ± 0.1155 | 0.8276 | w_ctrl=-0.0206 |
| V4-C NCT03107780 LOPO | M3b: MS + ctrl + cis-ATAC (No CellGemma) | -- | -0.0986 | 0.2404 ± 0.1152 | 0.8291 | w_ctrl=-0.0206 |
| V4-C NCT03107780 LOPO | M4: CellGemma × cis-ATAC Bilinear Hybrid (Regime 3 proj. logits) | -- | -0.0996 | 0.2408 ± 0.1146 | 0.8294 | w_ctrl=-0.0206 |
| V5 Sensitivity (Regime 2) | V5 M3c: Regime 2 Host-Filtered Logits LOPO | -- | -0.0385 | 0.0430 ± 0.0412 | 0.5599 | w_ctrl=+0.0000; sp×open=+0.0000 |
| V5 Sensitivity (Regime 2) | V5 M4c: Regime 2 Bilinear Hybrid (No ctrl_expr) | -- | -0.1588 | 0.0559 ± 0.0547 | 0.5948 | w_ctrl=+0.0000; sp×open=+0.0047 |
| V5 Sensitivity (Regime 2) | V5 M4b: Regime 2 CellGemma × cis-ATAC Bilinear Hybrid (Full) | -- | -0.1015 | 0.2409 ± 0.1136 | 0.8284 | w_ctrl=-0.0205; sp×open=+0.0034 |
