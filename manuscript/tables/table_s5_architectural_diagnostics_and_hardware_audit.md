# Table S5. CellGemma architectural diagnostics (Rank-1000 truncation census, 10-decoder scale drift, 8-slot task_oh BatchNorm1d audit) and complete native bfloat16 GPU execution ledger (v2-v6).

| Audit Category | Target / Run Stage | Key Measurement | Precision / Vocabulary / Status |
| --- | --- | --- | --- |
| E4A Rank-1000 Truncation | Gene SOX10 (GSE185213 n=27) | Truncated/silent in 85.2% (23/27) | Median rank=14060 |
| E4A Rank-1000 Truncation | Gene BIRC5 (GSE185213 n=27) | Truncated/silent in 100.0% (27/27) | Median rank=8552 |
| E4A Rank-1000 Truncation | Gene AURKB (GSE185213 n=27) | Truncated/silent in 100.0% (27/27) | Median rank=10740 |
| E4A Rank-1000 Truncation | Gene GPNMB (GSE185213 n=27) | Truncated/silent in 92.6% (25/27) | Median rank=8699 |
| E4A Rank-1000 Truncation | Gene EGFR (GSE185213 n=27) | Truncated/silent in 14.8% (4/27) | Median rank=21 |
| E4A Rank-1000 Truncation | Gene CD276 (GSE185213 n=27) | Truncated/silent in 59.3% (16/27) | Median rank=1042 |
| E4A Rank-1000 Truncation | Gene IL13RA2 (GSE185213 n=27) | Truncated/silent in 100.0% (27/27) | Median rank=12100 |
| E4A Rank-1000 Truncation | Gene EPHA2 (GSE185213 n=27) | Truncated/silent in 100.0% (27/27) | Median rank=10348 |
| E4A Rank-1000 Truncation | Gene CD274 (GSE185213 n=27) | Truncated/silent in 100.0% (27/27) | Median rank=10463 |
| E4A Rank-1000 Truncation | Gene IDO1 (GSE185213 n=27) | Truncated/silent in 100.0% (27/27) | Median rank=13823 |
| E4B 10-Decoder Scale | Identical 2048-tok Stage-1 across 10 decoders | L2 norm span = 13.36x (min 1.817, max 24.274) | 9237 shared genes |
| E4B 8-Slot task_oh | k562 Slot 7 vs Untrained Slots {3-6} | Slot 7 bn_mean=0.245, r=+0.897; Slot 5 bn=0 (L2=22.9) | Explains v1 short-list BatchNorm1d flip |
| Hardware v2 Stage A | NVIDIA L4 (22.03 GB) | Runtime = 2039.5 s (peak 16.68 GB) | bfloat16_native_zero_quantization |
| Hardware v2 Stage B | NVIDIA L4 (22.03 GB) | Runtime = 1962.8 s (peak 19.06 GB) | bfloat16_native_zero_quantization |
| Hardware v3 Clinical | NVIDIA L4 (22.03 GB) | Runtime = 434.5 s (peak 17.6 GB) | bfloat16_native_zero_quantization |
| Hardware v4 Causal/Hybrid | NVIDIA L4 (22.03 GB) | Runtime = 476.9 s (peak 16.96 GB) | bfloat16_native_zero_quantization |
| Hardware v5 Regime-2 Sens. | Tesla T4 (14.56 GB, High-RAM) | Runtime = 550.7 s (peak 12.13 GB) | bfloat16_native_zero_quantization_cpu_offload |
| Hardware v6 Exact EZH1/2 & Null | NVIDIA A100-SXM4-40GB (39.49 GB) | Runtime = 403.6 s (peak 17.26 GB) | bfloat16_native_zero_quantization |
