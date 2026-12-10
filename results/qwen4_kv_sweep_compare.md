# QuantCliff-128K Evaluation Comparison

Eval-only diagnostic benchmark (`canary`: `QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612`).
Baseline for deltas: `Qwen4-35B-A3B BF16 (GCP G4 96GB)`.

## Overall and Pillar Breakdown

| Run Label | Model | Overall pass@1 | Delta vs Base | precision_code | kv128k_repo | tool_recovery | spec_decode_suite | Median tok/s | Mean infer (s) | Truncated |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | `Qwen/Qwen4-35B-A3B` | 65.7% (197/300) | baseline | 69.8% (67/96) | 92.2% (71/77) | 53.7% (51/95) | 25.0% (8/32) | 71.9 | 50.8s | 12.0% (36/300) |
| Qwen4-35B-A3B FP8 (GCP G4 96GB) | `Qwen/Qwen4-35B-A3B-FP8` | 64.7% (194/300) | -1.0 pp | 71.9% (69/96) | 89.6% (69/77) | 51.6% (49/95) | 21.9% (7/32) | 89.5 | 41.4s | 9.7% (29/300) |
| Qwen4-35B-A3B FP8 + FP8-KV (GCP G4 96GB) | `Qwen/Qwen4-35B-A3B-FP8` | 90.9% (70/77) | +25.2 pp | n/a | 90.9% (70/77) | n/a | n/a | 66.1 | 34.2s | 1.3% (1/77) |
| Qwen4-35B-A3B GGUF UD-Q4_K_M (GCP G4 96GB) | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 64.0% (192/300) | -1.7 pp | 69.8% (67/96) | 94.8% (73/77) | 52.6% (50/95) | 6.2% (2/32) | 78.9 | 59.0s | 11.0% (33/300) |
| Qwen4-35B-A3B GGUF UD-Q4_K_M + Q4_0-KV (GCP G4 96GB) | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 88.3% (68/77) | +22.6 pp | n/a | 88.3% (68/77) | n/a | n/a | 15.2 | 126.0s | 0.0% (0/77) |

## KV-128K Context Bucket Curve

| Run Label | 16K | 32K | 64K | 128K | 128K vs 16K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 84.2% (16/19) | -10.8 pp |
| Qwen4-35B-A3B FP8 (GCP G4 96GB) | 90.0% (18/20) | 94.4% (17/18) | 85.0% (17/20) | 89.5% (17/19) | -0.5 pp |
| Qwen4-35B-A3B FP8 + FP8-KV (GCP G4 96GB) | 90.0% (18/20) | 88.9% (16/18) | 90.0% (18/20) | 94.7% (18/19) | +4.7 pp |
| Qwen4-35B-A3B GGUF UD-Q4_K_M (GCP G4 96GB) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 94.7% (18/19) | -0.3 pp |
| Qwen4-35B-A3B GGUF UD-Q4_K_M + Q4_0-KV (GCP G4 96GB) | 90.0% (18/20) | 94.4% (17/18) | 75.0% (15/20) | 94.7% (18/19) | +4.7 pp |

## Needle-Depth Recall

| Run Label | 0.10 | 0.35 | 0.65 | 0.90 |
| :--- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 84.2% (16/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| Qwen4-35B-A3B FP8 (GCP G4 96GB) | 89.5% (17/19) | 95.0% (19/20) | 85.0% (17/20) | 88.9% (16/18) |
| Qwen4-35B-A3B FP8 + FP8-KV (GCP G4 96GB) | 84.2% (16/19) | 95.0% (19/20) | 95.0% (19/20) | 88.9% (16/18) |
| Qwen4-35B-A3B GGUF UD-Q4_K_M (GCP G4 96GB) | 94.7% (18/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| Qwen4-35B-A3B GGUF UD-Q4_K_M + Q4_0-KV (GCP G4 96GB) | 89.5% (17/19) | 85.0% (17/20) | 90.0% (18/20) | 88.9% (16/18) |

## Language Breakdown

| Run Label | c | json_tools | python | rust | sqlite |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 66.7% (16/24) | 53.7% (51/95) | 67.5% (52/77) | 72.5% (58/80) | 83.3% (20/24) |
| Qwen4-35B-A3B FP8 (GCP G4 96GB) | 79.2% (19/24) | 51.6% (49/95) | 70.1% (54/77) | 63.7% (51/80) | 87.5% (21/24) |
| Qwen4-35B-A3B FP8 + FP8-KV (GCP G4 96GB) | n/a | n/a | 86.5% (32/37) | 95.0% (38/40) | n/a |
| Qwen4-35B-A3B GGUF UD-Q4_K_M (GCP G4 96GB) | 70.8% (17/24) | 52.6% (50/95) | 71.4% (55/77) | 60.0% (48/80) | 91.7% (22/24) |
| Qwen4-35B-A3B GGUF UD-Q4_K_M + Q4_0-KV (GCP G4 96GB) | n/a | n/a | 91.9% (34/37) | 85.0% (34/40) | n/a |

## Paired Task Delta vs `Qwen4-35B-A3B BF16 (GCP G4 96GB)`

| Run Label | Shared Tasks | Both Pass | Both Fail | Regressions (Base Only) | Improvements (Run Only) | Net Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B FP8 (GCP G4 96GB) | 300 | 174 | 83 | 23 | 20 | -3 |
| Qwen4-35B-A3B FP8 + FP8-KV (GCP G4 96GB) | 77 | 67 | 3 | 4 | 3 | -1 |
| Qwen4-35B-A3B GGUF UD-Q4_K_M (GCP G4 96GB) | 300 | 174 | 85 | 23 | 18 | -5 |
| Qwen4-35B-A3B GGUF UD-Q4_K_M + Q4_0-KV (GCP G4 96GB) | 77 | 65 | 3 | 6 | 3 | -3 |
