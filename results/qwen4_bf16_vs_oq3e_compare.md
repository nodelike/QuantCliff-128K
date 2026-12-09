# QuantCliff-128K Evaluation Comparison

Eval-only diagnostic benchmark (`canary`: `QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612`).
Baseline for deltas: `Qwen4-35B-A3B BF16 (GCP G4 96GB)`.

## Overall and Pillar Breakdown

| Run Label | Model | Overall pass@1 | Delta vs Base | precision_code | kv128k_repo | tool_recovery | spec_decode_suite | Median tok/s | Mean infer (s) | Truncated |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | `Qwen/Qwen4-35B-A3B` | 65.7% (197/300) | baseline | 69.8% (67/96) | 92.2% (71/77) | 53.7% (51/95) | 25.0% (8/32) | 71.9 | 50.8s | 12.0% (36/300) |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | `qwen4` | 66.0% (198/300) | +0.3 pp | 71.9% (69/96) | 94.8% (73/77) | 53.7% (51/95) | 15.6% (5/32) | 49.6 | 112.6s | 12.3% (37/300) |

## KV-128K Context Bucket Curve

| Run Label | 16K | 32K | 64K | 128K | 128K vs 16K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 84.2% (16/19) | -10.8 pp |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 95.0% (19/20) | 94.4% (17/18) | 95.0% (19/20) | 94.7% (18/19) | -0.3 pp |

## Needle-Depth Recall

| Run Label | 0.10 | 0.35 | 0.65 | 0.90 |
| :--- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 84.2% (16/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 94.7% (18/19) | 95.0% (19/20) | 95.0% (19/20) | 94.4% (17/18) |

## Language Breakdown

| Run Label | c | json_tools | python | rust | sqlite |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 66.7% (16/24) | 53.7% (51/95) | 67.5% (52/77) | 72.5% (58/80) | 83.3% (20/24) |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 62.5% (15/24) | 53.7% (51/95) | 70.1% (54/77) | 72.5% (58/80) | 83.3% (20/24) |

## Paired Task Delta vs `Qwen4-35B-A3B BF16 (GCP G4 96GB)`

| Run Label | Shared Tasks | Both Pass | Both Fail | Regressions (Base Only) | Improvements (Run Only) | Net Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 300 | 179 | 84 | 18 | 19 | +1 |
