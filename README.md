# QuantCliff-128K

Most quantization evals stop at 512-token perplexity or a single aggregate score that hides where a model actually breaks. `QuantCliff-128K` is a **2,632-task**, 100% deterministic sandbox-verified benchmark (paired with a stratified 300-task **`QuantCliff-Lite-300`** calibration split) built to find exact precision cliffs, 128K KV-cache regressions, tool-calling breaks, and long-horizon coding drift across models, engines, and quant formats.

- **Hugging Face Dataset (`CC-BY-4.0`, `eval_only: true`):** [huggingface.co/datasets/nodelike/QuantCliff-128K](https://huggingface.co/datasets/nodelike/QuantCliff-128K) (`default`: 2,632 rows, `lite_300`: 300 rows)
- **Inference Lab & Hardware Recipes:** [github.com/nodelike/anumana](https://github.com/nodelike/anumana)
- **Raw Comparison Tables:** [6-Point BPW Curve (MD)](results/qwen4_bpw_curve_compare.md) · [BPW Curve (JSON)](results/qwen4_bpw_curve_compare.json) · [128K KV Sweep (MD)](results/qwen4_kv_sweep_compare.md) · [KV Sweep (JSON)](results/qwen4_kv_sweep_compare.json)
- **Verified 1 KB Pointer Submissions & Agent Entry Points:** [submissions/](submissions/README.md) · [submissions/schema.json](submissions/schema.json) · [SKILL.md](SKILL.md) · [llms.txt](llms.txt)
- **Compliance Canary:** `QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612` (`eval_only: true`, non-training diagnostic benchmark)

## Four Evaluation Pillars

Every task runs inside a deterministic local sandbox (Python, Rust `rustc`, C `cc`, SQLite, or a stateful multi-turn JSON tool simulator). Zero LLM-as-a-judge variance:

| Pillar | Full (`default`) | Lite (`lite_300`) | Languages | What It Tests |
| :--- | ---: | ---: | :--- | :--- |
| `precision_code` | 938 | 96 | Python, Rust, C, SQLite | Exact arithmetic, IEEE-754/ULP rounding, bitwise packing, concurrency, ledgers, SQL window/MVCC edge cases |
| `kv128k_repo` | 602 | 77 | Python, Rust | Exact multi-file repo bugfixes at 16K, 32K, 64K, and 128K context buckets across 4 needle depths (`0.10`, `0.35`, `0.65`, `0.90`) |
| `tool_recovery` | 831 | 95 | `json_tools` | Strict JSON Schema conformance (`strict_schema`) and multi-turn fault/trap recovery (`stateful_trap`) |
| `spec_decode_suite` | 261 | 32 | Python, Rust | Long-horizon refactors, codecs, planners, and state machines sensitive to sustained decode drift |
| **Total** | **2,632** | **300** | **5 languages** | **100% sandbox-verified** |

## Multi-Architecture Leaderboard (`QuantCliff-Lite-300`)

`QuantCliff-128K` is designed as a living cross-architecture leaderboard comparing full-precision baselines against real serving quants and KV-cache formats across engines (`vLLM`, `llama.cpp`, `oMLX`, `SGLang`, `ExLlamaV3`).

- **Study #1 (Complete):** `Qwen/Qwen4-35B-A3B` Full 6-Point BPW Curve (`16 -> 8 -> 4 NVFP4 vs GGUF -> 3 -> 2.1 bpw`) + Isolated 128K KV-Cache Sweep (below).
- **Coming Next:** `Nanbeige4.3-3B` (2x looped dense), `Inkling-2-Mini` (3x looped MoE), and `Gemma-4-26B-A4B-it` (PTQ vs official Google QAT).

---

## Study #1: `Qwen/Qwen4-35B-A3B` Full 6-Point BPW Curve + 128K KV Sweep

Every point on the 6-point BPW curve ran all **300/300** `QuantCliff-Lite-300` tasks with **0 infrastructure errors** (`temperature=0.0`, `--max-model-len 147456` on GCP G4 RTX PRO 6000 96GB; Apple M5 32GB on oMLX for 3-bit `oQ3e-mtp`). Both isolated KV-cache sweeps ran all **77/77** `kv128k_repo` tasks with **0 errors**.

**Exact pinned Hugging Face revisions:**
- `Qwen/Qwen4-35B-A3B` (BF16): `c93e56b887` (`vLLM`, GCP G4 96GB)
- `Qwen/Qwen4-35B-A3B-FP8` (FP8): `96ea0a8503` (`vLLM`, GCP G4 96GB)
- `RadixArk/Qwen4-35B-A3B-NVFP4` (NVFP4): `b5e5f103d0` (`vLLM`, GCP G4 96GB)
- `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`, `UD-IQ2_XXS`): `3260a77d6f` (`llama.cpp` `llama-server`, GCP G4 96GB)
- `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (`oQ3e-mtp`, `KV-affine8`): `95e250a45e` (`oMLX`, Apple M5 32GB)

### Three Headline Findings

1. **The real cliff starts below 3 bits:** Aggregate pass@1 stays inside a 2-point band from 16-bit down to 3-bit (`64.0%` to `66.0%`), then drops **-5.0 pp** at 2.1-bit `UD-IQ2_XXS` (`60.7%`, `182/300`). The damage hits `precision_code` (**-7.3 pp**, `69.8% -> 62.5%`, with SQLite dropping `-12.5 pp`) and `tool_recovery` (**-5.3 pp**, `53.7% -> 48.4%`), while 128K retrieval stays completely intact (`92.2%` overall, `94.7%` at 128K).
2. **At 4-bit, quant format matters more than bit-width:** `RadixArk NVFP4` (`65.0%`, `90.9 tok/s`, `spec_decode_suite` `15.6%`) beats `GGUF UD-Q4_K_M` (`64.0%`, `78.9 tok/s`), where `spec_decode_suite` collapses **-75% relative** to `6.2% (2/32)`. Even 3-bit MLX `oQ3e-mtp` (`66.0%`, `spec_decode_suite` `15.6%`) holds **2.5x higher** than 4-bit `UD-Q4_K_M` on long-horizon coding.
3. **8-bit KV is lossless at 128K; 4-bit KV is a trap:** Switching `FP8` weights from BF16 KV to **`FP8` KV** holds `90.9% (70/77)` (**`+1.3 pp`** vs default BF16 KV on the same weights, `94.7%` at 128K) at **`66.1 tok/s`**, and `affine8` KV on M5 holds `94.8% (73/77)` (`94.7%` at 128K). Switching `UD-Q4_K_M` to **`Q4_0` KV** drops **-6.5 pp** overall (`94.8% -> 88.3%`), crashes **-15.0 pp at 64K** (`90.0% -> 75.0%`), and cuts decode speed ~4-5x to **`15.2 tok/s`**.

### 1. Full 6-Point BPW Curve (`300/300` per run, `0` infra errors)

Raw files: [results/qwen4_bpw_curve_compare.md](results/qwen4_bpw_curve_compare.md) · [results/qwen4_bpw_curve_compare.json](results/qwen4_bpw_curve_compare.json)

| BPW | Quant / Engine / Hardware | Model (HF SHA) | Overall pass@1 | Delta vs BF16 | `precision_code` | `kv128k_repo` | `tool_recovery` | `spec_decode_suite` | Median tok/s | Mean infer | Truncated |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16.0 | BF16 (`vLLM`, GCP G4 96GB) | `Qwen/Qwen4-35B-A3B` (`c93e56b887`) | **65.7% (197/300)** | baseline | 69.8% (67/96) | 92.2% (71/77) | 53.7% (51/95) | **25.0% (8/32)** | 71.9 | 50.8s | 12.0% (36/300) |
| 8.0 | FP8 (`vLLM`, GCP G4 96GB) | `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a8503`) | **64.7% (194/300)** | -1.0 pp | 71.9% (69/96) | 89.6% (69/77) | 51.6% (49/95) | 21.9% (7/32) | 89.5 | 41.4s | 9.7% (29/300) |
| ~4.0 | NVFP4 (`vLLM`, GCP G4 96GB) | `RadixArk/Qwen4-35B-A3B-NVFP4` (`b5e5f103d0`) | **65.0% (195/300)** | -0.7 pp | 69.8% (67/96) | 92.2% (71/77) | 54.7% (52/95) | 15.6% (5/32) | **90.9** | 39.7s | 11.3% (34/300) |
| ~4.0 | GGUF `UD-Q4_K_M` (`llama.cpp`, G4 96GB) | `unsloth/Qwen4-35B-A3B-GGUF` (`3260a77d6f`) | **64.0% (192/300)** | -1.7 pp | 69.8% (67/96) | 94.8% (73/77) | 52.6% (50/95) | **6.2% (2/32)** | 78.9 | 59.0s | 11.0% (33/300) |
| ~3.0 | MLX `oQ3e-mtp` (`oMLX`, M5 32GB, `affine8` KV) | `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (`95e250a45e`) | **66.0% (198/300)** | +0.3 pp | 71.9% (69/96) | 94.8% (73/77) | 53.7% (51/95) | 15.6% (5/32) | 49.6 | 112.6s | 12.3% (37/300) |
| ~2.1 | GGUF `UD-IQ2_XXS` (`llama.cpp`, G4 96GB) | `unsloth/Qwen4-35B-A3B-GGUF` (`3260a77d6f`) | **60.7% (182/300)** | **-5.0 pp** | **62.5% (60/96)** | 92.2% (71/77) | **48.4% (46/95)** | 15.6% (5/32) | 69.2 | 61.3s | 11.0% (33/300) |

#### Context Bucket Curve, Language Breakdown & Paired Task Churn (6-Point BPW)

| Run Label | 16K | 32K | 64K | 128K | 128K vs 16K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BF16 (`vLLM`) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 84.2% (16/19) | -10.8 pp |
| FP8 (`vLLM`) | 90.0% (18/20) | 94.4% (17/18) | 85.0% (17/20) | 89.5% (17/19) | -0.5 pp |
| NVFP4 (`vLLM`) | 90.0% (18/20) | 100.0% (18/18) | 90.0% (18/20) | 89.5% (17/19) | -0.5 pp |
| GGUF `UD-Q4_K_M` (`llama.cpp`) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 94.7% (18/19) | -0.3 pp |
| MLX `oQ3e-mtp` (`oMLX`, `affine8` KV) | 95.0% (19/20) | 94.4% (17/18) | 95.0% (19/20) | 94.7% (18/19) | -0.3 pp |
| GGUF `UD-IQ2_XXS` (`llama.cpp`) | 95.0% (19/20) | 94.4% (17/18) | 85.0% (17/20) | 94.7% (18/19) | -0.3 pp |

| Run Label | `c` | `json_tools` | `python` | `rust` | `sqlite` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BF16 (`vLLM`) | 66.7% (16/24) | 53.7% (51/95) | 67.5% (52/77) | 72.5% (58/80) | 83.3% (20/24) |
| FP8 (`vLLM`) | 79.2% (19/24) | 51.6% (49/95) | 70.1% (54/77) | 63.7% (51/80) | 87.5% (21/24) |
| NVFP4 (`vLLM`) | 58.3% (14/24) | 54.7% (52/95) | 72.7% (56/77) | 63.7% (51/80) | 91.7% (22/24) |
| GGUF `UD-Q4_K_M` (`llama.cpp`) | 70.8% (17/24) | 52.6% (50/95) | 71.4% (55/77) | 60.0% (48/80) | 91.7% (22/24) |
| MLX `oQ3e-mtp` (`oMLX`, `affine8` KV) | 62.5% (15/24) | 53.7% (51/95) | 70.1% (54/77) | 72.5% (58/80) | 83.3% (20/24) |
| GGUF `UD-IQ2_XXS` (`llama.cpp`) | 62.5% (15/24) | 48.4% (46/95) | 67.5% (52/77) | 65.0% (52/80) | **70.8% (17/24)** |

Even when aggregate scores look flat, paired task outcomes still churn 12% to 15% vs BF16:

| Run vs BF16 Baseline (`300` shared tasks) | Both Pass | Both Fail | Regressions (BF16 Only) | Improvements (Run Only) | Total Flips | Net Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP8 (`vLLM`) | 174 | 83 | 23 | 20 | 43/300 (14.3%) | -3 |
| NVFP4 (`vLLM`) | 173 | 81 | 24 | 22 | 46/300 (15.3%) | -2 |
| GGUF `UD-Q4_K_M` (`llama.cpp`) | 174 | 85 | 23 | 18 | 41/300 (13.7%) | -5 |
| MLX `oQ3e-mtp` (`oMLX`, `affine8` KV) | 179 | 84 | 18 | 19 | 37/300 (12.3%) | +1 |
| GGUF `UD-IQ2_XXS` (`llama.cpp`) | 167 | 88 | **30** | 15 | 45/300 (15.0%) | **-15** |

### 2. Isolated 128K KV-Cache Sweep (`kv128k_repo`, `77/77` per run, `0` errors)

Raw files: [results/qwen4_kv_sweep_compare.md](results/qwen4_kv_sweep_compare.md) · [results/qwen4_kv_sweep_compare.json](results/qwen4_kv_sweep_compare.json)

Holding weights fixed and changing only KV-cache precision isolates KV damage from weight quantization:

| Weights + KV Cache Config (Engine) | `kv128k_repo` pass@1 | Delta vs Same Weights F16/BF16 KV | 16K | 32K | 64K | 128K | Median Decode tok/s (`kv128k`) | Mean infer (`kv128k`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 + BF16 KV (`vLLM`, G4 96GB) | 92.2% (71/77) | reference | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 84.2% (16/19) | 52.8 | 35.5s |
| FP8 + BF16 KV (`vLLM`, G4 96GB) | 89.6% (69/77) | baseline (FP8) | 90.0% (18/20) | 94.4% (17/18) | 85.0% (17/20) | 89.5% (17/19) | 54.6 | 32.7s |
| **FP8 + `FP8` KV** (`vLLM`, G4 96GB) | **90.9% (70/77)** | **+1.3 pp** | 90.0% (18/20) | 88.9% (16/18) | 90.0% (18/20) | **94.7% (18/19)** | **66.1** | 34.2s |
| MLX `oQ3e-mtp` + **`affine8` KV** (`oMLX`, M5 32GB) | **94.8% (73/77)** | +2.6 pp vs BF16 | 95.0% (19/20) | 94.4% (17/18) | 95.0% (19/20) | **94.7% (18/19)** | 43.5 | 124.3s |
| GGUF `UD-Q4_K_M` + F16 KV (`llama.cpp`, G4 96GB) | 94.8% (73/77) | baseline (Q4_K_M) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 94.7% (18/19) | 30.3 (78.9 overall) | 74.0s |
| **GGUF `UD-Q4_K_M` + `Q4_0` KV** (`llama.cpp`, G4 96GB) | **88.3% (68/77)** | **-6.5 pp** | 90.0% (18/20) | 94.4% (17/18) | **75.0% (15/20)** | 94.7% (18/19) | **15.2** | 126.0s |

Needle-depth recall across the KV sweep:

| Run Label | Depth 0.10 | Depth 0.35 | Depth 0.65 | Depth 0.90 |
| :--- | ---: | ---: | ---: | ---: |
| BF16 + BF16 KV (`vLLM`) | 84.2% (16/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| FP8 + BF16 KV (`vLLM`) | 89.5% (17/19) | 95.0% (19/20) | 85.0% (17/20) | 88.9% (16/18) |
| FP8 + `FP8` KV (`vLLM`) | 84.2% (16/19) | 95.0% (19/20) | 95.0% (19/20) | 88.9% (16/18) |
| GGUF `UD-Q4_K_M` + F16 KV (`llama.cpp`) | 94.7% (18/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| GGUF `UD-Q4_K_M` + `Q4_0` KV (`llama.cpp`) | 89.5% (17/19) | 85.0% (17/20) | 90.0% (18/20) | 88.9% (16/18) |

## Quickstart

### 1. Install

Core harness and verifier use only the Python standard library. Install optional extras for Parquet / Hugging Face Hub loading:

```bash
git clone https://github.com/nodelike/QuantCliff-128K.git
cd QuantCliff-128K
pip install -e ".[hf]"
```

### 2. Load the Dataset from Hugging Face

```python
from datasets import load_dataset

# 300-task stratified calibration split
lite = load_dataset("nodelike/QuantCliff-128K", "lite_300", split="test")

# Full 2,632-task benchmark
full = load_dataset("nodelike/QuantCliff-128K", split="test")
```

Or download the Parquet directly with `huggingface-hub`:

```bash
hf download nodelike/QuantCliff-128K data/quantcliff_lite_300-test.parquet --repo-type dataset --local-dir .
```

### 3. Evaluate Any OpenAI-Compatible Endpoint

> **Serving Context Requirement:** The 19 `128K` rows in `QuantCliff-Lite-300` (and 150 `128K` rows in `QuantCliff-128K`) measure `131,048..131,071` Qwen4 tokens *before* chat template and system prompt overhead (~49 tokens). Start your inference server (`vLLM`, `SGLang`, `oMLX`, `llama.cpp`) with **`--max-model-len 147456`** (128K prompt + 16K output headroom).

```bash
# Example: vLLM server configured for full 128K + 16K headroom
vllm serve Qwen/Qwen4-35B-A3B --max-model-len 147456 --port 8000

# Run QuantCliff-Lite-300 with crash-proof JSONL checkpointing
python3 -m quantcliff eval \
  --dataset data/quantcliff_lite_300-test.parquet \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen4-35B-A3B \
  --label qwen4-bf16 \
  --temperature 0.0 \
  --concurrency 4 \
  --checkpoint qwen4_bf16.ckpt.jsonl \
  --out-dir eval_runs
```

Compare any set of runs into paired Markdown and JSON tables:

```bash
python3 -m quantcliff compare \
  --reports eval_runs/qwen4-bf16.json eval_runs/qwen4-fp8.json eval_runs/qwen4-nvfp4.json \
  --out-md compare.md \
  --out-json compare.json
```

### 4. Diagnose Cliffs, Submit a 1 KB Pointer PR, or Export Every Eval Ever

Generate a copy-paste **Markdown Cliff Diagnostic Card** (95% Wilson CIs, paired task-flip matrix, exact two-sided McNemar `p`-value, auto-verdict) and a zero-conflict 1 KB pointer receipt (pure Python stdlib):

```bash
python3 -m quantcliff diagnose \
  --baseline eval_runs/qwen4-bf16.json \
  --candidate eval_runs/qwen4-cand.json \
  --trace eval_runs/qwen4-cand.ckpt.jsonl \
  --model-sha <40-char-hf-sha> \
  --baseline-sha <40-char-baseline-hf-sha> \
  --engine vllm --quant-format NVFP4 --kv-cache-dtype bf16 \
  --hardware "GCP G4 RTX PRO 6000 96GB" --submitter your-handle \
  --emit-submission
```

Verify any pointer receipt offline at `$0` CPU cost (schema, canary, `infra_aborts == 0`, 40-char HF SHAs, and optional `--trace` exact SHA-256 + `<= 1e-6` pass@1 drift):

```bash
python3 -m quantcliff verify-submission --dir submissions
```

Export any QuantCliff report or comparison JSON into `Every Eval Ever` (`evaleval` v0.4.0) normalized JSONL (pure stdlib) or Apache Parquet (optional `pyarrow`):

```bash
python3 -m quantcliff export-eee \
  --input results/qwen4_bpw_curve_compare.json \
  --out quantcliff_eee.jsonl
```

See [submissions/README.md](submissions/README.md) for the zero-conflict PR rules and [SKILL.md](SKILL.md) / [llms.txt](llms.txt) for AI coding agent integration.

### 5. `PrimeIntellect/verifiers` Adapter

Deterministic programmatic grading is exposed via `quantcliff.verifiers_adapter`:

```python
from quantcliff.verifiers_adapter import (
    build_verifiers_rubric,
    grade_completion,
    grade_tool_trajectory,
)

rubric = build_verifiers_rubric()  # (completion: str, info: dict) -> float in {0.0, 1.0}
result = grade_completion(row, model_completion_text)
```

See [results/verifiers_config.json](results/verifiers_config.json) for column mappings and rubric entry points.

## Running the Test Suite

```bash
python3 -m unittest discover -s tests -v
```

## Non-Training Notice & Licenses

- **Canary:** `QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612` (`eval_only: true`).
- **Dataset (`nodelike/QuantCliff-128K` on Hugging Face):** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), strictly for evaluation and diagnostics. Prohibited for model training, fine-tuning, RL training, or distillation.
- **Harness & Verifier Code (this repository):** [Apache-2.0](LICENSE).
