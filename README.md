# QuantCliff-128K

**A 2,632-task, 100% deterministic sandbox-verified benchmark probing quantization cliffs, 128K KV-cache retention, multi-turn tool-call recovery, and long-horizon coding drift.**

- **Hugging Face Dataset:** [huggingface.co/datasets/nodelike/QuantCliff-128K](https://huggingface.co/datasets/nodelike/QuantCliff-128K) (`default`: 2,632 rows, `lite_300`: 300 stratified rows)
- **Inference Lab & Hardware Recipes:** [github.com/nodelike/anumana](https://github.com/nodelike/anumana)
- **Compliance Canary:** `QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612` (`eval_only: true`, non-training diagnostic benchmark)

## Four Evaluation Pillars

Every task executes inside a deterministic local sandbox (Python, Rust `rustc`, C `cc`, SQLite, or a stateful multi-turn JSON tool simulator) with zero LLM-as-a-judge variance:

| Pillar | Full (`default`) | Lite (`lite_300`) | Languages | Diagnostic Target |
| :--- | ---: | ---: | :--- | :--- |
| `precision_code` | 938 | 96 | Python, Rust, C, SQLite | Exact arithmetic, IEEE-754/ULP rounding, bitwise packing, concurrency, ledgers, and SQL window/MVCC semantics |
| `kv128k_repo` | 602 | 77 | Python, Rust | Exact Qwen4-tokenized multi-file repositories across 16K, 32K, 64K, and 128K context buckets at 4 needle depths (`0.10`, `0.35`, `0.65`, `0.90`) |
| `tool_recovery` | 831 | 95 | `json_tools` | Strict JSON Schema argument conformance (`strict_schema`) and multi-turn fault/trap recovery (`stateful_trap`) |
| `spec_decode_suite` | 261 | 32 | Python, Rust | Long-horizon refactors, codecs, planners, and deterministic state machines sensitive to sustained decode drift |
| **Total** | **2,632** | **300** | **5 languages** | **100% sandbox-verified** |

## Live Leaderboard (`QuantCliff-Lite-300`)

Spotless paired calibration (**300/300 vs 300/300**, **0 infrastructure aborts**) comparing `Qwen/Qwen4-35B-A3B` BF16 on GCP G4 (RTX PRO 6000 96GB, vLLM, `--max-model-len 147456`) against 3-bit `oQ3e-mtp` with `KV-affine8` cache quantization on Apple M5 32GB (oMLX). Full artifacts live in [results/qwen4_bf16_vs_oq3e_compare.md](results/qwen4_bf16_vs_oq3e_compare.md) and [results/qwen4_bf16_vs_oq3e_compare.json](results/qwen4_bf16_vs_oq3e_compare.json).

*Entry #2 (`Nanbeige/Nanbeige4.3-3B` BF16 vs INT4 calibration) is currently in progress.*

### Overall and Pillar Breakdown

| Run Label | Model | Overall pass@1 | Delta vs Base | `precision_code` | `kv128k_repo` | `tool_recovery` | `spec_decode_suite` | Median tok/s | Mean infer (s) | Truncated |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | `Qwen/Qwen4-35B-A3B` | **65.7% (197/300)** | baseline | 69.8% (67/96) | 92.2% (71/77) | 53.7% (51/95) | **25.0% (8/32)** | 71.9 | 50.8s | 12.0% (36/300) |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | `qwen4` | **66.0% (198/300)** | +0.3 pp | 71.9% (69/96) | 94.8% (73/77) | 53.7% (51/95) | **15.6% (5/32)** | 49.6 | 112.6s | 12.3% (37/300) |

### KV-128K Context Curve & Needle-Depth Recall

| Run Label | 16K | 32K | 64K | 128K | 128K vs 16K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 95.0% (19/20) | 100.0% (18/18) | 90.0% (18/20) | 84.2% (16/19) | -10.8 pp |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 95.0% (19/20) | 94.4% (17/18) | 95.0% (19/20) | 94.7% (18/19) | -0.3 pp |

| Run Label | Depth 0.10 | Depth 0.35 | Depth 0.65 | Depth 0.90 |
| :--- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 84.2% (16/19) | 95.0% (19/20) | 90.0% (18/20) | 100.0% (18/18) |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 94.7% (18/19) | 95.0% (19/20) | 95.0% (19/20) | 94.4% (17/18) |

### Language Breakdown & Paired Task Churn

| Run Label | `c` | `json_tools` | `python` | `rust` | `sqlite` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B BF16 (GCP G4 96GB) | 66.7% (16/24) | 53.7% (51/95) | 67.5% (52/77) | 72.5% (58/80) | 83.3% (20/24) |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 62.5% (15/24) | 53.7% (51/95) | 70.1% (54/77) | 72.5% (58/80) | 83.3% (20/24) |

| Comparison vs BF16 Baseline | Shared | Both Pass | Both Fail | BF16-Only Regressions | oQ3e-Only Improvements | Total Flips |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B oQ3e-mtp (M5 32GB, KV-affine8) | 300 | 179 | 84 | 18 | 19 | **37/300 (12.3%)** |

**Key findings:**
- Despite `+0.3 pp` aggregate parity (`66.0%` vs `65.7%`), **37/300 tasks (12.3%) flipped pass/fail outcome** between BF16 and `oQ3e-mtp` (`18` regressions, `19` improvements).
- `spec_decode_suite` exposes a clear cliff: **25.0% (8/32)** in BF16 vs **15.6% (5/32)** in `oQ3e-mtp` (**-9.4 pp / -37.5% relative**), along with a `-4.2 pp` dip in C (`66.7%` -> `62.5%`).
- `oQ3e-mtp` with `KV-affine8` maintained `94.4%..95.0%` across all 16K..128K buckets and all needle depths (`0.10..0.90`).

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

> **Serving Context Requirement:** The 19 `128K` rows in `QuantCliff-Lite-300` (and 150 `128K` rows in `QuantCliff-128K`) measure `131,048..131,071` Qwen4 tokens *before* chat template and system prompt overhead (~49 tokens). Start your inference server (vLLM, SGLang, oMLX, llama.cpp) with **`--max-model-len 147456`** (128K prompt + 16K output headroom).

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

Compare BF16 vs quantized runs into paired Markdown and JSON tables:

```bash
python3 -m quantcliff compare \
  --reports eval_runs/qwen4-bf16.json eval_runs/qwen4-oq3e.json \
  --out-md compare.md \
  --out-json compare.json
```

### 4. `PrimeIntellect/verifiers` Adapter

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
