---
name: quantcliff-128k
description: Run QuantCliff-128K diagnostics on local or cloud LLM quants and KV caches, check known cliffs and falsified configs in submissions/, emit 1 KB pointer PRs, and export Every Eval Ever rows.
---

# QuantCliff-128K Agent Skill

Evaluate quantization and 128K KV-cache regressions deterministically (zero LLM-as-a-judge, pure Python stdlib).

## 1. Check Known Cliffs Before Burning GPU Hours

Inspect `submissions/*.json` first (each file is ~1-2 KB with pinned 40-char HF SHAs and `verdict`: `BASELINE`, `PARITY`, `CLIFF`, `IMPROVEMENT`, `INCONCLUSIVE`, or `FALSIFIED`):

```bash
python3 -m quantcliff verify-submission --dir submissions
```

Already proven on `Qwen/Qwen4-35B-A3B`:
- `FP8`, `NVFP4`, `MLX oQ3e-mtp`, and `FP8 + FP8-KV` hold `PARITY` (no significant drop vs BF16).
- `GGUF UD-Q4_K_M` hits a localized `spec_decode_suite` `CLIFF` (`p=0.0312`).
- `GGUF UD-IQ2_XXS` hits an overall `CLIFF` (`-5.0 pp`, `p=0.0357`).
- `GGUF UD-Q4_K_M + Q4_0-KV` is `FALSIFIED` (`-6.5 pp`, `-15.0 pp` at 64K, `15.2 tok/s`).

## 2. Evaluate and Diagnose in 2 Commands

Serve the model with `--max-model-len 147456` (128K prompt + 16K output headroom) and run `QuantCliff-Lite-300`:

```bash
python3 -m quantcliff eval \
  --dataset data/quantcliff_lite_300-test.parquet \
  --base-url http://127.0.0.1:8000/v1 \
  --model <model_id> --label <run_label> --temperature 0.0 \
  --concurrency 4 --checkpoint eval_runs/<run>.ckpt.jsonl --out-dir eval_runs
```

Generate a copy-paste Markdown Cliff Diagnostic Card (95% Wilson CIs, paired task-flip matrix, exact two-sided McNemar `p`-value) and a 1 KB pointer receipt:

```bash
python3 -m quantcliff diagnose \
  --baseline eval_runs/baseline.json --candidate eval_runs/candidate.json \
  --trace eval_runs/candidate.ckpt.jsonl \
  --model-sha <40-char-hf-sha> --baseline-sha <40-char-hf-sha> \
  --engine <vllm|llama.cpp|oMLX|sglang> --quant-format <fmt> \
  --kv-cache-dtype <bf16|fp8|affine8|q4_0> --hardware "<rig>" \
  --submitter <handle> --emit-submission
```

## 3. Verify Offline and Open a Zero-Conflict PR

```bash
python3 -m quantcliff verify-submission submissions/<YYYY-MM-DD>_<slug>.json --trace eval_runs/candidate.ckpt.jsonl
```

Rules for PRs (enforced by `$0` CPU GitHub Actions):
- Add ONLY `submissions/<YYYY-MM-DD>_<slug>.json` (never edit a shared catalog; never commit raw traces).
- Require `eval_only: true`, exact canary `QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612`, `infra_aborts == 0`, pinned 40-char HF SHAs, and `<= 1e-6` pass@1 drift.
- Never extrapolate `N=32` fluctuations with `p >= 0.05` as a cliff; trust the exact McNemar `p`-value.

## 4. Export Every Eval Ever (`evaleval`) Rows

```bash
python3 -m quantcliff export-eee --input results/qwen4_bpw_curve_compare.json --out out.jsonl
```

Pass `.parquet` instead of `.jsonl` when `pyarrow` is installed, or `--level instance` on a full eval report JSON.
