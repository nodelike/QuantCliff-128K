# QuantCliff-128K Pointer Submissions

Submit verified quantization, KV-cache, or engine runs by adding a single **~1 KB pointer JSON** under `submissions/<YYYY-MM-DD>_<slug>.json`. Never edit a shared leaderboard file in a PR, so concurrent PRs have **zero merge conflicts**.

## Submission Rules

1. **One file per run:** `submissions/<YYYY-MM-DD>_<slug>.json` (strictly `<= 32 KB`, target ~1 KB). Host large `.ckpt.jsonl` or Parquet traces on Hugging Face or object storage and pin `artifacts.trace_sha256` + `artifacts.trace_url`.
2. **Zero infra aborts:** `infra_aborts` must equal `0`. Re-run any aborted tasks via `--checkpoint` before submitting.
3. **Pinned 40-char SHAs:** Pin exact 40-character lowercase hex commit SHAs for `model.hf_revision`, `dataset.hf_revision`, and `baseline.hf_revision` (when paired).
4. **Eval-only compliance:** `eval_only` must be `true` and `canary` must equal `QUANTCLIFF_128K_EVAL_ONLY_CANARY_202612`.
5. **Valid verdicts:** `BASELINE`, `PARITY`, `CLIFF`, `IMPROVEMENT`, `INCONCLUSIVE`, or `FALSIFIED` (negative results and broken quants are explicitly welcome!).

## 2-Command Workflow

Generate a Markdown Cliff Diagnostic Card plus a ready-to-PR pointer receipt:

```bash
python3 -m quantcliff diagnose \
  --baseline eval_runs/bf16.json \
  --candidate eval_runs/candidate.json \
  --trace eval_runs/candidate.ckpt.jsonl \
  --model-sha <40-char-hf-sha> \
  --baseline-sha <40-char-baseline-hf-sha> \
  --engine vllm \
  --quant-format NVFP4 \
  --kv-cache-dtype bf16 \
  --hardware "GCP G4 RTX PRO 6000 96GB" \
  --submitter your-github-handle \
  --emit-submission submissions/2026-12-10_my-run.json
```

Verify schema, math consistency, and exact trace SHA-256 + pass@1 (`<= 1e-6` drift) offline at `$0` CPU cost:

```bash
python3 -m quantcliff verify-submission submissions/2026-12-10_my-run.json --trace eval_runs/candidate.ckpt.jsonl
```

GitHub Actions (`.github/workflows/verify-submission.yml`) runs `python3 -m quantcliff verify-submission --dir submissions` and the full unit test suite automatically on every PR touching `submissions/`.
