#!/usr/bin/env python3
"""Unit and integration tests for QuantCliff-128K Decision #7 Vertical Wedge (stdlib unittest)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from quantcliff.cli import main as cli_main
from quantcliff.config import EVAL_ONLY_CANARY
from quantcliff.diagnose import (
    DEFAULT_DATASET_REVISION,
    build_submission_pointer,
    diagnose_reports,
    mcnemar_exact_p,
    render_diagnostic_card,
    wilson_ci_95,
)
from quantcliff.eval_runner import summarize_eval_results
from quantcliff.export_eee import (
    EEE_AGGREGATE_FIELDS,
    EEE_INSTANCE_FIELDS,
    EEE_SCHEMA_VERSION,
    ParquetDependencyError,
    export_eee_records,
)
from quantcliff.submissions import (
    EM_DASH,
    EN_DASH,
    MAX_SUBMISSION_BYTES,
    validate_submission_dict,
    verify_submission_file,
    verify_submissions_directory,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FAKE_SHA_BASE = "a" * 40
FAKE_SHA_CAND = "b" * 40


def _make_report(
    outcomes: list[tuple[str, str, str, bool]],
    *,
    label: str = "run",
    model: str = "org/model",
    tps: float = 80.0,
    infra_error_ids: set[str] | None = None,
) -> dict[str, Any]:
    infra_ids = infra_error_ids or set()
    rows: list[dict[str, Any]] = []
    for tid, pillar, lang, passed in outcomes:
        row: dict[str, Any] = {
            "task_id": tid,
            "pillar": pillar,
            "language": lang,
            "context_bucket_tokens": 131072 if pillar == "kv128k_repo" else 0,
            "needle_depth": 0.65 if pillar == "kv128k_repo" else -1.0,
            "passed": False if tid in infra_ids else passed,
            "detail": "eval_error: timeout" if tid in infra_ids else ("ok" if passed else "fail"),
            "finish_reason": "stop",
            "infer_seconds": 10.0,
            "seconds": 10.0,
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "decode_tps": tps,
            "end_to_end_tps": tps,
            "tps_source": "end_to_end",
        }
        if tid in infra_ids:
            row["infra_error"] = True
        rows.append(row)
    return summarize_eval_results(
        rows,
        label=label,
        model=model,
        base_url="http://127.0.0.1:8000/v1",
        dataset_path="data/quantcliff_lite_300-test.parquet",
        run_config={"temperature": 0.0, "max_model_len": 147456},
    )


def _write_trace_jsonl(path: Path, report: dict[str, Any]) -> str:
    lines = [json.dumps(r, sort_keys=True) for r in report["results"]]
    content = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


class StatisticalMathAndDiagnoseTests(unittest.TestCase):
    def test_wilson_ci_95_exact_values_and_boundaries(self) -> None:
        self.assertEqual(wilson_ci_95(0, 0), (0.0, 0.0))

        lo0, hi0 = wilson_ci_95(0, 100)
        z2 = 1.959963984540054**2
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, z2 / (100.0 + z2), places=6)

        lo1, hi1 = wilson_ci_95(100, 100)
        self.assertEqual(hi1, 1.0)
        self.assertAlmostEqual(lo1, 100.0 / (100.0 + z2), places=6)

        # Matches exact BF16 Qwen4 197/300 Wilson 95% CI with exact z=1.959963984540054
        lo, hi = wilson_ci_95(197, 300)
        self.assertAlmostEqual(lo, 0.601260, places=6)
        self.assertAlmostEqual(hi, 0.708112, places=6)
        self.assertLess(lo, 197 / 300)
        self.assertGreater(hi, 197 / 300)

    def test_mcnemar_exact_p_values_symmetry_and_large_n(self) -> None:
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)
        # Exact N=32 noisy fluctuation: 3 regressions, 0 improvements -> 2 * (1/8) = 0.25
        self.assertAlmostEqual(mcnemar_exact_p(3, 0), 0.25, places=12)
        self.assertAlmostEqual(mcnemar_exact_p(0, 3), 0.25, places=12)
        # Exact localized spec_decode_suite cliff: 6 regressions, 0 improvements -> 2 * (1/64) = 0.03125
        self.assertAlmostEqual(mcnemar_exact_p(6, 0), 0.03125, places=12)
        # Exact UD-IQ2_XXS vs BF16: b=30, c=15 -> m=45, k=15
        expected_45 = 2.0 * sum(math.comb(45, i) for i in range(16)) / (2**45)
        self.assertAlmostEqual(mcnemar_exact_p(30, 15), expected_45, places=12)
        self.assertLess(mcnemar_exact_p(30, 15), 0.05)

        # Equal discordant counts always yield p = 1.0
        self.assertEqual(mcnemar_exact_p(12, 12), 1.0)

        # Large discordant count m=2000 must not overflow IEEE-754 floats
        p_large = mcnemar_exact_p(1100, 900)
        self.assertGreater(p_large, 0.0)
        self.assertLess(p_large, 1e-5)

        with self.assertRaises(ValueError):
            mcnemar_exact_p(-1, 5)

    def test_diagnose_noisy_n32_is_inconclusive_not_cliff(self) -> None:
        # N=32 spec_decode_suite: baseline 8/32, candidate 5/32 (b=3, c=0 -> p=0.25)
        base_outcomes = [(f"spec_{i:02d}", "spec_decode_suite", "python", i < 8) for i in range(32)]
        cand_outcomes = [(f"spec_{i:02d}", "spec_decode_suite", "python", i < 5) for i in range(32)]
        base_rep = _make_report(base_outcomes, label="bf16", model="org/bf16")
        cand_rep = _make_report(cand_outcomes, label="nvfp4", model="org/nvfp4")

        diag = diagnose_reports(base_rep, cand_rep)
        self.assertEqual(diag["verdict"], "INCONCLUSIVE")
        self.assertAlmostEqual(diag["overall"]["paired"]["mcnemar_p"], 0.25, places=6)
        self.assertFalse(diag["overall"]["paired"]["significant"])
        self.assertIn("insufficient power / not significant", diag["overall"]["paired"]["significance_label"])

        card = render_diagnostic_card(diag)
        self.assertIn("`INCONCLUSIVE`", card)
        self.assertIn("0.2500 (3/0)", card)
        self.assertIn("insufficient power / not significant", card)
        self.assertNotIn(EM_DASH, card)
        self.assertNotIn(EN_DASH, card)

    def test_diagnose_verdicts_cliff_localized_parity_improvement_and_aborts(self) -> None:
        # 1. Localized pillar cliff (flat overall, spec_decode_suite b=6, c=0 -> p=0.03125)
        base_rows: list[tuple[str, str, str, bool]] = []
        cand_rows: list[tuple[str, str, str, bool]] = []
        for i in range(100):
            base_rows.append((f"p_{i:03d}", "precision_code", "python", i < 70))
            # +4 improvements on precision_code to keep overall nearly flat
            cand_rows.append((f"p_{i:03d}", "precision_code", "python", i < 74))
        for i in range(32):
            base_rows.append((f"s_{i:02d}", "spec_decode_suite", "rust", i < 8))
            cand_rows.append((f"s_{i:02d}", "spec_decode_suite", "rust", i < 2))

        diag_loc = diagnose_reports(
            _make_report(base_rows, label="bf16"),
            _make_report(cand_rows, label="q4km"),
        )
        self.assertEqual(diag_loc["verdict"], "CLIFF")
        self.assertIn("spec_decode_suite", diag_loc["verdict_reason"])
        self.assertAlmostEqual(diag_loc["by_pillar"]["spec_decode_suite"]["paired"]["mcnemar_p"], 0.03125, places=6)

        # 2. Overall PARITY (N=100, b=5, c=5 -> p=1.0)
        b_par = [(f"t_{i:03d}", "precision_code", "python", i < 60) for i in range(100)]
        c_par = [(f"t_{i:03d}", "precision_code", "python", (5 <= i < 65)) for i in range(100)]
        diag_par = diagnose_reports(_make_report(b_par, label="bf16"), _make_report(c_par, label="fp8"))
        self.assertEqual(diag_par["verdict"], "PARITY")
        self.assertEqual(diag_par["overall"]["paired"]["total_flips"], 10)
        self.assertAlmostEqual(diag_par["overall"]["paired"]["flip_rate"], 0.1, places=6)

        # 3. Overall IMPROVEMENT (N=100, b=0, c=12 -> p<0.001)
        b_imp = [(f"t_{i:03d}", "tool_recovery", "json_tools", i < 50) for i in range(100)]
        c_imp = [(f"t_{i:03d}", "tool_recovery", "json_tools", i < 62) for i in range(100)]
        diag_imp = diagnose_reports(_make_report(b_imp, label="base"), _make_report(c_imp, label="better"))
        self.assertEqual(diag_imp["verdict"], "IMPROVEMENT")
        self.assertLess(diag_imp["overall"]["paired"]["mcnemar_p"], 0.001)

        # 4. Non-zero infra_aborts forces INCONCLUSIVE
        diag_abort = diagnose_reports(
            _make_report(b_imp, label="base"),
            _make_report(c_imp, label="broken", infra_error_ids={"t_000"}),
        )
        self.assertEqual(diag_abort["verdict"], "INCONCLUSIVE")
        self.assertIn("infra aborts", diag_abort["verdict_reason"])

        # 5. Subset candidate (77 kv128k_repo tasks vs 177-task baseline) aligns on shared subset
        b_full = [(f"p_{i:03d}", "precision_code", "python", i < 50) for i in range(100)] + [
            (f"k_{i:02d}", "kv128k_repo", "rust", i < 70) for i in range(77)
        ]
        c_sub = [(f"k_{i:02d}", "kv128k_repo", "rust", i < 71) for i in range(77)]
        diag_sub = diagnose_reports(_make_report(b_full, label="full"), _make_report(c_sub, label="kv_only"))
        self.assertEqual(diag_sub["overall"]["scope"], "shared_subset")
        self.assertEqual(diag_sub["overall"]["baseline"]["total"], 77)
        self.assertEqual(diag_sub["verdict"], "PARITY")

    def test_diagnose_cli_emit_submission_and_verify_roundtrip(self) -> None:
        base_rows = [(f"t_{i:03d}", "precision_code", "python", i < 70) for i in range(100)]
        cand_rows = [(f"t_{i:03d}", "precision_code", "python", i < 55) for i in range(100)]
        base_rep = _make_report(base_rows, label="bf16", model="org/bf16")
        cand_rep = _make_report(cand_rows, label="iq2", model="org/iq2")

        with tempfile.TemporaryDirectory(prefix="qc_diag_") as td:
            tdir = Path(td)
            p_base = tdir / "base.json"
            p_cand = tdir / "cand.json"
            p_trace = tdir / "cand.ckpt.jsonl"
            p_md = tdir / "card.md"
            p_js = tdir / "diag.json"
            p_sub = tdir / "2026-12-10_iq2.json"

            p_base.write_text(json.dumps(base_rep, indent=2), encoding="utf-8")
            p_cand.write_text(json.dumps(cand_rep, indent=2), encoding="utf-8")
            _write_trace_jsonl(p_trace, cand_rep)

            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = cli_main(
                    [
                        "diagnose",
                        "--baseline",
                        str(p_base),
                        "--candidate",
                        str(p_cand),
                        "--out",
                        str(p_md),
                        "--json-out",
                        str(p_js),
                        "--trace",
                        str(p_trace),
                        "--model-sha",
                        FAKE_SHA_CAND,
                        "--baseline-sha",
                        FAKE_SHA_BASE,
                        "--engine",
                        "llama.cpp",
                        "--quant-format",
                        "GGUF-UD-IQ2_XXS",
                        "--kv-cache-dtype",
                        "f16",
                        "--hardware",
                        "Test GPU",
                        "--submitter",
                        "tester",
                        "--emit-submission",
                        str(p_sub),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("`CLIFF`", p_md.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(p_js.read_text(encoding="utf-8"))["verdict"], "CLIFF")

            # Now verify the emitted submission offline against the exact trace
            buf_v = io.StringIO()
            with redirect_stdout(buf_v):
                vrc = cli_main(["verify-submission", str(p_sub), "--trace", str(p_trace), "--json"])
            self.assertEqual(vrc, 0)
            vdata = json.loads(buf_v.getvalue())
            self.assertTrue(vdata["ok"])
            self.assertLessEqual(vdata["results"][0]["trace_verification"]["max_drift"], 1e-6)

            # Also verify --emit-submission - embeds pointer JSON cleanly in stdout
            buf_inline = io.StringIO()
            with redirect_stdout(buf_inline):
                rc2 = cli_main(
                    [
                        "diagnose",
                        "--baseline",
                        str(p_base),
                        "--candidate",
                        str(p_cand),
                        "--emit-submission",
                        "-",
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertIn("### Pointer Submission JSON", buf_inline.getvalue())

            # Minor 3: omitting --trace hashes raw candidate JSON bytes so verify-submission --trace <cand.json> passes
            p_sub_notrace = tdir / "2026-12-10_iq2_notrace.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc3 = cli_main(
                    [
                        "diagnose",
                        "--baseline",
                        str(p_base),
                        "--candidate",
                        str(p_cand),
                        "--model-sha",
                        FAKE_SHA_CAND,
                        "--baseline-sha",
                        FAKE_SHA_BASE,
                        "--emit-submission",
                        str(p_sub_notrace),
                    ]
                )
            self.assertEqual(rc3, 0)
            res_cand_trace = verify_submission_file(p_sub_notrace, trace_path=p_cand)
            self.assertTrue(res_cand_trace["ok"], res_cand_trace)

    def test_diagnose_partial_overlap_symmetric_alignment_alpha_and_none_config(self) -> None:
        # Major 2: Unaligned candidate pass rate (25%) is LOWER than baseline (50%),
        # yet on the 10 shared tasks candidate beats baseline 10-0 (b=0, c=10, p=0.00195).
        # Must symmetrically align BOTH overall and pillar to shared tasks and emit IMPROVEMENT, not CLIFF.
        base_outcomes = [(f"base_only_{i:02d}", "precision_code", "python", True) for i in range(10)] + [
            (f"shared_{i:02d}", "precision_code", "python", False) for i in range(10)
        ]
        cand_outcomes = [(f"cand_only_{i:02d}", "precision_code", "python", False) for i in range(30)] + [
            (f"shared_{i:02d}", "precision_code", "python", True) for i in range(10)
        ]
        base_rep = _make_report(base_outcomes, label="base")
        cand_rep = _make_report(cand_outcomes, label="cand")
        cand_rep["config"] = {"temperature": None, "max_model_len": None}

        diag = diagnose_reports(base_rep, cand_rep)
        self.assertEqual(diag["overall"]["scope"], "shared_subset")
        self.assertEqual(diag["overall"]["baseline"]["passed"], 0)
        self.assertEqual(diag["overall"]["baseline"]["total"], 10)
        self.assertEqual(diag["overall"]["candidate"]["passed"], 10)
        self.assertEqual(diag["overall"]["candidate"]["total"], 10)
        self.assertAlmostEqual(diag["overall"]["delta_pp"], 100.0, places=2)
        self.assertEqual(diag["by_pillar"]["precision_code"]["baseline"]["total"], 10)
        self.assertEqual(diag["by_pillar"]["precision_code"]["candidate"]["total"], 10)
        self.assertAlmostEqual(diag["by_pillar"]["precision_code"]["delta_pp"], 100.0, places=2)
        self.assertEqual(diag["verdict"], "IMPROVEMENT")

        # Minor 2: explicit None config values must not crash build_submission_pointer
        ptr = build_submission_pointer(
            diag,
            cand_rep,
            baseline_report=base_rep,
            model_hf_revision=FAKE_SHA_CAND,
            baseline_hf_revision=FAKE_SHA_BASE,
        )
        self.assertEqual(ptr["runtime"]["temperature"], 0.0)
        self.assertEqual(ptr["runtime"]["max_model_len"], 147456)

        # Minor 1: custom alpha=0.01 must appear in noisy sub-pillar note (not hardcoded 0.05)
        b_par = [(f"p_{i:03d}", "precision_code", "python", i < 50) for i in range(80)] + [
            (f"s_{i:02d}", "spec_decode_suite", "rust", i < 8) for i in range(32)
        ]
        c_par = [(f"p_{i:03d}", "precision_code", "python", i < 53) for i in range(80)] + [
            (f"s_{i:02d}", "spec_decode_suite", "rust", i < 5) for i in range(32)
        ]
        diag_a01 = diagnose_reports(_make_report(b_par, label="b"), _make_report(c_par, label="c"), alpha=0.01)
        self.assertEqual(diag_a01["verdict"], "PARITY")
        self.assertIn("p >= 0.01", diag_a01["verdict_reason"])
        self.assertNotIn("p >= 0.05", diag_a01["verdict_reason"])


class SubmissionVerificationAndAntiGamingTests(unittest.TestCase):
    def test_all_seeded_repo_submissions_pass_offline_verify(self) -> None:
        sub_dir = REPO_ROOT / "submissions"
        self.assertTrue((sub_dir / "schema.json").is_file())
        self.assertTrue((sub_dir / "README.md").is_file())

        # Verify via --dir submissions AND via direct directory positional arg
        for cli_args in (
            ["verify-submission", "--dir", str(sub_dir), "--json"],
            ["verify-submission", str(sub_dir), "--json"],
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(cli_args)
            self.assertEqual(rc, 0, buf.getvalue())
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"], payload)
            self.assertEqual(payload["directory_errors"], [])
            self.assertEqual(len(payload["results"]), 8)
            verdicts = {r["verdict"] for r in payload["results"]}
            self.assertTrue({"BASELINE", "PARITY", "CLIFF", "FALSIFIED"}.issubset(verdicts))

        # Major 4: Every seeded submission pins an immutable HF resolve/<40-hex>/traces/ URL
        for p in sorted(sub_dir.glob("20*.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            url = obj["artifacts"]["trace_url"]
            self.assertRegex(
                url,
                r"^https://huggingface\.co/datasets/nodelike/QuantCliff-128K/resolve/[0-9a-f]{40}/traces/qwen4_35b_a3b/\S+\.ckpt\.jsonl$",
            )

    def test_verify_submissions_directory_audit_rejections(self) -> None:
        sub_dir = REPO_ROOT / "submissions"
        sample_file = sorted(sub_dir.glob("20*.json"))[0]
        sample_text = sample_file.read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="qc_dir_audit_") as td:
            tdir = Path(td)
            (tdir / "README.md").write_text("# Submissions\n", encoding="utf-8")
            (tdir / "schema.json").write_text((sub_dir / "schema.json").read_text(encoding="utf-8"), encoding="utf-8")
            (tdir / sample_file.name).write_text(sample_text, encoding="utf-8")
            self.assertTrue(verify_submissions_directory(tdir)["ok"])

            # Unexpected file name rejected
            bad_file = tdir / "notes.txt"
            bad_file.write_text("oops\n", encoding="utf-8")
            res1 = verify_submissions_directory(tdir)
            self.assertFalse(res1["ok"])
            self.assertTrue(any("unexpected or misnamed" in e for e in res1["directory_errors"]))
            bad_file.unlink()

            # Invalid calendar date prefix rejected
            bad_date = tdir / "2026-02-31_bad-date.json"
            bad_date.write_text(sample_text, encoding="utf-8")
            res_date = verify_submissions_directory(tdir)
            self.assertFalse(res_date["ok"])
            self.assertTrue(any("invalid calendar date" in e for e in res_date["directory_errors"]))
            bad_date.unlink()

            # Unexpected subdirectory rejected
            nested = tdir / "nested"
            nested.mkdir()
            (nested / "2026-12-10_nested.json").write_text(sample_text, encoding="utf-8")
            res2 = verify_submissions_directory(tdir)
            self.assertFalse(res2["ok"])
            self.assertTrue(any("unexpected subdirectory" in e for e in res2["directory_errors"]))
            (nested / "2026-12-10_nested.json").unlink()
            nested.rmdir()

            # Duplicate submission_id across two files rejected
            dup_file = tdir / "2026-12-11_duplicate-copy.json"
            dup_file.write_text(sample_text, encoding="utf-8")
            res3 = verify_submissions_directory(tdir)
            self.assertFalse(res3["ok"])
            self.assertTrue(any("duplicate submission_id" in e for e in res3["directory_errors"]))
            dup_file.unlink()

            # Corrupt schema.json rejected
            (tdir / "schema.json").write_text("{not valid json", encoding="utf-8")
            res4 = verify_submissions_directory(tdir)
            self.assertFalse(res4["ok"])
            self.assertTrue(any("schema.json" in e for e in res4["directory_errors"]))

    def test_verify_submission_nan_infinity_paired_consistency_and_minor4(self) -> None:
        base_rows = [(f"t_{i:02d}", "precision_code", "python", i < 8) for i in range(10)]
        cand_rows = [(f"t_{i:02d}", "precision_code", "python", i < 7) for i in range(10)]
        base_rep = _make_report(base_rows, label="b")
        cand_rep = _make_report(cand_rows, label="c")
        diag = diagnose_reports(base_rep, cand_rep)

        with tempfile.TemporaryDirectory(prefix="qc_hardening_") as td:
            tdir = Path(td)
            trace_p = tdir / "trace.ckpt.jsonl"
            _write_trace_jsonl(trace_p, cand_rep)
            good = build_submission_pointer(
                diag,
                cand_rep,
                baseline_report=base_rep,
                trace_path=trace_p,
                model_hf_repo="org/cand",
                model_hf_revision=FAKE_SHA_CAND,
                baseline_hf_repo="org/base",
                baseline_hf_revision=FAKE_SHA_BASE,
                dataset_hf_revision=DEFAULT_DATASET_REVISION,
                engine="vllm",
                quant_format="NVFP4",
                kv_cache_dtype="bf16",
                hardware="Test Rig",
                submitter="tester",
            )
            self.assertEqual(validate_submission_dict(good), [])

            # Blocker 1: NaN / Infinity rejected in raw JSON AND in Python dict
            for bad_const in ("NaN", "Infinity", "-Infinity"):
                raw_json = json.dumps(good).replace('"pass_at_1": 0.7', f'"pass_at_1": {bad_const}', 1)
                p_bad = tdir / f"bad_{bad_const}.json"
                p_bad.write_text(raw_json, encoding="utf-8")
                res = verify_submission_file(p_bad)
                self.assertFalse(res["ok"])
                self.assertTrue(any("Non-RFC-8259" in e for e in res["errors"]), res)

            for field_path in (
                ("metrics", "pass_at_1"),
                ("metrics", "ci_95_low"),
                ("metrics", "ci_95_high"),
                ("metrics", "median_decode_tps"),
                ("runtime", "temperature"),
                ("paired_vs_baseline", "mcnemar_p"),
                ("paired_vs_baseline", "delta_pp"),
            ):
                for bad_val in (float("nan"), float("inf"), float("-inf")):
                    mutated = json.loads(json.dumps(good))
                    mutated[field_path[0]][field_path[1]] = bad_val
                    errs = validate_submission_dict(mutated)
                    self.assertTrue(len(errs) > 0, f"Expected failure for {field_path}={bad_val}")

            # Major 1: paired_vs_baseline consistency & verdict sign checks
            bad_dpp = json.loads(json.dumps(good))
            bad_dpp["paired_vs_baseline"]["delta_pp"] = -99.0
            self.assertTrue(any("delta_pp" in e for e in validate_submission_dict(bad_dpp)))

            bad_sh = json.loads(json.dumps(good))
            bad_sh["paired_vs_baseline"]["shared_tasks"] = 12
            bad_sh["paired_vs_baseline"]["both_fail"] = 4
            self.assertTrue(any("cannot exceed metrics.total" in e for e in validate_submission_dict(bad_sh)))

            bad_bp = json.loads(json.dumps(good))
            # bp=6, bf=3, reg=1, imp=0 -> sum=10, bp+imp=6 != metrics.passed=7
            bad_bp["paired_vs_baseline"]["both_pass"] = 6
            bad_bp["paired_vs_baseline"]["both_fail"] = 3
            self.assertTrue(any("both_pass + improvements" in e for e in validate_submission_dict(bad_bp)))

            no_base = json.loads(json.dumps(good))
            del no_base["baseline"]
            self.assertTrue(any("requires a 'baseline' block" in e for e in validate_submission_dict(no_base)))

            for req_v in ("PARITY", "CLIFF", "IMPROVEMENT"):
                no_paired = json.loads(json.dumps(good))
                no_paired["verdict"] = req_v
                del no_paired["paired_vs_baseline"]
                self.assertTrue(any("requires a 'paired_vs_baseline' block" in e for e in validate_submission_dict(no_paired)))

            # CLIFF rejected when regressions <= improvements; IMPROVEMENT rejected when improvements <= regressions
            bad_cliff = json.loads(json.dumps(good))
            bad_cliff["verdict"] = "CLIFF"
            bad_cliff["paired_vs_baseline"].update(
                {"both_pass": 7, "both_fail": 3, "regressions": 0, "improvements": 0, "net_delta": 0, "delta_pp": 0.0, "mcnemar_p": 1.0}
            )
            self.assertTrue(any("CLIFF" in e for e in validate_submission_dict(bad_cliff)))

            bad_imp = json.loads(json.dumps(good))
            bad_imp["verdict"] = "IMPROVEMENT"
            self.assertTrue(any("IMPROVEMENT" in e for e in validate_submission_dict(bad_imp)))

            # Minor 4: http:// URL rejected and naive timestamp without timezone rejected
            bad_url = json.loads(json.dumps(good))
            bad_url["artifacts"]["trace_url"] = "http://example.com/trace.jsonl"
            self.assertTrue(any("https://" in e for e in validate_submission_dict(bad_url)))

            bad_ts = json.loads(json.dumps(good))
            bad_ts["submitted_at_utc"] = "2026-12-10T04:21:07"
            self.assertTrue(any("timezone" in e for e in validate_submission_dict(bad_ts)))

    def test_verify_submission_anti_gaming_rejections(self) -> None:
        base_rows = [(f"t_{i:02d}", "precision_code", "python", i < 8) for i in range(10)]
        cand_rows = [(f"t_{i:02d}", "precision_code", "python", i < 7) for i in range(10)]
        base_rep = _make_report(base_rows, label="b")
        cand_rep = _make_report(cand_rows, label="c")
        diag = diagnose_reports(base_rep, cand_rep)

        with tempfile.TemporaryDirectory(prefix="qc_sub_") as td:
            tdir = Path(td)
            trace_p = tdir / "trace.ckpt.jsonl"
            _write_trace_jsonl(trace_p, cand_rep)
            good = build_submission_pointer(
                diag,
                cand_rep,
                baseline_report=base_rep,
                trace_path=trace_p,
                model_hf_repo="org/cand",
                model_hf_revision=FAKE_SHA_CAND,
                baseline_hf_repo="org/base",
                baseline_hf_revision=FAKE_SHA_BASE,
                dataset_hf_revision=DEFAULT_DATASET_REVISION,
                engine="vllm",
                quant_format="NVFP4",
                kv_cache_dtype="bf16",
                hardware="Test Rig",
                submitter="tester",
            )
            self.assertEqual(validate_submission_dict(good), [])

            # 1. Wrong canary / eval_only
            bad_canary = json.loads(json.dumps(good))
            bad_canary["eval_only"] = False
            bad_canary["canary"] = "WRONG"
            errs = validate_submission_dict(bad_canary)
            self.assertTrue(any("eval_only" in e for e in errs))
            self.assertTrue(any("canary" in e for e in errs))

            # 2. Non-zero infra_aborts
            bad_aborts = json.loads(json.dumps(good))
            bad_aborts["infra_aborts"] = 1
            self.assertTrue(any("infra_aborts" in e for e in validate_submission_dict(bad_aborts)))

            # 3. Unpinned / short / all-zero 40-char SHA
            bad_sha = json.loads(json.dumps(good))
            bad_sha["model"]["hf_revision"] = "c93e56b887"
            bad_sha["dataset"]["hf_revision"] = "0" * 40
            errs_sha = validate_submission_dict(bad_sha)
            self.assertTrue(any("model.hf_revision" in e for e in errs_sha))
            self.assertTrue(any("dataset.hf_revision" in e for e in errs_sha))

            # 4. Inflated pass_at_1 drifting > 1e-6 from passed/total
            bad_drift = json.loads(json.dumps(good))
            bad_drift["metrics"]["pass_at_1"] = 0.7001
            self.assertTrue(any("drifts" in e for e in validate_submission_dict(bad_drift)))

            # 5. Tampered McNemar p-value
            bad_p = json.loads(json.dumps(good))
            bad_p["paired_vs_baseline"]["mcnemar_p"] = 0.001
            self.assertTrue(any("mcnemar_p" in e for e in validate_submission_dict(bad_p)))

            # 6. Em dash or en dash in notes rejected
            bad_dash = json.loads(json.dumps(good))
            bad_dash["notes"] = f"Has {EM_DASH} and {EN_DASH}"
            errs_dash = validate_submission_dict(bad_dash)
            self.assertTrue(any("em dash" in e for e in errs_dash))
            self.assertTrue(any("en dash" in e for e in errs_dash))

            # 7. Oversized > 32 KB submission rejected
            sub_big = tdir / "big.json"
            big_obj = json.loads(json.dumps(good))
            big_obj["notes"] = "x" * (MAX_SUBMISSION_BYTES + 100)
            sub_big.write_text(json.dumps(big_obj), encoding="utf-8")
            res_big = verify_submission_file(sub_big)
            self.assertFalse(res_big["ok"])
            self.assertTrue(any("bytes" in e for e in res_big["errors"]))

            # 8. Trace tampering: SHA mismatch
            sub_ok = tdir / "ok.json"
            sub_ok.write_text(json.dumps(good, indent=2), encoding="utf-8")
            tampered_trace = tdir / "tampered.ckpt.jsonl"
            tampered_trace.write_text(trace_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            res_sha = verify_submission_file(sub_ok, trace_path=tampered_trace)
            self.assertFalse(res_sha["ok"])
            self.assertTrue(any("SHA-256 mismatch" in e for e in res_sha["errors"]))

            # 9. Trace gaming: duplicate task_id row even if SHA updated
            dup_trace = tdir / "dup.ckpt.jsonl"
            orig_lines = trace_p.read_text(encoding="utf-8").splitlines()
            dup_bytes = ("\n".join(orig_lines + [orig_lines[0]]) + "\n").encode("utf-8")
            dup_trace.write_bytes(dup_bytes)
            dup_sub_obj = json.loads(json.dumps(good))
            dup_sub_obj["artifacts"]["trace_sha256"] = hashlib.sha256(dup_bytes).hexdigest()
            sub_dup = tdir / "dup_sub.json"
            sub_dup.write_text(json.dumps(dup_sub_obj), encoding="utf-8")
            res_dup = verify_submission_file(sub_dup, trace_path=dup_trace)
            self.assertFalse(res_dup["ok"])
            self.assertTrue(any("duplicate task_id" in e for e in res_dup["errors"]))

            # 10. Trace with infra_error: true rejected
            abort_rep = _make_report(cand_rows, label="c", infra_error_ids={"t_09"})
            abort_trace = tdir / "abort.ckpt.jsonl"
            abort_sha = _write_trace_jsonl(abort_trace, abort_rep)
            abort_sub_obj = json.loads(json.dumps(good))
            abort_sub_obj["artifacts"]["trace_sha256"] = abort_sha
            sub_abort = tdir / "abort_sub.json"
            sub_abort.write_text(json.dumps(abort_sub_obj), encoding="utf-8")
            res_abort = verify_submission_file(sub_abort, trace_path=abort_trace)
            self.assertFalse(res_abort["ok"])
            self.assertTrue(any("infra_error" in e for e in res_abort["errors"]))


class EveryEvalEverExporterTests(unittest.TestCase):
    def test_export_eee_jsonl_on_real_qwen4_comparison_jsons(self) -> None:
        bpw_json = REPO_ROOT / "results" / "qwen4_bpw_curve_compare.json"
        kv_json = REPO_ROOT / "results" / "qwen4_kv_sweep_compare.json"
        self.assertTrue(bpw_json.is_file())
        self.assertTrue(kv_json.is_file())

        with tempfile.TemporaryDirectory(prefix="qc_eee_") as td:
            out_jsonl = Path(td) / "qwen4_eee.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "export-eee",
                        "--input",
                        str(bpw_json),
                        str(kv_json),
                        "--out",
                        str(out_jsonl),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            manifest = json.loads(buf.getvalue())
            self.assertEqual(manifest["schema_version"], EEE_SCHEMA_VERSION)
            self.assertEqual(manifest["format"], "jsonl")
            # Major 3: 186 raw rows deduplicated down to 132 unique rows (54 overlapping runs dropped)
            self.assertEqual(manifest["row_count"], 132)
            self.assertEqual(manifest["duplicates_dropped"], 54)

            rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 132)

            expected_keys = {name for name, _, _ in EEE_AGGREGATE_FIELDS}
            seen_pair_keys: set[tuple[str, str]] = set()
            for row in rows:
                self.assertEqual(set(row.keys()), expected_keys)
                pair_k = (row["evaluation_id"], row["evaluation_name"])
                self.assertNotIn(pair_k, seen_pair_keys)
                seen_pair_keys.add(pair_k)
                self.assertEqual(row["schema_version"], EEE_SCHEMA_VERSION)
                self.assertEqual(row["canary"], EVAL_ONLY_CANARY)
                self.assertTrue(row["eval_only"])
                self.assertGreaterEqual(row["score"], 0.0)
                self.assertLessEqual(row["score"], 1.0)
                self.assertLessEqual(row["ci_95_low"], row["score"])
                self.assertGreaterEqual(row["ci_95_high"], row["score"])

            overall_rows = [r for r in rows if r["slice_type"] == "overall"]
            # 6 BPW curve runs + 2 isolated KV sweep runs = 8 unique overall rows
            self.assertEqual(len(overall_rows), 8)
            by_model_name = {r["model_name"]: r for r in overall_rows}
            # Major 3: 77-task KV sweeps use apples-to-apples paired delta, not raw unaligned +25.24/+22.64
            self.assertAlmostEqual(
                by_model_name["Qwen4-35B-A3B FP8 + FP8-KV (GCP G4 96GB)"]["delta_vs_baseline_pp"],
                -1.3,
                places=2,
            )
            self.assertAlmostEqual(
                by_model_name["Qwen4-35B-A3B GGUF UD-Q4_K_M + Q4_0-KV (GCP G4 96GB)"]["delta_vs_baseline_pp"],
                -3.9,
                places=2,
            )

            # Re-exporting produces identical deterministic evaluation_id UUIDs
            out_jsonl_2 = Path(td) / "qwen4_eee_2.jsonl"
            export_eee_records([bpw_json, kv_json], out_jsonl_2)
            rows2 = [json.loads(line) for line in out_jsonl_2.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual([r["evaluation_id"] for r in rows], [r["evaluation_id"] for r in rows2])

    def test_export_eee_instance_level_and_parquet_mock(self) -> None:
        outcomes = [
            ("qc_p1", "precision_code", "python", True),
            ("qc_p2", "kv128k_repo", "rust", False),
            ("qc_p3", "tool_recovery", "json_tools", True),
        ]
        rep = _make_report(outcomes, label="qwen4-test", model="Qwen/Qwen4-35B-A3B")

        with tempfile.TemporaryDirectory(prefix="qc_eee_inst_") as td:
            tdir = Path(td)
            rep_path = tdir / "rep.json"
            rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            out_inst = tdir / "samples.jsonl"

            manifest = export_eee_records([rep_path, rep_path], out_inst, level="instance")
            self.assertEqual(manifest["row_count"], 3)
            self.assertEqual(manifest["duplicates_dropped"], 3)
            rows = [json.loads(l) for l in out_inst.read_text(encoding="utf-8").splitlines() if l.strip()]
            expected_inst_keys = {name for name, _, _ in EEE_INSTANCE_FIELDS}
            self.assertEqual(set(rows[0].keys()), expected_inst_keys)
            by_id = {r["sample_id"]: r for r in rows}
            self.assertEqual(by_id["qc_p3"]["interaction_type"], "agentic")
            self.assertEqual(by_id["qc_p1"]["interaction_type"], "single_turn")
            self.assertEqual(by_id["qc_p2"]["score"], 0.0)
            self.assertFalse(by_id["qc_p2"]["is_correct"])

            # Instance level on aggregate-only comparison JSON must fail cleanly
            bpw_json = REPO_ROOT / "results" / "qwen4_bpw_curve_compare.json"
            with self.assertRaises(ValueError):
                export_eee_records([bpw_json], tdir / "bad.jsonl", level="instance")

            # Missing pyarrow raises ParquetDependencyError (CLI exit code 2)
            with mock.patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
                buf_err = io.StringIO()
                with redirect_stderr(buf_err):
                    rc = cli_main(["export-eee", "--input", str(rep_path), "--out", str(tdir / "out.parquet")])
                self.assertEqual(rc, 2)
                self.assertIn("pyarrow", buf_err.getvalue())

            # Mocked pyarrow verifies typed Arrow table construction and write_table call
            written: dict[str, Any] = {}

            class _FakePA:
                @staticmethod
                def string():
                    return "string"

                @staticmethod
                def int64():
                    return "int64"

                @staticmethod
                def float64():
                    return "float64"

                @staticmethod
                def bool_():
                    return "bool"

                @staticmethod
                def field(name: str, typ: str, nullable: bool = False):
                    return (name, typ, nullable)

                @staticmethod
                def schema(fields: Any, metadata: Any = None):
                    return {"fields": fields, "metadata": metadata}

                @staticmethod
                def table(columns: dict[str, list[Any]], schema: Any = None):
                    return {"columns": columns, "schema": schema}

            class _FakePQ:
                @staticmethod
                def write_table(table: Any, path: str, compression: str = "snappy"):
                    written["table"] = table
                    written["path"] = path
                    written["compression"] = compression
                    Path(path).write_bytes(b"PAR1_FAKE")

            out_pq = tdir / "eee.parquet"
            pq_manifest = export_eee_records(
                [rep_path],
                out_pq,
                level="aggregate",
                pa_module=_FakePA,
                pq_module=_FakePQ,
            )
            self.assertEqual(pq_manifest["format"], "parquet")
            self.assertEqual(written["compression"], "snappy")
            self.assertIn("ci_95_low", written["table"]["columns"])
            self.assertEqual(written["table"]["schema"]["metadata"][b"canary"], EVAL_ONLY_CANARY.encode("utf-8"))


class AgentFilesAndRepoHygieneTests(unittest.TestCase):
    def test_skill_md_llms_txt_and_github_workflow(self) -> None:
        skill_path = REPO_ROOT / "SKILL.md"
        llms_path = REPO_ROOT / "llms.txt"
        wf_path = REPO_ROOT / ".github" / "workflows" / "verify-submission.yml"

        self.assertTrue(skill_path.is_file())
        self.assertTrue(llms_path.is_file())
        self.assertTrue(wf_path.is_file())

        skill_text = skill_path.read_text(encoding="utf-8")
        skill_lines = skill_text.splitlines()
        self.assertLessEqual(len(skill_lines), 70, f"SKILL.md has {len(skill_lines)} lines (max 70)")
        self.assertIn("quantcliff diagnose", skill_text)
        self.assertIn("quantcliff verify-submission", skill_text)
        self.assertIn("quantcliff export-eee", skill_text)
        self.assertIn(EVAL_ONLY_CANARY, skill_text)

        llms_text = llms_path.read_text(encoding="utf-8")
        self.assertIn("SKILL.md", llms_text)
        self.assertIn("submissions/schema.json", llms_text)
        self.assertIn("quantcliff diagnose", llms_text)

        wf_text = wf_path.read_text(encoding="utf-8")
        self.assertIn("verify-submission", wf_text)
        self.assertIn("python3 -m unittest", wf_text)

    def test_zero_em_and_en_dashes_across_entire_repository(self) -> None:
        check_exts = {".py", ".md", ".json", ".yml", ".yaml", ".toml", ".txt"}
        checked = 0
        for p in sorted(REPO_ROOT.rglob("*")):
            if ".git" in p.parts or "__pycache__" in p.parts:
                continue
            if not p.is_file() or p.suffix not in check_exts:
                continue
            checked += 1
            text = p.read_text(encoding="utf-8")
            self.assertNotIn(EM_DASH, text, f"Forbidden em dash (U+2014) found in {p.relative_to(REPO_ROOT)}")
            self.assertNotIn(EN_DASH, text, f"Forbidden en dash (U+2013) found in {p.relative_to(REPO_ROOT)}")
        self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
