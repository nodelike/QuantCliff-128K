"""Command-line interface for QuantCliff-128K (python3 -m quantcliff ...)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .assembler import TokenCounter, assemble_kv128k_task, assign_bucket_and_depth
from .batch_client import (
    AnthropicBatchClient,
    BudgetExceededError,
    PendingIntentError,
    WaveLedger,
    estimate_requests_cost,
    format_cost_estimate,
    parse_batch_result_line,
    reconcile_submitting_intents,
    submit_wave,
)
from .config import (
    DEFAULT_FULL_BUDGET_USD,
    DEFAULT_STATE_DIR,
    KV128K_BUCKETS,
    KV128K_NEEDLE_DEPTHS,
    OPUS_MODEL,
    WAVE_PROFILES,
    default_budget_for_wave,
)
from .diagnose import (
    DEFAULT_DATASET_REPO,
    DEFAULT_DATASET_REVISION,
    build_submission_pointer,
    diagnose_reports,
    render_diagnostic_card,
    suggest_submission_filename,
)
from .eval_runner import build_comparison_summary, render_comparison_markdown, run_eval_suite
from .export_eee import DEFAULT_SOURCE_NAME, export_eee_records
from .export_parquet import ParquetDependencyError, export_dataset
from .prompts import build_wave_requests
from .schemas import validate_qa_critic
from .submissions import VALID_VERDICTS, verify_submission_file, verify_submissions_directory
from .verifier import (
    ContaminationScanner,
    MinHashDeduplicator,
    normalize_rust_spec_decode_record,
    verify_task_gates_1_2_5,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _load_multi_jsonl(raw_inputs: list[Any]) -> list[dict[str, Any]]:
    paths: list[Path] = []
    for item in raw_inputs:
        if isinstance(item, list):
            paths.extend(Path(p) for p in item)
        else:
            paths.append(Path(item))
    rows: list[dict[str, Any]] = []
    for p in paths:
        rows.extend(_load_jsonl(p))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def _infer_repair_tier(record: dict[str, Any]) -> str:
    """Determine whether a task should route to Opus or Sonnet in Wave 2 repair."""
    src_model = str(record.get("source_model") or "")
    if src_model.startswith(OPUS_MODEL):
        return "opus"
    if src_model.startswith("claude-sonnet"):
        return "sonnet"
    if record.get("kind") in ("distractor", "decoy"):
        return "sonnet"
    pillar = str(record.get("pillar") or "")
    if pillar in ("precision_code", "kv128k_repo"):
        return "opus"
    if pillar == "tool_recovery" and record.get("subtier") == "stateful_trap":
        return "opus"
    return "sonnet"


def _collect_verification_diagnostics(res: dict[str, Any]) -> list[str]:
    diags: list[str] = []
    g1 = res.get("gate1")
    if isinstance(g1, dict) and not g1.get("passed"):
        for err in g1.get("errors") or []:
            diags.append(f"gate1: {err}")
    g2 = res.get("gate2")
    if isinstance(g2, dict) and not g2.get("passed"):
        if not g2.get("reference_passed"):
            diags.append(f"gate2 reference_solution failed: {g2.get('reference_detail', '')}")
        if not g2.get("noop_failed"):
            diags.append("gate2 no-op/unfixed candidate unexpectedly passed test_suite")
        for m in g2.get("mutants") or []:
            if m.get("compile_error"):
                diags.append(f"gate2 mutant {m.get('id')} failed to compile: {m.get('detail', '')}")
            elif not m.get("killed"):
                diags.append(f"gate2 mutant {m.get('id')} survived test_suite (strengthen tests or sharpen mutant)")
    g5 = res.get("gate5")
    if isinstance(g5, dict) and not g5.get("passed"):
        for err in g5.get("compliance_errors") or []:
            diags.append(f"gate5 compliance: {err}")
        for hit in g5.get("contamination_hits") or []:
            diags.append(f"gate5 13-gram contamination hit ({hit.get('source')}): {hit.get('ngram')}")
    return diags or ["Verification gate failed"]


def _extract_candidate_records(raw_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accept Anthropic Batch JSONL dumps or pre-parsed task JSONL files, tracking unparseable/errored rows."""
    candidates: list[dict[str, Any]] = []
    batch_errors: list[dict[str, Any]] = []
    for row in raw_rows:
        if "result" in row and "custom_id" in row:
            parsed = parse_batch_result_line(row)
            if parsed["ok"] and isinstance(parsed["parsed"], dict):
                rec = dict(parsed["parsed"])
                rec.setdefault("source_model", parsed.get("model") or "")
                candidates.append(rec)
            else:
                batch_errors.append(
                    {
                        "custom_id": parsed.get("custom_id"),
                        "repairable": False,
                        "diagnostics": [
                            f"batch_{parsed.get('result_type')}: {parsed.get('error')} "
                            f"(stop_reason={parsed.get('stop_reason')})"
                        ],
                        "verification": {
                            "passed": False,
                            "gate": "batch_parse",
                            "result_type": parsed.get("result_type"),
                            "stop_reason": parsed.get("stop_reason"),
                            "error": parsed.get("error"),
                        },
                    }
                )
        else:
            candidates.append(row)
    return candidates, batch_errors


def cmd_estimate(args: argparse.Namespace) -> int:
    max_usd = default_budget_for_wave(args.wave) if args.max_usd is None else float(args.max_usd)
    items = build_wave_requests(
        args.wave,
        limit_per_workload=args.limit_per_workload,
        allow_synthetic_for_estimate=True,
    )
    est = estimate_requests_cost(items, cache_hit_rate=args.cache_hit_rate)
    if args.json:
        print(json.dumps({"wave": args.wave, "max_usd": max_usd, "estimate": est}, indent=2))
    else:
        print(format_cost_estimate(est, max_usd=max_usd, wave=args.wave))
    if est["total_projected_usd"] > max_usd:
        print(
            f"ERROR: Projected spend ${est['total_projected_usd']:.4f} exceeds ceiling ${max_usd:.2f}.",
            file=sys.stderr,
        )
        return 2
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    qa_candidates = _load_jsonl(Path(args.qa_input)) if args.qa_input else None
    repair_items = None
    if args.repair_input:
        raw_repairs = _load_jsonl(Path(args.repair_input))
        repair_items = []
        for r in raw_repairs:
            if r.get("repairable") is False:
                continue
            if not isinstance(r.get("task"), dict):
                continue
            tier = r.get("tier") or _infer_repair_tier(r["task"])
            diags = r.get("diagnostics") or ["Fix gate or QA failure"]
            repair_items.append((r["task"], list(diags), str(tier)))

    try:
        res = submit_wave(
            args.wave,
            state_dir=Path(args.state_dir),
            dry_run=args.dry_run,
            max_usd=args.max_usd,
            global_max_usd=args.global_max_usd,
            chunk_size=args.chunk_size,
            limit_per_workload=args.limit_per_workload,
            force=args.force,
            reconcile=args.reconcile,
            qa_candidates=qa_candidates,
            repair_items=repair_items,
        )
    except BudgetExceededError as exc:
        print(f"BUDGET GUARD BLOCKED SUBMISSION: {exc}", file=sys.stderr)
        return 2
    except PendingIntentError as exc:
        print(f"PENDING INTENT BLOCKED SUBMISSION: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(format_cost_estimate(res["estimate"], max_usd=res["max_usd"], wave=args.wave))
        print(f"\nDry run complete: {res['chunk_count']} chunk(s) planned. No API calls were made.")
        return 0

    print(
        f"Submitted wave {args.wave}: {len(res['submitted_batches'])} chunk(s) "
        f"({res['skipped_chunks']} skipped/resumed; committed=${res['committed_usd_after']:.4f})."
    )
    for b in res["submitted_batches"]:
        tag = f"RESUMED:{b.get('reason', 'ledger')}" if b["resumed"] else "NEW"
        print(f"  [{tag}] {b['workload_id']}#{b['chunk_index']} -> {b['batch_id']} ({b['status']})")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    ledger = WaveLedger(args.state_dir)
    client = AnthropicBatchClient() if args.refresh else None

    if client is not None and ledger.pending_intents():
        rec = reconcile_submitting_intents(client, ledger)
        print(
            f"Reconciled {rec['reconciled']} submitting intent(s): "
            f"{len(rec['matched'])} matched, {len(rec['cleared'])} cleared."
        )

    if args.batch_id:
        if client is not None:
            info = client.get_batch(args.batch_id)
            ledger.update_batch(args.batch_id, info)
            print(json.dumps(info, indent=2))
            return 0
        entry = ledger.data.get("batches", {}).get(args.batch_id)
        if not entry:
            print(f"ERROR: Batch {args.batch_id} not found in ledger (pass --refresh to query API).", file=sys.stderr)
            return 1
        print(json.dumps(entry, indent=2))
        return 0

    batches = ledger.list_wave_batches(args.wave)
    if not batches and not ledger.pending_intents():
        print(f"No batches found in {ledger.ledger_path}" + (f" for wave {args.wave}" if args.wave else ""))
        return 0

    for b in batches:
        bid = b["batch_id"]
        if client is not None and b.get("processing_status") != "ended":
            info = client.get_batch(bid)
            ledger.update_batch(bid, info)
            b = ledger.data["batches"][bid]
        counts = b.get("request_counts") or {}
        print(
            f"{bid} | wave={b.get('wave')} | {b.get('workload_id')} | "
            f"status={b.get('processing_status')} | reqs={b.get('request_count')} | counts={counts}"
        )
    if ledger.pending_intents():
        print(f"Pending submitting intents: {len(ledger.pending_intents())} (run with --refresh to reconcile)")
    print(f"Cumulative committed USD: ${ledger.total_committed_usd():.4f}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    ledger = WaveLedger(args.state_dir)
    client = AnthropicBatchClient()

    batch_ids: list[str]
    if args.batch_id:
        batch_ids = [args.batch_id]
    else:
        batch_ids = [b["batch_id"] for b in ledger.list_wave_batches(args.wave)]

    if not batch_ids:
        print("No batches to fetch.", file=sys.stderr)
        return 1

    out_base = Path(args.state_dir) / "downloads"
    for bid in batch_ids:
        info = client.wait_batch(bid, poll_interval_s=args.poll_interval) if args.wait else client.get_batch(bid)
        ledger.update_batch(bid, info)
        if info.get("processing_status") != "ended":
            print(f"Skipping {bid}: processing_status={info.get('processing_status')} (pass --wait to poll)")
            continue
        dest = out_base / f"{bid}.jsonl"
        summary = client.download_results(bid, dest, results_url=info.get("results_url"))
        ledger.record_download(bid, dest, summary)
        print(
            f"Downloaded {bid} -> {dest} | ok={summary['succeeded']} failed={summary['failed']} "
            f"parse_err={summary['parse_errors']} truncated={summary['truncated_max_tokens']} "
            f"cache_hit={summary['cache_hit_ratio'] * 100:.1f}% actual_usd=${summary['actual_usd']:.4f}"
        )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    raw = _load_multi_jsonl(args.input)
    candidates, batch_errors = _extract_candidate_records(raw)

    scanner = ContaminationScanner()
    for corpus_path in args.ref_corpus or []:
        scanner.load_reference_corpus(corpus_path)

    passed_125: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = list(batch_errors)

    for rec in candidates:
        norm_rec = normalize_rust_spec_decode_record(rec)
        res = verify_task_gates_1_2_5(norm_rec, scanner=scanner)
        if res["passed"]:
            enriched = dict(norm_rec)
            if "mutation_kill_rate" in res:
                enriched["mutation_kill_rate"] = res["mutation_kill_rate"]
            passed_125.append(enriched)
        else:
            failed_records.append(
                {
                    "task_id": norm_rec.get("task_id") or norm_rec.get("module_id"),
                    "task": norm_rec,
                    "diagnostics": _collect_verification_diagnostics(res),
                    "tier": _infer_repair_tier(norm_rec),
                    "repairable": True,
                    "verification": res,
                }
            )

    dedup = MinHashDeduplicator(threshold=args.dedup_threshold)
    unique_records, dropped_dups = dedup.filter_records(passed_125)
    for dup in dropped_dups:
        failed_records.append(
            {
                "task_id": dup["item_id"],
                "repairable": False,
                "diagnostics": [f"gate4 near-duplicate of {dup['duplicate_of']} (jaccard={dup['jaccard']})"],
                "verification": dup,
            }
        )

    if args.out:
        _write_jsonl(Path(args.out), unique_records)
    if args.failed_out:
        _write_jsonl(Path(args.failed_out), failed_records)

    gate_fail_count = len(candidates) - len(passed_125)
    print(
        f"Verified {len(candidates)} candidate(s) (+ {len(batch_errors)} batch/parse errors): "
        f"{len(unique_records)} PASSED (Gates 1,2,4,5), "
        f"{len(dropped_dups)} duplicates dropped, {gate_fail_count} failed Gates 1/2/5."
    )
    return 0


def cmd_qa_merge(args: argparse.Namespace) -> int:
    """Join Haiku QA critic results onto verified tasks, writing passed tasks and repair JSONL."""
    tasks = _load_multi_jsonl(args.tasks)
    raw_qa = _load_multi_jsonl(args.qa_results)
    qa_records, qa_parse_errors = _extract_candidate_records(raw_qa)

    qa_by_id: dict[str, dict[str, Any]] = {}
    invalid_qa = 0
    for q in qa_records:
        if validate_qa_critic(q):
            invalid_qa += 1
            continue
        qa_by_id[str(q["task_id"])] = q

    passed_out: list[dict[str, Any]] = []
    repair_out: list[dict[str, Any]] = []
    missing_qa = 0

    for task in tasks:
        tid = str(task.get("task_id") or "")
        q = qa_by_id.get(tid)
        if q is None:
            missing_qa += 1
            continue
        qa_score = round((int(q["spec_clarity"]) + int(q["no_leakage"]) + int(q["edge_case_depth"])) / 3.0, 2)
        enriched = dict(task)
        enriched["qa_score"] = qa_score
        enriched["qa_audit"] = q
        if q["pass_qa"] is True and q["eval_only_compliant"] is True:
            passed_out.append(enriched)
        else:
            diags = [f"qa issue: {iss}" for iss in (q.get("issues") or [])]
            if q.get("repair_hint"):
                diags.append(f"qa repair_hint: {q['repair_hint']}")
            if not diags:
                diags.append(
                    f"qa failed (spec_clarity={q['spec_clarity']}, no_leakage={q['no_leakage']}, "
                    f"edge_case_depth={q['edge_case_depth']})"
                )
            repair_out.append(
                {
                    "task_id": tid,
                    "task": task,
                    "diagnostics": diags,
                    "tier": _infer_repair_tier(task),
                    "repairable": True,
                    "qa_audit": q,
                }
            )

    _write_jsonl(Path(args.out), passed_out)
    if args.repair_out:
        _write_jsonl(Path(args.repair_out), repair_out)

    print(
        f"QA merge complete: {len(passed_out)} PASSED QA -> {args.out}, "
        f"{len(repair_out)} queued for repair, {missing_qa} missing QA, "
        f"{invalid_qa + len(qa_parse_errors)} invalid/unparseable QA rows."
    )
    return 0


def cmd_assemble(args: argparse.Namespace) -> int:
    skeletons = _load_jsonl(Path(args.skeletons))
    distractors = _load_jsonl(Path(args.distractors)) if args.distractors else []
    decoys = _load_jsonl(Path(args.decoys)) if args.decoys else []
    counter = TokenCounter(tokenizer_path=args.tokenizer_path)

    assembled: list[dict[str, Any]] = []
    for idx, skel in enumerate(skeletons):
        bucket, depth = assign_bucket_and_depth(idx)
        if args.bucket is not None:
            bucket = int(args.bucket)
        if args.depth is not None:
            depth = float(args.depth)
        item = assemble_kv128k_task(
            skel,
            distractors,
            decoys,
            target_bucket=bucket,
            needle_depth=depth,
            token_counter=counter,
        )
        assembled.append(item)

    _write_jsonl(Path(args.out), assembled)
    print(
        f"Assembled {len(assembled)} kv128k_repo task(s) -> {args.out} "
        f"(tokenizer={counter.tokenizer_name}, exact_qwen4={counter.is_exact_qwen4})."
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    records = _load_jsonl(Path(args.input))
    try:
        manifest = export_dataset(
            records,
            Path(args.out_dir),
            lite_size=args.lite_size,
            require_parquet=not args.allow_jsonl_fallback,
            write_jsonl_mirror=args.write_jsonl_mirror,
        )
    except ParquetDependencyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2))
    return 0


def _resolve_baseline_index(reports: list[dict[str, Any]], baseline_arg: str | None) -> int:
    if baseline_arg is None:
        return 0
    raw = baseline_arg.strip()
    if raw.isdigit():
        idx = int(raw)
        if 0 <= idx < len(reports):
            return idx
        raise ValueError(f"--baseline index {idx} out of range (0..{len(reports) - 1})")
    for idx, rep in enumerate(reports):
        if str(rep.get("label") or "") == raw or str(rep.get("model") or "") == raw:
            return idx
    raise ValueError(f"--baseline {baseline_arg!r} did not match any report label or model")


def cmd_compare(args: argparse.Namespace) -> int:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
    try:
        base_idx = _resolve_baseline_index(reports, args.baseline)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    summary = build_comparison_summary(reports, baseline_index=base_idx)
    md = render_comparison_markdown(reports, baseline_index=base_idx)

    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(md, end="")
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    try:
        base_rep = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        cand_rep = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to read report JSON: {exc}", file=sys.stderr)
        return 2

    diag = diagnose_reports(base_rep, cand_rep, alpha=float(args.alpha))
    suggested_path = suggest_submission_filename(cand_rep)

    emitted_path: str | None = None
    emitted_pointer: dict[str, Any] | None = None
    if args.emit_submission is not None:
        emitted_pointer = build_submission_pointer(
            diag,
            cand_rep,
            baseline_report=base_rep,
            trace_path=args.trace,
            candidate_path=args.candidate,
            trace_url=args.trace_url or "",
            model_hf_repo=args.model_repo,
            model_hf_revision=args.model_sha,
            baseline_hf_repo=args.baseline_repo,
            baseline_hf_revision=args.baseline_sha,
            dataset_hf_repo=args.dataset_repo,
            dataset_hf_revision=args.dataset_sha,
            engine=args.engine,
            quant_format=args.quant_format,
            kv_cache_dtype=args.kv_cache_dtype,
            hardware=args.hardware,
            submitter=args.submitter,
            verdict_override=args.verdict,
        )
        if args.emit_submission == "-":
            emitted_path = suggested_path
        else:
            target = Path(suggested_path if args.emit_submission == "__AUTO__" else args.emit_submission)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(emitted_pointer, indent=2) + "\n", encoding="utf-8")
            emitted_path = str(target)

    card = render_diagnostic_card(diag, suggested_submission_path=emitted_path or suggested_path)
    if args.emit_submission == "-" and emitted_pointer is not None:
        card += (
            f"\n### Pointer Submission JSON (`{suggested_path}`)\n\n"
            "```json\n"
            + json.dumps(emitted_pointer, indent=2)
            + "\n```\n"
        )

    if args.out:
        out_md = Path(args.out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(card, encoding="utf-8")
    if args.json_out:
        out_js = Path(args.json_out)
        out_js.parent.mkdir(parents=True, exist_ok=True)
        out_js.write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")

    print(card, end="")
    if emitted_path and args.emit_submission != "-":
        print(f"\nSaved pointer submission: {emitted_path}", file=sys.stderr)
    return 0


def cmd_verify_submission(args: argparse.Namespace) -> int:
    dir_targets: list[Path] = []
    file_targets: list[Path] = []

    if args.dir:
        dir_targets.append(Path(args.dir))
    for raw in args.submissions or []:
        p = Path(raw)
        if p.is_dir():
            dir_targets.append(p)
        else:
            file_targets.append(p)

    if not dir_targets and not file_targets:
        print("ERROR: provide --dir <submissions_dir> or one or more submission JSON files.", file=sys.stderr)
        return 2

    if args.trace and (dir_targets or len(file_targets) != 1):
        print("ERROR: --trace can only be used when verifying a single submission JSON file.", file=sys.stderr)
        return 2

    if dir_targets and not file_targets and len(dir_targets) == 1:
        dir_res = verify_submissions_directory(dir_targets[0], tolerance=float(args.tolerance))
        all_ok = bool(dir_res["ok"])
        if args.json:
            print(json.dumps(dir_res, indent=2))
        else:
            for derr in dir_res["directory_errors"]:
                print(f"[DIR FAIL] {derr}")
            for res in dir_res["results"]:
                status = "PASS" if res["ok"] else "FAIL"
                verdict = res.get("verdict") or "unknown"
                print(f"[{status}] {res['path']} (verdict={verdict}, {res.get('bytes', 0)} bytes)")
                for err in res.get("errors") or []:
                    print(f"  - {err}")
        return 0 if all_ok else 1

    all_ok = True
    dir_errors: list[str] = []
    results: list[dict[str, Any]] = []

    for d in dir_targets:
        dres = verify_submissions_directory(d, tolerance=float(args.tolerance))
        if not dres["ok"]:
            all_ok = False
        dir_errors.extend(dres["directory_errors"])
        results.extend(dres["results"])

    if len(file_targets) > 1:
        file_targets = [p for p in file_targets if p.name != "schema.json"]

    for p in file_targets:
        res = verify_submission_file(p, trace_path=args.trace, tolerance=float(args.tolerance))
        results.append(res)
        if not res["ok"]:
            all_ok = False

    if not results and not dir_errors:
        print("ERROR: no submission JSON files to verify.", file=sys.stderr)
        return 2

    if args.json:
        payload: dict[str, Any] = {"ok": all_ok, "results": results}
        if dir_errors:
            payload["directory_errors"] = dir_errors
        print(json.dumps(payload, indent=2))
    else:
        for derr in dir_errors:
            print(f"[DIR FAIL] {derr}")
        for res in results:
            status = "PASS" if res["ok"] else "FAIL"
            verdict = res.get("verdict") or "unknown"
            extra = ""
            if "trace_verification" in res:
                tv = res["trace_verification"]
                extra = (
                    f" | trace={tv['recomputed_passed']}/{tv['recomputed_total']} "
                    f"(drift={tv['max_drift']})"
                )
            print(f"[{status}] {res['path']} (verdict={verdict}, {res.get('bytes', 0)} bytes){extra}")
            for err in res.get("errors") or []:
                print(f"  - {err}")

    return 0 if all_ok else 1


def cmd_export_eee(args: argparse.Namespace) -> int:
    try:
        manifest = export_eee_records(
            args.input,
            args.out,
            level=args.level,
            source_name=args.source_name,
            source_type=args.source_type,
        )
    except ParquetDependencyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(
            f"Exported {manifest['row_count']} Every Eval Ever ({manifest['level']}) row(s) "
            f"[{manifest['format']}] -> {manifest['out_path']}"
        )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if args.compare:
        reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare]
        md = render_comparison_markdown(reports)
        if args.out_md:
            out_md = Path(args.out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md, encoding="utf-8")
        print(md, end="")
        return 0

    if not args.dataset or not args.base_url or not args.model:
        print("ERROR: --dataset, --base-url, and --model are required unless --compare is used.", file=sys.stderr)
        return 2

    if args.concurrency < 1:
        print("ERROR: --concurrency must be >= 1.", file=sys.stderr)
        return 2
    if args.max_tokens is not None and args.max_tokens < 1:
        print("ERROR: --max-tokens must be >= 1 when specified.", file=sys.stderr)
        return 2

    extra_body: dict[str, Any] | None = None
    if args.extra_body_json:
        try:
            parsed_extra = json.loads(args.extra_body_json)
        except json.JSONDecodeError as exc:
            print(f"ERROR: --extra-body-json is not valid JSON: {exc}", file=sys.stderr)
            return 2
        if not isinstance(parsed_extra, dict):
            print("ERROR: --extra-body-json must decode to a JSON object.", file=sys.stderr)
            return 2
        extra_body = parsed_extra

    report, json_file, md_file = run_eval_suite(
        dataset_path=args.dataset,
        base_url=args.base_url,
        model=args.model,
        label=args.label or args.model,
        out_dir=args.out_dir,
        api_key_env=args.api_key_env,
        limit=args.limit,
        pillar_filter=args.pillar,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_body=extra_body,
        max_tool_turns=args.max_tool_turns,
        timeout=args.timeout,
        concurrency=args.concurrency,
        checkpoint_path=args.checkpoint,
    )
    ov = report["overall"]
    print(
        f"Eval complete [{report['label']}]: pass@1 = {ov['pass_at_1'] * 100:.1f}% "
        f"({ov['passed']}/{ov['total']}) | median_decode_tps = {ov['median_decode_tps']:.1f} "
        f"| mean_infer = {ov['mean_infer_seconds']:.1f}s "
        f"| truncated = {ov['length_truncation_rate'] * 100:.1f}%"
    )
    print(f"Saved JSON: {json_file}")
    print(f"Saved Markdown: {md_file}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python3 -m quantcliff",
        description="QuantCliff-128K batch generation, 5-gate verification, Parquet export, and eval harness.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # estimate
    p_est = sub.add_parser("estimate", help="Dry-run token and USD cost estimator per wave/pillar")
    p_est.add_argument("--wave", default="wave0-smoke", choices=sorted(WAVE_PROFILES))
    p_est.add_argument("--max-usd", type=float, default=None, help="Budget cap in USD")
    p_est.add_argument("--cache-hit-rate", type=float, default=0.90)
    p_est.add_argument("--limit-per-workload", type=int, default=None)
    p_est.add_argument("--json", action="store_true")
    p_est.set_defaults(func=cmd_estimate)

    # submit
    p_sub = sub.add_parser("submit", help="Submit a wave to Anthropic Message Batches with budget guard")
    p_sub.add_argument("--wave", default="wave0-smoke", choices=sorted(WAVE_PROFILES))
    p_sub.add_argument("--dry-run", action="store_true", help="Estimate and validate without submitting")
    p_sub.add_argument("--max-usd", type=float, default=None, help="Hard per-wave spend ceiling in USD")
    p_sub.add_argument("--global-max-usd", type=float, default=DEFAULT_FULL_BUDGET_USD, help="Cumulative ceiling across all waves")
    p_sub.add_argument("--chunk-size", type=int, default=500, help="Max requests per parallel batch chunk")
    p_sub.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_sub.add_argument("--limit-per-workload", type=int, default=None)
    p_sub.add_argument("--force", action="store_true", help="Re-submit chunks already present in ledger")
    p_sub.add_argument("--reconcile", action="store_true", help="Reconcile pending 'submitting' intents via GET /messages/batches first")
    p_sub.add_argument("--qa-input", default=None, help="Verified task JSONL for wave2-qa-repair")
    p_sub.add_argument("--repair-input", default=None, help="Failed near-miss JSONL for wave2-qa-repair")
    p_sub.set_defaults(func=cmd_submit)

    # status
    p_st = sub.add_parser("status", help="Inspect ledger and optionally refresh live Anthropic batch status")
    p_st.add_argument("--wave", default=None)
    p_st.add_argument("--batch-id", default=None)
    p_st.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_st.add_argument("--refresh", action="store_true", help="Poll Anthropic API and reconcile pending intents")
    p_st.set_defaults(func=cmd_status)

    # fetch
    p_ft = sub.add_parser("fetch", help="Download completed batch JSONL results and compute realized spend")
    p_ft.add_argument("--wave", default=None)
    p_ft.add_argument("--batch-id", default=None)
    p_ft.add_argument("--state-dir", default=str(DEFAULT_STATE_DIR))
    p_ft.add_argument("--wait", action="store_true", help="Wait until batch status reaches ended")
    p_ft.add_argument("--poll-interval", type=float, default=30.0)
    p_ft.set_defaults(func=cmd_fetch)

    # verify
    p_vf = sub.add_parser("verify", help="Run Gates 1, 2, 4, and 5 local verification pipeline")
    p_vf.add_argument("--input", required=True, action="append", nargs="+", help="Input JSONL file(s) (batch downloads or tasks)")
    p_vf.add_argument("--out", default=None, help="Output JSONL of verified passing tasks")
    p_vf.add_argument("--failed-out", default=None, help="Output JSONL of failed tasks and repair diagnostics")
    p_vf.add_argument("--ref-corpus", action="append", default=[], help="Reference benchmark file for 13-gram scan")
    p_vf.add_argument("--dedup-threshold", type=float, default=0.75)
    p_vf.set_defaults(func=cmd_verify)

    # qa-merge
    p_qm = sub.add_parser("qa-merge", help="Join Haiku QA critic results onto verified tasks and emit repair queue")
    p_qm.add_argument("--tasks", required=True, action="append", nargs="+", help="Verified tasks JSONL file(s)")
    p_qm.add_argument("--qa-results", required=True, action="append", nargs="+", help="Downloaded Haiku QA critic JSONL file(s)")
    p_qm.add_argument("--out", required=True, help="Output JSONL of QA-approved tasks with qa_score")
    p_qm.add_argument("--repair-out", default=None, help="Output JSONL of QA-rejected tasks formatted for Wave 2 repair")
    p_qm.set_defaults(func=cmd_qa_merge)

    # assemble
    p_as = sub.add_parser("assemble", help="Run Gate 3 exact 16K/32K/64K/128K repo assembler for Pillar 2")
    p_as.add_argument("--skeletons", required=True, help="Verified kv128k_skeleton JSONL")
    p_as.add_argument("--distractors", default=None, help="Verified distractor modules JSONL")
    p_as.add_argument("--decoys", default=None, help="Verified decoy modules JSONL")
    p_as.add_argument("--out", required=True, help="Output assembled kv128k_repo JSONL")
    p_as.add_argument("--tokenizer-path", default=None, help="Local Qwen4 tokenizer directory or tokenizer.json")
    p_as.add_argument("--bucket", type=int, choices=list(KV128K_BUCKETS), default=None)
    p_as.add_argument("--depth", type=float, choices=list(KV128K_NEEDLE_DEPTHS), default=None)
    p_as.set_defaults(func=cmd_assemble)

    # export
    p_ex = sub.add_parser("export", help="Export verified rows to Apache Parquet (QuantCliff-128K + Lite-300)")
    p_ex.add_argument("--input", required=True, help="Verified tasks JSONL")
    p_ex.add_argument("--out-dir", required=True, help="Output dataset directory")
    p_ex.add_argument("--lite-size", type=int, default=300)
    p_ex.add_argument("--allow-jsonl-fallback", action="store_true")
    p_ex.add_argument("--write-jsonl-mirror", action="store_true")
    p_ex.set_defaults(func=cmd_export)

    # eval
    p_ev = sub.add_parser("eval", help="Run QuantCliff-Lite-300 against an OpenAI-compatible endpoint")
    p_ev.add_argument("--dataset", default=None, help="Path to exported .parquet or .jsonl dataset")
    p_ev.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8000/v1)")
    p_ev.add_argument("--model", default=None, help="Served model ID")
    p_ev.add_argument("--label", default=None, help="Human-readable run label (e.g. oQ3e-mtp-m5)")
    p_ev.add_argument("--api-key-env", default="OMLX_API_KEY")
    p_ev.add_argument("--out-dir", default=str(DEFAULT_STATE_DIR / "eval"))
    p_ev.add_argument("--limit", type=int, default=None)
    p_ev.add_argument("--pillar", default=None)
    p_ev.add_argument("--temperature", type=float, default=0.0)
    p_ev.add_argument("--max-tokens", type=int, default=None, help="Optional completion token cap (omitted by default)")
    p_ev.add_argument(
        "--extra-body-json",
        default=None,
        help="Optional JSON object merged into the chat completion payload (e.g. vLLM/oMLX knobs)",
    )
    p_ev.add_argument("--max-tool-turns", type=int, default=12, help="Max multi-turn tool calls per tool_recovery task")
    p_ev.add_argument("--timeout", type=int, default=600)
    p_ev.add_argument("--concurrency", type=int, default=1, help="Concurrent evaluation worker threads (default: 1)")
    p_ev.add_argument("--checkpoint", default=None, help="Optional JSONL checkpoint path for crash-proof resume")
    p_ev.add_argument("--compare", nargs="+", default=None, help="Compare multiple eval JSON files into Markdown")
    p_ev.add_argument("--out-md", default=None, help="Optional output path when using --compare")
    p_ev.set_defaults(func=cmd_eval)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare multiple eval JSON reports into paired Markdown and JSON")
    p_cmp.add_argument("--reports", required=True, nargs="+", help="Eval report JSON files (first is baseline by default)")
    p_cmp.add_argument("--baseline", default=None, help="Optional baseline run label, model ID, or 0-based index")
    p_cmp.add_argument("--out-md", default=None, help="Output Markdown comparison report path")
    p_cmp.add_argument("--out-json", default=None, help="Output JSON comparison summary path")
    p_cmp.set_defaults(func=cmd_compare)

    # diagnose
    p_dg = sub.add_parser(
        "diagnose",
        help="Compute 95%% Wilson CIs, paired task-flip matrix, exact McNemar p-value, and Markdown Cliff Diagnostic Card",
    )
    p_dg.add_argument("--baseline", required=True, help="Baseline eval report JSON path")
    p_dg.add_argument("--candidate", required=True, help="Candidate eval report JSON path")
    p_dg.add_argument("--out", default=None, help="Optional output Markdown card path")
    p_dg.add_argument("--json-out", default=None, help="Optional output structured diagnosis JSON path")
    p_dg.add_argument("--alpha", type=float, default=0.05, help="Significance threshold for exact McNemar p (default: 0.05)")
    p_dg.add_argument(
        "--emit-submission",
        nargs="?",
        const="__AUTO__",
        default=None,
        help="Emit 1 KB pointer JSON (omit path for submissions/<date>_<slug>.json, or pass '-' to embed in stdout)",
    )
    p_dg.add_argument("--trace", default=None, help="Optional candidate trace JSONL to compute exact trace_sha256")
    p_dg.add_argument("--trace-url", default=None, help="External HTTPS URL hosting the raw trace")
    p_dg.add_argument("--model-repo", default=None, help="Candidate Hugging Face model repo ID")
    p_dg.add_argument("--model-sha", default=None, help="Pinned 40-char HF commit SHA for candidate model")
    p_dg.add_argument("--baseline-repo", default=None, help="Baseline Hugging Face model repo ID")
    p_dg.add_argument("--baseline-sha", default=None, help="Pinned 40-char HF commit SHA for baseline model")
    p_dg.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO, help="HF dataset repo ID")
    p_dg.add_argument("--dataset-sha", default=DEFAULT_DATASET_REVISION, help="Pinned 40-char HF dataset commit SHA")
    p_dg.add_argument("--engine", default="unknown", help="Inference engine (e.g. vllm, llama.cpp, oMLX, sglang)")
    p_dg.add_argument("--quant-format", default="unknown", help="Weight quant format (e.g. NVFP4, GGUF-UD-Q4_K_M, MLX-oQ3e-mtp)")
    p_dg.add_argument("--kv-cache-dtype", default="fp16", help="KV-cache precision (e.g. bf16, fp8, affine8, q4_0)")
    p_dg.add_argument("--hardware", default="unknown", help="Hardware descriptor (e.g. 'Apple M5 32GB', 'GCP G4 96GB')")
    p_dg.add_argument("--submitter", default="anonymous", help="GitHub or HF handle of submitter")
    p_dg.add_argument("--verdict", default=None, choices=list(VALID_VERDICTS), help="Optional explicit verdict override")
    p_dg.set_defaults(func=cmd_diagnose)

    # verify-submission
    p_vs = sub.add_parser(
        "verify-submission",
        help="Validate 1 KB pointer submission JSON(s) or a submissions/ directory offline with optional trace verification",
    )
    p_vs.add_argument("submissions", nargs="*", help="Submission JSON file(s) or submissions/ directory path")
    p_vs.add_argument("--dir", default=None, help="Audit an entire submissions/ directory recursively")
    p_vs.add_argument("--trace", default=None, help="Optional trace JSONL/JSON for exact offline SHA-256 and pass@1 verification")
    p_vs.add_argument("--tolerance", type=float, default=1e-6, help="Max allowed pass@1 drift (default: 1e-6)")
    p_vs.add_argument("--json", action="store_true", help="Emit JSON verification report")
    p_vs.set_defaults(func=cmd_verify_submission)

    # export-eee
    p_ee = sub.add_parser(
        "export-eee",
        help="Export QuantCliff report/compare JSON(s) to Every Eval Ever (evaleval) normalized JSONL or Parquet",
    )
    p_ee.add_argument("--input", required=True, nargs="+", help="One or more QuantCliff report or comparison JSON files")
    p_ee.add_argument("--out", required=True, help="Output .jsonl, .ndjson, or .parquet path")
    p_ee.add_argument("--level", default="aggregate", choices=["aggregate", "instance"], help="Export granularity")
    p_ee.add_argument("--source-name", default=DEFAULT_SOURCE_NAME, help="EEE source_name provenance tag")
    p_ee.add_argument("--source-type", default="first_party", help="EEE source_type tag")
    p_ee.add_argument("--json", action="store_true", help="Print export manifest as JSON")
    p_ee.set_defaults(func=cmd_export_eee)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
