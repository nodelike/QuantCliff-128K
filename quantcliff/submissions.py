"""Zero-conflict 1 KB pointer submission schema validator and offline trace verifier.

Pure Python stdlib only. Validates submission pointer JSONs against QuantCliff-128K
integrity rules (eval_only canary, infra_aborts == 0, pinned 40-char HF/Git SHAs,
exact internal math consistency, zero em/en dashes) and optionally re-scores raw
JSONL traces offline to enforce <= 1e-6 pass@1 drift and exact SHA-256 integrity.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, NoReturn

from .config import EVAL_ONLY_CANARY
from .diagnose import PILLAR_ORDER, SUBMISSION_SCHEMA_VERSION, mcnemar_exact_p, wilson_ci_95

MAX_SUBMISSION_BYTES = 32768
VALID_VERDICTS = ("BASELINE", "PARITY", "CLIFF", "IMPROVEMENT", "INCONCLUSIVE", "FALSIFIED")
PAIRED_REQUIRED_VERDICTS = frozenset({"PARITY", "CLIFF", "IMPROVEMENT"})
VALID_PILLARS = frozenset(PILLAR_ORDER)

EM_DASH = "\u2014"
EN_DASH = "\u2013"

SHA1_HEX_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
SUBMISSION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
URL_RE = re.compile(r"^https://\S+$")
POINTER_FILENAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_[a-z0-9][a-z0-9._-]*\.json$")


def _reject_json_constant(val: str) -> NoReturn:
    raise ValueError(f"Non-RFC-8259 JSON constant {val!r} is forbidden")


def _strict_json_loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _check_no_dashes(obj: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(obj, str):
        if EM_DASH in obj:
            errors.append(f"{path}: contains forbidden em dash (U+2014)")
        if EN_DASH in obj:
            errors.append(f"{path}: contains forbidden en dash (U+2013)")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                errors.extend(_check_no_dashes(k, f"{path}.{k}"))
            errors.extend(_check_no_dashes(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            errors.extend(_check_no_dashes(item, f"{path}[{idx}]"))
    return errors


def _validate_sha40(val: Any, field: str, errors: list[str]) -> None:
    if not isinstance(val, str) or not SHA1_HEX_RE.fullmatch(val):
        errors.append(f"{field}: must be a pinned 40-char lowercase hex commit SHA, got {val!r}")
        return
    if val == "0" * 40:
        errors.append(f"{field}: placeholder all-zero commit SHA is not allowed")


def _validate_sha256(val: Any, field: str, errors: list[str]) -> None:
    if not isinstance(val, str) or not SHA256_HEX_RE.fullmatch(val):
        errors.append(f"{field}: must be a 64-char lowercase hex SHA-256 digest, got {val!r}")
        return
    if val == "0" * 64:
        errors.append(f"{field}: placeholder all-zero SHA-256 digest is not allowed")


def _require_nonempty_str(obj: dict[str, Any], key: str, prefix: str, errors: list[str]) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        errors.append(f"{prefix}.{key}: must be a non-empty string")
        return ""
    return val


def _validate_iso_utc(val: Any, field: str, errors: list[str]) -> None:
    if not isinstance(val, str) or not val.strip():
        errors.append(f"{field}: must be an ISO-8601 UTC timestamp string")
        return
    norm = val[:-1] + "+00:00" if val.endswith("Z") else val
    try:
        parsed = dt.datetime.fromisoformat(norm)
    except ValueError:
        errors.append(f"{field}: invalid ISO-8601 timestamp {val!r}")
        return
    if parsed.tzinfo is None:
        errors.append(f"{field}: timestamp {val!r} must include explicit timezone ('Z' or UTC offset)")


def validate_submission_dict(
    data: Any,
    *,
    tolerance: float = 1e-6,
) -> list[str]:
    """Validate a parsed 1 KB pointer submission JSON object (pure stdlib)."""
    if not isinstance(data, dict):
        return ["submission root must be a JSON object"]

    errors: list[str] = []
    errors.extend(_check_no_dashes(data))

    if data.get("schema_version") != SUBMISSION_SCHEMA_VERSION:
        errors.append(f"schema_version must equal {SUBMISSION_SCHEMA_VERSION!r}")

    sid = data.get("submission_id")
    if not isinstance(sid, str) or not SUBMISSION_ID_RE.fullmatch(sid):
        errors.append(f"submission_id must match {SUBMISSION_ID_RE.pattern!r}, got {sid!r}")

    _validate_iso_utc(data.get("submitted_at_utc"), "submitted_at_utc", errors)
    _require_nonempty_str(data, "submitter", "submission", errors)

    if data.get("eval_only") is not True:
        errors.append("eval_only must be boolean true")
    if data.get("canary") != EVAL_ONLY_CANARY:
        errors.append(f"canary must equal {EVAL_ONLY_CANARY!r}")

    verdict = data.get("verdict")
    if verdict not in VALID_VERDICTS:
        errors.append(f"verdict must be one of {VALID_VERDICTS}, got {verdict!r}")

    aborts = data.get("infra_aborts")
    if not _is_int(aborts) or aborts != 0:
        errors.append(f"infra_aborts must be integer 0, got {aborts!r}")

    # model block
    model = data.get("model")
    if not isinstance(model, dict):
        errors.append("model must be an object")
    else:
        _require_nonempty_str(model, "label", "model", errors)
        _require_nonempty_str(model, "hf_repo", "model", errors)
        _validate_sha40(model.get("hf_revision"), "model.hf_revision", errors)
        _require_nonempty_str(model, "quant_format", "model", errors)
        _require_nonempty_str(model, "kv_cache_dtype", "model", errors)

    # runtime block
    runtime = data.get("runtime")
    if not isinstance(runtime, dict):
        errors.append("runtime must be an object")
    else:
        _require_nonempty_str(runtime, "engine", "runtime", errors)
        _require_nonempty_str(runtime, "hardware", "runtime", errors)
        temp = runtime.get("temperature")
        if not _is_num(temp) or float(temp) < 0.0:
            errors.append(f"runtime.temperature must be a number >= 0, got {temp!r}")
        mml = runtime.get("max_model_len")
        if not _is_int(mml) or mml <= 0:
            errors.append(f"runtime.max_model_len must be a positive integer, got {mml!r}")

    # dataset block
    dataset = data.get("dataset")
    if not isinstance(dataset, dict):
        errors.append("dataset must be an object")
    else:
        _require_nonempty_str(dataset, "hf_repo", "dataset", errors)
        _validate_sha40(dataset.get("hf_revision"), "dataset.hf_revision", errors)
        _require_nonempty_str(dataset, "split", "dataset", errors)

    # optional harness block
    if "harness" in data and data["harness"] is not None:
        harness = data["harness"]
        if not isinstance(harness, dict):
            errors.append("harness must be an object when present")
        elif harness.get("git_commit") is not None:
            _validate_sha40(harness.get("git_commit"), "harness.git_commit", errors)

    # metrics block
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        errors.append("metrics must be an object")
    else:
        passed = metrics.get("passed")
        total = metrics.get("total")
        p1 = metrics.get("pass_at_1")
        if not _is_int(passed) or passed < 0:
            errors.append(f"metrics.passed must be an integer >= 0, got {passed!r}")
        if not _is_int(total) or total <= 0:
            errors.append(f"metrics.total must be an integer > 0, got {total!r}")
        if _is_int(passed) and _is_int(total) and total > 0:
            if passed > total:
                errors.append(f"metrics.passed ({passed}) cannot exceed metrics.total ({total})")
            if not _is_num(p1):
                errors.append(f"metrics.pass_at_1 must be numeric, got {p1!r}")
            else:
                expected_p1 = passed / total
                drift = abs(float(p1) - expected_p1)
                if drift > tolerance:
                    errors.append(
                        f"metrics.pass_at_1 ({p1}) drifts by {drift:.8f} from passed/total "
                        f"({expected_p1:.8f}), exceeding tolerance {tolerance:g}"
                    )
            if "ci_95_low" in metrics or "ci_95_high" in metrics:
                lo_exp, hi_exp = wilson_ci_95(passed, total)
                lo_val = metrics.get("ci_95_low")
                hi_val = metrics.get("ci_95_high")
                if not _is_num(lo_val) or not _is_num(hi_val):
                    errors.append("metrics.ci_95_low and metrics.ci_95_high must be numeric when provided")
                else:
                    if abs(float(lo_val) - lo_exp) > 1e-5 or abs(float(hi_val) - hi_exp) > 1e-5:
                        errors.append(
                            f"metrics Wilson 95% CI [{lo_val}, {hi_val}] does not match "
                            f"exact [{lo_exp}, {hi_exp}]"
                        )

        if "median_decode_tps" in metrics and metrics["median_decode_tps"] is not None:
            tps = metrics["median_decode_tps"]
            if not _is_num(tps) or float(tps) < 0.0:
                errors.append(f"metrics.median_decode_tps must be numeric >= 0, got {tps!r}")

        by_pillar = metrics.get("by_pillar")
        if by_pillar is not None:
            if not isinstance(by_pillar, dict) or not by_pillar:
                errors.append("metrics.by_pillar must be a non-empty object when present")
            else:
                sum_p = 0
                sum_t = 0
                for pname, pstat in by_pillar.items():
                    if pname not in VALID_PILLARS:
                        errors.append(f"metrics.by_pillar.{pname}: unknown pillar name")
                        continue
                    if not isinstance(pstat, dict):
                        errors.append(f"metrics.by_pillar.{pname}: must be an object")
                        continue
                    pp = pstat.get("passed")
                    pt = pstat.get("total")
                    pp1 = pstat.get("pass_at_1")
                    if not _is_int(pp) or pp < 0 or not _is_int(pt) or pt <= 0 or pp > pt:
                        errors.append(f"metrics.by_pillar.{pname}: invalid passed/total ({pp}/{pt})")
                        continue
                    sum_p += pp
                    sum_t += pt
                    if not _is_num(pp1):
                        errors.append(f"metrics.by_pillar.{pname}.pass_at_1 must be numeric")
                    else:
                        p_drift = abs(float(pp1) - (pp / pt))
                        if p_drift > tolerance:
                            errors.append(
                                f"metrics.by_pillar.{pname}.pass_at_1 ({pp1}) drifts by {p_drift:.8f} "
                                f"from {pp / pt:.8f} (tolerance {tolerance:g})"
                            )
                if _is_int(total) and _is_int(passed) and sum_t > 0:
                    if sum_t != total:
                        errors.append(f"metrics.by_pillar totals sum to {sum_t}, expected metrics.total={total}")
                    if sum_p != passed:
                        errors.append(f"metrics.by_pillar passed sum to {sum_p}, expected metrics.passed={passed}")

    # artifacts block
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, dict):
        errors.append("artifacts must be an object")
    else:
        _validate_sha256(artifacts.get("trace_sha256"), "artifacts.trace_sha256", errors)
        turl = artifacts.get("trace_url")
        if not isinstance(turl, str) or not URL_RE.fullmatch(turl.strip()):
            errors.append(f"artifacts.trace_url must be an https:// URL, got {turl!r}")

    # optional baseline block
    has_baseline = "baseline" in data and data["baseline"] is not None
    if has_baseline:
        base = data["baseline"]
        if not isinstance(base, dict):
            errors.append("baseline must be an object when present")
        else:
            _require_nonempty_str(base, "label", "baseline", errors)
            _require_nonempty_str(base, "hf_repo", "baseline", errors)
            _validate_sha40(base.get("hf_revision"), "baseline.hf_revision", errors)

    # paired_vs_baseline block (required for PARITY, CLIFF, IMPROVEMENT)
    has_paired = "paired_vs_baseline" in data and data["paired_vs_baseline"] is not None
    if verdict in PAIRED_REQUIRED_VERDICTS and not has_paired:
        errors.append(f"verdict {verdict!r} requires a 'paired_vs_baseline' block")

    if has_paired:
        if not has_baseline:
            errors.append("paired_vs_baseline requires a 'baseline' block")
        pb = data["paired_vs_baseline"]
        if not isinstance(pb, dict):
            errors.append("paired_vs_baseline must be an object when present")
        else:
            req_ints = ("shared_tasks", "both_pass", "both_fail", "regressions", "improvements")
            ok_ints = True
            for k in req_ints:
                v = pb.get(k)
                if not _is_int(v) or v < 0:
                    errors.append(f"paired_vs_baseline.{k} must be an integer >= 0, got {v!r}")
                    ok_ints = False
            if ok_ints:
                sh = int(pb["shared_tasks"])
                bp = int(pb["both_pass"])
                bf = int(pb["both_fail"])
                reg = int(pb["regressions"])
                imp = int(pb["improvements"])
                if sh <= 0:
                    errors.append("paired_vs_baseline.shared_tasks must be > 0")
                if bp + bf + reg + imp != sh:
                    errors.append(
                        f"paired_vs_baseline counts ({bp}+{bf}+{reg}+{imp}) != shared_tasks ({sh})"
                    )
                if isinstance(metrics, dict):
                    m_tot = metrics.get("total")
                    m_pass = metrics.get("passed")
                    if _is_int(m_tot) and m_tot > 0:
                        if sh > m_tot:
                            errors.append(
                                f"paired_vs_baseline.shared_tasks ({sh}) cannot exceed metrics.total ({m_tot})"
                            )
                        elif sh == m_tot and _is_int(m_pass) and (bp + imp) != m_pass:
                            errors.append(
                                f"paired_vs_baseline both_pass + improvements ({bp + imp}) != "
                                f"metrics.passed ({m_pass}) when shared_tasks == metrics.total"
                            )
                nd = pb.get("net_delta")
                if not _is_int(nd) or nd != (imp - reg):
                    errors.append(f"paired_vs_baseline.net_delta must equal {imp - reg}, got {nd!r}")
                dpp = pb.get("delta_pp")
                if not _is_num(dpp):
                    errors.append(f"paired_vs_baseline.delta_pp must be a finite number, got {dpp!r}")
                elif sh > 0:
                    exp_dpp = ((imp - reg) / sh) * 100.0
                    if abs(float(dpp) - exp_dpp) > tolerance:
                        errors.append(
                            f"paired_vs_baseline.delta_pp ({dpp}) drifts from exact {exp_dpp:.8f} "
                            f"(tolerance {tolerance:g})"
                        )
                mp = pb.get("mcnemar_p")
                if not _is_num(mp):
                    errors.append(f"paired_vs_baseline.mcnemar_p must be a finite number, got {mp!r}")
                else:
                    exp_p = mcnemar_exact_p(reg, imp)
                    if abs(float(mp) - exp_p) > tolerance:
                        errors.append(
                            f"paired_vs_baseline.mcnemar_p ({mp}) drifts from exact {exp_p:.8f} "
                            f"(tolerance {tolerance:g})"
                        )
                if verdict == "CLIFF" and reg <= imp:
                    errors.append(
                        f"verdict 'CLIFF' requires regressions ({reg}) > improvements ({imp})"
                    )
                if verdict == "IMPROVEMENT" and imp <= reg:
                    errors.append(
                        f"verdict 'IMPROVEMENT' requires improvements ({imp}) > regressions ({reg})"
                    )

    return errors


def _load_trace_rows(trace_path: Path) -> tuple[list[dict[str, Any]], str, list[str]]:
    raw_bytes = trace_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    errors: list[str] = []
    text = raw_bytes.decode("utf-8")

    # Support either per-task JSONL trace (.ckpt.jsonl / .jsonl) or single eval report JSON with "results"
    if trace_path.suffix == ".json":
        try:
            parsed = _strict_json_loads(text)
        except (json.JSONDecodeError, ValueError) as exc:
            return [], digest, [f"trace JSON parse error: {exc}"]
        if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
            rows = [r for r in parsed["results"] if isinstance(r, dict)]
            if len(rows) != len(parsed["results"]):
                errors.append("trace report contains non-object entries in results")
            return rows, digest, errors
        return [], digest, ["trace .json file must be an eval report containing a 'results' list"]

    rows = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = _strict_json_loads(line)
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"trace JSONL line {lineno} parse error: {exc}")
            continue
        if not isinstance(rec, dict):
            errors.append(f"trace JSONL line {lineno} is not a JSON object")
            continue
        rows.append(rec)
    return rows, digest, errors


def verify_trace_against_submission(
    submission: dict[str, Any],
    trace_path: Path | str,
    *,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Recompute exact SHA-256 and pass@1 from a trace file to prevent score gaming."""
    tpath = Path(trace_path)
    if not tpath.is_file():
        return {
            "ok": False,
            "errors": [f"trace file not found: {tpath}"],
            "trace_sha256": None,
            "recomputed_passed": 0,
            "recomputed_total": 0,
            "recomputed_pass_at_1": 0.0,
            "max_drift": None,
            "infra_aborts": 0,
        }

    rows, actual_sha256, errors = _load_trace_rows(tpath)
    expected_sha256 = str((submission.get("artifacts") or {}).get("trace_sha256") or "")
    if actual_sha256 != expected_sha256:
        errors.append(
            f"trace SHA-256 mismatch: expected {expected_sha256}, computed {actual_sha256}"
        )

    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    infra_aborts = 0
    passed_count = 0
    pillar_counts: dict[str, list[int]] = {}

    for idx, row in enumerate(rows):
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            errors.append(f"trace row[{idx}] missing valid task_id")
            continue
        if tid in seen_ids:
            dup_ids.append(tid)
            continue
        seen_ids.add(tid)

        if row.get("infra_error") is True:
            infra_aborts += 1

        passed_val = row.get("passed")
        if not isinstance(passed_val, bool):
            errors.append(f"trace row {tid!r} missing boolean 'passed' field")
            continue
        if passed_val:
            passed_count += 1

        pillar = str(row.get("pillar") or "")
        if pillar:
            bucket = pillar_counts.setdefault(pillar, [0, 0])
            bucket[0] += 1 if passed_val else 0
            bucket[1] += 1

    if dup_ids:
        errors.append(f"trace contains {len(dup_ids)} duplicate task_id(s), e.g. {dup_ids[0]!r}")
    if infra_aborts > 0:
        errors.append(f"trace contains {infra_aborts} infra_error row(s); infra_aborts must be 0")

    total_count = len(seen_ids)
    recomputed_p1 = (passed_count / total_count) if total_count > 0 else 0.0
    metrics = submission.get("metrics") or {}
    claimed_total = int(metrics.get("total") or 0)
    claimed_passed = int(metrics.get("passed") or 0)
    raw_claimed_p1 = metrics.get("pass_at_1")
    if not _is_num(raw_claimed_p1):
        errors.append(f"submission metrics.pass_at_1 is not a finite number: {raw_claimed_p1!r}")
        max_drift = float("inf")
    else:
        claimed_p1 = float(raw_claimed_p1)
        max_drift = abs(recomputed_p1 - claimed_p1)
        if max_drift > tolerance:
            errors.append(
                f"recomputed pass@1 ({recomputed_p1:.8f}) drifts by {max_drift:.8f} from claimed "
                f"({claimed_p1:.8f}), exceeding tolerance {tolerance:g}"
            )

    if total_count != claimed_total:
        errors.append(f"trace task count ({total_count}) != submission metrics.total ({claimed_total})")
    if passed_count != claimed_passed:
        errors.append(f"trace passed count ({passed_count}) != submission metrics.passed ({claimed_passed})")

    claimed_pillars = metrics.get("by_pillar")
    if isinstance(claimed_pillars, dict):
        if set(claimed_pillars.keys()) != set(pillar_counts.keys()):
            errors.append(
                f"trace pillars {sorted(pillar_counts.keys())} != submission pillars {sorted(claimed_pillars.keys())}"
            )
        for pname, pstat in claimed_pillars.items():
            if pname not in pillar_counts or not isinstance(pstat, dict):
                continue
            rp, rt = pillar_counts[pname]
            cp = int(pstat.get("passed") or 0)
            ct = int(pstat.get("total") or 0)
            raw_cp1 = pstat.get("pass_at_1")
            if rp != cp or rt != ct:
                errors.append(f"trace pillar {pname!r} ({rp}/{rt}) != submission ({cp}/{ct})")
            if not _is_num(raw_cp1):
                errors.append(f"trace pillar {pname!r} pass_at_1 is not a finite number: {raw_cp1!r}")
                max_drift = float("inf")
            else:
                p_drift = abs((rp / rt) - float(raw_cp1)) if rt > 0 else 0.0
                if math.isfinite(max_drift):
                    max_drift = max(max_drift, p_drift)
                if p_drift > tolerance:
                    errors.append(
                        f"trace pillar {pname!r} pass@1 drift {p_drift:.8f} exceeds tolerance {tolerance:g}"
                    )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "trace_sha256": actual_sha256,
        "recomputed_passed": passed_count,
        "recomputed_total": total_count,
        "recomputed_pass_at_1": round(recomputed_p1, 6),
        "max_drift": round(max_drift, 10) if math.isfinite(max_drift) else None,
        "infra_aborts": infra_aborts,
    }


def verify_submission_file(
    submission_path: Path | str,
    *,
    trace_path: Path | str | None = None,
    tolerance: float = 1e-6,
    max_bytes: int = MAX_SUBMISSION_BYTES,
) -> dict[str, Any]:
    """Validate a submission pointer JSON file and optionally verify its trace offline."""
    spath = Path(submission_path)
    if not spath.is_file():
        return {"ok": False, "path": str(spath), "errors": [f"file not found: {spath}"]}

    raw_bytes = spath.read_bytes()
    errors: list[str] = []
    if len(raw_bytes) > max_bytes:
        errors.append(
            f"submission pointer file is {len(raw_bytes)} bytes (max {max_bytes} bytes; "
            "commit only the 1 KB pointer JSON, not raw traces)"
        )

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return {"ok": False, "path": str(spath), "errors": [f"UTF-8 decode error: {exc}"]}

    if EM_DASH in text:
        errors.append("file contains forbidden em dash (U+2014)")
    if EN_DASH in text:
        errors.append("file contains forbidden en dash (U+2013)")

    try:
        data = _strict_json_loads(text)
    except (json.JSONDecodeError, ValueError) as exc:
        return {"ok": False, "path": str(spath), "errors": errors + [f"JSON parse error: {exc}"]}

    errors.extend(validate_submission_dict(data, tolerance=tolerance))

    trace_result: dict[str, Any] | None = None
    if trace_path is not None:
        trace_result = verify_trace_against_submission(data, trace_path, tolerance=tolerance)
        errors.extend(trace_result["errors"])

    # Deduplicate errors while preserving order
    unique_errors = list(dict.fromkeys(errors))
    out: dict[str, Any] = {
        "ok": len(unique_errors) == 0,
        "path": str(spath),
        "bytes": len(raw_bytes),
        "submission_id": data.get("submission_id") if isinstance(data, dict) else None,
        "verdict": data.get("verdict") if isinstance(data, dict) else None,
        "errors": unique_errors,
    }
    if trace_result is not None:
        out["trace_verification"] = trace_result
    return out


def verify_submissions_directory(
    dir_path: Path | str,
    *,
    tolerance: float = 1e-6,
    max_bytes: int = MAX_SUBMISSION_BYTES,
) -> dict[str, Any]:
    """Recursively audit a submissions/ directory for structure, naming, uniqueness, and validity."""
    dpath = Path(dir_path)
    if not dpath.is_dir():
        return {
            "ok": False,
            "directory": str(dpath),
            "directory_errors": [f"directory not found: {dpath}"],
            "results": [],
        }

    dir_errors: list[str] = []
    results: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}

    for entry in sorted(dpath.rglob("*")):
        rel = entry.relative_to(dpath)
        if entry.is_dir():
            dir_errors.append(f"unexpected subdirectory in submissions directory: {rel.as_posix()}")
            continue
        if len(rel.parts) > 1:
            dir_errors.append(f"unexpected nested file in submissions directory: {rel.as_posix()}")
            continue

        name = entry.name
        if name == "README.md":
            try:
                readme_text = entry.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                dir_errors.append(f"README.md UTF-8 decode error: {exc}")
                continue
            if EM_DASH in readme_text:
                dir_errors.append("README.md contains forbidden em dash (U+2014)")
            if EN_DASH in readme_text:
                dir_errors.append("README.md contains forbidden en dash (U+2013)")
            continue

        if name == "schema.json":
            try:
                schema_text = entry.read_text(encoding="utf-8")
                if EM_DASH in schema_text:
                    dir_errors.append("schema.json contains forbidden em dash (U+2014)")
                if EN_DASH in schema_text:
                    dir_errors.append("schema.json contains forbidden en dash (U+2013)")
                schema_obj = _strict_json_loads(schema_text)
                if not isinstance(schema_obj, dict):
                    dir_errors.append("schema.json must be a JSON object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                dir_errors.append(f"schema.json invalid JSON: {exc}")
            continue

        m = POINTER_FILENAME_RE.fullmatch(name)
        if not m:
            dir_errors.append(
                f"unexpected or misnamed file in submissions directory: {name} "
                "(expected YYYY-MM-DD_<slug>.json, schema.json, or README.md)"
            )
            continue

        try:
            dt.date.fromisoformat(m.group(1))
        except ValueError:
            dir_errors.append(f"invalid calendar date prefix in filename: {name}")
            continue

        res = verify_submission_file(entry, tolerance=tolerance, max_bytes=max_bytes)
        sid = res.get("submission_id")
        if isinstance(sid, str) and sid:
            if sid in seen_ids:
                dup_err = f"duplicate submission_id {sid!r} (already used in {seen_ids[sid]})"
                res["errors"] = list(dict.fromkeys(list(res["errors"]) + [dup_err]))
                res["ok"] = False
                dir_errors.append(f"{entry}: {dup_err}")
            else:
                seen_ids[sid] = str(entry)
        results.append(res)

    all_ok = len(dir_errors) == 0 and all(r["ok"] for r in results)
    return {
        "ok": all_ok,
        "directory": str(dpath),
        "directory_errors": list(dict.fromkeys(dir_errors)),
        "results": results,
    }
