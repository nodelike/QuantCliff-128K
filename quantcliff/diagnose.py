"""Statistical cliff diagnostics for QuantCliff-128K (pure Python stdlib).

Computes exact 95% Wilson score confidence intervals, paired task-flip matrices,
exact two-sided McNemar p-values via math.comb, auto-verdicts, copy-paste Markdown
Cliff Diagnostic Cards, and lightweight 1 KB pointer submission receipts.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from .config import EVAL_ONLY_CANARY
from .eval_runner import _hydrate_report_metrics

PILLAR_ORDER = ("precision_code", "kv128k_repo", "tool_recovery", "spec_decode_suite")
Z_95 = 1.959963984540054
DEFAULT_DATASET_REPO = "nodelike/QuantCliff-128K"
DEFAULT_DATASET_REVISION = "bb308042f32b615651ef723267a99b2637ee7dce"
SUBMISSION_SCHEMA_VERSION = "1.0.0"

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def wilson_ci_95(passed: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Compute exact two-sided Wilson score confidence interval in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(passed), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return (round(low, 6), round(high, 6))


def mcnemar_exact_p(regressions: int, improvements: int) -> float:
    """Compute exact two-sided McNemar binomial p-value on discordant pairs (b, c).

    Uses arbitrary-precision integer math.comb with bit-shift scaling into math.ldexp
    so arbitrarily large discordant counts never overflow IEEE-754 floats.
    """
    b = int(regressions)
    c = int(improvements)
    if b < 0 or c < 0:
        raise ValueError("Discordant counts must be non-negative integers")
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail_sum = sum(math.comb(m, i) for i in range(k + 1))
    shift = max(0, tail_sum.bit_length() - 60)
    scaled = tail_sum >> shift
    p_one_sided = math.ldexp(float(scaled), shift - m)
    return min(1.0, 2.0 * p_one_sided)


def _exact_rate(passed: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(passed / total, 6)


def _count_infra_aborts(report: dict[str, Any]) -> int:
    results = report.get("results")
    if isinstance(results, list):
        return sum(1 for r in results if isinstance(r, dict) and r.get("infra_error") is True)
    return int(report.get("infra_aborts") or 0)


def _extract_task_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    results = report.get("results")
    if not isinstance(results, list):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in results:
        if isinstance(row, dict) and row.get("task_id"):
            out[str(row["task_id"])] = row
    return out


def compute_paired_matrix(
    base_map: dict[str, dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    *,
    task_ids: list[str] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any] | None:
    """Compute paired contingency table, flip rate, and exact McNemar p-value."""
    shared = sorted(set(base_map) & set(cand_map)) if task_ids is None else sorted(task_ids)
    if not shared:
        return None

    both_pass = 0
    both_fail = 0
    regressions = 0
    improvements = 0
    regressed_ids: list[str] = []
    improved_ids: list[str] = []

    for tid in shared:
        bp = bool(base_map[tid].get("passed"))
        cp = bool(cand_map[tid].get("passed"))
        if bp and cp:
            both_pass += 1
        elif not bp and not cp:
            both_fail += 1
        elif bp and not cp:
            regressions += 1
            regressed_ids.append(tid)
        else:
            improvements += 1
            improved_ids.append(tid)

    total_flips = regressions + improvements
    flip_rate = round(total_flips / len(shared), 6)
    p_val = mcnemar_exact_p(regressions, improvements)
    is_sig = p_val < alpha
    return {
        "shared_tasks": len(shared),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "regressions": regressions,
        "improvements": improvements,
        "total_flips": total_flips,
        "flip_rate": flip_rate,
        "net_delta": improvements - regressions,
        "mcnemar_p": round(p_val, 8),
        "significant": is_sig,
        "significance_label": (
            f"significant (p < {alpha:g})"
            if is_sig
            else "insufficient power / not significant"
        ),
        "regressed_task_ids": regressed_ids,
        "improved_task_ids": improved_ids,
    }


def _stat_block(stats: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(stats, dict) or not int(stats.get("total") or 0):
        return {
            "passed": 0,
            "total": 0,
            "pass_at_1": 0.0,
            "ci_95_low": 0.0,
            "ci_95_high": 0.0,
        }
    passed = int(stats.get("passed") or 0)
    total = int(stats.get("total") or 0)
    lo, hi = wilson_ci_95(passed, total)
    return {
        "passed": passed,
        "total": total,
        "pass_at_1": _exact_rate(passed, total),
        "ci_95_low": lo,
        "ci_95_high": hi,
    }


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", (text or "").lower()).strip("-")
    return slug[:64] or "candidate"


def suggest_submission_filename(candidate_report: dict[str, Any], *, date_str: str | None = None) -> str:
    """Return a clean zero-conflict submissions/<date>_<slug>.json relative path."""
    if date_str is None:
        ts = str(candidate_report.get("timestamp_utc") or "")
        if len(ts) >= 10 and ts[4:5] == "-" and ts[7:8] == "-":
            date_str = ts[:10]
        else:
            date_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    label = str(candidate_report.get("label") or candidate_report.get("model") or "run")
    return f"submissions/{date_str}_{_slugify(label)}.json"


def diagnose_reports(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    alpha: float = 0.05,
    parity_band_pp: float = 2.5,
    pillar_cliff_pp: float = 5.0,
    min_parity_tasks: int = 75,
) -> dict[str, Any]:
    """Compare a candidate report against a baseline report with exact paired statistics."""
    base = _hydrate_report_metrics(baseline_report)
    cand = _hydrate_report_metrics(candidate_report)

    base_map = _extract_task_map(base)
    cand_map = _extract_task_map(cand)
    base_aborts = _count_infra_aborts(base)
    cand_aborts = _count_infra_aborts(cand)

    base_ov = _stat_block(base.get("overall"))
    cand_ov = _stat_block(cand.get("overall"))
    overall_paired = compute_paired_matrix(base_map, cand_map, alpha=alpha)

    # Whenever baseline and candidate only partially overlap (or one is a subset of the other),
    # symmetrically align BOTH baseline and candidate stats to the exact shared task subset.
    if overall_paired is not None and (
        overall_paired["shared_tasks"] < base_ov["total"]
        or overall_paired["shared_tasks"] < cand_ov["total"]
    ):
        shared_total = overall_paired["shared_tasks"]
        aligned_base_ov = _stat_block(
            {"passed": overall_paired["both_pass"] + overall_paired["regressions"], "total": shared_total}
        )
        aligned_cand_ov = _stat_block(
            {"passed": overall_paired["both_pass"] + overall_paired["improvements"], "total": shared_total}
        )
        overall_scope = "shared_subset"
    else:
        aligned_base_ov = base_ov
        aligned_cand_ov = cand_ov
        overall_scope = "full"

    if overall_paired is not None:
        overall_delta_pp = round(
            ((overall_paired["improvements"] - overall_paired["regressions"]) / overall_paired["shared_tasks"])
            * 100.0,
            2,
        )
    else:
        overall_delta_pp = round((aligned_cand_ov["pass_at_1"] - aligned_base_ov["pass_at_1"]) * 100.0, 2)

    base_pillars = base.get("by_pillar") or {}
    cand_pillars = cand.get("by_pillar") or {}
    pillar_names = [
        p for p in PILLAR_ORDER if (p in base_pillars or p in cand_pillars)
    ] + sorted(
        p for p in (set(base_pillars) | set(cand_pillars)) if p not in PILLAR_ORDER
    )

    pillars_out: dict[str, dict[str, Any]] = {}
    significant_pillar_cliffs: list[str] = []
    noisy_pillar_drops: list[str] = []

    for pillar in pillar_names:
        b_stat = _stat_block(base_pillars.get(pillar))
        c_stat = _stat_block(cand_pillars.get(pillar))
        if b_stat["total"] == 0 and c_stat["total"] == 0:
            continue
        shared_pillar_ids = [
            tid
            for tid in (set(base_map) & set(cand_map))
            if str(base_map[tid].get("pillar") or cand_map[tid].get("pillar") or "") == pillar
        ]
        p_paired = compute_paired_matrix(base_map, cand_map, task_ids=shared_pillar_ids, alpha=alpha)
        if p_paired is not None and (
            p_paired["shared_tasks"] < b_stat["total"] or p_paired["shared_tasks"] < c_stat["total"]
        ):
            p_shared = p_paired["shared_tasks"]
            b_stat = _stat_block({"passed": p_paired["both_pass"] + p_paired["regressions"], "total": p_shared})
            c_stat = _stat_block({"passed": p_paired["both_pass"] + p_paired["improvements"], "total": p_shared})

        if p_paired is not None:
            delta_pp: float | None = round(
                ((p_paired["improvements"] - p_paired["regressions"]) / p_paired["shared_tasks"]) * 100.0,
                2,
            )
        elif b_stat["total"] > 0 and c_stat["total"] > 0:
            delta_pp = round((c_stat["pass_at_1"] - b_stat["pass_at_1"]) * 100.0, 2)
        else:
            delta_pp = None

        if p_paired is not None and delta_pp is not None:
            if p_paired["significant"] and delta_pp <= -pillar_cliff_pp and p_paired["regressions"] > p_paired["improvements"]:
                significant_pillar_cliffs.append(pillar)
            elif not p_paired["significant"] and abs(delta_pp) >= pillar_cliff_pp:
                noisy_pillar_drops.append(pillar)

        pillars_out[pillar] = {
            "baseline": b_stat,
            "candidate": c_stat,
            "delta_pp": delta_pp,
            "paired": p_paired,
        }

    # Auto-verdict logic (strictly gated on paired discordant counts, never unaligned totals)
    if base_aborts > 0 or cand_aborts > 0:
        verdict = "INCONCLUSIVE"
        verdict_reason = (
            f"Non-zero infra aborts detected (baseline={base_aborts}, candidate={cand_aborts}); "
            "re-run cleanly with 0 infra aborts before accepting results."
        )
    elif overall_paired is None:
        verdict = "INCONCLUSIVE"
        verdict_reason = (
            "Per-task results are missing or disjoint; cannot compute exact paired McNemar p-value."
        )
    elif overall_paired["significant"] and overall_paired["regressions"] > overall_paired["improvements"]:
        verdict = "CLIFF"
        verdict_reason = (
            f"Statistically significant overall regression ({overall_delta_pp:+.2f} pp, "
            f"b={overall_paired['regressions']} vs c={overall_paired['improvements']}, "
            f"exact McNemar p={overall_paired['mcnemar_p']:.4f} < {alpha:g})."
        )
    elif overall_paired["significant"] and overall_paired["improvements"] > overall_paired["regressions"]:
        verdict = "IMPROVEMENT"
        verdict_reason = (
            f"Statistically significant overall improvement ({overall_delta_pp:+.2f} pp, "
            f"b={overall_paired['regressions']} vs c={overall_paired['improvements']}, "
            f"exact McNemar p={overall_paired['mcnemar_p']:.4f} < {alpha:g})."
        )
    elif significant_pillar_cliffs and overall_paired["regressions"] > overall_paired["improvements"]:
        details = []
        for p in significant_pillar_cliffs:
            pd = pillars_out[p]
            pp = pd["paired"]
            details.append(f"{p} ({pd['delta_pp']:+.1f} pp, p={pp['mcnemar_p']:.4f})")
        verdict = "CLIFF"
        verdict_reason = (
            "Localized statistically significant pillar cliff despite flat aggregate: "
            + ", ".join(details)
            + "."
        )
    elif significant_pillar_cliffs:
        details = []
        for p in significant_pillar_cliffs:
            pd = pillars_out[p]
            pp = pd["paired"]
            details.append(f"{p} ({pd['delta_pp']:+.1f} pp, p={pp['mcnemar_p']:.4f})")
        verdict = "INCONCLUSIVE"
        verdict_reason = (
            "Mixed trade-off: localized pillar regression ("
            + ", ".join(details)
            + ") offset by non-negative net overall paired flips "
            + f"(b={overall_paired['regressions']} vs c={overall_paired['improvements']})."
        )
    elif overall_paired["shared_tasks"] >= min_parity_tasks and abs(overall_delta_pp) <= parity_band_pp:
        verdict = "PARITY"
        note = ""
        if noisy_pillar_drops:
            note = (
                " Sub-pillar shifts in "
                + ", ".join(noisy_pillar_drops)
                + f" have p >= {alpha:g} (insufficient power / not significant)."
            )
        verdict_reason = (
            f"Within +/-{parity_band_pp:.1f} pp parity band ({overall_delta_pp:+.2f} pp, "
            f"exact McNemar p={overall_paired['mcnemar_p']:.4f}, N={overall_paired['shared_tasks']}).{note}"
        )
    else:
        verdict = "INCONCLUSIVE"
        verdict_reason = (
            f"Delta {overall_delta_pp:+.2f} pp across N={overall_paired['shared_tasks']} shared tasks "
            f"has exact McNemar p={overall_paired['mcnemar_p']:.4f} >= {alpha:g} "
            "(insufficient power / not significant)."
        )

    base_tps = float((base.get("overall") or {}).get("median_decode_tps") or 0.0)
    cand_tps = float((cand.get("overall") or {}).get("median_decode_tps") or 0.0)
    tps_ratio = round(cand_tps / base_tps, 2) if base_tps > 0 and cand_tps > 0 else None

    return {
        "benchmark": "QuantCliff-128K",
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
        "alpha": alpha,
        "baseline": {
            "label": str(base.get("label") or base.get("model") or "baseline"),
            "model": str(base.get("model") or "unknown"),
            "dataset": str(base.get("dataset") or ""),
            "timestamp_utc": str(base.get("timestamp_utc") or ""),
            "infra_aborts": base_aborts,
            "median_decode_tps": base_tps,
            "overall": base_ov,
        },
        "candidate": {
            "label": str(cand.get("label") or cand.get("model") or "candidate"),
            "model": str(cand.get("model") or "unknown"),
            "dataset": str(cand.get("dataset") or ""),
            "timestamp_utc": str(cand.get("timestamp_utc") or ""),
            "infra_aborts": cand_aborts,
            "median_decode_tps": cand_tps,
            "overall": cand_ov,
        },
        "overall": {
            "scope": overall_scope,
            "baseline": aligned_base_ov,
            "candidate": aligned_cand_ov,
            "delta_pp": overall_delta_pp,
            "paired": overall_paired,
            "median_decode_tps_ratio": tps_ratio,
        },
        "by_pillar": pillars_out,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
    }


def _fmt_rate_ci(block: dict[str, Any]) -> str:
    if not block or not block.get("total"):
        return "n/a"
    pct = block["pass_at_1"] * 100.0
    lo = block["ci_95_low"] * 100.0
    hi = block["ci_95_high"] * 100.0
    return f"{pct:.1f}% ({block['passed']}/{block['total']}) [{lo:.1f}%, {hi:.1f}%]"


def _fmt_delta_pp(val: float | None) -> str:
    if val is None:
        return "n/a"
    if abs(val) < 1e-9:
        return "0.0 pp"
    return f"{val:+.1f} pp"


def render_diagnostic_card(
    diagnosis: dict[str, Any],
    *,
    suggested_submission_path: str | None = None,
) -> str:
    """Render a copy-paste Markdown Cliff Diagnostic Card (zero em/en dashes)."""
    base = diagnosis["baseline"]
    cand = diagnosis["candidate"]
    ov = diagnosis["overall"]
    paired = ov.get("paired")

    lines = [
        "## QuantCliff-128K Cliff Diagnostic Card",
        "",
        f"- **Verdict:** `{diagnosis['verdict']}`",
        f"- **Summary:** {diagnosis['verdict_reason']}",
        f"- **Baseline:** `{base['label']}` (`{base['model']}`, infra_aborts={base['infra_aborts']})",
        f"- **Candidate:** `{cand['label']}` (`{cand['model']}`, infra_aborts={cand['infra_aborts']})",
    ]
    if ov.get("median_decode_tps_ratio") is not None:
        lines.append(
            f"- **Median Decode Speed:** {cand['median_decode_tps']:.1f} tok/s vs "
            f"{base['median_decode_tps']:.1f} tok/s ({ov['median_decode_tps_ratio']:.2f}x)"
        )
    lines.append(f"- **Compliance Canary:** `{EVAL_ONLY_CANARY}` (`eval_only: true`)")
    lines.extend(
        [
            "",
            "### Overall and 4-Pillar Pass@1 (95% Wilson CI + Exact McNemar p)",
            "",
            "| Scope | Baseline pass@1 [95% CI] | Candidate pass@1 [95% CI] | Delta | McNemar p (b/c) | Significance |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    def _p_cell(p_block: dict[str, Any] | None) -> tuple[str, str]:
        if not p_block:
            return ("n/a", "unpaired")
        return (
            f"{p_block['mcnemar_p']:.4f} ({p_block['regressions']}/{p_block['improvements']})",
            str(p_block["significance_label"]),
        )

    ov_label = "**Overall**" if ov["scope"] == "full" else "**Overall (shared)**"
    p_str, sig_str = _p_cell(paired)
    lines.append(
        "| "
        + " | ".join(
            [
                ov_label,
                _fmt_rate_ci(ov["baseline"]),
                _fmt_rate_ci(ov["candidate"]),
                _fmt_delta_pp(ov["delta_pp"]),
                p_str,
                sig_str,
            ]
        )
        + " |"
    )

    for pillar, pdata in (diagnosis.get("by_pillar") or {}).items():
        pp_str, psig_str = _p_cell(pdata.get("paired"))
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{pillar}`",
                    _fmt_rate_ci(pdata["baseline"]),
                    _fmt_rate_ci(pdata["candidate"]),
                    _fmt_delta_pp(pdata["delta_pp"]),
                    pp_str,
                    psig_str,
                ]
            )
            + " |"
        )

    if paired is not None:
        lines.extend(
            [
                "",
                "### Paired Task-Flip Matrix",
                "",
                "| Shared Tasks | Both Pass | Both Fail | Regressions (b) | Improvements (c) | Total Flips | Flip Rate | Exact McNemar p |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                "| "
                + " | ".join(
                    [
                        str(paired["shared_tasks"]),
                        str(paired["both_pass"]),
                        str(paired["both_fail"]),
                        str(paired["regressions"]),
                        str(paired["improvements"]),
                        str(paired["total_flips"]),
                        f"{paired['flip_rate'] * 100.0:.1f}%",
                        f"{paired['mcnemar_p']:.4f}",
                    ]
                )
                + " |",
            ]
        )
        reg_ids = paired.get("regressed_task_ids") or []
        if reg_ids:
            preview = ", ".join(f"`{tid}`" for tid in reg_ids[:10])
            more = f" (+{len(reg_ids) - 10} more)" if len(reg_ids) > 10 else ""
            lines.extend(["", f"**Sample regressed tasks:** {preview}{more}"])

    if suggested_submission_path:
        lines.extend(
            [
                "",
                "### Next Step: Open a 1 KB Pointer PR",
                "",
                "```bash",
                f"python3 -m quantcliff verify-submission {suggested_submission_path}",
                "```",
            ]
        )

    return "\n".join(lines) + "\n"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _infer_dataset_split(dataset_path: str, total: int) -> str:
    lower = (dataset_path or "").lower()
    if "lite_300" in lower or total in (300, 77):
        return "lite_300"
    if total == 2632:
        return "default"
    return "custom"


def build_submission_pointer(
    diagnosis: dict[str, Any],
    candidate_report: dict[str, Any],
    baseline_report: dict[str, Any] | None = None,
    *,
    trace_path: Path | str | None = None,
    candidate_path: Path | str | None = None,
    trace_url: str = "",
    model_hf_repo: str | None = None,
    model_hf_revision: str | None = None,
    baseline_hf_repo: str | None = None,
    baseline_hf_revision: str | None = None,
    dataset_hf_repo: str = DEFAULT_DATASET_REPO,
    dataset_hf_revision: str = DEFAULT_DATASET_REVISION,
    engine: str = "unknown",
    quant_format: str = "unknown",
    kv_cache_dtype: str = "fp16",
    hardware: str = "unknown",
    submitter: str = "anonymous",
    verdict_override: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Generate a schema-conformant 1 KB pointer receipt from a diagnose result."""
    cand_info = diagnosis["candidate"]
    base_info = diagnosis["baseline"]
    ov_cand = cand_info["overall"]

    if trace_path is not None:
        trace_sha256 = _sha256_file(Path(trace_path))
    elif candidate_path is not None:
        trace_sha256 = _sha256_file(Path(candidate_path))
    else:
        canonical = json.dumps(candidate_report.get("results") or [], sort_keys=True).encode("utf-8")
        trace_sha256 = hashlib.sha256(canonical).hexdigest()

    by_pillar: dict[str, dict[str, Any]] = {}
    for pname, pstats in (candidate_report.get("by_pillar") or {}).items():
        if isinstance(pstats, dict) and int(pstats.get("total") or 0) > 0:
            p_pass = int(pstats.get("passed") or 0)
            p_tot = int(pstats.get("total") or 0)
            by_pillar[pname] = {
                "passed": p_pass,
                "total": p_tot,
                "pass_at_1": _exact_rate(p_pass, p_tot),
            }

    ts = str(candidate_report.get("timestamp_utc") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    run_id = _slugify(f"{ts[:10]}-{cand_info['label']}")

    verdict = verdict_override or str(diagnosis["verdict"])
    cand_model_id = model_hf_repo or str(cand_info["model"])
    base_model_id = baseline_hf_repo or str(base_info["model"])

    receipt: dict[str, Any] = {
        "schema_version": SUBMISSION_SCHEMA_VERSION,
        "submission_id": run_id,
        "submitted_at_utc": ts,
        "submitter": submitter,
        "eval_only": True,
        "canary": EVAL_ONLY_CANARY,
        "verdict": verdict,
        "infra_aborts": int(cand_info["infra_aborts"]),
        "model": {
            "label": str(cand_info["label"]),
            "hf_repo": cand_model_id,
            "hf_revision": model_hf_revision or "REPLACE_WITH_40_CHAR_HF_COMMIT_SHA",
            "quant_format": quant_format,
            "kv_cache_dtype": kv_cache_dtype,
        },
        "runtime": {
            "engine": engine,
            "hardware": hardware,
            "temperature": (
                0.0
                if (candidate_report.get("config") or {}).get("temperature") is None
                else float((candidate_report.get("config") or {})["temperature"])
            ),
            "max_model_len": (
                147456
                if (candidate_report.get("config") or {}).get("max_model_len") is None
                else int((candidate_report.get("config") or {})["max_model_len"])
            ),
        },
        "dataset": {
            "hf_repo": dataset_hf_repo,
            "hf_revision": dataset_hf_revision,
            "split": _infer_dataset_split(str(cand_info["dataset"]), int(ov_cand["total"])),
        },
        "metrics": {
            "passed": int(ov_cand["passed"]),
            "total": int(ov_cand["total"]),
            "pass_at_1": _exact_rate(int(ov_cand["passed"]), int(ov_cand["total"])),
            "ci_95_low": float(ov_cand["ci_95_low"]),
            "ci_95_high": float(ov_cand["ci_95_high"]),
            "median_decode_tps": float(cand_info["median_decode_tps"]),
            "by_pillar": by_pillar,
        },
        "artifacts": {
            "trace_sha256": trace_sha256,
            "trace_url": trace_url or f"https://huggingface.co/datasets/{dataset_hf_repo}",
        },
        "notes": notes if notes is not None else str(diagnosis["verdict_reason"]),
    }

    paired = diagnosis["overall"].get("paired")
    if baseline_report is not None and paired is not None and verdict != "BASELINE":
        receipt["baseline"] = {
            "label": str(base_info["label"]),
            "hf_repo": base_model_id,
            "hf_revision": baseline_hf_revision or "REPLACE_WITH_40_CHAR_HF_COMMIT_SHA",
        }
        receipt["paired_vs_baseline"] = {
            "shared_tasks": int(paired["shared_tasks"]),
            "both_pass": int(paired["both_pass"]),
            "both_fail": int(paired["both_fail"]),
            "regressions": int(paired["regressions"]),
            "improvements": int(paired["improvements"]),
            "net_delta": int(paired["net_delta"]),
            "delta_pp": round(
                ((int(paired["improvements"]) - int(paired["regressions"])) / int(paired["shared_tasks"])) * 100.0,
                6,
            ),
            "mcnemar_p": float(paired["mcnemar_p"]),
        }

    return receipt
