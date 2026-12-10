"""Every Eval Ever (evaleval) compatible exporter for QuantCliff-128K reports.

Converts single-run QuantCliff eval JSON reports or multi-run comparison JSONs into
normalized Every Eval Ever (EEE schema v0.4.0) flat rows for JSONL (pure stdlib)
or Apache Parquet (optional pyarrow).
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from pathlib import Path
from typing import Any

from .config import EVAL_ONLY_CANARY, EVAL_ONLY_LICENSE_NOTICE
from .diagnose import wilson_ci_95
from .export_parquet import ParquetDependencyError, _import_pyarrow

EEE_SCHEMA_VERSION = "0.4.0"
DEFAULT_SOURCE_NAME = "nodelike/QuantCliff-128K"
_EEE_UUID_NS = uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")  # RFC 4122 URL namespace

EEE_AGGREGATE_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("schema_version", "string", False),
    ("record_level", "string", False),
    ("evaluation_id", "string", False),
    ("retrieved_timestamp", "string", False),
    ("source_type", "string", False),
    ("source_name", "string", False),
    ("benchmark_name", "string", False),
    ("dataset_split", "string", False),
    ("eval_only", "bool", False),
    ("canary", "string", False),
    ("model_name", "string", False),
    ("model_id", "string", False),
    ("is_baseline", "bool", False),
    ("evaluation_name", "string", False),
    ("slice_type", "string", False),
    ("slice_key", "string", False),
    ("metric_name", "string", False),
    ("score_type", "string", False),
    ("score", "float64", False),
    ("passed", "int64", False),
    ("total", "int64", False),
    ("ci_95_low", "float64", False),
    ("ci_95_high", "float64", False),
    ("delta_vs_baseline_pp", "float64", True),
    ("median_decode_tps", "float64", False),
    ("mean_infer_seconds", "float64", False),
    ("additional_details_json", "string", False),
)

EEE_INSTANCE_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("schema_version", "string", False),
    ("record_level", "string", False),
    ("evaluation_id", "string", False),
    ("sample_id", "string", False),
    ("retrieved_timestamp", "string", False),
    ("source_name", "string", False),
    ("benchmark_name", "string", False),
    ("dataset_split", "string", False),
    ("eval_only", "bool", False),
    ("canary", "string", False),
    ("model_name", "string", False),
    ("model_id", "string", False),
    ("interaction_type", "string", False),
    ("pillar", "string", False),
    ("language", "string", False),
    ("context_bucket_tokens", "int64", False),
    ("needle_depth", "float64", False),
    ("score_type", "string", False),
    ("score", "float64", False),
    ("is_correct", "bool", False),
    ("infra_error", "bool", False),
    ("finish_reason", "string", False),
    ("infer_seconds", "float64", False),
    ("prompt_tokens", "int64", False),
    ("completion_tokens", "int64", False),
    ("decode_tps", "float64", False),
    ("additional_details_json", "string", False),
)


def _infer_split(dataset_str: str, total: int) -> str:
    lower = (dataset_str or "").lower()
    if "lite_300" in lower or total in (300, 77):
        return "lite_300"
    if total == 2632:
        return "default"
    return "custom"


def _deterministic_eval_id(source_name: str, model_name: str, model_id: str, timestamp: str, split: str) -> str:
    seed = f"{source_name}|{model_name}|{model_id}|{timestamp}|{split}"
    return str(uuid.uuid5(_EEE_UUID_NS, seed))


def _unpack_runs(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str, str]:
    """Normalize either a single eval report JSON or a multi-run comparison JSON into run objects."""
    if not isinstance(payload, dict):
        raise ValueError("Input report must be a JSON object")
    benchmark = str(payload.get("benchmark") or "QuantCliff-128K")
    default_ts = str(
        payload.get("generated_at_utc")
        or payload.get("timestamp_utc")
        or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    if isinstance(payload.get("runs"), list) and payload["runs"]:
        runs = [r for r in payload["runs"] if isinstance(r, dict)]
        if not runs:
            raise ValueError("Comparison JSON 'runs' list contains no valid run objects")
        return runs, benchmark, default_ts
    if isinstance(payload.get("overall"), dict):
        return [payload], benchmark, default_ts
    raise ValueError(
        "Unsupported QuantCliff JSON structure: expected either a single eval report "
        "(with 'overall') or a comparison JSON (with 'runs')."
    )


def report_to_eee_aggregate_rows(
    payload: dict[str, Any],
    *,
    source_name: str = DEFAULT_SOURCE_NAME,
    source_type: str = "first_party",
) -> list[dict[str, Any]]:
    """Convert a QuantCliff eval report or comparison JSON into normalized EEE aggregate rows."""
    runs, benchmark, default_ts = _unpack_runs(payload)
    rows: list[dict[str, Any]] = []

    for idx, run in enumerate(runs):
        ov = run.get("overall") or {}
        total_ov = int(ov.get("total") or 0)
        if total_ov <= 0:
            continue
        ts = str(run.get("timestamp_utc") or default_ts)
        model_name = str(run.get("label") or run.get("model") or f"run_{idx}")
        model_id = str(run.get("model") or model_name)
        split = _infer_split(str(run.get("dataset") or ""), total_ov)
        eval_id = _deterministic_eval_id(source_name, model_name, model_id, ts, split)
        is_baseline = bool(run.get("is_baseline", False))
        delta_block = run.get("delta_vs_baseline") if isinstance(run.get("delta_vs_baseline"), dict) else {}

        def _append_slice(
            slice_type: str,
            slice_key: str,
            eval_name: str,
            stats: dict[str, Any],
            delta_pp: float | None,
            extra: dict[str, Any],
        ) -> None:
            tot = int(stats.get("total") or 0)
            if tot <= 0:
                return
            pas = int(stats.get("passed") or 0)
            score = round(pas / tot, 6)
            lo, hi = wilson_ci_95(pas, tot)
            rows.append(
                {
                    "schema_version": EEE_SCHEMA_VERSION,
                    "record_level": "aggregate",
                    "evaluation_id": eval_id,
                    "retrieved_timestamp": ts,
                    "source_type": source_type,
                    "source_name": source_name,
                    "benchmark_name": benchmark,
                    "dataset_split": split,
                    "eval_only": True,
                    "canary": EVAL_ONLY_CANARY,
                    "model_name": model_name,
                    "model_id": model_id,
                    "is_baseline": is_baseline,
                    "evaluation_name": eval_name,
                    "slice_type": slice_type,
                    "slice_key": slice_key,
                    "metric_name": "pass_at_1",
                    "score_type": "binary",
                    "score": score,
                    "passed": pas,
                    "total": tot,
                    "ci_95_low": lo,
                    "ci_95_high": hi,
                    "delta_vs_baseline_pp": float(delta_pp) if delta_pp is not None else None,
                    "median_decode_tps": float(stats.get("median_decode_tps") or 0.0),
                    "mean_infer_seconds": float(stats.get("mean_infer_seconds") or 0.0),
                    "additional_details_json": json.dumps(extra, sort_keys=True),
                }
            )

        ov_extra: dict[str, Any] = {
            "dataset": str(run.get("dataset") or ""),
            "length_truncation_rate": float(ov.get("length_truncation_rate") or 0.0),
            "finish_reason_counts": run.get("finish_reason_counts") or {},
        }
        if delta_block.get("paired_overlap"):
            ov_extra["paired_overlap"] = delta_block["paired_overlap"]
        if delta_block.get("median_decode_tps_ratio") is not None:
            ov_extra["median_decode_tps_ratio"] = delta_block["median_decode_tps_ratio"]
        if isinstance(run.get("config"), dict):
            ov_extra["run_config"] = run["config"]

        paired_ov = delta_block.get("paired_overlap") if isinstance(delta_block.get("paired_overlap"), dict) else None
        if (
            not is_baseline
            and paired_ov is not None
            and isinstance(paired_ov.get("shared_tasks"), int)
            and paired_ov["shared_tasks"] > 0
            and paired_ov["shared_tasks"] == total_ov
            and isinstance(paired_ov.get("net_task_delta"), int)
        ):
            overall_delta_pp: float | None = round(
                (paired_ov["net_task_delta"] / paired_ov["shared_tasks"]) * 100.0,
                2,
            )
        else:
            overall_delta_pp = delta_block.get("overall_pp")

        _append_slice(
            "overall",
            "all",
            f"{benchmark}/overall",
            ov,
            overall_delta_pp,
            ov_extra,
        )

        slice_specs = (
            ("pillar", "by_pillar", "by_pillar_pp", "pillar"),
            ("language", "by_language", None, "language"),
            ("kv128k_bucket", "by_kv128k_bucket", "by_kv128k_bucket_pp", "kv_bucket"),
            ("needle_depth", "by_needle_depth", "by_needle_depth_pp", "needle_depth"),
        )
        for stype, group_key, delta_key, name_prefix in slice_specs:
            group = run.get(group_key)
            if not isinstance(group, dict):
                continue
            dmap = delta_block.get(delta_key) if (delta_key and isinstance(delta_block.get(delta_key), dict)) else {}
            for skey in sorted(group.keys()):
                stats = group[skey]
                if not isinstance(stats, dict):
                    continue
                _append_slice(
                    stype,
                    str(skey),
                    f"{benchmark}/{name_prefix}/{skey}",
                    stats,
                    dmap.get(str(skey)) if isinstance(dmap, dict) else None,
                    {"dataset": str(run.get("dataset") or "")},
                )

    return rows


def report_to_eee_instance_rows(
    payload: dict[str, Any],
    *,
    source_name: str = DEFAULT_SOURCE_NAME,
) -> list[dict[str, Any]]:
    """Convert a single-run QuantCliff eval report (with 'results') into EEE instance rows."""
    runs, benchmark, default_ts = _unpack_runs(payload)
    rows: list[dict[str, Any]] = []

    for idx, run in enumerate(runs):
        results = run.get("results")
        if not isinstance(results, list) or not results:
            continue
        ts = str(run.get("timestamp_utc") or default_ts)
        model_name = str(run.get("label") or run.get("model") or f"run_{idx}")
        model_id = str(run.get("model") or model_name)
        split = _infer_split(str(run.get("dataset") or ""), len(results))
        eval_id = _deterministic_eval_id(source_name, model_name, model_id, ts, split)

        for item in results:
            if not isinstance(item, dict) or not item.get("task_id"):
                continue
            pillar = str(item.get("pillar") or "unknown")
            passed = bool(item.get("passed"))
            interaction_type = "agentic" if pillar == "tool_recovery" else "single_turn"
            extra: dict[str, Any] = {
                "detail": str(item.get("detail") or "")[:400],
                "tps_source": str(item.get("tps_source") or "unknown"),
            }
            if item.get("turns") is not None:
                extra["turns"] = int(item["turns"])
            if item.get("reasoning_tokens") is not None:
                extra["reasoning_tokens"] = int(item["reasoning_tokens"])
            if item.get("xml_tool_fallback") is not None:
                extra["xml_tool_fallback"] = bool(item["xml_tool_fallback"])

            rows.append(
                {
                    "schema_version": EEE_SCHEMA_VERSION,
                    "record_level": "instance",
                    "evaluation_id": eval_id,
                    "sample_id": str(item["task_id"]),
                    "retrieved_timestamp": ts,
                    "source_name": source_name,
                    "benchmark_name": benchmark,
                    "dataset_split": split,
                    "eval_only": True,
                    "canary": EVAL_ONLY_CANARY,
                    "model_name": model_name,
                    "model_id": model_id,
                    "interaction_type": interaction_type,
                    "pillar": pillar,
                    "language": str(item.get("language") or "unknown"),
                    "context_bucket_tokens": int(item.get("context_bucket_tokens") or 0),
                    "needle_depth": float(item.get("needle_depth", -1.0)),
                    "score_type": "binary",
                    "score": 1.0 if passed else 0.0,
                    "is_correct": passed,
                    "infra_error": bool(item.get("infra_error") is True),
                    "finish_reason": str(item.get("finish_reason") or "none"),
                    "infer_seconds": float(item.get("infer_seconds", item.get("seconds", 0.0)) or 0.0),
                    "prompt_tokens": int(item.get("prompt_tokens") or 0),
                    "completion_tokens": int(item.get("completion_tokens") or 0),
                    "decode_tps": float(item.get("decode_tps") or 0.0),
                    "additional_details_json": json.dumps(extra, sort_keys=True),
                }
            )

    if not rows:
        raise ValueError(
            "No per-task 'results' entries found for --level instance export. "
            "Use --level aggregate for comparison JSONs or supply a full eval report JSON."
        )
    return rows


def _build_eee_arrow_schema(pa: Any, fields_spec: tuple[tuple[str, str, bool], ...]) -> Any:
    type_map = {
        "string": pa.string(),
        "int64": pa.int64(),
        "float64": pa.float64(),
        "bool": pa.bool_(),
    }
    fields = [pa.field(name, type_map[atype], nullable=nullable) for name, atype, nullable in fields_spec]
    metadata = {
        b"schema": b"every_eval_ever_compatible",
        b"schema_version": EEE_SCHEMA_VERSION.encode("utf-8"),
        b"benchmark": b"QuantCliff-128K",
        b"eval_only": b"true",
        b"canary": EVAL_ONLY_CANARY.encode("utf-8"),
        b"license_notice": EVAL_ONLY_LICENSE_NOTICE.encode("utf-8"),
    }
    return pa.schema(fields, metadata=metadata)


def export_eee_records(
    input_paths: list[Path | str],
    out_path: Path | str,
    *,
    level: str = "aggregate",
    source_name: str = DEFAULT_SOURCE_NAME,
    source_type: str = "first_party",
    pa_module: Any = None,
    pq_module: Any = None,
) -> dict[str, Any]:
    """Export one or more QuantCliff report/compare JSONs to EEE JSONL or Parquet."""
    if level not in ("aggregate", "instance"):
        raise ValueError(f"Unsupported level {level!r}; expected 'aggregate' or 'instance'")
    if not input_paths:
        raise ValueError("At least one input JSON file is required")

    all_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    duplicates_dropped = 0
    for raw_p in input_paths:
        payload = json.loads(Path(raw_p).read_text(encoding="utf-8"))
        if level == "aggregate":
            batch = report_to_eee_aggregate_rows(
                payload,
                source_name=source_name,
                source_type=source_type,
            )
        else:
            batch = report_to_eee_instance_rows(
                payload,
                source_name=source_name,
            )
        for row in batch:
            key = (
                (str(row["evaluation_id"]), str(row["evaluation_name"]))
                if level == "aggregate"
                else (str(row["evaluation_id"]), str(row["sample_id"]))
            )
            if key in seen_keys:
                duplicates_dropped += 1
                continue
            seen_keys.add(key)
            all_rows.append(row)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    suffix = dest.suffix.lower()

    if suffix in (".jsonl", ".ndjson"):
        with dest.open("w", encoding="utf-8") as fh:
            for row in all_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        fmt = "jsonl"
    elif suffix == ".parquet":
        pa, pq = _import_pyarrow(pa_module, pq_module)
        fields_spec = EEE_AGGREGATE_FIELDS if level == "aggregate" else EEE_INSTANCE_FIELDS
        schema = _build_eee_arrow_schema(pa, fields_spec)
        columns = {name: [row[name] for row in all_rows] for name, _, _ in fields_spec}
        table = pa.table(columns, schema=schema)
        pq.write_table(table, str(dest), compression="snappy")
        fmt = "parquet"
    else:
        raise ValueError(
            f"Unsupported output extension {suffix!r}; expected .jsonl, .ndjson, or .parquet"
        )

    return {
        "schema_version": EEE_SCHEMA_VERSION,
        "level": level,
        "format": fmt,
        "row_count": len(all_rows),
        "duplicates_dropped": duplicates_dropped,
        "input_files": [str(p) for p in input_paths],
        "out_path": str(dest),
    }


__all__ = [
    "DEFAULT_SOURCE_NAME",
    "EEE_AGGREGATE_FIELDS",
    "EEE_INSTANCE_FIELDS",
    "EEE_SCHEMA_VERSION",
    "ParquetDependencyError",
    "export_eee_records",
    "report_to_eee_aggregate_rows",
    "report_to_eee_instance_rows",
]
