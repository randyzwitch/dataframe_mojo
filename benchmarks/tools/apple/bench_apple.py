#!/usr/bin/env python3
"""Apple silicon benchmark driver: CPU against forced Metal on the suites.

    bench_apple.py coverage ...       exact CPU/Metal answer receipt
    bench_apple.py timing ...         CPU/forced-Metal timing samples
    bench_apple.py numeric-audit ...  float-tolerance audit of exported answers

`coverage` checks unchanged external-suite inputs and expressions with Metal
forced. It is a correctness/coverage driver, not a performance report.
Generated sources make every materialization explicit and are retained with
their hashes. H2O's eager expressions are wrapped as equivalent lazy queries
only in the generated Metal worker; the original CPU worker remains eager. No
unsupported query retries on CPU. Every selected case has one isolated
process and outcome.

`timing` collects CPU/forced-Metal complete-query samples; no HTML or coverage
timings. Preparation/building and measurement are separate invocations. Run
only after feature work on a quiet Mac. Strict CPU/GPU coverage and the
external DuckDB complete-result checks are separate evidence; neither changes
the other's outcome.

`numeric-audit` compares retained CPU/Metal answer multisets under the pinned
numeric policy. It checks CPU/Metal agreement for registered wrong-answer
cases. It does not certify independent query correctness or row ordering.

apple_html.py renders the receipts; report_apple.sh runs the steps in order.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import tokenize
from typing import Any

APPLE = Path(__file__).resolve().parent
TOOLS = APPLE.parent
ROOT = TOOLS.parents[1]
METAL = ROOT / "benchmarks/metal"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(APPLE))
import bench_policy
import bench_suites as suites
from metal_materialization_adapter import lift_scalar_selects
from numeric_compare import (
    _physical_dtype_matches,
    compare_rows,
    validate_policy,
)

ENGINES = ("cpu", "metal")
CALIBRATED_ENGINES = (*ENGINES, "auto")
FORMAT = "dataframe-apple-query-performance-v1"
ANSWER_POLICY = "suite-complete-selection-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(argv, cwd=ROOT):
    return subprocess.check_output(argv, cwd=cwd, text=True).strip()


# --- observed pipeline execution ---------------------------------------------
#
# Validate observed pipeline evidence independently of placement labels.

PIPELINE_FORMAT = "dataframe-pipeline-observation-v1"
PHASES = (
    "context_wall_ms",
    "input_wall_ms",
    "device_work_wall_ms",
    "finish_wall_ms",
)


def validate_pipeline(record):
    if not isinstance(record, dict) or record.get("format") != PIPELINE_FORMAT:
        raise ValueError("Unknown pipeline observation format")
    for name in (
        "node",
        "pipeline",
        "plan_id",
        "query_id",
        "execution_attempt",
        "executions",
        "gpu_launches",
        "gpu_completed_launches",
        "upload_bytes",
        "download_bytes",
        "device_waits",
    ):
        if type(record.get(name)) is not int or record[name] < 0:
            raise ValueError(f"Invalid pipeline counter: {name}")
    # Earlier v1 observations predate the reservation counter.
    peak = record.get("peak_reserved_bytes", 0)
    if type(peak) is not int or peak < 0:
        raise ValueError("Invalid peak reservation")
    if record["node"] != record["pipeline"] or record["executions"] == 0:
        raise ValueError("Pipeline record must describe an executed terminal")
    if record["plan_id"] > record["node"]:
        raise ValueError("Pipeline node precedes its plan's ID range")
    if type(record.get("result_used")) is not bool:
        raise ValueError("Missing pipeline result disposition")
    for name in (
        "operator",
        "result_device",
        "device_status",
        "fallback_reason",
    ):
        if not isinstance(record.get(name), str):
            raise ValueError(f"Missing pipeline field: {name}")
    launches, completed = (
        record["gpu_launches"],
        record["gpu_completed_launches"],
    )
    if completed > launches:
        raise ValueError("More completed kernels than submitted kernels")
    status = record["device_status"]
    if status not in {
        "cpu",
        "cpu_fallback",
        "no_device_work",
        "completed",
        "failed",
        "unverified",
    }:
        raise ValueError("Unknown device execution status")
    if status == "completed" and not (launches > 0 and launches == completed):
        raise ValueError("Device completion lacks completed kernel evidence")
    if record["result_device"] == "metal" and status != "completed":
        raise ValueError("Metal result lacks verified device completion")
    if status == "completed" and record["result_device"] != "metal":
        raise ValueError("Completed Metal work lacks its device result")
    if status == "cpu" and record["result_device"] != "cpu":
        raise ValueError("CPU status contradicts result device")
    if status == "failed" and record["result_used"]:
        raise ValueError("Failed pipeline cannot supply a used result")
    if status in {"cpu", "no_device_work"} and launches != 0:
        raise ValueError("No-device status contradicts submitted kernels")
    if status == "no_device_work" and record["result_device"] != "host":
        raise ValueError("No-device result must be identified as host work")
    if status == "cpu_fallback" and (
        record["result_device"] != "cpu" or not record["fallback_reason"]
    ):
        raise ValueError("CPU fallback lacks its outcome or reason")
    timing = record.get("phase_timing_kind")
    if timing not in {"host_wall", "unavailable"}:
        raise ValueError(
            "Pipeline phases must be host wall times or unavailable"
        )
    for name in PHASES:
        value = record.get(name)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Invalid pipeline phase: {name}")
        if (timing == "host_wall" and value < 0) or (
            timing == "unavailable" and value != -1
        ):
            raise ValueError("Pipeline phase availability is inconsistent")
    wait = record.get("synchronize_wall_ms")
    if type(wait) not in (int, float) or not math.isfinite(wait) or wait < 0:
        raise ValueError("Invalid host synchronization time")
    return record


def summarize_execution(calls, collections):
    verified = len(calls) >= collections and collections > 0
    counts = dict(
        gpu_completed_calls=0,
        gpu_result_calls=0,
        cpu_fallback_calls=0,
        cpu_compute_calls=0,
        no_device_work_calls=0,
        pipeline_count=0,
    )
    for call in calls:
        records = [validate_pipeline(r) for r in call["pipelines"]]
        ids = {
            (r["query_id"], r["execution_attempt"], r["pipeline"])
            for r in records
        }
        if len(ids) != len(records):
            raise ValueError(
                "Duplicate pipeline observations in one collection"
            )
        if len({r["query_id"] for r in records}) > 1:
            raise ValueError("One collection has multiple query identities")
        verified &= (
            bool(records)
            and call["status"]
            in {"gpu_observed", "cpu_only", "no_device_work", "cpu"}
            and all(r["device_status"] != "unverified" for r in records)
        )
        used = [r for r in records if r["result_used"]]
        verified &= bool(used)
        gpu = any(
            r["result_device"] == "metal" and r["gpu_completed_launches"] > 0
            for r in used
        )
        if records and call["status"] == "gpu_observed" and not gpu:
            raise ValueError(
                "GPU collection summary lacks a used device result"
            )
        if (
            records
            and call["status"] in {"cpu_only", "no_device_work", "cpu"}
            and gpu
        ):
            raise ValueError(
                "CPU/host collection summary contradicts a used device result"
            )
        counts["gpu_completed_calls"] += any(
            r["gpu_completed_launches"] > 0 for r in records
        )
        counts["gpu_result_calls"] += gpu
        counts["cpu_fallback_calls"] += any(
            r["device_status"] == "cpu_fallback" for r in used
        )
        counts["cpu_compute_calls"] += any(
            r["result_device"] == "cpu" and r["operator"] != "SCAN frame"
            for r in used
        )
        counts["no_device_work_calls"] += any(
            r["device_status"] == "no_device_work" for r in used
        )
        counts["pipeline_count"] += len(records)
    return dict(
        format="dataframe-runtime-execution-v1",
        status="complete" if verified else "incomplete",
        observed_calls=len(calls),
        whole_query_gpu_certificate=False,
        calls=calls,
        **counts,
    )


def verified_summary(evidence, collections):
    """Recompute admission counters from the retained pipeline records."""
    if (
        not isinstance(evidence, dict)
        or type(collections) is not int
        or collections <= 0
    ):
        return False
    try:
        actual = summarize_execution(evidence["calls"], collections)
    except (KeyError, TypeError, ValueError):
        return False
    return actual["status"] == "complete" and actual == evidence


# --- answer exports ----------------------------------------------------------
#
# Verify optional answer exports without changing query correctness status.

EXPORT_ENGINES = {"cpu", "metal", "cpu_repeat"}

def parse_export(payload):
    record = json.loads(payload)
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("engine"), str)
        or record.get("engine") not in EXPORT_ENGINES
        or type(record.get("repetition")) is not int
        or record["repetition"] < 0
        or not isinstance(record.get("status"), str)
        or record.get("status") not in {"written", "unavailable"}
        or any(
            not isinstance(record.get(k), str) for k in ("path", "schema_path")
        )
        or (
            record["status"] == "unavailable"
            and not isinstance(record.get("error"), str)
        )
    ):
        raise ValueError("Malformed answer export protocol")
    return record


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_exports(records, prefix, repetitions):
    """Read only driver-owned paths, pin complete files, retain missing evidence."""
    prefix = Path(prefix)
    expected = (
        [("cpu", 0)]
        + [("metal", i) for i in range(repetitions)]
        + [("cpu_repeat", 0)]
    )
    selected = {}
    for record in records:
        key = record["engine"], record["repetition"]
        if key not in expected or key in selected:
            raise ValueError("Duplicate or unexpected answer export")
        stem = str(prefix) + "-" + key[0] + "-" + str(key[1])
        paths = {
            "path": Path(stem + ".parquet"),
            "schema_path": Path(stem + ".schema.json"),
        }
        if any(
            Path(record[k]) != p
            or p.resolve().parent != prefix.parent.resolve()
            for k, p in paths.items()
        ):
            raise ValueError("Answer export path is not owned by this case")
        result = dict(record)
        if result["status"] == "written":
            try:
                schema = json.loads(paths["schema_path"].read_text())
                columns = schema.get("columns")
                if (
                    schema.get("format") != "dataframe-answer-schema-v1"
                    or schema.get("engine") != key[0]
                    or schema.get("repetition") != key[1]
                    or type(schema.get("rows")) is not int
                    or schema["rows"] < 0
                    or not isinstance(columns, list)
                    or any(
                        not isinstance(c, dict)
                        or c.get("index") != i
                        or not isinstance(c.get("name"), str)
                        or not isinstance(c.get("dtype"), dict)
                        or any(
                            not isinstance(c["dtype"].get(k), str)
                            for k in ("name", "encoded")
                        )
                        for i, c in enumerate(columns)
                    )
                    or len({c["name"] for c in columns}) != len(columns)
                ):
                    raise ValueError("Invalid original answer schema receipt")
                result.update(
                    sha256=file_sha256(paths["path"]),
                    schema_sha256=file_sha256(paths["schema_path"]),
                    original_schema=schema,
                )
            except (OSError, ValueError, TypeError, AttributeError) as error:
                result.update(status="unavailable", error=str(error))
        selected[key] = result
    return [
        selected.get(
            key,
            dict(
                engine=key[0],
                repetition=key[1],
                status="not_observed",
                reason="Query phase was not observed; CPU repeat is only executed after a mismatch.",
            ),
        )
        for key in expected
    ]


# --- coverage receipts and case metadata -------------------------------------

COVERAGE_STATUSES = {
    "ok",
    "wrong_answer",
    "unsupported",
    "execution_failed",
    "reference_unsupported",
    "reference_failed",
    "process_failed",
    "timeout",
    "protocol_failed",
}


def key(case):
    return case["suite"], case["variant"], case["query"]


def load_receipts(paths):
    """Reject mixed engine/workload measurements and duplicate case receipts."""
    cases = {}
    identity = None
    source_hashes = {}
    fields = (
        "engine_revision",
        "implementation",
        "mojo",
        "threads",
        "scale",
        "repetitions",
        "driver_sha256",
        "case_metadata_sha256",
        "comparison",
    )
    for path in paths:
        data = json.loads(path.read_text())
        if data.get("format") != "dataframe-metal-suite-coverage-v1":
            raise ValueError(f"Unknown receipt format: {path}")
        provenance = data["provenance"]
        if (
            provenance.get("engine_status")
            or provenance.get("implementation") != "mojo"
        ):
            raise ValueError(f"Dirty or non-Mojo measurement: {path}")
        observed = {f: provenance.get(f) for f in fields}
        if not observed["engine_revision"]:
            raise ValueError(f"Missing engine revision: {path}")
        if identity is not None and observed != identity:
            raise ValueError(f"Mixed measurement identity: {path}")
        identity = observed
        for source, value in provenance.get(
            "original_source_sha256", {}
        ).items():
            if source in source_hashes and source_hashes[source] != value:
                raise ValueError(f"Mixed workload source: {source}")
            source_hashes[source] = value
        for case in data["cases"]:
            case_key = key(case)
            if case_key in cases:
                raise ValueError(f"Duplicate case: {case_key}")
            if case["status"] not in COVERAGE_STATUSES:
                raise ValueError(f"Unknown status: {case['status']}")
            if case["status"] == "ok" and (
                not isinstance(case.get("ordered_equal"), bool)
                or not isinstance(case.get("collections"), int)
                or case["collections"] < 1
            ):
                raise ValueError(
                    f"Successful case lacks comparison/repetition evidence: {case_key}"
                )
            cases[case_key] = case
    if identity is None:
        raise ValueError("At least one receipt is required")
    return cases


def execution_audit(case, source_hashes, metadata, derived_hashes=None):
    entry = case.get("execution_audit")
    if entry is None:
        entry = metadata.get("cases", {}).get(
            case["suite"] + "/" + case["variant"] + "/" + case["query"]
        )
    if entry is None:
        entry = metadata.get("cases", {}).get(
            case["suite"] + "/" + case["query"]
        )
    if not entry:
        return {
            "execution_boundary": "gpu_collects",
            "audit_reason": "Adapter forces every collect; other eager operations are not certified.",
        }
    validate_metadata(
        {
            "format": "dataframe-metal-case-metadata-v1",
            "cases": {"selected": entry},
        }
    )
    result = dict(entry)
    reason = ""
    if source_hashes.get(entry["source_path"]) != entry["source_sha256"]:
        reason = "Execution audit canonical source hash does not match receipt."
    if entry.get("metal_derived_source_sha256"):
        measured = derived_hashes or {}
        worker = "metal_" + Path(entry["source_path"]).stem + ".mojo"
        if measured.get(worker) != entry["metal_derived_source_sha256"]:
            reason = "Execution audit derived worker hash is missing or does not match receipt."
    if reason:
        result.update(
            execution_boundary="unknown",
            alignment_keys=[],
            order_keys=[],
            audit_reason=reason,
        )
    return result


def validate_metadata(metadata):
    if metadata.get("format") != "dataframe-metal-case-metadata-v1":
        raise ValueError("Unknown case metadata format")
    for case, entry in metadata.get("cases", {}).items():
        if entry.get("execution_boundary") not in {
            "gpu_collects",
            "hybrid",
            "unknown",
        }:
            raise ValueError(f"Invalid execution boundary: {case}")
        if entry.get("workload_kind") not in {"canonical", "supplemental"}:
            raise ValueError(f"Invalid workload kind: {case}")
        if not all(
            entry.get(field)
            for field in ("audit_reason", "source_path", "source_sha256")
        ):
            raise ValueError(f"Missing execution audit evidence: {case}")


# --- coverage: exact CPU/Metal answer receipt --------------------------------

def derive(source, name, engine, *, audit_runtime=False):
    """Only change materialization boundaries, preserving query expressions."""
    if engine not in {"cpu", "metal", "auto"}:
        raise ValueError(engine)
    if name not in {"h2o", "pdsh", "tpcds", "clickbench"}:
        raise ValueError(name)
    if re.search(r"\.collect\((?!\))", source):
        raise ValueError(
            "Suite has a collect with arguments; review derivation"
        )
    if engine == "cpu":
        return source.replace(".collect()", '.collect(engine="cpu")')
    source, _ = lift_scalar_selects(source)
    # Placement needs the registered provider's device inventory and costs.
    # Explicit MetalRuntime is for forced dispatch and inherits an empty
    # devices() list from AcceleratorBackend.
    collect = ('.collect(engine="auto")' if engine == "auto"
               else ".collect(accelerator=MetalRuntime())")
    source = source.replace(".collect()", collect)
    if name == "h2o":
        if source.count('ref x = t["x"]') != 2:
            raise ValueError("H2O scan definitions changed; review derivation")
        source = source.replace('ref x = t["x"]', 'var x = t["x"].lazy()')
        source = re.sub(r't\["(small|medium|big)"\]', r't["\1"].lazy()', source)
        # Wrap each query's returned expression as one explicit Metal collect.
        # Token boundaries respect multiline parentheses, comments and strings.
        lines = source.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))

        def offset(position):
            return offsets[position[0] - 1] + position[1]

        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        replacements = []
        for index, token in enumerate(tokens):
            if token.type == tokenize.NAME and token.string == "return":
                if token.start[1] != 8:
                    raise ValueError("Unexpected H2O return; review derivation")
                end = next(
                    t for t in tokens[index + 1 :] if t.type == tokenize.NEWLINE
                )
                start, stop = offset(token.end), offset(end.start)
                expression = source[start:stop].strip()
                replacements.append(
                    (
                        start,
                        stop,
                        " ("
                        + expression
                        + ")" + collect,
                    )
                )
        if len(replacements) != 15:
            raise ValueError("H2O query count changed; review derivation")
        for start, stop, value in reversed(replacements):
            source = source[:start] + value + source[stop:]
    if engine == "auto":
        return source
    # Mojo only accepts the module docstring before imports. Keep it first.
    source, imports = re.subn(
        r"(?m)^from ",
        (
            "from metal_coverage_audit import CoverageAuditRuntime as MetalRuntime\nfrom "
            if audit_runtime
            else "from dataframe_metal.metal import MetalRuntime\nfrom "
        ),
        source,
        count=1,
    )
    if imports != 1:
        raise ValueError("Suite has no import boundary; review derivation")
    return source


def stage_sources(destination, *, audit_runtime=True):
    destination.mkdir(parents=True, exist_ok=True)
    copied = {}
    materialization_proofs = {}
    for name in ("h2o", "pdsh", "tpcds", "clickbench"):
        original = ROOT / "benchmarks/suites" / (name + ".mojo")
        copied[str(original.relative_to(ROOT))] = sha(original)
        _, proof = lift_scalar_selects(original.read_text())
        proof["canonical_source_sha256"] = sha(original)
        proof["metal_derived_source_sha256"] = hashlib.sha256(
            derive(
                original.read_text(), name, "metal", audit_runtime=audit_runtime
            ).encode()
        ).hexdigest()
        materialization_proofs[str(original.relative_to(ROOT))] = proof
        for engine in ("cpu", "metal"):
            (destination / f"{engine}_{name}.mojo").write_text(
                derive(
                    original.read_text(),
                    name,
                    engine,
                    audit_runtime=audit_runtime and engine == "metal",
                )
            )
        if name == "h2o":
            wrapper = """from std.sys import argv
from metal_suite_common import run
from cpu_h2o import groupby as cpu_groupby, join as cpu_join
from metal_h2o import groupby as metal_groupby, join as metal_join
def main() raises:
    if String(argv()[1]) == "h2o_groupby":
        run[cpu_groupby, metal_groupby]()
    else:
        run[cpu_join, metal_join]()
"""
        else:
            wrapper = f'''from metal_suite_common import run
from cpu_{name} import query as cpu_query
from metal_{name} import query as metal_query
def main() raises:
    run[cpu_query, metal_query]()
'''
        (destination / f"suite_{name}.mojo").write_text(wrapper)
    copied_sources = {
        "suite_common.mojo": ROOT / "benchmarks/suites/suite_common.mojo",
        "answer_exports.mojo": ROOT / "benchmarks/suites/answer_exports.mojo",
        "metal_suite_common.mojo": METAL / "metal_suite_common.mojo",
        "metal_suite_answer_exports.mojo": METAL
        / "metal_suite_answer_exports.mojo",
        "metal_suite_diagnostics.mojo": METAL
        / "metal_suite_diagnostics.mojo",
    }
    if audit_runtime:
        copied_sources["metal_coverage_audit.mojo"] = (
            METAL / "metal_coverage_audit.mojo"
        )
    for name, original in copied_sources.items():
        shutil.copyfile(original, destination / name)
        copied[str(original.relative_to(ROOT))] = sha(original)
    return {
        "original_source_sha256": copied,
        "scalar_materialization_proofs": materialization_proofs,
        "scalar_materialization_adapter_sha256": sha(
            Path(__file__).with_name("metal_materialization_adapter.py")
        ),
        "derived_source_sha256": {
            p.name: sha(p) for p in destination.glob("*.mojo")
        },
        "derivation": "Only materialization boundaries changed; token-reviewed scalar SELECT/item after collected DataFrames gains lazy/forced-collect boundaries, with exact expression hashes. H2O eager expressions adapted to lazy scans in the Metal worker. CPU expressions and all input dtypes retained. Every collect in Metal query modules explicitly names the forced runtime; no automatic placement or CPU retry. Coverage-only builds wrap MetalRuntime to record its returned fault_adjudication marker; timing-worker builds use MetalRuntime directly.",
    }


def parse_coverage(output, query):
    rows = [
        line.split("\t", 3)
        for line in output.splitlines()
        if line.startswith("coverage\t")
    ]
    if len(rows) != 1 or len(rows[0]) != 4 or rows[0][1] != query:
        raise ValueError("Missing or ambiguous per-query coverage outcome")
    status = rows[0][2]
    if status not in {
        "ok",
        "unsupported",
        "execution_failed",
        "wrong_answer",
        "reference_unsupported",
        "reference_failed",
    }:
        raise ValueError("Unknown coverage outcome")
    result = {"status": status, "reason": rows[0][3]}
    diagnostics = {}
    exports = []
    runtime_events = []
    runtime_calls = []
    pending_pipelines = []
    for line in output.splitlines():
        fields = line.split("\t")
        if fields[0] == "runtime_pipeline":
            if len(fields) != 2:
                raise ValueError("Malformed pipeline execution audit")
            pending_pipelines.append(
                validate_pipeline(json.loads(fields[1]))
            )
        elif fields[0] == "runtime_audit":
            if len(fields) != 2 or fields[1] not in {
                "cpu",
                "no_marker",
                "unknown",
                "failed",
                "gpu_observed",
                "cpu_only",
                "no_device_work",
            }:
                raise ValueError("Malformed runtime adjudication audit")
            runtime_events.append(fields[1])
            runtime_calls.append(
                dict(status=fields[1], pipelines=pending_pipelines)
            )
            pending_pipelines = []
        elif fields[0] == "answer_export":
            if len(fields) != 2:
                raise ValueError("Malformed answer export line")
            exports.append(parse_export(fields[1]))
        elif len(fields) == 2 and fields[0] in {
            "output_rows",
            "collections",
            "collection_ns",
            "expected_rows",
            "actual_rows",
        }:
            result[fields[0]] = int(fields[1])
        elif len(fields) == 2 and fields[0] == "ordered_equal":
            if fields[1] not in {"True", "False"}:
                raise ValueError("Invalid ordered equality")
            result["ordered_equal"] = fields[1] == "True"
        elif len(fields) == 2 and fields[0] == "match":
            if fields[1] not in {"exact", "within_float_tolerance"}:
                raise ValueError("Invalid match kind")
            result["match"] = fields[1]
        elif len(fields) == 2 and fields[0] == "cpu_repeat_equal":
            if fields[1] not in {"True", "False"}:
                raise ValueError("Invalid CPU repeat equality")
            diagnostics["cpu_repeat_ordered_equal"] = fields[1] == "True"
        elif fields[0] == "diagnostic":
            if len(fields) != 3 or fields[1] in diagnostics:
                raise ValueError("Malformed or duplicate diagnostic")
            name, value = fields[1:]
            if not name.startswith(("cpu_metal.", "cpu_repeat.")):
                raise ValueError("Unknown comparison diagnostic")
            if name.endswith(("_equal", "_ties")):
                if value not in {"True", "False"}:
                    raise ValueError("Invalid diagnostic Boolean")
                value = value == "True"
            diagnostics[name] = value
        elif fields[0] == "column_bag":
            if (
                len(fields) != 4
                or fields[1] not in {"cpu_metal", "cpu_repeat"}
                or fields[3] not in {"True", "False"}
            ):
                raise ValueError("Malformed column bag diagnostic")
            values = diagnostics.setdefault(fields[1] + ".column_bags", {})
            if fields[2] in values:
                raise ValueError("Duplicate column bag diagnostic")
            values[fields[2]] = fields[3] == "True"
        elif fields[0] == "column_diagnostic":
            if len(fields) != 11 or fields[1] not in {
                "cpu_metal",
                "cpu_repeat",
            }:
                raise ValueError("Malformed numeric column diagnostic")
            counts = [int(value) for value in fields[4:8]]
            if min(counts) < 0 or sum(counts[1:]) > counts[0]:
                raise ValueError("Invalid column mismatch counts")
            metrics = dict(
                zip(
                    (
                        "mismatches",
                        "null_mismatches",
                        "finite_float_mismatches",
                        "nonfinite_float_mismatches",
                    ),
                    counts,
                )
            )
            metrics["dtype"] = fields[3]
            if counts[2] == 0:
                if fields[8:] != ["unavailable"] * 3:
                    raise ValueError(
                        "Distances require finite floating mismatches"
                    )
                metrics.update(
                    max_ulp=None, max_absolute=None, max_relative=None
                )
            else:
                ulp = int(fields[8])
                if not 0 <= ulp <= (1 << 64) - 1 or any(
                    math.isnan(float(v)) or float(v) < 0 for v in fields[9:]
                ):
                    raise ValueError("Invalid finite floating distance")
                metrics.update(
                    max_ulp=ulp, max_absolute=fields[9], max_relative=fields[10]
                )
            values = diagnostics.setdefault(fields[1] + ".columns", {})
            if fields[2] in values:
                raise ValueError("Duplicate numeric column diagnostic")
            values[fields[2]] = metrics
        elif fields[0] == "diagnostic_error":
            if len(fields) != 3 or fields[1] not in {"cpu_metal", "cpu_repeat"}:
                raise ValueError("Malformed diagnostic error")
            diagnostics.setdefault("errors", []).append(
                {"comparison": fields[1], "reason": fields[2]}
            )
    if pending_pipelines:
        raise ValueError("Pipeline execution records lack a collection outcome")
    if runtime_events:
        runtime = {
            "status": "complete",
            "observed_calls": len(runtime_events),
            "cpu_adjudicated_calls": runtime_events.count("cpu"),
            "no_cpu_adjudication_marker_calls": runtime_events.count("no_marker"),
            "unknown_calls": runtime_events.count("unknown"),
            "failed_calls": runtime_events.count("failed"),
            "events": runtime_events,
            "interpretation": (
                "no_cpu_adjudication_marker means only that the returned report "
                "had no CPU data-fault adjudication marker; it is not a GPU-only certificate."
            ),
        }
        if runtime["unknown_calls"] or runtime["failed_calls"]:
            runtime["status"] = "incomplete"
        result["runtime_adjudication"] = runtime
        result["runtime_execution"] = summarize_execution(
            runtime_calls, result.get("collections", 0)
        )
    elif status == "ok":
        raise ValueError("Successful outcome lacks per-collection runtime audit")
    if status == "ok" and (
        result.get("collections", 0) < 1
        or "ordered_equal" not in result
        or "match" not in result
    ):
        raise ValueError(
            "Successful outcome lacks correctness/repetition evidence"
        )
    if status == "ok" and (
        result["runtime_adjudication"]["status"] != "complete"
        or result["runtime_adjudication"]["observed_calls"]
        < result.get("collections", 0)
    ):
        raise ValueError(
            "Successful outcome lacks complete per-collection runtime audit"
        )
    if diagnostics:
        result["diagnostics"] = diagnostics
    if exports:
        result["answer_exports"] = exports
    return result


def case_audit(
    metadata, suite, variant, query, source_hashes, derived_source_hashes=None
):
    entry = metadata.get("cases", {}).get(suite + "/" + variant + "/" + query)
    if entry is None:
        entry = metadata.get("cases", {}).get(suite + "/" + query)
    if entry is None:
        module = suites.SUITES[suite]["runner"]
        path = "benchmarks/suites/" + module + ".mojo"
        return {
            "workload_kind": "canonical",
            "execution_boundary": "gpu_collects",
            "source_path": path,
            "source_sha256": source_hashes[path],
            "audit_reason": "Every collect is forced; no separate eager-operation certificate.",
        }
    validate_metadata(
        {
            "format": "dataframe-metal-case-metadata-v1",
            "cases": {"selected": entry},
        }
    )
    result = dict(entry)
    module = suites.SUITES[suite]["runner"]
    derived_path = "metal_" + module + ".mojo"
    canonical_matches = (
        source_hashes.get(entry["source_path"]) == entry["source_sha256"]
    )
    derived_pin = entry.get("metal_derived_source_sha256")
    if derived_pin is not None and (
        not isinstance(derived_pin, str) or not derived_pin
    ):
        raise ValueError("Invalid derived worker source pin")
    derived_matches = derived_pin is None or (
        derived_source_hashes is not None
        and derived_source_hashes.get(derived_path) == derived_pin
    )
    if not canonical_matches or not derived_matches:
        result.update(
            execution_boundary="unknown",
            alignment_keys=[],
            order_keys=[],
            whole_query_gpu_certificate=False,
            audit_reason="Case audit canonical or derived worker source hash does not match current workload.",
        )
    for field in ("alignment_keys", "order_keys"):
        keys = result.get(field, [])
        if (
            not isinstance(keys, list)
            or any(
                not isinstance(k, str) or not k or "\t" in k or "\n" in k
                for k in keys
            )
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Invalid declared diagnostic keys")
    return result


def driver_provenance():
    return {
        "driver_sha256": sha(__file__),
        # The verifiers are part of this file; the fields keep the receipt
        # format the timing step and the report check.
        "execution_audit_verifier_sha256": sha(__file__),
        "answer_export_verifier_sha256": sha(__file__),
    }


def worker_compiler(engine_tree, shared_engine):
    if not shared_engine:
        return ["mojo", "build", "-O3"], {"mode": "source"}
    builder = engine_tree / "scripts/native_build.py"
    if not builder.is_file():
        raise ValueError(f"Shared-engine builder is missing from {engine_tree}")
    return [sys.executable, str(builder), "build"], {
        "mode": "shared_engine",
        "driver_sha256": sha(builder),
    }


def coverage_main(argv):
    parser = argparse.ArgumentParser(prog="bench_apple.py coverage")
    parser.add_argument("--suites", default="h2o_groupby,h2o_join,pdsh")
    parser.add_argument("--all-suites", action="store_true")
    parser.add_argument("--scale", choices=list(suites.SCALES), default="smoke")
    parser.add_argument("--queries", default="")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "build/metal-suites/results.json"
    )
    parser.add_argument("--prepare-only", action="store_true")
    build = parser.add_mutually_exclusive_group()
    build.add_argument("--skip-build", action="store_true")
    build.add_argument(
        "--shared-engine",
        action="store_true",
        help="Build workers against the cached native engine",
    )
    parser.add_argument(
        "--export-answers",
        action="store_true",
        help="Export complete typed CPU/Metal answers outside collection timing; CPU repeat when the existing mismatch diagnostic runs.",
    )
    parser.add_argument(
        "--case-metadata",
        type=Path,
        default=APPLE / "metal_case_metadata.json",
    )
    args = parser.parse_args(argv)
    selected = list(suites.SUITES) if args.all_suites else args.suites.split(
        ","
    )
    if (
        not set(selected) <= set(suites.SUITES)
        or min(args.reps, args.threads, args.timeout) < 1
    ):
        parser.error("Unknown suite or nonpositive execution setting")
    wanted = set(args.queries.split(",")) if args.queries else None
    out = args.output.resolve().parent
    sources = out / "sources"
    provenance = stage_sources(sources)
    metadata = json.loads(args.case_metadata.read_text())
    validate_metadata(metadata)
    provenance["case_metadata_sha256"] = sha(args.case_metadata)
    if args.prepare_only:
        print(json.dumps(provenance, indent=2))
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Execution requires an Apple Silicon Mac")
    if args.skip_build:
        worker_build = {"mode": "prebuilt"}
    else:
        try:
            compiler, worker_build = worker_compiler(ROOT, args.shared_engine)
        except ValueError as error:
            parser.error(str(error))
    binaries = {}
    for name in sorted({suites.SUITES[s]["runner"] for s in selected}):
        binary = out / ("suite_" + name)
        if not args.skip_build:
            subprocess.run(
                [
                    *compiler,
                    "-I",
                    str(ROOT),
                    "-I",
                    str(sources),
                    str(sources / ("suite_" + name + ".mojo")),
                    "-o",
                    str(binary),
                ],
                cwd=ROOT,
                check=True,
            )
        binaries[name] = binary
    data = {
        "format": "dataframe-metal-suite-coverage-v1",
        "provenance": {
            **provenance,
            "recorded_at_utc": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
            "engine_revision": command(["git", "rev-parse", "HEAD"]),
            "engine_status": command(
                ["git", "status", "--porcelain", "--", "dataframe", "dataframe_metal", "dataframe_provider", "providers"]
            ),
            "mojo": command(["mojo", "--version"]),
            "platform": platform.platform(),
            **driver_provenance(),
            "answer_exports_requested": args.export_answers,
            "implementation": "mojo",
            "worker_build": worker_build,
            "binaries_sha256": {
                name: sha(path) for name, path in binaries.items()
            },
            "threads": args.threads,
            "scale": args.scale,
            "repetitions": args.reps,
            "evaluation": bench_policy.record(ROOT, selected, suites.SUITES),
            "comparison": "Full schema and row multiset against original CPU query, retaining duplicate rows. Original-order equality recorded separately. Every cell is bit-equal except floating cells, which may differ by |a-b| <= 1e-6 * max(1, |a|, |b|), the answer-check rule of bench_suites._close, when rows pair uniquely on non-floating columns or declared keys, because parallel float reductions add in a scheduler-chosen order on the CPU too; each case records match=exact or match=within_float_tolerance. No dtype conversion or query rewriting for support. The requested Metal backend may use CPU data-fault adjudication according to its engine policy; collect-boundary audits do not certify GPU-only execution. Collection durations are diagnostic, not performance evidence.",
        },
        "cases": [],
    }
    (out / "logs").mkdir(exist_ok=True)
    for suite in selected:
        queries = [
            q
            for q in suites.SUITES[suite]["queries"]
            if wanted is None or q in wanted
        ]
        for variant in suites.VARIANTS[suite]:
            paths = suites.tables(suite, variant, args.scale)
            inputs = {
                name: {"path": str(path), "sha256": sha(path)}
                for name, path in paths.items()
            }
            for query in queries:
                label = f"{suite}-{variant}-{query}"
                case = {
                    "suite": suite,
                    "variant": variant,
                    "query": query,
                    "inputs": inputs,
                    "log": f"logs/{label}.txt",
                }
                audit = case_audit(
                    metadata,
                    suite,
                    variant,
                    query,
                    provenance["original_source_sha256"],
                    provenance["derived_source_sha256"],
                )
                case["execution_audit"] = audit
                env = os.environ.copy()
                env.update(DATAFRAME_THREADS=str(args.threads))
                env.pop("DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX", None)
                export_prefix = None
                if args.export_answers:
                    (out / "answers").mkdir(exist_ok=True)
                    export_prefix = (
                        Path(
                            tempfile.mkdtemp(
                                prefix=label + "-", dir=out / "answers"
                            )
                        )
                        / "answer"
                    )
                    env["DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX"] = str(
                        export_prefix
                    )
                env["DATAFRAME_BENCH_ALIGNMENT_KEYS"] = "\t".join(
                    audit.get("alignment_keys", [])
                )
                env["DATAFRAME_BENCH_ORDER_KEYS"] = "\t".join(
                    audit.get("order_keys", [])
                )
                call = [
                    str(binaries[suites.SUITES[suite]["runner"]]),
                    suite,
                    query,
                    str(args.reps),
                ] + [f"{name}={path}" for name, path in paths.items()]
                try:
                    process = subprocess.run(
                        call,
                        cwd=ROOT,
                        env=env,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        timeout=args.timeout,
                    )
                    (out / case["log"]).write_text(process.stdout)
                    if process.returncode:
                        case.update(
                            status="process_failed",
                            reason=process.stdout,
                            exit_code=process.returncode,
                        )
                    else:
                        case.update(parse_coverage(process.stdout, query))
                except subprocess.TimeoutExpired as error:
                    raw = error.stdout or b""
                    (out / case["log"]).write_text(
                        raw.decode(errors="replace") if isinstance(
                            raw, bytes
                        ) else raw
                    )
                    case.update(
                        status="timeout",
                        reason=f"Exceeded {args.timeout} seconds",
                    )
                except ValueError as error:
                    case.update(status="protocol_failed", reason=str(error))
                if export_prefix is not None:
                    try:
                        case["answer_exports"] = collect_exports(
                            case.get("answer_exports", []),
                            export_prefix,
                            args.reps,
                        )
                    except ValueError as error:
                        case["answer_exports"] = {
                            "status": "unavailable",
                            "error": str(error),
                        }
                data["cases"].append(case)
                args.output.write_text(json.dumps(data, indent=2) + "\n")
                print(label, case["status"], case.get("reason", ""), flush=True)
    # Unsupported coverage is expected; wrong answers and execution failures
    # still make the validation command fail while retaining the complete grid.
    sys.exit(
        any(
            c["status"] not in {"ok", "unsupported", "reference_unsupported"}
            for c in data["cases"]
        )
    )


# --- timing: CPU/forced-Metal samples ----------------------------------------

def engine_identity(tree):
    paths = command(["git", "ls-files", "dataframe", "dataframe_metal", "dataframe_provider", "providers"], tree).splitlines()
    return {
        "revision": command(["git", "rev-parse", "HEAD"], tree),
        "status": command(["git", "status", "--porcelain", "--", "dataframe", "dataframe_metal", "dataframe_provider", "providers"], tree),
        "package_sha256": {path: sha(tree / path) for path in paths},
    }


def stage(destination, engines=ENGINES):
    receipt = stage_sources(destination, audit_runtime=False)
    helper = METAL / "metal_suite_timing.mojo"
    (destination / helper.name).write_bytes(helper.read_bytes())
    for name in ("h2o", "pdsh", "tpcds", "clickbench"):
        auto_path = destination / f"auto_{name}.mojo"
        if "auto" in engines:
            source = (ROOT / "benchmarks/suites" / f"{name}.mojo").read_text()
            auto_path.write_text(derive(source, name, "auto"))
        else:
            auto_path.unlink(missing_ok=True)

        callbacks = ("groupby", "join") if name == "h2o" else ("query",)
        imports = [
            f"from {engine}_{name} import " + ", ".join(
                f"{callback} as {engine}_{callback}" for callback in callbacks
            )
            for engine in engines
        ]
        dispatch = []
        for callback in callbacks:
            indent = "    "
            if name == "h2o":
                dispatch.append(
                    '    if String(argv()[1]) == "h2o_groupby":'
                    if callback == "groupby" else "    else:"
                )
                indent += "    "
            for index, engine in enumerate(engines):
                keyword = "if" if index == 0 else "elif"
                dispatch.append(indent + f'{keyword} String(argv()[3]) == "{engine}":')
                dispatch.append(indent + f"    run[{engine}_{callback}]()")
            dispatch.append(indent + "else:")
            dispatch.append(indent + '    raise Error("Unknown timing engine")')
        (destination / f"performance_{name}.mojo").write_text(
            "from std.sys import argv\nfrom metal_suite_timing import run\n"
            + "\n".join(imports)
            + "\ndef main() raises:\n"
            + "\n".join(dispatch)
            + "\n"
        )
    receipt["original_source_sha256"][str(helper.relative_to(ROOT))] = sha(helper)
    receipt["derived_source_sha256"] = {
        path.name: sha(path) for path in sorted(destination.glob("*.mojo"))
    }
    return receipt


def schedule(cases, rounds, engines=ENGINES):
    """Alternate first engine by round and case, retaining a reproducible order."""
    result = []
    for round_index in range(rounds):
        for index, case in enumerate(cases):
            if len(engines) == 2:
                order = engines if (index + round_index) % 2 == 0 else engines[::-1]
            else:
                start = (index + round_index) % len(engines)
                order = engines[start:] + engines[:start]
            for engine in order:
                result.append(dict(case, engine=engine, round=round_index))
    return result


def parse_timing(
    output,
    repetitions,
    warmups,
    allow_incomplete=False,
    answer_directory=None,
    query=None,
):
    samples = {}
    outcomes = []
    for line in output.splitlines():
        fields = line.split("\t")
        if fields[0] == "complete_answer":
            if (
                len(fields) != 3
                or fields[1] != query
                or answer_directory is None
            ):
                raise ValueError("Malformed complete answer identity")
            receipt = suites.suite_answers.pin_export(
                json.loads(fields[2]), answer_directory, query
            )
            ordinal = receipt["repetition"]
            if ordinal == 0:
                phase, index = "cold", 0
            elif ordinal <= warmups:
                phase, index = "warmup", ordinal - 1
            elif ordinal < 1 + warmups + repetitions:
                phase, index = "warm", ordinal - warmups - 1
            else:
                raise ValueError("Unexpected complete answer repetition")
            sample = samples.setdefault(
                (phase, index), dict(phase=phase, index=index)
            )
            if "complete_answer" in sample:
                raise ValueError("Duplicate complete answer")
            sample["complete_answer"] = receipt
        elif fields[0] == "outcome":
            if len(fields) != 3 or fields[1] not in {
                "ok",
                "unsupported",
                "execution_failed",
                "input_failed",
                "answer_failed",
            }:
                raise ValueError("Malformed performance outcome")
            outcomes.append(dict(status=fields[1], reason=fields[2]))
        elif fields[0] in {"sample", "answer"}:
            if len(fields) != (4 if fields[0] == "sample" else 6):
                raise ValueError("Malformed performance sample")
            phase, index = fields[1], int(fields[2])
            limits = {"cold": 1, "warmup": warmups, "warm": repetitions}
            if phase not in limits or not 0 <= index < limits[phase]:
                raise ValueError("Unexpected sample phase or index")
            sample = samples.setdefault(
                (phase, index), dict(phase=phase, index=index)
            )
            name = "ns" if fields[0] == "sample" else "summary"
            if name in sample:
                raise ValueError("Duplicate performance sample")
            if name == "ns":
                value = int(fields[3])
                if value < 0:
                    raise ValueError("Negative query duration")
                sample[name] = value
            else:
                values = [float(v) for v in fields[4].split(",")] if fields[
                    4
                ] else []
                names = fields[5].split(",") if fields[5] else []
                height = int(fields[3])
                if height < 0 or len(values) != len(names):
                    raise ValueError("Malformed answer summary")
                # Numeric strings preserve NaN/Inf without nonstandard JSON numbers.
                sample[name] = dict(
                    height=height,
                    values=fields[4].split(",") if fields[4] else [],
                    names=names,
                )
    if not outcomes and allow_incomplete:
        return dict(
            status="uncompleted_protocol", samples=list(samples.values())
        )
    if len(outcomes) != 1:
        raise ValueError("Missing or ambiguous performance outcome")
    outcome = outcomes[0]
    if outcome["status"] == "ok" and (
        len(samples) != 1 + warmups + repetitions
        or any("ns" not in s or "summary" not in s for s in samples.values())
    ):
        raise ValueError("Successful worker has incomplete samples")
    return dict(outcome, samples=list(samples.values()))


def strict_basis(case, receipts, engine, source_hashes, mojo, threads, metadata):
    """Require a matching exact receipt; never derive correctness from timings."""
    case_key = key(case)
    for receipt in receipts:
        provenance = receipt.get("provenance", {})
        if (
            provenance.get("engine_revision") != engine["revision"]
            or provenance.get("engine_status")
            or engine["status"]
            or provenance.get("mojo") != mojo
            or provenance.get("threads") != threads
        ):
            continue
        originals = provenance.get("original_source_sha256", {})
        workload = {
            p: h for p, h in source_hashes.items() if p.startswith("benchmarks/suites/")
        }
        if any(originals.get(p) != h for p, h in workload.items()):
            continue
        matches = [c for c in receipt.get("cases", []) if key(c) == case_key]
        if len(matches) != 1:
            continue
        measured = matches[0]
        inputs = lambda c: {n: v["sha256"] for n, v in c.get("inputs", {}).items()}
        if inputs(measured) != inputs(case):
            continue
        audit = execution_audit(
            measured, originals, metadata, provenance.get("derived_source_sha256", {})
        )
        runtime = measured.get("runtime_adjudication", {})
        execution = measured.get("runtime_execution", {})
        runtime_verified = (
            runtime.get("status") == "complete"
            and runtime.get("observed_calls", 0) >= measured.get("collections", 0)
            and runtime.get("unknown_calls", 0) == 0
            and runtime.get("failed_calls", 0) == 0
            and verified_summary(
                execution, measured.get("collections", 0)
            )
        )
        wrapper_path = "benchmarks/metal/metal_coverage_audit.mojo"
        wrapper_pin_matches = (
            originals.get(wrapper_path) == sha(ROOT / wrapper_path)
            and provenance.get("driver_sha256") == sha(__file__)
            and provenance.get("execution_audit_verifier_sha256") == sha(__file__)
        )
        return dict(
            receipt_sha256=receipt.get("receipt_sha256"),
            status=measured["status"],
            execution_boundary=audit["execution_boundary"],
            execution_audit=audit,
            runtime_adjudication=runtime,
            runtime_execution=execution,
            runtime_audit_verified=(
                runtime_verified
                and wrapper_pin_matches
                and audit.get("execution_boundary") != "unknown"
            ),
            whole_query_gpu_certificate=audit.get("whole_query_gpu_certificate", False),
            verified=measured["status"] == "ok"
            and measured.get("collections", 0) > 0
            and isinstance(measured.get("ordered_equal"), bool)
            and runtime_verified
            and wrapper_pin_matches
            and audit.get("execution_boundary") != "unknown",
            note="Separate exact full-schema/duplicate-row receipt; not per-timed-sample exact comparison.",
        )
    return dict(
        status="unmeasured",
        execution_boundary="unknown",
        verified=False,
        note="No matching engine/SDK/thread/workload/input exact receipt.",
    )


def oracle_checks(run, reference):
    if reference.get("status") != "ok":
        return dict(status=reference.get("status", "unavailable"), samples=[])
    checks = []
    try:
        if (
            reference.get("answer_error")
            or reference.get("oracle_error")
            or len(reference.get("oracles", [])) != 1
        ):
            raise ValueError("missing independent full relation")
        suite, query = run["suite"], run["query"]
        record = reference["oracles"][0]
        if record.get("query") != query:
            raise ValueError("independent oracle query identity differs")
        oracle = suites.suite_schema.normalize(
            suites.suite_answers.load_answer(record), suite, query
        )
        tolerant = suites.suite_answers.tolerant_columns(suite, query, oracle)
        ranks = suites.suite_answers.tolerant_ranks(
            suite, query, oracle, tolerant
        )
        for sample in run.get("samples", []):
            record = sample.get("complete_answer")
            if record is None or record.get("query") != query:
                raise ValueError("missing complete timed answer")
            actual = suites.suite_schema.normalize(
                suites.suite_answers.load_answer(record), suite, query
            )
            comparison = suites.suite_answers.compare_selection(
                actual, oracle, tolerant_columns=tolerant, tolerant_ranks=ranks
            )
            if comparison["status"] == "unverified":
                raise ValueError(comparison["reason"])
            checks.append(
                dict(
                    phase=sample["phase"],
                    index=sample["index"],
                    equal=comparison["status"] == "equal",
                    reason=comparison["reason"],
                )
            )
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        return dict(status="unverified", reason=str(error), samples=checks)
    return dict(
        status="matches" if checks
        and all(c["equal"] for c in checks) else "differs",
        format=ANSWER_POLICY,
        samples=checks,
    )


def worker_receipts(stdout):
    return [json.loads(line.split("\t", 1)[1]) for line in stdout.splitlines()
                if line.startswith("calibration\t")]


def worker_identity(stdout, expected):
    return worker_receipts(stdout) == [{"identity": expected, "status": "Metal calibration identity matches"}]


def placement_evidence(raw, trace, identity, reps, warmups, answers, suite, query, reference):
    parsed = parse_timing(raw["stdout"], reps, warmups, answer_directory=answers, query=query)
    if raw["status"] != "completed" or parsed["status"] != "ok" or not worker_identity(raw["stdout"], identity):
        raise ValueError("Placement replay did not complete with matching calibration")
    parsed.update(suite=suite, query=query)
    if oracle_checks(parsed, reference)["status"] != "matches":
        raise ValueError("Placement replay answer did not match the oracle")
    groups = {}
    observed_samples = {}
    current = None
    for line in trace.read_text().splitlines():
        record = json.loads(line)
        if "sample_phase" in record:
            current = (record["sample_phase"], record["sample_index"])
            if current in observed_samples:
                raise ValueError("Duplicate placement replay sample")
            observed_samples[current] = 0
            continue
        validate_pipeline(record)
        if current is None or (record.get("query_status") != "completed" and record["result_used"]):
            raise ValueError("Placement replay contains unattributed or failed used result")
        observed_samples[current] += 1
        groups.setdefault((current, record["query_id"]), []).append(record)
    expected_samples = {(s["phase"], s["index"]) for s in parsed["samples"]}
    if set(observed_samples) != expected_samples or not all(observed_samples.values()):
        raise ValueError("Missing placement observations for one or more replay samples")
    calls = []
    for (sample, _), pipelines in groups.items():
        used = [r for r in pipelines if r["result_used"]]
        status = "gpu_observed" if any(r["result_device"] == "metal" for r in used) else "cpu_only"
        calls.append(dict(status=status, pipelines=pipelines, phase=sample[0], index=sample[1]))
    evidence = summarize_execution(calls, 1 + reps + warmups)
    if evidence["status"] != "complete":
        raise ValueError("Incomplete placement observations")
    return evidence, parsed, worker_receipts(raw["stdout"])


def auto_ratio_basis(runs, rounds, repetitions, warmups, identity, reference):
    expected_samples = {("cold", 0)} | {
        (phase, index)
        for phase, count in (("warmup", warmups), ("warm", repetitions))
        for index in range(count)
    }
    receipts = [{"identity": identity, "status": "Metal calibration identity matches"}]
    for engine in ("cpu", "auto"):
        selected = [r for r in runs if r["engine"] == engine]
        if len(selected) != rounds or {r["round"] for r in selected} != set(range(rounds)):
            return "incomplete_rounds"
        for run in selected:
            if run["status"] != "ok" or run.get("busy_host") or run.get("compiler_overlap"):
                return "failed_or_contaminated_run"
            if run.get("oracle", {}).get("status") != "matches" or run["oracle"].get("format") != ANSWER_POLICY:
                return "external_answer_policy_not_verified"
            samples = run.get("samples", [])
            if len(samples) != len(expected_samples) or {
                (s["phase"], s["index"]) for s in samples if s.get("ns", 0) > 0
            } != expected_samples:
                return "incomplete_samples"
            if engine != "auto":
                continue
            if run.get("calibration_receipts") != receipts or run.get("placement_calibration_receipts") != receipts:
                return "calibration_identity_not_verified"
            placement = run.get("placement")
            if not verified_summary(placement, len(expected_samples)) or {
                (c.get("phase"), c.get("index")) for c in placement["calls"]
            } != expected_samples:
                return "placement_not_verified"
            if any(record["fallback_reason"] == "no_accelerator_available"
                   for call in placement["calls"] for record in call["pipelines"]):
                return "accelerator_unavailable"
            replay = run.get("placement_replay", {})
            replay_samples = replay.get("samples", [])
            if replay.get("status") != "ok" or (replay.get("suite"), replay.get("query")) != (run["suite"], run["query"]) or len(replay_samples) != len(expected_samples) or {
                (s["phase"], s["index"]) for s in replay_samples
            } != expected_samples or oracle_checks(replay, reference)["status"] != "matches":
                return "placement_answer_not_verified"
    return "eligible_calibrated_auto"


def ratio_basis(runs, strict, rounds, repetitions):
    """Conservative admission only; HTML and aggregate ratios are a later step."""
    if not strict.get("runtime_audit_verified"):
        return "runtime_adjudication_unverified"
    if (
        not strict.get("verified")
        or strict.get("execution_boundary") != "gpu_collects"
    ):
        return "unverified_or_hybrid_exact_basis"
    runtime = strict.get("runtime_adjudication", {})
    if runtime.get("cpu_adjudicated_calls", 0) > 0:
        return "cpu_data_fault_adjudication_observed"
    execution = strict.get("runtime_execution", {})
    if not verified_summary(
        execution, execution.get("observed_calls", 0)
    ):
        return "pipeline_execution_unverified"
    if execution["cpu_fallback_calls"] or execution["cpu_compute_calls"]:
        return "cpu_pipeline_work_observed"
    if execution["gpu_result_calls"] != execution["observed_calls"]:
        return "gpu_result_not_observed_for_every_collection"
    for engine in ENGINES:
        values = [r for r in runs if r["engine"] == engine]
        if len(values) != rounds or {r["round"] for r in values} != set(
            range(rounds)
        ):
            return "incomplete_rounds"
        for run in values:
            if (
                run["status"] != "ok"
                or run.get("compiler_overlap")
                or run.get("busy_host")
            ):
                return "failed_or_contaminated_run"
            if (
                run.get("oracle", {}).get("status") != "matches"
                or run["oracle"].get("format") != ANSWER_POLICY
            ):
                return "external_answer_policy_not_verified"
            if (
                len(
                    [
                        s
                        for s in run["samples"]
                        if s["phase"] == "warm" and s.get("ns", 0) > 0
                    ]
                )
                != repetitions
            ):
                return "incomplete_warm_samples"
    return "eligible_separate_exact_and_external_complete_evidence"


def input_plan(selected, wanted, scale):
    cases = []
    for suite in selected:
        queries = [
            q for q in suites.SUITES[suite]["queries"] if wanted is None or q in wanted
        ]
        if not queries:
            continue
        for variant in suites.VARIANTS[suite]:
            paths = suites.tables(suite, variant, scale)
            inputs = {
                n: dict(
                    path=str(p.resolve()), sha256=sha(p), file_bytes=p.stat().st_size
                )
                for n, p in paths.items()
            }
            for query in queries:
                cases.append(
                    dict(suite=suite, variant=variant, query=query, inputs=inputs)
                )
    return dict(
        scale=scale,
        suites=selected,
        queries=sorted(wanted) if wanted else None,
        cases=cases,
    )


def validate_input_plan(plan, selected, wanted, scale):
    expected = {
        (s, v, q)
        for s in selected
        for v in suites.VARIANTS[s]
        for q in suites.SUITES[s]["queries"]
        if wanted is None or q in wanted
    }
    observed = [key(c) for c in plan["cases"]]
    if (
        plan["scale"] != scale
        or plan["suites"] != selected
        or plan["queries"] != (sorted(wanted) if wanted else None)
        or len(observed) != len(set(observed))
        or set(observed) != expected
        or any(not c.get("inputs") for c in plan["cases"])
    ):
        raise ValueError(
            "Input manifest does not cover the selected catalog/configuration"
        )


def inputs_unchanged(cases):
    hashes = {v["path"]: v["sha256"] for c in cases for v in c["inputs"].values()}
    return all(
        Path(path).is_file() and sha(path) == value for path, value in hashes.items()
    )


def host():
    return dict(
        load_average=list(os.getloadavg()), compilers=suites.compiler_processes()
    )


def worker_environment(threads, inherited=None):
    env = dict(os.environ if inherited is None else inherited)
    env.update(
        DATAFRAME_THREADS=str(threads),
        BENCH_THREADS=str(threads),
        POLARS_MAX_THREADS=str(threads),
        OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
    )
    for name in (
        "DATAFRAME_TRACE_PATHS",
        "DATAFRAME_EXECUTION_REPORT",
        "DATAFRAME_EXECUTION_TRACE",
        "DATAFRAME_METAL_PLACEMENT_TRACE",
        "DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX",
        "DATAFRAME_HANDOFF_CALIBRATION",
    ):
        env.pop(name, None)
    return env


def parse_join_holdout(stdout, identity, reps):
    lines = stdout.splitlines()
    times = [int(line) for line in lines[:reps + 1]]
    if len(times) != reps + 1 or min(times) <= 0:
        raise ValueError("Incomplete holdout timings")
    records = [json.loads(line) for line in lines[reps + 1:]]
    if len(records) < 2 or records[-1] != {
        "identity": identity, "calibration_status": "Metal calibration identity matches"
    }:
        raise ValueError("Missing join observations or mismatched calibration")
    pipelines = records[:-1]
    if not all(isinstance(row, dict) for row in pipelines) or not any(
        row["used"] for row in pipelines
    ):
        raise ValueError("No used holdout result")
    for row in pipelines:
        for field in ("completed", "waits", "upload", "download", "peak"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"Invalid holdout counter {field}")
        if row["used"] not in (0, 1) or row["device"] not in ("cpu", "metal", "host"):
            raise ValueError("Unknown holdout placement")
        if not all(isinstance(row[field], str) for field in ("operator", "reason", "status")):
            raise ValueError("Missing pipeline observation")
        if row["used"] and row["device"] == "metal" and (
            row["status"] != "completed" or row["completed"] <= 0
        ):
            raise ValueError("Unverified holdout Metal result")
    return dict(cold_ns=times[0], warm_ns=times[1:], pipelines=pipelines)


def join_holdouts(binary, args, identity):
    # Separate from profile fitting, external suite admission and headline ratios.
    env = worker_environment(args.threads)
    env["DATAFRAME_HANDOFF_CALIBRATION"] = str(args.calibration.resolve())
    cases = [dict(rows=65539, fanout=1), dict(rows=65539, fanout=16)]
    runs = []
    for case in schedule(cases, args.rounds, CALIBRATED_ENGINES):
        engine = "accel" if case["engine"] == "metal" else case["engine"]
        raw = execute([str(binary), engine, str(case["rows"]), str(case["fanout"]),
                       str(args.reps)], env, args.timeout)
        entry = dict(case, status=raw["status"], peak_rss_bytes=raw.get("peak_rss_bytes"))
        if raw["status"] == "completed":
            try:
                entry.update(parse_join_holdout(raw["stdout"], identity, args.reps))
            except (ValueError, KeyError, TypeError) as exc:
                entry.update(status="invalid", reason=str(exc))
        else:
            entry["reason"] = raw.get("reason") or raw["stderr"][-2000:]
        runs.append(entry)
    return runs


def timing_main(argv):
    parser = argparse.ArgumentParser(prog="bench_apple.py timing")
    parser.add_argument("--engine-tree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suites", default=",".join(suites.SUITES))
    parser.add_argument("--scale", choices=suites.SCALES, default="default")
    parser.add_argument("--queries", default="")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument(
        "--shared-engine",
        action="store_true",
        help="Build workers against the engine checkout's cached native engine",
    )
    parser.add_argument("--prepare-inputs", action="store_true")
    parser.add_argument(
        "--strict-coverage", type=Path, action="append", default=[]
    )
    parser.add_argument(
        "--case-metadata", type=Path, default=APPLE / "metal_case_metadata.json"
    )
    parser.add_argument("--calibration", type=Path, help="Tested local Metal calibration profile")
    parser.add_argument("--packages", type=Path, help="Identified packages used to capture calibration")
    args = parser.parse_args(argv)
    if bool(args.calibration) != bool(args.packages):
        parser.error("--calibration and --packages must be supplied together")
    if args.packages and args.shared_engine:
        parser.error("Use the identified calibration packages for timing")
    profile = json.loads(args.calibration.read_text()) if args.calibration else None
    engines = CALIBRATED_ENGINES if profile else ENGINES
    package_hashes = {p.name: sha(p) for p in args.packages.glob("*.mojoc")} if args.packages else {}
    if args.packages and set(package_hashes) != {"dataframe.mojoc", "dataframe_provider.mojoc", "dataframe_metal.mojoc"}:
        parser.error("Missing identified calibration packages")
    if profile and profile["identity"]["workers"] != args.threads:
        parser.error("Calibration and timing worker counts differ")
    if args.shared_engine and not args.build_only:
        parser.error("--shared-engine requires --build-only")
    selected = args.suites.split(",")
    if not set(selected) <= set(suites.SUITES) or len(set(selected)) != len(
        selected
    ):
        parser.error("Unknown or duplicate suite")
    if (
        min(args.rounds, args.reps, args.warmups, args.threads, args.timeout)
        < 1
    ):
        parser.error("Execution settings must be positive")
    if sum((args.prepare_only, args.build_only, args.prepare_inputs)) > 1:
        parser.error(
            "Source preparation, input preparation and building are separate modes"
        )
    wanted = set(args.queries.split(",")) if args.queries else None
    available = {q for name in selected for q in suites.SUITES[name]["queries"]}
    if wanted is not None and not wanted <= available:
        parser.error("Query selection is outside the selected catalog")
    output = args.output.resolve()
    if output.exists():
        parser.error("Refusing to overwrite a performance receipt")
    tree = args.engine_tree.resolve()
    directory = output.parent / (output.stem + ".work")
    directory.mkdir(parents=True, exist_ok=True)
    sources = directory / "performance-sources"
    staged = stage(sources, engines)
    if profile:
        holdout = METAL / "bench_apple_holdout.mojo"
        (sources / holdout.name).write_bytes(holdout.read_bytes())
        staged["original_source_sha256"][str(holdout.relative_to(ROOT))] = sha(holdout)
        staged["derived_source_sha256"][holdout.name] = sha(holdout)
    engine = engine_identity(tree)
    if args.packages:
        manifest = json.loads((args.packages / "provider.json").read_text())
        if (manifest["engine_dirty"] or manifest["engine_revision"] != engine["revision"]
            or manifest["packages"] != package_hashes
            or manifest["runtime_build_id"] != profile["identity"]["runtime_build_id"]
            or manifest["mojo"] != command(["mojo", "--version"])):
            parser.error("Calibration packages differ from the clean engine, profile or SDK")
    if engine["status"]:
        parser.error("Engine dataframe working tree must be clean")
    runners = sorted({suites.SUITES[s]["runner"] for s in selected})
    binaries = {name: directory / ("performance_" + name) for name in runners}
    if profile:
        binaries["join_holdout"] = directory / "performance_join_holdout"
    if args.prepare_inputs:
        (directory / "performance-inputs.json").write_text(
            json.dumps(input_plan(selected, wanted, args.scale), indent=2)
            + "\n"
        )
        return
    if args.prepare_only:
        print(json.dumps(dict(engine=engine, staged=staged), indent=2))
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Execution/building requires Apple Silicon")
    if args.build_only:
        try:
            compiler, worker_build = worker_compiler(tree, args.shared_engine)
        except ValueError as error:
            parser.error(str(error))
        for name, binary in binaries.items():
            source = "bench_apple_holdout.mojo" if name == "join_holdout" else f"performance_{name}.mojo"
            subprocess.run(
                [
                    *compiler,
                    "-I",
                    str(args.packages.resolve() if args.packages else tree),
                    "-I",
                    str(sources),
                    str(sources / source),
                    "-o",
                    str(binary),
                ],
                check=True,
                **({"cwd": directory} if args.packages else {}),
            )
        (directory / "performance-build.json").write_text(
            json.dumps(
                dict(
                    engine=engine,
                    staged=staged,
                    mojo=command(["mojo", "--version"]),
                    worker_build=worker_build,
                    packages=package_hashes,
                    binaries={n: sha(p) for n, p in binaries.items()},
                ),
                indent=2,
            )
            + "\n"
        )
        return
    build = json.loads((directory / "performance-build.json").read_text())
    mojo = command(["mojo", "--version"])
    if (
        build.get("packages", {}) != package_hashes
        or build["engine"] != engine
        or build["staged"] != staged
        or build["mojo"] != mojo
        or build["binaries"] != {n: sha(p) for n, p in binaries.items()}
    ):
        parser.error(
            "Build receipt does not match engine, SDK, harness sources or binaries"
        )
    metadata = json.loads(args.case_metadata.read_text())
    validate_metadata(metadata)
    if args.strict_coverage:
        load_receipts(args.strict_coverage)
    strict_receipts = [
        dict(json.loads(p.read_text()), receipt_sha256=sha(p))
        for p in args.strict_coverage
    ]
    plan = json.loads((directory / "performance-inputs.json").read_text())
    validate_input_plan(plan, selected, wanted, args.scale)
    if not inputs_unchanged(plan["cases"]):
        parser.error("Prepared input hashes no longer match")
    cases = plan["cases"]
    is_headline = (
        args.scale == "default"
        and set(selected) == set(suites.SUITES)
        and wanted is None
        and args.rounds == args.reps == 3
        and args.threads == 8
    )
    result = dict(
        format=FORMAT,
        provenance=dict(
            recorded_at_utc=datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
            engine=engine,
            harness_revision=command(["git", "rev-parse", "HEAD"]),
            harness_status=command(
                ["git", "status", "--porcelain", "--", "benchmarks"]
            ),
            harness_sha256={
                str(p.relative_to(ROOT)): sha(p)
                for p in [
                    Path(__file__),
                    METAL / "metal_suite_timing.mojo",
                    TOOLS / "bench_suites.py",
                    TOOLS / "bench_policy.py",
                ]
            },
            staged=staged,
            mojo=mojo,
            worker_build=build.get("worker_build", {"mode": "source"}),
            platform=platform.platform(),
            physical_memory_bytes=int(command(["sysctl", "-n", "hw.memsize"])),
            binaries_sha256={n: sha(p) for n, p in binaries.items()},
            threads=args.threads,
            scale=args.scale,
            scale_parameters=suites.SCALES[args.scale],
            engines=list(engines),
            calibration=dict(sha256=sha(args.calibration), identity=profile["identity"], packages=package_hashes) if profile else None,
            rounds=args.rounds,
            repetitions=args.reps,
            warmups=args.warmups,
            headline_full_tier_attempt=is_headline,
            quiet_host_policy="Observed compiler processes and load before/after each worker; no operator attestation required. Load above the configured thread budget flags busy-host ratios; process snapshots do not prove absence of all competing work.",
            timing_scope="Full query call returning materialized host DataFrame; table loading, answer summary and destruction excluded. Cold is first invocation in fresh worker after loading, not cold filesystem/cache/compilation.",
            metal_execution_policy="End-to-end requested Metal backend. Engines with CPU data-fault adjudication may rerun a query on CPU; any rerun is included in elapsed time. Collect-boundary audits do not certify GPU-only execution.",
            strict_coverage_receipts=[
                dict(path=str(p), sha256=sha(p)) for p in args.strict_coverage
            ],
            case_metadata_sha256=sha(args.case_metadata),
            input_manifest_sha256=sha(directory / "performance-inputs.json"),
            evaluation=bench_policy.record(ROOT, selected, suites.SUITES),
            oracle_policy="Complete typed answers outside timing, checked against independent DuckDB full relations, multiplicities and ordered LIMIT/OFFSET selections. Explicit suite numerical/schema policies apply. Separate exact CPU/GPU coverage remains required.",
            oracle_worker_sha256=sha(ROOT / "benchmarks/suites/engines.py"),
            oracle_runtime=oracle_runtime_identity(),
            exposure_note="Existing development/heldout policy retained. These runs measure correctness and complete collection; heldout timing results are not a tuning license.",
        ),
        cases=cases,
        runs=[],
        oracle={},
    )
    logs = directory / "performance-logs"
    logs.mkdir(exist_ok=True)
    env = worker_environment(args.threads)

    def save():
        pending = output.with_name(output.name + ".tmp")
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        pending.replace(output)

    result["provenance"]["query_environment"] = {
        k: v
        for k, v in env.items()
        if k.startswith("DATAFRAME_")
        or k
        in {
            "BENCH_THREADS",
            "POLARS_MAX_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
        }
    }
    for case in cases:
        case["strict_basis"] = strict_basis(
            case,
            strict_receipts,
            engine,
            staged["original_source_sha256"],
            mojo,
            args.threads,
            metadata,
        )
    save()
    for planned in schedule(cases, args.rounds, engines):
        before = host()
        if before["compilers"]:
            result["aborted"] = "Compiler active; remaining workers unmeasured"
            save()
            break
        case_key = "/".join(key(planned))
        if case_key not in result["oracle"]:
            argv = [
                sys.executable,
                str(ROOT / "benchmarks/suites/engines.py"),
                "duckdb",
                planned["suite"],
                planned["query"],
                "0",
            ] + [n + "=" + v["path"] for n, v in planned["inputs"].items()]
            reference_directory = (
                directory / "oracle-answers" / case_key.replace("/", "-")
            )
            reference_directory.mkdir(parents=True, exist_ok=True)
            reference = execute(
                argv,
                dict(
                    env,
                    DATAFRAME_SUITE_ANSWER_DIR=str(
                        reference_directory.resolve()
                    ),
                ),
                args.timeout,
            )
            if reference["status"] == "completed":
                parsed = suites.parse(
                    reference["stdout"], [planned["query"]], reference_directory
                )[planned["query"]]
                # Store finite/nonfinite summary values as strings in strict JSON.
                if "summary" in parsed:
                    # The workers' answer lines carry no neighbouring-column
                    # sums, and they can be NaN, which strict JSON rejects.
                    parsed["summary"].pop("pairs", None)
                    parsed["summary"]["values"] = [
                        str(v) for v in parsed["summary"]["values"]
                    ]
                reference["answer"] = parsed
            result["oracle"][case_key] = reference
        before = host()
        if before["compilers"]:
            result[
                "aborted"
            ] = "Compiler active after oracle; remaining workers unmeasured"
            save()
            break
        argv = [
            str(binaries[suites.SUITES[planned["suite"]]["runner"]]),
            planned["suite"],
            planned["query"],
            planned["engine"],
            str(args.reps),
            str(args.warmups),
        ] + [n + "=" + v["path"] for n, v in planned["inputs"].items()]
        label = f"{planned['suite']}-{planned['variant']}-{planned['query']}-{planned['engine']}-{planned['round']}"
        answer_directory = directory / "answers" / label
        answer_directory.mkdir(parents=True, exist_ok=True)
        run_env = dict(env, DATAFRAME_SUITE_ANSWER_DIR=str(answer_directory.resolve()))
        if planned["engine"] == "auto":
            run_env["DATAFRAME_HANDOFF_CALIBRATION"] = str(args.calibration.resolve())
        raw = execute(
            argv,
            run_env,
            args.timeout,
        )
        log = logs / (label + ".txt")
        log.write_text(raw["stdout"] + "\nSTDERR\n" + raw["stderr"])
        run = dict(
            planned,
            status=raw["status"],
            reason=raw.get("reason", ""),
            returncode=raw.get("returncode"),
            peak_rss_bytes=raw.get("peak_rss_bytes"),
            log=str(log.relative_to(output.parent)),
            log_sha256=sha(log),
            host_before=before,
            host_after=host(),
        )
        run["compiler_overlap"] = bool(run["host_after"]["compilers"])
        run["busy_host"] = before["load_average"][0] > args.threads
        try:
            parsed = parse_timing(
                raw["stdout"],
                args.reps,
                args.warmups,
                allow_incomplete=raw["status"] != "completed",
                answer_directory=answer_directory,
                query=planned["query"],
            )
            if raw["status"] == "completed":
                run.update(parsed)
            else:
                run["samples"] = parsed["samples"]
        except (OSError, ValueError, TypeError, KeyError) as error:
            run["protocol_error"] = str(error)
            if raw["status"] == "completed":
                run.update(status="protocol_failed", reason=str(error))
        reference = result["oracle"][case_key].get(
            "answer", dict(status="unavailable")
        )
        if "summary" in reference:
            reference = dict(
                reference,
                summary=dict(
                    reference["summary"],
                    values=[float(v) for v in reference["summary"]["values"]],
                ),
            )
        run["oracle"] = oracle_checks(run, reference)
        if planned["engine"] == "auto" and run["status"] == "ok":
            try:
                run["calibration_receipts"] = worker_receipts(raw["stdout"])
            except (ValueError, TypeError) as error:
                run["calibration_receipt_error"] = str(error)
            trace = directory / "performance-logs" / (label + ".pipelines.jsonl")
            replay_answers = directory / "answers" / (label + "-placement")
            replay_answers.mkdir(exist_ok=True)
            trace.unlink(missing_ok=True)
            run["placement_host_before"] = host()
            replay = execute(argv, dict(run_env,
                DATAFRAME_EXECUTION_TRACE=str(trace.resolve()),
                DATAFRAME_SUITE_ANSWER_DIR=str(replay_answers.resolve())), args.timeout)
            run["placement_host_after"] = host()
            try:
                run["placement"], run["placement_replay"], run["placement_calibration_receipts"] = placement_evidence(replay, trace, profile["identity"], args.reps, args.warmups, replay_answers, planned["suite"], planned["query"], reference)
            except (OSError, ValueError, KeyError, TypeError) as error:
                run["placement"] = {"status": "unverified", "reason": str(error)}
            replay_log = logs / (label + "-placement.txt")
            replay_log.write_text(replay["stdout"] + "\nSTDERR\n" + replay["stderr"])
            run["placement_log"] = str(replay_log.relative_to(output.parent))
            run["placement_log_sha256"] = sha(replay_log)
            if trace.exists():
                run["placement_trace"] = str(trace.relative_to(output.parent))
                run["placement_trace_sha256"] = sha(trace)
        result["runs"].append(run)
        save()
        print(label, run["status"], flush=True)
    for case in cases:
        runs = [
            r for r in result["runs"] if key(r) == key(case)
        ]
        case["ratio_basis"] = ratio_basis(
            runs, case["strict_basis"], args.rounds, args.reps
        )
    result["all_scheduled_workers_attempted"] = (
        len(result["runs"]) == len(cases) * args.rounds * len(engines)
    )
    if profile and not result.get("aborted"):
        result["join_holdouts"] = join_holdouts(binaries["join_holdout"], args, profile["identity"])
    result["engine_unchanged_after"] = engine_identity(tree) == engine
    if args.packages:
        result["engine_unchanged_after"] &= (
            package_hashes == {p.name: sha(p) for p in args.packages.glob("*.mojoc")}
            and result["provenance"]["calibration"]["sha256"] == sha(args.calibration)
        )
    result["inputs_unchanged_after"] = inputs_unchanged(cases)
    if (
        not result["engine_unchanged_after"]
        or not result["inputs_unchanged_after"]
    ):
        for case in cases:
            case["ratio_basis"] = "engine_or_inputs_changed_during_measurement"
    save()


def oracle_runtime_identity():
    code = "import duckdb,json,platform; print(json.dumps({'duckdb_version':duckdb.__version__,'python_version':platform.python_version()}))"
    try:
        return dict(available=True, **json.loads(command([sys.executable, "-c", code])))
    except (subprocess.CalledProcessError, ValueError) as error:
        return dict(available=False, reason=str(error))


def peak_rss(stderr):
    matches = re.findall(r"(?m)^\s*(\d+)\s+maximum resident set size\s*$", stderr)
    return int(matches[0]) if len(matches) == 1 else None


def execute(argv, env, timeout):
    # A private process group ensures a timed-out time(1) wrapper cannot leave
    # its benchmark child running and contaminate the following measurements.
    measured_argv = [
        "/usr/bin/time",
        "-l",
    ] + argv if platform.system() == "Darwin" else argv
    try:
        proc = subprocess.Popen(
            measured_argv,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as error:
        return dict(status="process_failed", reason=str(error), stdout="", stderr="")
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        return dict(
            status="timeout",
            reason=f"Exceeded {timeout}s; owned worker process group terminated",
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
        )
    return dict(
        status="completed" if proc.returncode == 0 else "process_failed",
        returncode=proc.returncode,
        peak_rss_bytes=peak_rss(stderr) if platform.system() == "Darwin" else None,
        stdout=stdout,
        stderr=stderr,
    )


# --- numeric-audit: float-tolerance agreement of exported answers -----------

DEFAULT_POLICY = TOOLS / "suite_numerical_policy.json"
ANSWER_FORMAT = "dataframe-answer-schema-v1"


class AuditInputError(ValueError):
    """Raised when receipts or policy cannot be safely interpreted."""


def _resolve_path(raw: Any, root: Path, role: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise AuditInputError(f"missing {role} path")
    path = Path(raw)
    if path.is_file():
        return path
    parts = path.parts
    try:
        marker = len(parts) - 1 - tuple(reversed(parts)).index("answers")
    except ValueError as exc:
        raise AuditInputError(f"{role} path has no answers suffix: {raw}") from exc
    suffix = Path(*parts[marker + 1 :])
    resolved_root, resolved = root.resolve(), (root.resolve() / suffix).resolve()
    if not suffix.parts or resolved_root not in resolved.parents or not resolved.is_file():
        raise AuditInputError(f"{role} artifact not found under answer root: {raw}")
    return resolved


def _validate_descriptor(descriptor: Any, receipt_export: dict[str, Any], export: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(descriptor, dict) or descriptor != receipt_export.get("original_schema"):
        raise AuditInputError("schema sidecar differs from receipt original_schema")
    if descriptor.get("format") != ANSWER_FORMAT:
        raise AuditInputError("unsupported answer schema format")
    if (descriptor.get("engine") != export.get("engine") or type(descriptor.get("repetition")) is not int
            or descriptor.get("repetition") != export.get("repetition")):
        raise AuditInputError("schema engine/repetition differs from export identity")
    rows = descriptor.get("rows")
    if type(rows) is not int or rows < 0:
        raise AuditInputError("schema row count must be a nonnegative integer")
    columns = descriptor.get("columns")
    if not isinstance(columns, list):
        raise AuditInputError("schema columns must be a list")
    names, indexes = set(), set()
    for position, col in enumerate(columns):
        if not isinstance(col, dict) or type(col.get("index")) is not int or col["index"] < 0:
            raise AuditInputError("schema column has invalid index")
        if col["index"] in indexes or not isinstance(col.get("name"), str) or col["name"] in names:
            raise AuditInputError("schema column indexes and names must be unique")
        if col["index"] != position:
            raise AuditInputError("schema column indexes must follow column order")
        dtype = col.get("dtype")
        if (not isinstance(dtype, dict) or not isinstance(dtype.get("name"), str) or not dtype["name"]
                or not isinstance(dtype.get("encoded"), str) or not dtype["encoded"]):
            raise AuditInputError("schema column lacks logical dtype name/encoding")
        indexes.add(col["index"])
        names.add(col["name"])
    if indexes != set(range(len(columns))):
        raise AuditInputError("schema column indexes must be contiguous")
    return columns


def _load_export(export: dict[str, Any], receipt: dict[str, Any], answer_root: Path, pa: Any) -> tuple[Any, dict[str, Any], list[str], list[tuple[Any, ...]]]:
    if export.get("status") != "written":
        raise AuditInputError("requested comparison export is not written")
    answer = _resolve_path(export.get("path"), answer_root, "answer")
    schema_path = _resolve_path(export.get("schema_path"), answer_root, "schema")
    if file_sha256(answer) != receipt.get("sha256"):
        raise AuditInputError(f"answer Parquet hash mismatch: {answer}")
    if file_sha256(schema_path) != receipt.get("schema_sha256"):
        raise AuditInputError(f"answer schema hash mismatch: {schema_path}")
    try:
        descriptor = json.loads(schema_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditInputError(f"invalid schema sidecar {schema_path}: {exc}") from exc
    cols = _validate_descriptor(descriptor, receipt, export)
    table = pa.parquet.read_table(answer)
    names = [column["name"] for column in cols]
    if table.column_names != names or table.num_rows != descriptor["rows"]:
        raise AuditInputError("Parquet names or row count differ from schema sidecar")
    for field, col in zip(table.schema, cols):
        if not _physical_dtype_matches(col["dtype"]["name"], field.type, pa):
            raise AuditInputError(f"Parquet physical dtype differs for column {col['name']}: {field.type} vs {col['dtype']['name']}")
    rows = [tuple(row[name] for name in names) for row in table.to_pylist()]
    return table, descriptor, names, rows


def _case_policy(policy: dict[str, Any], case: dict[str, Any]) -> list[str] | None:
    # Registry keys identify query families; their values are eligible output
    # columns and apply across variants. Runtime dtype filtering keeps non-float64 exact.
    return policy["cases"].get(f"{case.get('suite')}/{case.get('query')}")


def _validate_export_identities(exports: Any, query: str) -> dict[tuple[str, int], dict[str, Any]]:
    if not isinstance(exports, list):
        raise AuditInputError(f"{query} lacks answer_exports")
    result = {}
    for entry in exports:
        if not isinstance(entry, dict):
            raise AuditInputError(f"{query} contains malformed answer export")
        engine, repetition = entry.get("engine"), entry.get("repetition")
        if type(engine) is not str or engine not in {"cpu", "metal", "cpu_repeat"} or type(repetition) is not int or repetition < 0:
            raise AuditInputError(f"{query} contains invalid export identity {(engine, repetition)!r}")
        key = engine, repetition
        if key in result:
            raise AuditInputError(f"{query} contains duplicate export identity {key}")
        result[key] = entry
    for key in (("cpu", 0), ("metal", 0)):
        if key not in result or result[key].get("status") != "written":
            raise AuditInputError(f"{query} requires written {key[0]} repetition {key[1]}")
    return result


def audit_coverage(coverage_path: Path, answer_root: Path, policy_path: Path, max_candidate_pairs: int = 1_000_000) -> dict[str, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet  # noqa: F401
    except ImportError as exc:
        raise AuditInputError("CLI requires PyArrow") from exc
    try:
        coverage = json.loads(coverage_path.read_text())
        policy = validate_policy(json.loads(policy_path.read_text()))
    except (OSError, ValueError) as exc:
        raise AuditInputError(f"cannot load audit input: {exc}") from exc
    provenance = coverage.get("provenance", {}).get("evaluation", {})
    receipt_sources = provenance.get("source_sha256", {})
    for source, pinned in policy["source_sha256"].items():
        if receipt_sources.get(source) != pinned:
            raise AuditInputError(f"coverage source hash does not match policy pin: {source}")

    cases = coverage.get("cases")
    if not isinstance(cases, list):
        raise AuditInputError("coverage lacks cases list")
    seen = set()
    results = []
    for case in cases:
        if not isinstance(case, dict):
            raise AuditInputError("coverage contains malformed case")
        identity = case.get("suite"), case.get("variant"), case.get("query")
        if identity in seen:
            raise AuditInputError(f"duplicate coverage case {identity}")
        seen.add(identity)
        status = case.get("status")
        row = {"suite": identity[0], "variant": identity[1], "query": identity[2], "strict_status": status}
        if status == "ok":
            row.update(comparison_status="exact_match", basis="strict_receipt")
            results.append(row)
            continue
        if status in ("unsupported", "reference_unsupported"):
            row.update(comparison_status=status, basis="strict_receipt")
            results.append(row)
            continue
        if status != "wrong_answer":
            row.update(comparison_status="unverified", reason="unknown_strict_status")
            results.append(row)
            continue
        declared_tolerance = _case_policy(policy, case)
        if declared_tolerance is None:
            row.update(comparison_status="unverified", reason="unregistered_wrong_answer")
            results.append(row)
            continue
        exports = _validate_export_identities(case.get("answer_exports"), str(identity[2]))
        baseline, base_desc, names, base_rows = _load_export(exports[("cpu", 0)], exports[("cpu", 0)], answer_root, pa)
        base_columns = {col["name"]: col for col in base_desc["columns"]}
        missing = set(declared_tolerance) - set(base_columns)
        if missing:
            raise AuditInputError(f"policy names absent output columns: {sorted(missing)}")
        tolerant = []
        for name in declared_tolerance:
            dtype_name = base_columns[name]["dtype"]["name"]
            if dtype_name == "float64":
                tolerant.append(name)
            elif not (dtype_name.startswith("decimal") or re.fullmatch(r"(?:u?int)(?:8|16|32|64)", dtype_name)):
                raise AuditInputError(f"registered tolerance field has unsupported logical dtype: {name}={dtype_name}")
        comparisons = []
        for key, export in sorted(exports.items()):
            if key == ("cpu", 0) or export.get("status") != "written":
                continue
            table, descriptor, other_names, other_rows = _load_export(export, export, answer_root, pa)
            if other_names != names:
                raise AuditInputError("CPU/Metal column names differ")
            if descriptor["columns"] != base_desc["columns"]:
                raise AuditInputError("CPU/Metal logical dtype name/encoding differs")
            outcome = compare_rows(base_rows, other_rows, names, tolerant, policy["rtol"], policy["atol"], max_candidate_pairs)
            comparisons.append({
                "engine": key[0], "repetition": key[1],
                "comparison_status": {"equal": "tolerance_match", "different": "different", "unverified": "unverified"}[outcome["status"]],
                "answer_sha256": export["sha256"], "schema_sha256": export["schema_sha256"],
                "rows": outcome["actual_rows"], "comparison": outcome,
            })
        row.update(
            comparison_status=("tolerance_match" if all(item["comparison_status"] == "tolerance_match" for item in comparisons)
                               else "different" if any(item["comparison_status"] == "different" for item in comparisons)
                               else "unverified"),
            tolerant_columns=tolerant,
            baseline={"engine": "cpu", "repetition": 0, "answer_sha256": exports[("cpu", 0)]["sha256"],
                      "schema_sha256": exports[("cpu", 0)]["schema_sha256"], "rows": len(base_rows)},
            comparisons=comparisons,
            reason=None if comparisons else "no_written_comparison_exports",
        )
        results.append(row)
    return {
        "audit": "metal_numerical_answer_agreement",
        "engine_revision": coverage.get("provenance", {}).get("engine_revision"),
        "coverage_path": str(coverage_path), "coverage_sha256": file_sha256(coverage_path),
        "tool_sha256": file_sha256(Path(__file__).resolve()),
        "comparator_sha256": file_sha256(TOOLS / "numeric_compare.py"),
        "policy_path": str(policy_path), "policy_sha256": file_sha256(policy_path),
        "rtol": policy["rtol"], "atol": policy["atol"],
        "source_sha256": policy["source_sha256"],
        "comparison_scope": "Unordered CPU/Metal answer multiset agreement only; does not establish independent correctness or ordered behavior.",
        "cases": results,
    }


def numeric_audit_main(argv):
    parser = argparse.ArgumentParser(prog="bench_apple.py numeric-audit")
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--answer-root", required=True, type=Path)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = audit_coverage(args.coverage, args.answer_root, args.policy)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


COMMANDS = {
    "coverage": coverage_main,
    "timing": timing_main,
    "numeric-audit": numeric_audit_main,
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in COMMANDS:
        sys.exit("usage: bench_apple.py {" + ",".join(COMMANDS) + "} ...")
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
