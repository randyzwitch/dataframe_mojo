"""Apple driver (bench_apple.py): forced-Metal derivation, coverage and timing
protocols, execution and answer-export evidence, and receipt admission.
No compiler or timed queries."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "bench_apple", ROOT / "benchmarks/tools/apple/bench_apple.py"
)
apple = importlib.util.module_from_spec(spec)
spec.loader.exec_module(apple)
from suite_answer_fixture import export_fixture  # suite_answer_fixture.py
from metal_execution_fixture import evidence, pipeline

METADATA = ROOT / "benchmarks/tools/apple/metal_case_metadata.json"
WRAPPER = "benchmarks/metal/metal_coverage_audit.mojo"


class MetalSuiteDriver(unittest.TestCase):
    def test_derivation_preserves_original_queries_and_forces_every_collect(
        self,
    ):
        original = {
            name: (ROOT / "benchmarks/suites" / (name + ".mojo")).read_text()
            for name in ("h2o", "pdsh", "tpcds", "clickbench")
        }
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp)
            manifest = apple.stage_sources(destination)
            for name, text in original.items():
                cpu = (destination / f"cpu_{name}.mojo").read_text()
                self.assertEqual(
                    cpu, text.replace(".collect()", '.collect(engine="cpu")')
                )
                metal = (destination / f"metal_{name}.mojo").read_text()
                self.assertNotIn(".collect()", metal)
                self.assertNotIn('engine="auto"', metal)
                adapted = manifest["scalar_materialization_proofs"][
                    "benchmarks/suites/" + name + ".mojo"
                ]["adapted"]
                expected = 15 if name == "h2o" else text.count(
                    ".collect()"
                ) + len(adapted)
                self.assertEqual(
                    metal.count(".collect(accelerator=MetalRuntime())"),
                    expected,
                )
                self.assertEqual(
                    (ROOT / "benchmarks/suites" / (name + ".mojo")).read_text(),
                    text,
                )
            self.assertEqual(len(manifest["derived_source_sha256"]), 18)
            self.assertIn("answer_exports.mojo", manifest["derived_source_sha256"])
            self.assertIn("metal_coverage_audit.mojo", manifest["derived_source_sha256"])
            self.assertIn(
                WRAPPER,
                manifest["original_source_sha256"],
            )
            self.assertIn(
                "from metal_coverage_audit import CoverageAuditRuntime as MetalRuntime",
                (destination / "metal_h2o.mojo").read_text(),
            )
            self.assertEqual(
                sum(
                    len(p["adapted"])
                    for p in manifest["scalar_materialization_proofs"].values()
                ),
                1,
            )
            for path, proof in manifest[
                "scalar_materialization_proofs"
            ].items():
                self.assertEqual(
                    proof["canonical_source_sha256"],
                    manifest["original_source_sha256"][path],
                )
                name = Path(path).stem
                self.assertEqual(
                    proof["metal_derived_source_sha256"],
                    manifest["derived_source_sha256"][
                        "metal_" + name + ".mojo"
                    ],
                )

    def test_unreviewed_materialization_changes_fail_closed(self):
        with self.assertRaises(ValueError):
            apple.derive("x.collect(streaming=False)", "pdsh", "metal")
        text = (ROOT / "benchmarks/suites/h2o.mojo").read_text()
        with self.assertRaises(ValueError):
            apple.derive(
                text.replace('ref x = t["x"]', "ref x = missing"),
                "h2o",
                "metal",
            )
        with self.assertRaises(ValueError):
            apple.derive(
                text.replace(
                    'if query == "q5":', 'if query == "q5":\n        return x'
                ),
                "h2o",
                "metal",
            )

    def test_no_partial_protocol_can_claim_success(self):
        for output in (
            "",
            "coverage\tq1\tok\t\n",
            "coverage\tq2\tok\t\n",
            "coverage\tq1\tother\t\n",
        ):
            with self.assertRaises(ValueError):
                apple.parse_coverage(output, "q1")
        result = apple.parse_coverage(
            "coverage\tq1\tok\t\nordered_equal\tFalse\ncollections\t2\n"
            "match\twithin_float_tolerance\n"
            "runtime_audit\tno_marker\nruntime_audit\tcpu\n"
            "output_rows\t3\ncollection_ns\t17\n",
            "q1",
        )
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["ordered_equal"])
        self.assertEqual(result["match"], "within_float_tolerance")
        self.assertEqual(result["collections"], 2)
        self.assertEqual(result["runtime_adjudication"]["observed_calls"], 2)
        self.assertEqual(result["runtime_adjudication"]["events"], ["no_marker", "cpu"])
        self.assertEqual(result["runtime_adjudication"]["cpu_adjudicated_calls"], 1)
        self.assertEqual(
            result["runtime_adjudication"]["no_cpu_adjudication_marker_calls"], 1
        )
        self.assertIn(
            "not a GPU-only certificate",
            result["runtime_adjudication"]["interpretation"],
        )

    def test_runtime_audit_is_required_and_unknown_fails_closed(self):
        success = (
            "coverage\tq1\tok\t\nordered_equal\tTrue\ncollections\t2\n"
            "match\texact\n"
            "runtime_audit\tno_marker\nruntime_audit\tcpu\n"
        )
        for output in (
            success.replace("runtime_audit\tcpu\n", ""),
            success.replace("runtime_audit\tno_marker\n", ""),
            success.replace("runtime_audit\tcpu\n", "runtime_audit\tunknown\n"),
            success.replace("runtime_audit\tcpu\n", "runtime_audit\tbogus\n"),
            success.replace("runtime_audit\tcpu\n", "runtime_audit\tcpu\textra\n"),
        ):
            with self.subTest(output=output), self.assertRaises(ValueError):
                apple.parse_coverage(output, "q1")
        failed = apple.parse_coverage(
            "coverage\tq1\tunsupported\tunsupported operator\n"
            "runtime_audit\tfailed\n",
            "q1",
        )
        self.assertEqual(failed["status"], "unsupported")
        self.assertEqual(failed["runtime_adjudication"]["failed_calls"], 1)

    def test_every_failure_category_is_retained(self):
        for status in (
            "unsupported",
            "execution_failed",
            "wrong_answer",
            "reference_unsupported",
            "reference_failed",
        ):
            result = apple.parse_coverage(
                f"coverage\tq6\t{status}\tprecise reason\n", "q6"
            )
            self.assertEqual(
                result, dict(status=status, reason="precise reason")
            )

    def test_full_answer_diagnostics_preserve_primary_failure(self):
        output = (
            "coverage\tq1\twrong_answer\texact multiset differs\n"
            "expected_rows\t2\nactual_rows\t2\n"
            "cpu_repeat_equal\tFalse\n"
            "diagnostic\tcpu_metal.schema_equal\tTrue\n"
            "diagnostic\tcpu_metal.alignment\tverified_unique_keys\n"
            "column_bag\tcpu_metal\tkey\tTrue\n"
            "column_diagnostic\tcpu_metal\tmean\tFloat64\t1\t0\t1\t0\t18446744073709551615\t1e-15\t2e-15\n"
            "column_diagnostic\tcpu_repeat\tcount\tInt64\t1\t0\t0\t0\tunavailable\tunavailable\tunavailable\n"
            "diagnostic_error\tcpu_repeat\tsecondary comparison failed\n"
        )
        result = apple.parse_coverage(output, "q1")
        self.assertEqual(result["status"], "wrong_answer")
        facts = result["diagnostics"]
        self.assertFalse(facts["cpu_repeat_ordered_equal"])
        self.assertTrue(facts["cpu_metal.schema_equal"])
        self.assertTrue(facts["cpu_metal.column_bags"]["key"])
        self.assertEqual(
            facts["cpu_metal.columns"]["mean"]["max_ulp"], (1 << 64) - 1
        )
        self.assertEqual(
            facts["cpu_metal.columns"]["mean"]["max_absolute"], "1e-15"
        )
        self.assertIsNone(facts["cpu_repeat.columns"]["count"]["max_ulp"])
        self.assertEqual(len(facts["errors"]), 1)

    def test_malformed_diagnostics_fail_closed(self):
        prefix = "coverage\tq1\twrong_answer\tdiff\n"
        numeric = "column_diagnostic\tcpu_metal\tv\tFloat64\t1\t0\t1\t0\t1\t1e-15\t1e-15\n"
        invalid = [
            "diagnostic\tcpu_metal.schema_equal\tmaybe\n",
            "diagnostic\tunknown.schema_equal\tTrue\n",
            "column_bag\tcpu_metal\tv\tTrue\n" * 2,
            numeric * 2,
            numeric.replace("\t1\t0\t1\t0\t", "\t-1\t0\t1\t0\t"),
            numeric.replace("\t1e-15\t1e-15", "\tnan\t1e-15"),
            numeric.replace("\t1e-15\t1e-15", "\t-1\t1e-15"),
            numeric.replace("\t1\t1e-15", "\t18446744073709551616\t1e-15"),
            numeric.replace("\t1\t0\t1\t0\t", "\t1\t0\t0\t0\t"),
        ]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                apple.parse_coverage(prefix + payload, "q1")

    def test_source_pinned_variant_audits_and_invalid_keys(self):
        path = "benchmarks/suites/h2o.mojo"
        entry = dict(
            workload_kind="canonical",
            execution_boundary="gpu_collects",
            source_path=path,
            source_sha256="hash",
            audit_reason="group keys",
            alignment_keys=["id1"],
        )
        metadata = {
            "cases": {
                "h2o_groupby/q1": entry,
                "h2o_groupby/base/q1": dict(entry, alignment_keys=["id2"]),
            }
        }
        selected = apple.case_audit(
            metadata, "h2o_groupby", "base", "q1", {path: "hash"}
        )
        self.assertEqual(selected["alignment_keys"], ["id2"])
        stale = apple.case_audit(
            metadata, "h2o_groupby", "base", "q1", {path: "changed"}
        )
        self.assertEqual(stale["execution_boundary"], "unknown")
        self.assertEqual(stale["alignment_keys"], [])
        for keys in (["id1", "id1"], ["bad\tkey"], "id1"):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                apple.case_audit(
                    {
                        "cases": {
                            "h2o_groupby/q1": dict(entry, alignment_keys=keys)
                        }
                    },
                    "h2o_groupby",
                    "base",
                    "q1",
                    {path: "hash"},
                )

    def test_derived_worker_pin_cannot_certify_another_adapter(self):
        path = "benchmarks/suites/tpcds.mojo"
        entry = dict(
            workload_kind="canonical",
            execution_boundary="gpu_collects",
            source_path=path,
            source_sha256="canonical",
            metal_derived_source_sha256="adapted",
            whole_query_gpu_certificate=False,
            alignment_keys=["key"],
            order_keys=["key"],
            audit_reason="Reviewed canonical and derived materialization boundaries",
        )
        metadata = {"cases": {"tpcds/q24": entry}}
        valid = apple.case_audit(
            metadata,
            "tpcds",
            "base",
            "q24",
            {path: "canonical"},
            {"metal_tpcds.mojo": "adapted"},
        )
        self.assertEqual(valid["execution_boundary"], "gpu_collects")
        for derived in (None, {}, {"metal_tpcds.mojo": "old"}):
            stale = apple.case_audit(
                metadata, "tpcds", "base", "q24", {path: "canonical"}, derived
            )
            self.assertEqual(stale["execution_boundary"], "unknown")
            self.assertEqual(stale["alignment_keys"], [])
            self.assertEqual(stale["order_keys"], [])
            self.assertFalse(stale["whole_query_gpu_certificate"])
        legacy = dict(entry, execution_boundary="hybrid")
        legacy.pop("metal_derived_source_sha256")
        unchanged = apple.case_audit(
            {"cases": {"tpcds/q24": legacy}},
            "tpcds",
            "base",
            "q24",
            {path: "canonical"},
            {"metal_tpcds.mojo": "adapted"},
        )
        self.assertEqual(unchanged["execution_boundary"], "hybrid")

    def test_only_floating_cells_are_compared_with_tolerance(self):
        source = (ROOT / "benchmarks/metal/metal_suite_common.mojo").read_text()
        self.assertIn("float_tolerance_match", source)
        self.assertIn("actual.sort(actual.columns()).equals(canonical)", source)
        self.assertIn('print("match\\t"', source)
        diagnostics = (
            ROOT / "benchmarks/metal/metal_suite_diagnostics.mojo"
        ).read_text()
        self.assertIn("FLOAT_TOLERANCE = 1e-6", diagnostics)
        # The rule is bench_suites._close; keep the two in step.
        self.assertIn(
            "abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))",
            (ROOT / "benchmarks/tools/bench_suites.py").read_text(),
        )

    def test_a_match_kind_is_required_and_validated(self):
        base = (
            "coverage\tq1\tok\t\nordered_equal\tTrue\ncollections\t1\n"
            "runtime_audit\tno_marker\n"
        )
        with self.assertRaises(ValueError):
            apple.parse_coverage(base, "q1")
        with self.assertRaises(ValueError):
            apple.parse_coverage(base + "match\tclose\n", "q1")
        self.assertEqual(
            apple.parse_coverage(base + "match\texact\n", "q1")["match"], "exact"
        )


class MetalExecutionAudit(unittest.TestCase):
    def test_completion_requires_actual_work_and_consistent_counters(self):
        self.assertEqual(
            apple.validate_pipeline(pipeline())["gpu_completed_launches"], 2
        )
        for change in (
            dict(gpu_launches=0, gpu_completed_launches=0),
            dict(gpu_completed_launches=3),
            dict(gpu_completed_launches=1),
            dict(gpu_launches=True),
            dict(peak_reserved_bytes=-1),
            dict(peak_reserved_bytes=True),
            dict(result_device="cpu"),
            dict(device_status="cpu"),
            dict(result_used="True"),
            dict(phase_timing_kind="device_elapsed"),
            dict(context_wall_ms=-1),
            dict(synchronize_wall_ms=float("nan")),
            dict(node=2),
            dict(executions=0),
            dict(plan_id=-1),
            dict(plan_id=2),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                apple.validate_pipeline(pipeline(**change))

    def test_cpu_retry_keeps_completed_gpu_attempt_separate(self):
        failed = pipeline(
            device_status="failed",
            result_device="none",
            result_used=False,
            fallback_reason="data_fault",
        )
        cpu = pipeline(
            execution_attempt=1,
            result_device="cpu",
            device_status="cpu_fallback",
            fallback_reason="data_fault_adjudication",
            gpu_launches=0,
            gpu_completed_launches=0,
        )
        result = apple.summarize_execution(
            [dict(status="cpu", pipelines=[failed, cpu])], 1
        )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["gpu_completed_calls"], 1)
        self.assertEqual(result["gpu_result_calls"], 0)
        self.assertEqual(result["cpu_fallback_calls"], 1)
        self.assertFalse(result["whole_query_gpu_certificate"])

    def test_empty_and_hybrid_results_are_not_gpu_certificates(self):
        host = pipeline(
            device_status="no_device_work",
            result_device="host",
            gpu_launches=0,
            gpu_completed_launches=0,
        )
        result = apple.summarize_execution(
            [dict(status="no_device_work", pipelines=[host])], 1
        )
        self.assertEqual(result["gpu_result_calls"], 0)
        self.assertEqual(result["no_device_work_calls"], 1)
        producer = pipeline(
            node=0,
            pipeline=0,
            operator="FILTER",
            result_device="cpu",
            device_status="cpu",
            gpu_launches=0,
            gpu_completed_launches=0,
        )
        hybrid = apple.summarize_execution(
            [dict(status="gpu_observed", pipelines=[producer, pipeline()])], 1
        )
        self.assertEqual(hybrid["gpu_result_calls"], 1)
        self.assertEqual(hybrid["cpu_compute_calls"], 1)

    def test_admission_recomputes_evidence_and_rejects_missing_or_forged_records(
        self,
    ):
        valid = evidence(apple)
        self.assertTrue(apple.verified_summary(valid, 2))
        self.assertFalse(apple.verified_summary(valid, 3))
        for change in (
            dict(gpu_result_calls=3),
            dict(calls=[]),
            dict(whole_query_gpu_certificate=True),
        ):
            self.assertFalse(apple.verified_summary(dict(valid, **change), 2))
        duplicate = copy.deepcopy(valid)
        duplicate["calls"][0]["pipelines"].append(pipeline(query_id=0))
        self.assertFalse(apple.verified_summary(duplicate, 2))
        legacy = apple.summarize_execution([dict(status="no_marker", pipelines=[])], 1)
        self.assertEqual(legacy["status"], "incomplete")
        with self.assertRaises(ValueError):
            apple.summarize_execution(
                [dict(status="cpu_only", pipelines=[pipeline()])], 1
            )

    def test_protocol_binds_pipeline_records_to_each_collection(self):
        output = (
            "runtime_pipeline\t" + json.dumps(pipeline()) + "\n"
            "runtime_audit\tgpu_observed\ncollections\t1\nordered_equal\tTrue\n"
            "match\texact\ncoverage\tq1\tok\t\n"
        )
        result = apple.parse_coverage(output, "q1")
        self.assertTrue(apple.verified_summary(result["runtime_execution"], 1))
        with self.assertRaises(ValueError):
            apple.parse_coverage(
                output.replace("runtime_audit\tgpu_observed\n", ""), "q1"
            )


def fixture_schema(engine="cpu", repetition=0):
    return dict(
        format="dataframe-answer-schema-v1",
        engine=engine,
        repetition=repetition,
        rows=3,
        columns=[
            dict(
                index=i,
                name=name,
                dtype=dict(
                    name=dtype, encoded="P" + str(len(dtype)) + ":" + dtype
                ),
            )
            for i, (name, dtype) in enumerate(
                [("URL\tname", "string"), ("key", "int64"), ("f32", "float32")]
            )
        ],
    )


class AnswerExports(unittest.TestCase):
    def test_complete_typed_independent_parquet_fixture(self):
        try:
            import polars as pl
        except ImportError:
            self.skipTest(
                "Independent Parquet fixture requires the oracle environment"
            )
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "answer"
            source = pl.DataFrame(
                {
                    "URL\tname": pl.Series(
                        ["https://example/" + "λ" * 300, None, 'quote"\nline'],
                        dtype=pl.String,
                    ),
                    "key": pl.Series(
                        [9223372036854775807, -1, None], dtype=pl.Int64
                    ),
                    "f32": pl.Series([1.25, None, -0.5], dtype=pl.Float32),
                }
            )
            path = str(prefix) + "-cpu-0.parquet"
            source.write_parquet(path)
            schema_path = str(prefix) + "-cpu-0.schema.json"
            Path(schema_path).write_text(
                json.dumps(fixture_schema(), ensure_ascii=False)
            )
            payload = dict(
                engine="cpu",
                repetition=0,
                status="written",
                path=path,
                schema_path=schema_path,
            )
            observed = apple.collect_exports(
                [apple.parse_export(json.dumps(payload))], prefix, 1
            )
            self.assertEqual(observed[0]["status"], "written")
            self.assertEqual(
                pl.read_parquet(path).to_dicts(), source.to_dicts()
            )
            self.assertEqual(pl.read_parquet(path).schema, source.schema)
            self.assertEqual(
                observed[0]["original_schema"]["columns"][0]["name"],
                "URL\tname",
            )
            self.assertEqual(len(observed[0]["sha256"]), 64)
            self.assertEqual(observed[1]["status"], "not_observed")

    def test_wrong_answer_cannot_be_promoted_by_exports(self):
        payload = dict(
            engine="metal",
            repetition=0,
            status="unavailable",
            path="p",
            schema_path="s",
            error="no writer",
        )
        result = apple.parse_coverage(
            "answer_export\t"
            + json.dumps(payload)
            + "\ncoverage\tq38\twrong_answer\tfull result differs\n",
            "q38",
        )
        self.assertEqual(result["status"], "wrong_answer")
        self.assertEqual(result["answer_exports"][0]["status"], "unavailable")

    def test_unowned_duplicate_and_unexpected_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "answer"
            record = dict(
                engine="cpu",
                repetition=0,
                status="unavailable",
                path=str(prefix) + "-cpu-0.parquet",
                schema_path=str(prefix) + "-cpu-0.schema.json",
                error="writer missing",
            )
            self.assertEqual(
                apple.collect_exports([record], prefix, 2)[0]["status"], "unavailable"
            )
            for records in (
                [record, record],
                [dict(record, path="/unowned.parquet")],
                [dict(record, engine="metal", repetition=99)],
            ):
                with self.assertRaises(ValueError):
                    apple.collect_exports(records, prefix, 2)

    def test_missing_or_invalid_schema_stays_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "answer"
            record = dict(
                engine="cpu",
                repetition=0,
                status="written",
                path=str(prefix) + "-cpu-0.parquet",
                schema_path=str(prefix) + "-cpu-0.schema.json",
            )
            self.assertEqual(
                apple.collect_exports([record], prefix, 1)[0]["status"], "unavailable"
            )
            Path(record["schema_path"]).write_text(
                json.dumps(dict(fixture_schema(), rows=-1))
            )
            self.assertEqual(
                apple.collect_exports([record], prefix, 1)[0]["status"], "unavailable"
            )

    def test_malformed_protocol_and_fractional_repetition_rejected(self):
        for value in (
            {},
            dict(
                engine=[],
                repetition=0,
                status="written",
                path="p",
                schema_path="s",
            ),
            [],
            dict(
                engine="cpu",
                repetition=0.5,
                status="written",
                path="p",
                schema_path="s",
            ),
        ):
            with self.assertRaises(ValueError):
                apple.parse_export(json.dumps(value))

    def test_exports_follow_timing_and_precede_query_comparisons(self):
        text = (ROOT / "benchmarks/metal/metal_suite_common.mojo").read_text()
        self.assertLess(
            text.index("elapsed +="),
            text.index('export_answer(actual, "metal", repetition)'),
        )
        self.assertLess(
            text.index('export_answer(actual, "metal", repetition)'),
            text.index("ordered_equal &= actual.equals(expected)"),
        )
        helper = (
            ROOT / "benchmarks/metal/metal_suite_answer_exports.mojo"
        ).read_text()
        self.assertIn("write_parquet(frame, path)", helper)
        self.assertNotIn(".sort(", helper)
        self.assertNotIn(".head(", helper)
        self.assertNotIn(".cast(", helper)


def coverage_case(query, variant="base", status="ok", rows=1):
    return dict(
        suite="example",
        query=query,
        variant=variant,
        status=status,
        reason="",
        output_rows=rows,
        ordered_equal=True,
        collections=2,
    )


def coverage_receipt(cases):
    return {
        "format": "dataframe-metal-suite-coverage-v1",
        "provenance": {
            "engine_revision": "a" * 40,
            "implementation": "mojo",
            "engine_status": "",
            "mojo": "fixture",
            "threads": 8,
            "scale": "smoke",
            "repetitions": 2,
            "driver_sha256": "driver",
            "comparison": "exact",
            "original_source_sha256": {"query.mojo": "source"},
        },
        "cases": cases,
    }


class CoverageReceipts(unittest.TestCase):
    def test_stale_execution_audit_fails_closed(self):
        metadata = {
            "cases": {
                "example/q1": {
                    "workload_kind": "canonical",
                    "execution_boundary": "gpu_collects",
                    "source_path": "query.mojo",
                    "source_sha256": "old",
                    "audit_reason": "reviewed",
                }
            }
        }
        self.assertEqual(
            apple.execution_audit(coverage_case("q1"), {"query.mojo": "new"}, metadata)[
                "execution_boundary"
            ],
            "unknown",
        )

    def test_embedded_audit_is_preserved_instead_of_current_registry(self):
        c = coverage_case("q1")
        c["execution_audit"] = dict(
            workload_kind="canonical",
            execution_boundary="hybrid",
            source_path="query.mojo",
            source_sha256="source",
            audit_reason="measured adapter boundary",
        )
        current = {
            "cases": {
                "example/base/q1": dict(
                    c["execution_audit"], execution_boundary="gpu_collects"
                )
            }
        }
        selected = apple.execution_audit(c, {"query.mojo": "source"}, current)
        self.assertEqual(selected["execution_boundary"], "hybrid")
        self.assertEqual(selected["audit_reason"], "measured adapter boundary")
        c["execution_audit"] = {"execution_boundary": "hybrid"}
        with self.assertRaises(ValueError):
            apple.execution_audit(c, {"query.mojo": "source"}, current)

    def test_measured_audit_and_canonical_derived_identity(self):
        c = coverage_case("q1")
        entry = dict(
            workload_kind="canonical",
            execution_boundary="gpu_collects",
            source_path="query.mojo",
            source_sha256="canonical",
            metal_derived_source_sha256="new worker",
            audit_reason="typed insertion proof",
            whole_query_gpu_certificate=False,
            alignment_keys=["key"],
        )
        metadata = {"cases": {"example/base/q1": entry}}
        observed = apple.execution_audit(
            c,
            {"query.mojo": "canonical"},
            metadata,
            {"metal_query.mojo": "new worker"},
        )
        self.assertEqual(observed["execution_boundary"], "gpu_collects")
        for derived in ({}, {"metal_query.mojo": "old worker"}):
            unknown = apple.execution_audit(
                c, {"query.mojo": "canonical"}, metadata, derived
            )
            self.assertEqual(unknown["execution_boundary"], "unknown")
            self.assertEqual(unknown["alignment_keys"], [])
        c["execution_audit"] = dict(
            entry,
            execution_boundary="hybrid",
            metal_derived_source_sha256="old worker",
        )
        historical = apple.execution_audit(
            c,
            {"query.mojo": "canonical"},
            metadata,
            {"metal_query.mojo": "old worker"},
        )
        self.assertEqual(historical["execution_boundary"], "hybrid")
        self.assertFalse(historical["whole_query_gpu_certificate"])

    def test_duplicate_dirty_mixed_revision_and_partial_success_are_rejected(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "one.json", Path(tmp) / "two.json"
            original = coverage_receipt([coverage_case("q1")])
            first.write_text(json.dumps(original))
            second.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                apple.load_receipts([first, second])
            altered = copy.deepcopy(original)
            altered["provenance"]["engine_revision"] = "b" * 40
            second.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "Mixed measurement"):
                apple.load_receipts([first, second])
            altered = copy.deepcopy(original)
            altered["provenance"]["engine_status"] = " M dataframe/frame.mojo"
            second.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "Dirty"):
                apple.load_receipts([second])
            altered = copy.deepcopy(original)
            del altered["cases"][0]["ordered_equal"]
            second.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "lacks comparison"):
                apple.load_receipts([second])


def protocol():
    result = ""
    for phase, count in (("cold", 1), ("warmup", 1), ("warm", 3)):
        for index in range(count):
            result += f"sample\t{phase}\t{index}\t{index + 1}\nanswer\t{phase}\t{index}\t1\t3.0\tv\n"
    return result + "outcome\tok\t\n"


class ApplePerformanceCollector(unittest.TestCase):
    def test_shared_worker_build_uses_selected_engine_and_records_launcher(self):
        with tempfile.TemporaryDirectory() as folder:
            # The driver resolves the engine path. macOS aliases /var to /private/var.
            workspace = Path(folder).resolve()
            engine = workspace / "engine"
            launcher = engine / "scripts/native_build.py"
            launcher.parent.mkdir(parents=True)
            launcher.write_text("# test engine launcher\n")
            output = workspace / "results.json"

            def compile_worker(command, *, check):
                self.assertTrue(check)
                self.assertEqual(
                    command[:3], [sys.executable, str(launcher), "build"]
                )
                self.assertEqual(command[3:5], ["-I", str(engine)])
                Path(command[-1]).write_bytes(b"worker")

            arguments = [
                "--engine-tree",
                str(engine),
                "--output",
                str(output),
                "--suites",
                "h2o_groupby",
                "--build-only",
                "--shared-engine",
            ]
            with (
                patch.object(apple.platform, "system", return_value="Darwin"),
                patch.object(apple.platform, "machine", return_value="arm64"),
                patch.object(
                    apple, "engine_identity", return_value={"status": ""}
                ),
                patch.object(apple, "command", return_value="Mojo version"),
                patch.object(
                    apple.subprocess, "run", side_effect=compile_worker
                ),
            ):
                apple.timing_main(arguments)
            receipt = json.loads(
                (workspace / "results.work/performance-build.json").read_text()
            )
            self.assertEqual(
                receipt["worker_build"],
                {
                    "mode": "shared_engine",
                    "driver_sha256": apple.sha(launcher),
                },
            )
            self.assertEqual(list(receipt["binaries"]), ["h2o"])

    def test_complete_answer_protocol_binds_every_phase(self):
        with tempfile.TemporaryDirectory() as folder:
            records = [
                export_fixture(repetition=i, directory=folder) for i in range(5)
            ]
            output = (
                "".join(
                    "complete_answer\tq1\t" + json.dumps(record) + "\n"
                    for record in records
                )
                + protocol()
            )
            run = dict(
                apple.parse_timing(
                    output, 3, 1, answer_directory=folder, query="q1"
                ),
                suite="h2o_groupby",
                query="q1",
            )
            self.assertEqual(
                [
                    (s["phase"], s["index"], s["complete_answer"]["repetition"])
                    for s in run["samples"]
                ],
                [
                    ("cold", 0, 0),
                    ("warmup", 0, 1),
                    ("warm", 0, 2),
                    ("warm", 1, 3),
                    ("warm", 2, 4),
                ],
            )
            reference = dict(status="ok", oracles=[export_fixture(oracle=True)])
            self.assertEqual(
                apple.oracle_checks(run, reference)["status"], "matches"
            )
            run["samples"][-1].pop("complete_answer")
            self.assertEqual(
                apple.oracle_checks(run, reference)["status"], "unverified"
            )

    def test_rotated_order_retains_every_case_engine_round(self):
        cases = [dict(query="q1"), dict(query="q2")]
        plan = apple.schedule(cases, 3)
        self.assertEqual(len(plan), 12)
        self.assertEqual(
            [(r["query"], r["engine"]) for r in plan[:4]],
            [("q1", "cpu"), ("q1", "metal"), ("q2", "metal"), ("q2", "cpu")],
        )
        self.assertEqual([r["engine"] for r in plan[4:6]], ["metal", "cpu"])
        self.assertEqual(cases, [dict(query="q1"), dict(query="q2")])

    def test_join_holdout_requires_full_samples_identity_and_completed_work(self):
        identity = {"workers": 4}
        end = dict(identity=identity, calibration_status="Metal calibration identity matches")
        row = dict(used=1, device="metal", status="completed", completed=2,
                   operator="join", reason="", waits=1, upload=8, download=16, peak=1024)

        def parse(record=row, receipt=end, samples="100\n80\n70\n"):
            return apple.parse_join_holdout(
                samples + json.dumps(record) + "\n" + json.dumps(receipt), identity, 2
            )

        self.assertEqual(parse()["warm_ns"], [80, 70])
        self.assertEqual(parse(dict(row, device="cpu", completed=0))["cold_ns"], 100)
        for change in (dict(record=dict(row, completed=0)), dict(record=dict(row, used=0)),
                       dict(record=dict(row, peak=-1)), dict(record=dict(row, waits=False)),
                       dict(receipt=dict(end, identity={})), dict(samples="100\n80\n")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse(**change)

    def test_join_holdouts_rotate_engines_and_keep_failures(self):
        args = Mock(threads=4, rounds=1, reps=2, timeout=30, calibration=Path("profile"))
        failure = dict(status="process_failed", stderr="wrong pair")
        with patch.object(apple, "execute", return_value=failure) as execute:
            runs = apple.join_holdouts(Path("worker"), args, {})
        self.assertEqual(len(runs), 6)
        self.assertEqual({(run["engine"], run["fanout"]) for run in runs},
                         {(e, f) for e in apple.CALIBRATED_ENGINES for f in (1, 16)})
        self.assertTrue(all(run["reason"] == "wrong pair" for run in runs))
        self.assertEqual({call.args[0][1] for call in execute.call_args_list},
                         {"accel", "cpu", "auto"})

    def test_calibrated_schedule_rotates_all_three_engines(self):
        plan = apple.schedule([dict(query="q1")], 3, apple.CALIBRATED_ENGINES)
        self.assertEqual([r["engine"] for r in plan],
                         ["cpu", "metal", "auto", "metal", "auto", "cpu",
                          "auto", "cpu", "metal"])

    def test_calibrated_worker_requires_matching_runtime_identity(self):
        identity = {"runtime_build_id": "test", "workers": 8}
        receipt = {"identity": identity, "status": "Metal calibration identity matches"}
        line = "calibration\t" + json.dumps(receipt)
        self.assertTrue(apple.worker_identity(line, identity))
        self.assertFalse(apple.worker_identity(line + "\n" + line, identity))
        self.assertFalse(apple.worker_identity(line, dict(identity, workers=4)))
        self.assertFalse(apple.worker_identity("", identity))

    def test_placement_replay_groups_collects_by_sample_and_query(self):
        identity = {"runtime_build_id": "test", "workers": 8}
        receipt = {"identity": identity, "status": "Metal calibration identity matches"}
        stdout = protocol() + "calibration\t" + json.dumps(receipt) + "\n"
        parsed = apple.parse_timing(protocol(), 3, 1)
        records = []
        for index, sample in enumerate(parsed["samples"]):
            records.extend([
                dict(sample_phase=sample["phase"], sample_index=sample["index"]),
                pipeline(query_id=index * 2, query_status="completed"),
                pipeline(query_id=index * 2 + 1, query_status="completed"),
            ])
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.jsonl"
            def write_trace():
                trace.write_text("\n".join(map(json.dumps, records)))
            write_trace()
            with patch.object(apple, "oracle_checks", return_value={"status": "matches"}):
                raw = {"status": "completed", "stdout": stdout}
                placement, replay, receipts = apple.placement_evidence(
                    raw, trace, identity, 3, 1, Path(tmp), "pdsh", "q1", {}
                )
                self.assertEqual(placement["observed_calls"], 10)
                self.assertEqual(placement["gpu_result_calls"], 10)
                self.assertEqual(receipts, [receipt])
                self.assertEqual(len(replay["samples"]), 5)
                del records[-2:]
                write_trace()
                with self.assertRaisesRegex(ValueError, "Missing placement observations"):
                    apple.placement_evidence(
                        raw, trace, identity, 3, 1, Path(tmp), "pdsh", "q1", {}
                    )

    def test_auto_admission_requires_complete_replay_and_exact_samples(self):
        samples = apple.parse_timing(protocol(), 3, 1)["samples"]
        identity = {"runtime_build_id": "test", "workers": 8}
        receipts = [{"identity": identity, "status": "Metal calibration identity matches"}]
        oracle = {"status": "matches", "format": apple.ANSWER_POLICY}
        calls = [
            dict(status="gpu_observed", pipelines=[pipeline(query_id=index)],
                 phase=sample["phase"], index=sample["index"])
            for index, sample in enumerate(samples)
        ]
        cpu = dict(engine="cpu", round=0, status="ok", suite="pdsh", query="q1",
                   samples=samples, oracle=oracle)
        auto = dict(cpu, engine="auto", calibration_receipts=receipts,
                    placement_calibration_receipts=receipts,
                    placement=apple.summarize_execution(calls, len(samples)),
                    placement_replay=dict(cpu))
        def basis():
            return apple.auto_ratio_basis([cpu, auto], 1, 3, 1, identity, {})
        with patch.object(apple, "oracle_checks", return_value=oracle):
            self.assertEqual(basis(), "eligible_calibrated_auto")
            hidden = dict(status="cpu_only", phase="cold", index=0,
                          pipelines=[pipeline(result_device="cpu",
                                              device_status="cpu_fallback",
                                              gpu_launches=0, gpu_completed_launches=0,
                                              fallback_reason="no_accelerator_available")])
            auto["placement"] = apple.summarize_execution([hidden, *calls[1:]], len(samples))
            self.assertEqual(basis(), "accelerator_unavailable")
            auto["placement"] = apple.summarize_execution(calls, len(samples))
            auto["placement_replay"] = dict(cpu, samples=samples[:-1])
            self.assertEqual(basis(), "placement_answer_not_verified")
            auto["placement_replay"] = dict(cpu)
            auto["placement_calibration_receipts"] = []
            self.assertEqual(basis(), "calibration_identity_not_verified")

    def test_complete_samples_keep_cold_warmup_warm_separate(self):
        result = apple.parse_timing(protocol(), 3, 1)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(
            [s["phase"] for s in result["samples"]],
            ["cold", "warmup", "warm", "warm", "warm"],
        )
        self.assertEqual(result["samples"][0]["summary"]["values"], ["3.0"])
        json.dumps(result, allow_nan=False)
        nonfinite = apple.parse_timing(protocol().replace("3.0", "nan"), 3, 1)
        json.dumps(nonfinite, allow_nan=False)

    def test_protocol_never_invents_missing_or_duplicate_success(self):
        for text in (
            "",
            "outcome\tok\t\n",
            protocol() + "outcome\tok\t\n",
            protocol().replace("sample\tcold\t0\t1\n", ""),
            protocol().replace("sample\tcold\t0\t1\n", "sample\tcold\t0\t-1\n"),
            protocol().replace("sample\tcold\t0\t1\n", "sample\tcold\t0\t1\n" * 2),
            protocol().replace(
                "answer\tcold\t0\t1\t3.0\tv", "answer\tcold\t0\t1\t3.0,4.0\tv"
            ),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                apple.parse_timing(text, 3, 1)
        failed = apple.parse_timing(
            "sample\tcold\t0\t5\noutcome\texecution_failed\tresource budget exceeded\n",
            3,
            1,
        )
        self.assertEqual(failed["samples"][0]["ns"], 5)
        self.assertEqual(failed["reason"], "resource budget exceeded")

    def test_process_failure_keeps_completed_raw_collections_without_success(self):
        result = apple.parse_timing("sample\tcold\t0\t123\n", 3, 1, allow_incomplete=True)
        self.assertEqual(result["status"], "uncompleted_protocol")
        self.assertEqual(result["samples"], [dict(phase="cold", index=0, ns=123)])
        failed = apple.parse_timing(
            "sample\tcold\t0\t123\noutcome\tanswer_failed\tuntimed answer summary: memory\n",
            3,
            1,
        )
        self.assertEqual(failed["status"], "answer_failed")

    def test_staged_queries_use_existing_forced_derivation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu_forced = apple.stage(root)
            self.assertFalse(any(name.startswith("auto_") for name in cpu_forced["derived_source_sha256"]))
            receipt = apple.stage(root, apple.CALIBRATED_ENGINES)
            expected = {
                f"{prefix}_{name}.mojo"
                for prefix in ("cpu", "metal", "auto", "suite", "performance")
                for name in ("h2o", "pdsh", "tpcds", "clickbench")
            }
            expected |= {
                "suite_common.mojo",
                "metal_suite_common.mojo",
                "metal_suite_timing.mojo",
            }
            self.assertTrue(expected <= set(receipt["derived_source_sha256"]))
            self.assertEqual(
                set(receipt["derived_source_sha256"]),
                {p.name for p in root.glob("*.mojo")},
            )
            for name in ("h2o", "pdsh", "tpcds", "clickbench"):
                original = (ROOT / "benchmarks/suites" / (name + ".mojo")).read_text()
                self.assertEqual(
                    (root / ("cpu_" + name + ".mojo")).read_text(),
                    apple.derive(original, name, "cpu"),
                )
                self.assertEqual(
                    (root / ("metal_" + name + ".mojo")).read_text(),
                    apple.derive(original, name, "metal"),
                )
                self.assertEqual(
                    (root / f"auto_{name}.mojo").read_text(),
                    (root / f"metal_{name}.mojo").read_text().replace(
                        'collect(accelerator=MetalRuntime())',
                        'collect(engine="auto")',
                    ).replace("from dataframe_metal.metal import MetalRuntime\n", ""),
                )
            # These callbacks must return completed DataFrames. The plan()
            # exports of PDS-H/TPC-DS return LazyFrames and cannot be timed here.
            for name in ("pdsh", "tpcds", "clickbench"):
                wrapper = (root / f"performance_{name}.mojo").read_text()
                for engine in ("cpu", "metal", "auto"):
                    self.assertIn(
                        f"from {engine}_{name} import query as {engine}_query",
                        wrapper,
                    )
            self.assertNotIn("def main", (root / "metal_suite_timing.mojo").read_text())
            self.assertNotIn(
                "reference(", (root / "metal_suite_timing.mojo").read_text()
            )

    def test_input_preparation_covers_variants_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.parquet"
            path.write_bytes(b"literal fixture")
            with patch.object(apple.suites, "tables", return_value={"x": path}):
                plan = apple.input_plan(["h2o_groupby"], {"q1"}, "smoke")
            self.assertEqual(len(plan["cases"]), 5)
            apple.validate_input_plan(plan, ["h2o_groupby"], {"q1"}, "smoke")
            self.assertTrue(apple.inputs_unchanged(plan["cases"]))
            altered = copy.deepcopy(plan)
            altered["cases"].pop()
            with self.assertRaises(ValueError):
                apple.validate_input_plan(altered, ["h2o_groupby"], {"q1"}, "smoke")
            altered = copy.deepcopy(plan)
            altered["cases"].append(altered["cases"][0])
            with self.assertRaises(ValueError):
                apple.validate_input_plan(altered, ["h2o_groupby"], {"q1"}, "smoke")
            path.write_bytes(b"changed")
            self.assertFalse(apple.inputs_unchanged(plan["cases"]))

    def test_strict_basis_requires_matching_engine_sdk_threads_source_inputs(self):
        case = dict(
            suite="example",
            variant="base",
            query="q1",
            inputs={"x": {"sha256": "input"}},
        )
        engine = dict(revision="engine", status="")
        sources = {"benchmarks/suites/example.mojo": "source"}
        row = dict(
            case,
            status="ok",
            ordered_equal=False,
            collections=2,
            runtime_execution=evidence(apple),
            runtime_adjudication=dict(
                status="complete",
                observed_calls=2,
                cpu_adjudicated_calls=0,
                no_cpu_adjudication_marker_calls=2,
                unknown_calls=0,
                failed_calls=0,
                events=["no_marker", "no_marker"],
            ),
        )
        wrapper_path = WRAPPER
        wrapper_sha = apple.sha(ROOT / wrapper_path)
        built_driver_provenance = apple.driver_provenance()
        receipt = dict(
            provenance=dict(
                engine_revision="engine",
                engine_status="",
                mojo="sdk",
                threads=8,
                **built_driver_provenance,
                original_source_sha256={**sources, wrapper_path: wrapper_sha},
                derived_source_sha256={"metal_example.mojo": "derived"},
            ),
            cases=[row],
        )
        metadata = {
            "format": "dataframe-metal-case-metadata-v1",
            "cases": {
                "example/base/q1": {
                    "execution_boundary": "gpu_collects",
                    "workload_kind": "canonical",
                    "audit_reason": "Fixture with pinned derived worker.",
                    "source_path": "benchmarks/suites/example.mojo",
                    "source_sha256": "source",
                    "metal_derived_source_sha256": "derived",
                }
            },
        }
        self.assertEqual(
            built_driver_provenance["driver_sha256"],
            apple.sha(apple.__file__),
        )
        result = apple.strict_basis(
            case, [receipt], engine, sources, "sdk", 8, metadata
        )
        self.assertTrue(result["verified"])
        self.assertTrue(result["runtime_audit_verified"])
        for field, value in (
            ("engine_revision", "old"),
            ("mojo", "old"),
            ("threads", 4),
            ("engine_status", "dirty"),
        ):
            changed = copy.deepcopy(receipt)
            changed["provenance"][field] = value
            self.assertFalse(
                apple.strict_basis(
                    case, [changed], engine, sources, "sdk", 8, metadata
                )["verified"]
            )
        for field, value in (
            ("status", "wrong_answer"),
            ("collections", 0),
            ("ordered_equal", None),
        ):
            changed = copy.deepcopy(receipt)
            changed["cases"][0][field] = value
            self.assertFalse(
                apple.strict_basis(
                    case, [changed], engine, sources, "sdk", 8, metadata
                )["verified"]
            )
        self.assertFalse(
            apple.strict_basis(
                dict(case, inputs={"x": {"sha256": "different"}}),
                [receipt],
                engine,
                sources,
                "sdk",
                8,
                metadata,
            )["verified"]
        )
        self.assertFalse(
            apple.strict_basis(
                case,
                [receipt],
                engine,
                {"benchmarks/suites/example.mojo": "new"},
                "sdk",
                8,
                metadata,
            )["verified"]
        )
        stale_wrapper = copy.deepcopy(receipt)
        stale_wrapper["provenance"]["original_source_sha256"][wrapper_path] = "old"
        self.assertFalse(
            apple.strict_basis(
                case, [stale_wrapper], engine, sources, "sdk", 8, metadata
            )["runtime_audit_verified"]
        )
        stale_driver = copy.deepcopy(receipt)
        stale_driver["provenance"]["driver_sha256"] = apple.sha(
            ROOT / "benchmarks/tools/bench_suites.py"
        )
        self.assertFalse(
            apple.strict_basis(
                case, [stale_driver], engine, sources, "sdk", 8, metadata
            )["runtime_audit_verified"]
        )
        stale_derived = copy.deepcopy(receipt)
        stale_derived["provenance"]["derived_source_sha256"][
            "metal_example.mojo"
        ] = "old"
        stale_result = apple.strict_basis(
            case, [stale_derived], engine, sources, "sdk", 8, metadata
        )
        self.assertEqual(stale_result["execution_boundary"], "unknown")
        self.assertFalse(stale_result["runtime_audit_verified"])
        self.assertFalse(stale_result["verified"])
        missing_derived = copy.deepcopy(receipt)
        missing_derived["provenance"]["derived_source_sha256"].pop(
            "metal_example.mojo"
        )
        missing_result = apple.strict_basis(
            case, [missing_derived], engine, sources, "sdk", 8, metadata
        )
        self.assertEqual(missing_result["execution_boundary"], "unknown")
        self.assertFalse(missing_result["runtime_audit_verified"])
        old_receipt = copy.deepcopy(receipt)
        old_receipt["cases"][0].pop("runtime_execution")
        self.assertFalse(
            apple.strict_basis(
                case, [old_receipt], engine, sources, "sdk", 8, metadata
            )["verified"]
        )
        old_receipt = copy.deepcopy(receipt)
        old_receipt["cases"][0].pop("runtime_adjudication")
        self.assertFalse(
            apple.strict_basis(
                case, [old_receipt], engine, sources, "sdk", 8, metadata
            )["verified"]
        )

    def test_oracle_policy_remains_separate_from_exact_outcome(self):
        run = dict(apple.parse_timing(protocol(), 3, 1), suite="h2o_groupby", query="q1")
        self.assertEqual(
            apple.oracle_checks(
                run,
                dict(
                    status="ok",
                    summary=dict(height=1, values=[3.0], names=["v"]),
                ),
            )["status"],
            "unverified",
        )
        self.assertEqual(
            apple.oracle_checks(
                run,
                dict(
                    status="ok",
                    summary=dict(height=1, values=[4.0], names=["v"]),
                ),
            )["status"],
            "unverified",
        )
        self.assertEqual(run["status"], "ok")

    def test_ratio_admission_rejects_failed_hybrid_or_incomplete_evidence(self):
        strict = dict(
            verified=True,
            execution_boundary="gpu_collects",
            runtime_audit_verified=True,
            runtime_adjudication=dict(cpu_adjudicated_calls=0),
            runtime_execution=evidence(apple),
        )
        runs = [
            dict(
                apple.parse_timing(protocol(), 3, 1),
                engine=engine,
                round=index,
                oracle=dict(status="matches", format=apple.ANSWER_POLICY),
            )
            for index in range(3)
            for engine in ("cpu", "metal")
        ]
        self.assertTrue(
            apple.ratio_basis(runs, strict, 3, 3).startswith("eligible")
        )
        for basis in (
            dict(strict, verified=False),
            dict(strict, execution_boundary="hybrid"),
            dict(strict, runtime_audit_verified=False),
        ):
            self.assertFalse(
                apple.ratio_basis(runs, basis, 3, 3).startswith("eligible")
            )
        self.assertEqual(
            apple.ratio_basis(runs[:-1], strict, 3, 3), "incomplete_rounds"
        )
        hybrid = apple.summarize_execution([
            dict(status="gpu_observed", pipelines=[
                pipeline(),
                pipeline(node=0, pipeline=0, operator="FILTER", result_device="cpu",
                         device_status="cpu", gpu_launches=0, gpu_completed_launches=0),
            ])
        ], 1)
        self.assertEqual(
            apple.ratio_basis(runs, dict(strict, runtime_execution=hybrid), 3, 3),
            "cpu_pipeline_work_observed",
        )
        self.assertEqual(
            apple.ratio_basis(
                runs,
                dict(
                    strict,
                    runtime_adjudication=dict(cpu_adjudicated_calls=1),
                ),
                3,
                3,
            ),
            "cpu_data_fault_adjudication_observed",
        )
        for field, value in (
            ("status", "process_failed"),
            ("compiler_overlap", True),
            ("busy_host", True),
            ("oracle", dict(status="differs")),
        ):
            changed = copy.deepcopy(runs)
            changed[0][field] = value
            self.assertFalse(
                apple.ratio_basis(changed, strict, 3, 3).startswith(
                    "eligible"
                )
            )

    def test_inherited_exports_cannot_contaminate_actual_worker_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            exported = Path(tmp) / "unexpected-answer.txt"
            inherited = dict(
                DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX=str(exported),
                DATAFRAME_TRACE_PATHS="1",
                DATAFRAME_EXECUTION_REPORT="1",
                DATAFRAME_EXECUTION_TRACE="unexpected-trace.jsonl",
                DATAFRAME_METAL_PLACEMENT_TRACE="unexpected-metal-trace.jsonl",
                DATAFRAME_HANDOFF_CALIBRATION="unexpected-calibration.json",
                DATAFRAME_THREADS="99",
                BENCH_KEEP_SENTINEL="preserved",
            )
            env = apple.worker_environment(8, inherited)
            code = "import os,json; from pathlib import Path; prefix=os.getenv('DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX'); Path(prefix).write_text('contaminated') if prefix else None; print(json.dumps(dict(os.environ)))"
            worker = apple.execute([sys.executable, "-c", code], env, 5)
            self.assertEqual(worker["status"], "completed")
            observed = json.loads(worker["stdout"])
            for name in (
                "DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX",
                "DATAFRAME_TRACE_PATHS",
                "DATAFRAME_EXECUTION_REPORT",
                "DATAFRAME_EXECUTION_TRACE",
                "DATAFRAME_METAL_PLACEMENT_TRACE",
                "DATAFRAME_HANDOFF_CALIBRATION",
            ):
                self.assertNotIn(name, observed)
            self.assertFalse(exported.exists())
            self.assertEqual(observed["DATAFRAME_THREADS"], "8")
            self.assertEqual(observed["BENCH_THREADS"], "8")
            self.assertEqual(observed["BENCH_KEEP_SENTINEL"], "preserved")
            self.assertEqual(
                inherited["DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX"], str(exported)
            )

    def test_timeout_terminates_only_the_owned_worker_group(self):
        process = Mock(pid=12345, returncode=-9)
        process.communicate.side_effect = [
            subprocess.TimeoutExpired("worker", 1),
            ("partial", "error"),
        ]
        with patch.object(
            apple.subprocess, "Popen", return_value=process
        ) as start, patch.object(apple.os, "killpg") as kill:
            result = apple.execute(["worker"], {}, 1)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["stdout"], "partial")
        self.assertTrue(start.call_args.kwargs["start_new_session"])
        kill.assert_called_once_with(12345, apple.signal.SIGKILL)

    def test_oracle_runtime_version_is_observed_or_explicitly_unavailable(self):
        with patch.object(
            apple,
            "command",
            return_value='{"duckdb_version":"fixture-version","python_version":"fixture-python"}',
        ):
            self.assertEqual(
                apple.oracle_runtime_identity(),
                dict(
                    available=True,
                    duckdb_version="fixture-version",
                    python_version="fixture-python",
                ),
            )
        with patch.object(
            apple, "command", side_effect=subprocess.CalledProcessError(1, "python")
        ):
            self.assertFalse(apple.oracle_runtime_identity()["available"])

    def test_darwin_peak_memory_is_explicit_and_not_inferred_from_signal(self):
        self.assertEqual(
            apple.peak_rss("  123456 maximum resident set size\n"), 123456
        )
        self.assertIsNone(apple.peak_rss("Command terminated by signal 9\n"))
        self.assertIsNone(
            apple.peak_rss(
                "1 maximum resident set size\n2 maximum resident set size\n"
            )
        )


def hashlib_digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class CaseMetadataPins(unittest.TestCase):
    def test_pins_match_current_sources(self):
        cases = json.loads(METADATA.read_text())["cases"]
        stale = []
        for name, entry in sorted(cases.items()):
            path = ROOT / entry["source_path"]
            source = path.read_text()
            if hashlib_digest(source) != entry["source_sha256"]:
                stale.append(name + ": canonical source_sha256")
            pin = entry.get("metal_derived_source_sha256")
            if pin is not None:
                # The coverage run derives the Metal worker with the audit
                # runtime; its hash is what the report compares against.
                derived = apple.derive(
                    source, path.stem, "metal", audit_runtime=True
                )
                if hashlib_digest(derived) != pin:
                    stale.append(name + ": metal_derived_source_sha256")
        self.assertEqual(
            stale,
            [],
            "Stale pins in metal_case_metadata.json; re-verify each case's "
            "audit_reason against the current suite and update the hashes.",
        )


if __name__ == "__main__":
    unittest.main()
