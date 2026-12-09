"""The shared Float64 tolerance check (numeric_compare.py): the row
comparator, policy validation, and the Apple numeric audit built on them."""

import importlib.util
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


comparator = load("numeric_compare", ROOT / "benchmarks/tools/numeric_compare.py")
audit = load("bench_apple", ROOT / "benchmarks/tools/apple/bench_apple.py")


class NumericalComparisonTests(unittest.TestCase):
    def compare(self, expected, actual, *, rtol=0.0, atol=1e-9, budget=1_000_000):
        return comparator.compare_rows(expected, actual, ["key", "value"], ["value"], rtol, atol, budget)

    def test_adversarial_nontransitive_greedy_trap_finds_perfect_matching(self):
        # First expected value can match either actual; the second can match only
        # the first actual. Augmenting paths must move the first match to -0.5.
        result = self.compare([(1, 0.0), (1, 1.0)], [(1, 0.5), (1, -0.5)], atol=0.6)
        self.assertEqual(result["status"], "equal")

    def test_duplicate_multiplicity_cannot_reuse_approximate_candidate(self):
        result = self.compare([(1, 0.0), (1, 0.0)], [(1, 0.0), (1, 0.4)], atol=0.1)
        self.assertEqual(result["status"], "different")
        self.assertEqual(result["reason"], "no_tolerant_perfect_matching")

    def test_row_count_and_exact_key_differences_fail(self):
        self.assertEqual(self.compare([(1, 1.0)], [], atol=1.0)["reason"], "row_count_mismatch")
        self.assertEqual(self.compare([(1, 1.0)], [(2, 1.0)], atol=1.0)["reason"], "exact_key_mismatch")

    def test_large_integer_exact_key_is_not_rounded_through_float(self):
        large = 2**53 + 1
        result = comparator.compare_rows([(large, 1.0)], [(float(large), 1.0)], ["key", "value"], ["value"])
        self.assertEqual(result["status"], "different")

    def test_tolerant_null_nan_infinity_and_signed_zero_rules(self):
        expected = [(1, None), (2, float("nan")), (3, float("inf")), (4, -0.0)]
        actual = [(4, 0.0), (3, float("inf")), (2, float("nan")), (1, None)]
        self.assertEqual(self.compare(expected, actual)["status"], "equal")
        self.assertEqual(self.compare([(1, float("inf"))], [(1, -float("inf"))])["status"], "different")
        self.assertEqual(self.compare([(1, None)], [(1, float("nan"))])["status"], "different")

    def test_absolute_tolerance_near_zero(self):
        self.assertEqual(self.compare([(1, 1e-13)], [(1, 8e-13)], atol=1e-12)["status"], "equal")

    def test_relative_tolerance_at_large_magnitude(self):
        self.assertEqual(self.compare([(1, 1e12)], [(1, 1e12 + 500)], rtol=1e-9, atol=0)["status"], "equal")

    def test_finite_difference_outside_budget_fails(self):
        self.assertEqual(self.compare([(1, 1.0)], [(1, 1.01)], rtol=1e-6, atol=1e-6)["status"], "different")

    def test_candidate_pair_budget_exhaustion_is_unverified(self):
        result = self.compare([(1, 1.0)], [(1, 1.0)], budget=0)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["reason"], "candidate_pair_budget_exceeded")

    def test_tolerant_columns_reject_boolean_or_integer_coercion(self):
        with self.assertRaises(ValueError):
            self.compare([(1, True)], [(1, 1.0)])
        with self.assertRaises(ValueError):
            self.compare([(1, 1)], [(1, 1.0)])

    def test_exact_columns_preserve_numeric_type(self):
        result = comparator.compare_rows([(True, 1.0)], [(1, 1.0)], ["key", "value"], ["value"])
        self.assertEqual(result["status"], "different")



SOURCE_PINS = {
    "benchmarks/suites/h2o.mojo": "bba2b834539145cbd45d1751bf72ed172e94672f5328e64352c32015fbbae05c",
    "benchmarks/suites/pdsh.mojo": "f27444f0de2e128f05ed457b65fa1d1fc93ebae1f3f7eabe1dd9e306819b990e",
    "benchmarks/suites/tpcds.mojo": "14d4f9e0288dcadbb01f4c5aae341951ebb60dd011af478a35010688a8c74e68",
}


def minimal_policy(columns):
    return {
        "format": comparator.POLICY_FORMAT,
        "rtol": 1e-9,
        "atol": 1e-12,
        "comparison": "abs(a-b) <= max(atol, rtol * max(abs(a), abs(b)))",
        "source_sha256": dict(SOURCE_PINS),
        "cases": {"h2o_groupby/q3": columns},
    }


class PolicyValidationTests(unittest.TestCase):
    def test_valid_policy(self):
        self.assertEqual(comparator.validate_policy(minimal_policy(["value"]))["rtol"], 1e-9)

    def test_rejects_changed_tolerance_or_source_pin_set(self):
        policy = minimal_policy(["value"])
        policy["rtol"] = 1e-8
        with self.assertRaises(ValueError):
            comparator.validate_policy(policy)
        policy = minimal_policy(["value"])
        del policy["source_sha256"]["benchmarks/suites/pdsh.mojo"]
        with self.assertRaises(ValueError):
            comparator.validate_policy(policy)

    def test_rejects_bad_or_duplicate_column_registry(self):
        with self.assertRaises(ValueError):
            comparator.validate_policy(minimal_policy(["value", "value"]))
        with self.assertRaises(ValueError):
            comparator.validate_policy(minimal_policy([3]))

    def test_duplicate_or_missing_required_exports_fail(self):
        cpu = dict(engine="cpu", repetition=0, status="written")
        metal = dict(engine="metal", repetition=0, status="written")
        for exports in ([cpu], [cpu, metal, metal], [cpu, dict(metal, repetition=True)]):
            with self.subTest(exports=exports), self.assertRaises(audit.AuditInputError):
                audit._validate_export_identities(exports, "q3")


try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
    pq = None


@unittest.skipIf(pa is None, "PyArrow is required for end-to-end audit tests")
class NumericalAuditParquetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.answer_root = self.root / "answers"
        self.answer_root.mkdir()
        self.coverage_path = self.root / "coverage.json"
        self.policy_path = self.root / "policy.json"

    def _export(self, engine, table, dtype_name, encoded):
        stem = f"answer-{engine}-0"
        answer = self.answer_root / f"{stem}.parquet"
        sidecar = self.answer_root / f"{stem}.schema.json"
        pq.write_table(table, answer)
        descriptor = {
            "format": "dataframe-answer-schema-v1", "engine": engine, "repetition": 0,
            "rows": table.num_rows,
            "columns": [
                {"index": 0, "name": "key", "dtype": {"name": "int64", "encoded": "P5:int64"}},
                {"index": 1, "name": "value", "dtype": {"name": dtype_name, "encoded": encoded}},
            ],
        }
        sidecar.write_text(json.dumps(descriptor))
        return {
            "engine": engine, "repetition": 0, "path": str(answer), "schema_path": str(sidecar),
            "status": "written", "sha256": audit.file_sha256(answer),
            "schema_sha256": audit.file_sha256(sidecar), "original_schema": descriptor,
        }

    def _run(self, cpu_table, metal_table, dtype_name="float64", encoded="P7:float64", declared=("value",)):
        exports = [self._export("cpu", cpu_table, dtype_name, encoded), self._export("metal", metal_table, dtype_name, encoded)]
        coverage = {
            "provenance": {"evaluation": {"source_sha256": dict(SOURCE_PINS)}},
            "cases": [{"suite": "h2o_groupby", "query": "q3", "variant": "v3", "status": "wrong_answer", "answer_exports": exports}],
        }
        policy = minimal_policy(list(declared))
        self.coverage_path.write_text(json.dumps(coverage))
        self.policy_path.write_text(json.dumps(policy))
        return audit.audit_coverage(self.coverage_path, self.answer_root, self.policy_path)

    def _float_table(self, values, keys=None):
        return pa.table({"key": pa.array(keys or [1] * len(values), type=pa.int64()), "value": pa.array(values, type=pa.float64())})

    def test_float64_cpu_metal_within_policy_matches(self):
        report = self._run(self._float_table([10.0]), self._float_table([10.0 + 5e-9]))
        self.assertEqual(report["cases"][0]["comparison_status"], "tolerance_match")

    def test_decimal_registry_field_remains_exact(self):
        types = [pa.decimal128(7, 2)]
        if hasattr(pa, "decimal32"):
            types.append(pa.decimal32(7, 2))
        for typ in types:
            with self.subTest(storage=str(typ)):
                cpu = pa.table({"key": pa.array([1], type=pa.int64()), "value": pa.array([Decimal("1.00")], type=typ)})
                metal = pa.table({"key": pa.array([1], type=pa.int64()), "value": pa.array([Decimal("1.01")], type=typ)})
                report = self._run(cpu, metal, "decimal32[7,2]", "P14:decimal32[7,2]")
                self.assertEqual(report["cases"][0]["tolerant_columns"], [])
                self.assertEqual(report["cases"][0]["comparison_status"], "different")

    def test_decimal_precision_mismatch_is_rejected(self):
        table = pa.table({"key": pa.array([1], type=pa.int64()), "value": pa.array([Decimal("1.00")], type=pa.decimal128(8, 2))})
        with self.assertRaisesRegex(audit.AuditInputError, "physical dtype"):
            self._run(table, table, "decimal32[7,2]", "P14:decimal32[7,2]")

    def test_physical_schema_mismatch_fails_closed(self):
        cpu = self._float_table([1.0])
        metal = pa.table({"key": pa.array([1], type=pa.int64()), "value": pa.array([1.0], type=pa.float32())})
        with self.assertRaisesRegex(audit.AuditInputError, "physical dtype"):
            self._run(cpu, metal)

    def test_parquet_hash_tampering_fails_closed(self):
        self._run(self._float_table([1.0]), self._float_table([1.0]))
        export_path = self.answer_root / "answer-metal-0.parquet"
        with export_path.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(audit.AuditInputError, "Parquet hash"):
            audit.audit_coverage(self.coverage_path, self.answer_root, self.policy_path)

    def test_duplicate_float_rows_preserve_multiplicity(self):
        cpu = self._float_table([1.0, 1.0], [1, 1])
        metal = self._float_table([1.0, 1.0 + 1e-4], [1, 1])
        report = self._run(cpu, metal)
        self.assertEqual(report["cases"][0]["comparisons"][0]["comparison_status"], "different")

    def test_changed_suite_source_fails_closed(self):
        self._run(self._float_table([1.0]), self._float_table([1.0]))
        receipt = json.loads(self.coverage_path.read_text())
        receipt["provenance"]["evaluation"]["source_sha256"]["benchmarks/suites/h2o.mojo"] = "0" * 64
        self.coverage_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(audit.AuditInputError, "source hash"):
            audit.audit_coverage(self.coverage_path, self.answer_root, self.policy_path)


if __name__ == "__main__":
    unittest.main()
