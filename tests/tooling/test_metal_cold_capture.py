"""New calibration captures cannot silently price cold GPU work as warm."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/tools"))
from bench_metal_calibration import checked_profile, invoke, validate_capture
import test_metal_calibration as existing


class MetalColdCaptureTests(unittest.TestCase):
    def records(self):
        records = existing.MetalCalibrationTests().captures()
        for record in records:
            record["first_accel_ns"] = record["accel_ns"][1] + 30_000
        second = copy.deepcopy(records)
        for record in second:
            record["key"] += ":second"
        return records + second

    def test_every_region_retains_its_measured_startup(self):
        profile = checked_profile(self.records())
        self.assertEqual(len(profile["regions"]), 2)
        self.assertTrue(all(region["startup_ns"] == 30_000 for region in profile["regions"].values()))

    def test_later_warm_only_shape_cannot_be_published(self):
        records = self.records()
        for record in records[3:]:
            del record["first_accel_ns"]
        with self.assertRaisesRegex(ValueError, "first Metal"):
            checked_profile(records)

    def test_invalid_or_unverified_first_samples_are_rejected(self):
        for value in (None, True, -1, 0, float("nan"), float("inf")):
            record = self.records()[0]
            record["first_accel_ns"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_capture(record, record["rows"])
        for field in ("verified", "direct_gpu"):
            record = self.records()[0]
            record[field] = False
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_capture(record, record["rows"])

    def test_wrong_shape_population_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "row count"):
            validate_capture(self.records()[0], 999)

    def test_unsupported_cases_remain_explicit_without_a_fabricated_cold_time(self):
        skipped = self.records()[0]
        skipped["status"] = "skipped"
        skipped["reason"] = "unsupported region"
        del skipped["first_accel_ns"]
        del skipped["rows"]
        validate_capture(skipped, 100)
        profile = checked_profile(self.records() + [skipped])
        self.assertEqual(profile["skipped"], [skipped])

    def test_invocations_are_distinct_processes_with_no_active_profile(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "capture"
            record = self.records()[0]
            binary.write_text(
                "#!" + sys.executable + "\n"
                + "import json, os, sys\n"
                + "assert sys.argv[1:] == ['capture','100','0','1','0','3']\n"
                + "assert os.environ['DATAFRAME_HANDOFF_CALIBRATION'] == ''\n"
                + "record = json.loads(" + repr(json.dumps(record)) + ")\n"
                + "record['child_pid'] = os.getpid()\n"
                + "print(json.dumps(record))\n"
            )
            binary.chmod(0o700)
            environment = dict(os.environ, DATAFRAME_HANDOFF_CALIBRATION="")
            first = invoke(binary, (100, False, 1, 0), 3, environment, 10)
            second = invoke(binary, (100, False, 1, 0), 3, environment, 10)
            self.assertNotEqual(first["child_pid"], second["child_pid"])
            self.assertNotIn(os.getpid(), (first["child_pid"], second["child_pid"]))


if __name__ == "__main__":
    unittest.main()
