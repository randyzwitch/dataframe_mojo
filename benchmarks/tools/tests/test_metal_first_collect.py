"""First-collect audit controls use real bulk coverage and separate wall times."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks/tools"))
from bench_metal_first_collect import SHAPES, legacy_coverage, phases, summarize


class FirstCollectStudyTests(unittest.TestCase):
    def setUp(self):
        self.training = []
        self.bulk = []
        self.profile = {"identity": {"device": "fixture"}, "regions": {}}
        for rows in (32, 64, 128):
            for nulls, chunks, mode in SHAPES:
                key = f"{nulls}-{chunks}-{mode}"
                case = dict(rows=rows, nulls=nulls, chunks=chunks, mode=mode)
                record = dict(
                    status="measured",
                    key=key,
                    identity=self.profile["identity"],
                    verified=True,
                    direct_gpu=True,
                    rows=rows,
                    first_accel_ns=120,
                )
                self.training.append(dict(record, capture_case=case))
                self.profile["regions"][key] = {"startup_ns": 100, "accel": {"row_ns": 20}}
                if self.bulk:
                    del record["first_accel_ns"]
                self.bulk.append(record)

    def test_reconstruct_only_cold_coverage(self):
        before = deepcopy(self.profile)
        legacy, keys = legacy_coverage(self.profile, self.training, self.bulk)
        self.assertEqual(keys, [self.bulk[0]["key"]])
        self.assertEqual(before, self.profile)
        for key, region in legacy["regions"].items():
            self.assertEqual(region["accel"], before["regions"][key]["accel"])
            self.assertEqual("startup_ns" in region, key in keys)

    def test_reject_wrong_bulk_shape_and_restarted_process(self):
        self.bulk[2]["first_accel_ns"] = 123
        with self.assertRaisesRegex(ValueError, "one legacy bulk process"):
            legacy_coverage(self.profile, self.training, self.bulk)
        del self.bulk[2]["first_accel_ns"]
        self.bulk[2]["key"] = "different shape"
        with self.assertRaisesRegex(ValueError, "Incomparable"):
            legacy_coverage(self.profile, self.training, self.bulk)

    def test_phase_totals_preserve_per_process_samples(self):
        self.assertEqual(
            phases([100, 12, 13, 10]), {"first": 100, "fourth": 10, "four_collects": 135}
        )
        ops = [{"device": "metal", "completed": 2, "status": "completed", "reason": ""}]
        observations = {
            policy: [{"operators": ops}] * 4 for policy in ["legacy", "complete", "metal"]
        }
        timings = {
            policy: [{"ns": n + off} for n in (100, 12, 13, 10)]
            for off, policy in enumerate(["cpu", "materialized", "metal", "legacy", "complete"])
        }
        trial = {"profiles": observations, "timings": timings}
        summary = summarize((96, False, 1, 0), [trial], True, [])
        self.assertEqual(summary["phases"]["four_collects"]["best_cpu_ns"], 135)
        self.assertEqual(summary["phases"]["first"]["legacy_minus_complete_ns"], -1)
        self.assertTrue(summary["forced_metal_direct_all_four"])


if __name__ == "__main__":
    unittest.main()
