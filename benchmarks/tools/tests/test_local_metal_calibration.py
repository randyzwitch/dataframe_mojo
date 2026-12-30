import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apple"))
from metal_calibration import CAPTURE_WORKLOADS, WORKLOADS
from calibrate_local import audit_case, check_relational_audit, probe_device, training_grid


class LocalMetalCalibrationTest(unittest.TestCase):
    def test_bounded_training_and_independent_audits(self):
        for gib in (4, 8, 16, 192):
            sizes, audit, relational, heldout, budget = training_grid(gib << 30)
            self.assertEqual(budget, (gib << 30) // 8)
            for grid, unseen, per_row, cap in (
                (sizes, audit, 192, 100_000_000),
                (relational, heldout, 512, 1_000_000),
            ):
                self.assertGreaterEqual(len(set(grid)), 3)
                self.assertLessEqual(max(grid), min(budget // per_row, cap))
                self.assertLess(grid[-2], unseen)
                self.assertLess(unseen, grid[-1])

    def test_classification_workload_is_opt_in_and_uses_its_own_mode(self):
        self.assertNotIn("classification", WORKLOADS)
        minimum, maximum, sizes, chunks, modes = CAPTURE_WORKLOADS["classification"]
        self.assertEqual((minimum, maximum), (32, 100_000_000))
        self.assertEqual(tuple(modes), (11,))
        self.assertEqual(chunks, (1, 8))
        self.assertGreaterEqual(len(set(sizes)), 3)

    def test_filtered_ranking_is_opt_in_and_uses_separate_modes(self):
        self.assertNotIn("filtered-topk", WORKLOADS)
        grid = CAPTURE_WORKLOADS["filtered-topk"]
        self.assertEqual(grid[:-1], WORKLOADS["topk"][:-1])
        self.assertEqual(tuple(grid[-1]), (1, 2, 3))

    def test_invalid_training_grid(self):
        for options in (
            dict(sizes=[32, 32, 33]),
            dict(sizes=[32, 64, 100_000_000]),
            dict(sizes=[32, 64, 128], audit_size=64),
            dict(relational_sizes=[4097, 8191, 8192]),
            dict(relational_sizes=[4096, 8191, 16383]),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                training_grid(8 << 30, **options)

    def test_relational_audit_needs_matching_build_and_completed_observations(self):
        profile = {"identity": {"workers": 4}}
        end = dict(profile, calibration_status="Metal calibration identity matches")
        cpu = dict(rep=0, device="cpu", used=1, completed=0)
        gpu = dict(rep=1, device="metal", used=1, completed=2, status="completed")
        check_relational_audit([cpu, gpu, end], profile, 2)
        for rows in (
            [], [cpu, end], [cpu, gpu, dict(end, identity={"workers": 1})],
            [cpu, dict(gpu, completed=0), end], [cpu, dict(gpu, status="failed"), end],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                check_relational_audit(rows, profile, 2)

    def test_absent_device_stops_the_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("calibrate_local.subprocess.run"), patch(
                "calibrate_local.subprocess.check_output", return_value="absent\n"
            ):
                with self.assertRaisesRegex(ValueError, "cannot access an Apple GPU"):
                    probe_device(Path(directory))

    def test_audit_accepts_cpu_and_rejects_stale_or_changed_worker_profiles(self):
        identity = {"runtime_build_id": "identified", "device": "Apple M1", "workers": 4}
        cpu = {
            "verified": True, "ns": 100,
            "operators": [{"device": "cpu", "completed": 0,
                           "reason": "cost_model_prefers_cpu"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            profile = path / "model.json"
            profile.write_text(json.dumps({"identity": identity, "regions": {}}))

            def audit(status):
                output = "\n".join(map(json.dumps, [
                    cpu, cpu, {"calibration_status": status}, {"identity": identity},
                ]))
                with patch("calibrate_local.subprocess.check_output", return_value=output):
                    return audit_case(path / "bench", profile, 50, 0, 1, 0, 2, 10)

            result = audit("Metal calibration identity matches")
            self.assertEqual(result["cold"]["operators"][0]["device"], "cpu")
            self.assertEqual(result["warm"][0]["operators"][0]["completed"], 0)
            for field in ("runtime_build_id", "workers"):
                with self.subTest(field=field):
                    with self.assertRaisesRegex(ValueError, f"mismatch: {field}"):
                        audit(f"calibration identity mismatch: {field}")


if __name__ == "__main__":
    unittest.main()
