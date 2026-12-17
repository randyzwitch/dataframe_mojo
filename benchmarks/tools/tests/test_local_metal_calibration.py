import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apple"))
from calibrate_local import audit_case, probe_device


class LocalMetalCalibrationTest(unittest.TestCase):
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
