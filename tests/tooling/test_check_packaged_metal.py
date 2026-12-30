"""Discovery for the optional packaged execution suite."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from check_packaged_metal import execution_contracts


class PackagedExecutionTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.path = self.root / "tests" / "public_contracts" / "test_a.mojo"
        self.path.parent.mkdir(parents=True)

    def test_discovers_by_group_and_keeps_placement_cases(self):
        self.path.write_text(
            "# contract-group: execution.backends\n"
            "def test_shared() raises:\n"
            "def helper():\n"
            "def test_other():\n"
        )
        self.path.with_name("test_b.mojo").write_text(
            "# contract-group: planner.routing\ndef test_unrelated():\n"
        )
        self.path.with_name("test_c.mojo").write_text(
            "# contract-group: execution.reporting\ndef test_reporting():\n"
        )
        cases = {"test_first": "placement", "test_shared": "tests.public_contracts.test_a"}
        self.assertEqual(execution_contracts(cases, self.root), {
            **cases,
            "test_other": "tests.public_contracts.test_a",
            "test_reporting": "tests.public_contracts.test_c",
        })
        self.assertEqual(len(cases), 2)

    def test_cannot_shadow_a_case(self):
        self.path.write_text("# contract-group: execution.modes\ndef test_same():\n")
        with self.assertRaisesRegex(ValueError, "Duplicate.*test_same"):
            execution_contracts({"test_same": "another.module"}, self.root)

    def test_cannot_silently_skip_contracts(self):
        with self.assertRaisesRegex(ValueError, "No additional"):
            execution_contracts({}, self.root)
        self.path.write_text("# contract-group: execution.lifecycle\ndef test_arg(i: Int):\n")
        with self.assertRaisesRegex(ValueError, "Unsupported.*test_arg"):
            execution_contracts({}, self.root)


if __name__ == "__main__":
    unittest.main()
