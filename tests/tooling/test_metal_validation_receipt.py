import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from metal_validation_receipt import CONTRACTS, contract_results


class MetalValidationReceiptTest(unittest.TestCase):
    def test_receipt_requires_each_contract_to_pass(self):
        identity = {"device": "Apple M1"}
        reports = ["Identity " + json.dumps(identity)]
        reports.extend(f"PASS {name}" for name in CONTRACTS)
        self.assertEqual(contract_results("\n".join(reports)), identity)

        for invalid in (
            ["absent"],
            reports[:-1],
            [*reports[:-1], f"SKIP {CONTRACTS[-1]}"],
        ):
            with self.subTest(report=invalid):
                with self.assertRaises(ValueError):
                    contract_results("\n".join(invalid))


if __name__ == "__main__":
    unittest.main()
