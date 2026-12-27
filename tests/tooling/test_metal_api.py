from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from metal_api import render


class SignatureInventoryTests(unittest.TestCase):
    def test_existing_overload_change_affects_inventory(self):
        prefix = ("Expr", "round", "Fused")
        before = render([(*prefix, "def round(self, decimals: Int = 0)")])
        after = render([(*prefix, "def round(self, decimals: Int = 1)")])
        self.assertNotEqual(before, after)
        self.assertIn("1 qualified names and 1 signatures", before)

    def test_order_alone_does_not_change_inventory(self):
        rows = [
            ("Expr", "abs", "Fused", "def abs(self)"),
            ("Expr", "sum", "Reduction", "def sum(self)"),
        ]
        self.assertEqual(render(rows), render(list(reversed(rows))))


if __name__ == "__main__":
    unittest.main()
