from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from metal_api import render, signature_route


class SignatureInventoryTests(unittest.TestCase):
    def test_string_expression_arguments_do_not_inherit_literal_routes(self):
        for name, argument in (
            ("starts_with", "prefix"), ("ends_with", "suffix"), ("contains", "pattern"),
            ("replace", "pattern: String, value"), ("replace_all", "pattern: String, value"),
        ):
            key = "StrNamespace", name
            route = "LiteralReplace" if name.startswith("replace") else "Text"
            signature = f"def {name}(self, {argument}: Expr) -> Expr"
            expected = "RowReplace" if name.startswith("replace") else "RowText"
            self.assertEqual(signature_route(key, route, signature), expected)
            fixed = signature.replace(": Expr", ": String")
            self.assertEqual(signature_route(key, route, fixed), route)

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
