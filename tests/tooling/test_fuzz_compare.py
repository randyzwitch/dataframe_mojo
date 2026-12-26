"""Check how the fuzzer compares a result with the reference frame."""

from pathlib import Path
import decimal
import sys
import unittest
from unittest import mock

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "fuzz"))

import fuzz  # noqa: E402


class TestSameColumn(unittest.TestCase):
    def same(self, a, b):
        return fuzz.same_column(pl.Series("a", a[0], dtype=a[1]),
                                pl.Series("a", b[0], dtype=b[1]))

    def test_nulls_and_nan_equal_themselves(self):
        values = [1.5, None, float("nan"), float("inf"), -0.0]
        self.assertTrue(self.same((values, pl.Float64), (values, pl.Float64)))
        self.assertFalse(
            self.same((values, pl.Float64), ([1.5, 0.0, float("nan"), float("inf"), 0.0], pl.Float64))
        )

    def test_integer_widths_compare_by_value(self):
        self.assertTrue(self.same(([1, None, 3], pl.Int64), ([1, None, 3], pl.UInt32)))
        self.assertTrue(self.same(([2**64 - 1], pl.UInt64), ([2**64 - 1], pl.Int128)))
        self.assertFalse(self.same(([1, 2, 3], pl.Int64), ([1, 2, 4], pl.UInt8)))
        self.assertFalse(self.same(([1, None], pl.Int64), ([1, 0], pl.Int8)))

    def test_other_type_pairs_are_left_to_the_cell_walk(self):
        self.assertFalse(
            self.same(([1.5], pl.Float64), ([decimal.Decimal("1.5")], pl.Decimal(10, 2)))
        )
        self.assertFalse(self.same(([1.0], pl.Float64), ([1.0], pl.Float32)))
        self.assertFalse(self.same(([True], pl.Boolean), ([1], pl.Int8)))

    def test_nested_values(self):
        lists = [[1, None], None, []]
        self.assertTrue(
            self.same((lists, pl.List(pl.Int64)), (lists, pl.List(pl.Int64)))
        )
        self.assertFalse(
            self.same((lists, pl.List(pl.Int64)), ([[1, 2], None, []], pl.List(pl.Int64)))
        )


class TestCompare(unittest.TestCase):
    def test_equal_frames_never_reach_the_cell_walk(self):
        wide = pl.DataFrame({f"c{i}": [i, None] for i in range(3000)})
        counts = wide.cast(pl.UInt32)
        with mock.patch.object(fuzz, "norm_value", side_effect=AssertionError):
            self.assertIsNone(fuzz.compare(wide, wide.clone(), True))
            self.assertIsNone(fuzz.compare(wide, counts, False))
            self.assertIsNone(fuzz.compare(wide, counts, True, ["c0"], True))

    def test_schema_is_read_once_per_frame(self):
        # A frame builds its schema on each request; one request per column
        # made a result with thousands of columns take minutes.
        frame = pl.DataFrame({f"c{i}": [1.0] for i in range(50)})
        other = frame.with_columns(pl.col("c7") + 1e-9)
        reads = []
        original = pl.DataFrame.schema.fget

        def counted(self):
            reads.append(1)
            return original(self)

        with mock.patch.object(pl.DataFrame, "schema", property(counted)):
            self.assertIsNone(fuzz.compare(frame, other, True))
        self.assertLess(len(reads), 20)

    def test_ordered_walk_covers_only_columns_that_differ(self):
        expected = pl.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0], "c": ["x", "y", "z"]})
        close = expected.with_columns(pl.col("b") * (1 + 1e-9))
        walked = []
        original = fuzz.values_equal

        def counted(a, b, rtol=fuzz.RTOL):
            walked.append((a, b))
            return original(a, b, rtol)

        with mock.patch.object(fuzz, "values_equal", counted):
            self.assertIsNone(fuzz.compare(expected, close, True))
        self.assertEqual(len(walked), 3)

    def test_first_difference_reports_the_whole_rows(self):
        expected = pl.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0], "c": ["x", "y", "z"]})
        got = expected.with_columns(pl.Series("b", [1.0, 2.5, 3.5]))
        self.assertEqual(
            fuzz.compare(expected, got, True),
            "row 1 column 'b': expected 2.0, got 2.5\n"
            "  expected row (2, 2.0, 'y')\n  got row      (2, 2.5, 'y')",
        )
        self.assertEqual(
            fuzz.compare(expected, got, False),
            "row 1 (sorted) column 'b': expected 2.0, got 2.5\n"
            "  expected row (2, 2.0, 'y')\n  got row      (2, 2.5, 'y')",
        )

    def test_rows_in_another_order_match_as_a_multiset(self):
        expected = pl.DataFrame({"a": [1, 2, 3], "b": [0.5, None, 1.5]})
        got = expected.reverse()
        self.assertIsNone(fuzz.compare(expected, got, False))
        self.assertIn("row 0 column 'a'", fuzz.compare(expected, got, True))

    def test_sort_keys_are_checked_in_order(self):
        expected = pl.DataFrame({"k": [1, 1, 2], "v": ["a", "b", "c"]})
        tied = pl.DataFrame({"k": [1, 1, 2], "v": ["b", "a", "c"]})
        moved = pl.DataFrame({"k": [1, 2, 1], "v": ["a", "c", "b"]})
        self.assertIsNone(fuzz.compare(expected, tied, False, ["k"]))
        self.assertEqual(
            fuzz.compare(expected, moved, False, ["k"]),
            "sort key 'k' row 1: expected 1, got 2",
        )

    def test_tolerances_and_types(self):
        expected = pl.DataFrame({"x": [100.0, None]})
        self.assertIsNone(fuzz.compare(expected, expected.with_columns(pl.col("x") * (1 + 1e-7)), True))
        self.assertIn("column 'x'", fuzz.compare(expected, expected.with_columns(pl.col("x") * (1 + 1e-4)), True))
        as_decimal = expected.with_columns(pl.col("x").cast(pl.Decimal(10, 2)))
        self.assertIsNone(fuzz.compare(expected, as_decimal, True))
        self.assertIn("dtype of 'x'", fuzz.compare(expected, expected.cast(pl.String), True))
        self.assertIn("height", fuzz.compare(expected, expected.head(1), True))
        self.assertIn("columns differ", fuzz.compare(expected, expected.rename({"x": "y"}), True))


if __name__ == "__main__":
    unittest.main()
