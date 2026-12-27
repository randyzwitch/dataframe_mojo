"""Run with the built bridge path as the first command-line argument."""
import sys
import unittest

from arrow_sql import (
    EXPECTED, EXPECTED_SCHEMA, QUERY, Frame, example, load_bridge, make_batch,
)


class ArrowSqlTest(unittest.TestCase):
    def test_copy_and_borrow_lifetimes(self):
        copied = example(BRIDGE, copy=True)
        borrowed = example(BRIDGE, copy=False)
        self.assertEqual(borrowed.to_pydict(), EXPECTED)
        self.assertTrue(borrowed.schema.equals(EXPECTED_SCHEMA))
        self.assertTrue(borrowed.equals(copied))

    def test_query_failure_and_close(self):
        batch = make_batch()
        self.assertTrue(all(column.offset == 1 for column in batch.columns))
        with Frame(BRIDGE, batch, copy=False) as frame:
            with self.assertRaisesRegex(RuntimeError, "SQL query failed"):
                frame.query("SELECT invalid FROM sales")
            self.assertEqual(frame.query(QUERY).to_pydict(), EXPECTED)
        frame.close()
        with self.assertRaisesRegex(RuntimeError, "Frame is closed"):
            frame.query(QUERY)


if __name__ == "__main__":
    BRIDGE = load_bridge(sys.argv.pop(1))
    unittest.main()
