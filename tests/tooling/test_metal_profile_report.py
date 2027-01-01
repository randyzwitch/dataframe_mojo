from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from metal_profile_report import HEADER, summarize


class ProfileReportTests(unittest.TestCase):
    source = '''
    fails += check("lag", query)
    fails += check(
        "retag_cpu", retag, False
    )
    fails += empty_parity("lag", empty)
    '''
    rows = [
        HEADER,
        "lag True 0 metal completed 2 2 ",
        "retag_cpu True 0 cpu cpu_fallback 0 0 unsupported_operator_or_dtype",
        "empty lag True",
    ]

    def test_counts_root_results_and_keeps_empty_checks_separate(self):
        self.assertEqual(summarize(self.source, self.rows), {
            "queries": 2,
            "metal_results": 1,
            "cpu_results": 1,
            "cpu_reasons": {"retag_cpu": "unsupported_operator_or_dtype"},
            "completed_launches": 2,
            "empty_checks": 1,
        })

    def test_rejects_incomplete_and_duplicate_observations(self):
        for rows in (
            self.rows[1:],
            self.rows[:-1],
            self.rows + self.rows[1:2],
            self.rows + self.rows[-1:],
            self.rows + ["extra True 0 metal completed 1 1"],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(self.source, rows)
        with self.assertRaises(ValueError):
            summarize(self.source + self.source, self.rows)

    def test_rejects_device_swaps_even_when_counts_match(self):
        rows = [
            HEADER,
            "lag True 0 cpu cpu_fallback 0 0 unsupported_operator_or_dtype",
            "retag_cpu True 0 metal completed 2 2",
            "empty lag True",
        ]
        with self.assertRaisesRegex(ValueError, "expected metal"):
            summarize(self.source, rows)
        with self.assertRaisesRegex(ValueError, "expected cpu"):
            summarize(self.source, [*self.rows[:2], *rows[2:]])

    def test_nested_arguments_and_comments_do_not_change_placement(self):
        source = """
        # check("ignored", query, False)
        def check(label: String, query: LazyFrame, gpu: Bool = True):
            pass

        fails += check("lag", frame.select(x.foo([1, 2], False, "a, )")),)
        fails += check(
            "retag_cpu", frame.select(x.method(")", True)),
            gpu=False,  # control
        )
        fails += empty_parity("lag", frame.slice(0, 0))
        """
        self.assertEqual(summarize(source, self.rows), summarize(self.source, self.rows))

    def test_budget_does_not_replace_device_control(self):
        source = self.source.replace("query)", "query, nonstreaming_budget=8192)")
        source = source.replace("retag, False", "retag, False, nonstreaming_budget=16384")
        self.assertEqual(summarize(source, self.rows), summarize(self.source, self.rows))
        for invalid in ("limit", "0", "-1", "True", "1+2"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "budget"):
                summarize(source.replace("8192", invalid), self.rows)

    def test_rejects_unknown_device_expression(self):
        with self.assertRaisesRegex(ValueError, "device control"):
            summarize(self.source.replace("False", "dynamic"), self.rows)

    def test_rejects_invalid_evidence(self):
        for observation in (
            "lag False 0 metal completed 2 2",
            "lag True 1 metal completed 2 2",
            "lag True 0 metal completed 2 1",
            "lag True 0 metal completed 0 0",
            "lag True 0 metal cpu_fallback 2 2",
            "lag True 0 cpu cpu_fallback 1 1",
            "lag error",
        ):
            with self.subTest(observation=observation), self.assertRaises(ValueError):
                summarize(self.source, [HEADER, observation, *self.rows[2:]])


if __name__ == "__main__":
    unittest.main()
