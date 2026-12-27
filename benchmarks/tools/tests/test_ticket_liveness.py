"""Check AIR liveness on small control-flow graphs with known live sets."""

import importlib.util
from pathlib import Path
import struct
import unittest


spec = importlib.util.spec_from_file_location(
    "ticket_liveness", Path(__file__).resolve().parents[1] / "apple/ticket_liveness.py"
)
air = importlib.util.module_from_spec(spec)
spec.loader.exec_module(air)


LOOP = """
target datalayout = "e-p:64:64"
define void @kernel(i64 %0, i32 %1) {
  br label %loop
loop:
  %index = phi i64 [ %0, %2 ], [ %next, %loop ]
  call void @air.wg.barrier(i32 2, i32 1)
  %next = add i64 %index, 1
  %done = icmp eq i32 %1, 1
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
"""


class TicketLiveness(unittest.TestCase):
    def test_loop_carries_only_the_next_index_and_condition_input(self):
        metrics = air.pressure(LOOP)
        self.assertEqual(metrics["blocks"], 3)
        self.assertEqual(metrics["instructions"], 6)
        self.assertEqual(metrics["barriers"], 1)
        self.assertEqual(metrics["peak_live_values_at_barrier"], 2)
        # The branch needs %done, %next and %1. The initial %0 is dead.
        self.assertEqual(metrics["peak_live_values"], 3)
        self.assertEqual(metrics["peak_virtual_32bit_slots"], 4)
        self.assertEqual(metrics["median_virtual_32bit_slots"], 3)

    def test_widths_and_unexpected_instructions(self):
        self.assertEqual(air.slots("<3 x i32> %thread"), 3)
        self.assertEqual(air.result_width("load i32 addrspace(1)*, i32** %0"), 2)
        self.assertEqual(air.result_width("select i1 %a, i64 %b, i64 0"), 2)
        self.assertEqual(air.result_width("trunc i64 %x to i32"), 1)
        with self.assertRaises(ValueError):
            air.pressure(LOOP.replace("add i64", "unknown i64"))

    def test_invalid_control_flow(self):
        with self.assertRaises(ValueError):
            air.pressure(LOOP.replace("[ %0, %2 ]", "[ %0, %exit ]"))
        with self.assertRaises(ValueError):
            air.pressure(LOOP.replace("label %exit", "label %missing"))

    def test_extract_exactly_one_library(self):
        lib = b"MTLB" + bytes(12) + struct.pack("<Q", 28) + b"data"
        self.assertEqual(air.embedded_library(b"prefix" + lib + b"end"), lib)
        for bad in (b"", lib[:-1], lib + lib, b"MTLB"):
            with self.assertRaises(ValueError):
                air.embedded_library(bad)


if __name__ == "__main__":
    unittest.main()
