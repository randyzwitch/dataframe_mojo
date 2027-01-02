"""Reuse aligned time intervals across overlapping extrema queries."""
from dataframe import Column, DataType, Series
from dataframe.expr import ARG_MIN, ARG_MAX, Expr
from .accelerator.gpu.dynamic_ranges import RANGE_TILE, RANGE_COUNT_BITS


def _span(start: Int, end: Int) -> Int:
    # Largest aligned power of two inside [start, end). Each interval
    # has a unique doubled midpoint 2*start + span in 1 .. 2*rows-1.
    var width = min(start & -start, RANGE_TILE) if start else RANGE_TILE
    while width > end - start:
        width >>= 1
    return width


struct RangeExtrema(Movable):
    var bounds: List[UInt32]
    var values: List[Int64]
    var positions: List[Int32]
    var largest: Bool

    def __init__(out self, rows: Int, pairs: List[UInt32], largest: Bool):
        self.largest = largest
        self.bounds = List[UInt32]()
        self.values = List[Int64](length=2 * rows, fill=0)
        self.positions = List[Int32](length=2 * rows, fill=-1)
        for i in range(0, len(pairs), 2):
            var start = Int(pairs[i])
            var end = Int(pairs[i + 1])
            while start < end:
                var width = _span(start, end)
                self.positions[2 * start + width] = -2
                start += width
        # Emit only requested intervals, in spatial order for paging.
        # The low bit of the doubled midpoint recovers the interval size.
        for slot in range(1, 2 * rows):
            if self.positions[slot] == -2:
                var width = slot & -slot
                self.bounds.append(UInt32((slot - width) // 2))
                self.bounds.append(UInt32((slot + width) // 2))

    def merge(mut self, index: Int, start: UInt32, value: Int64, word: Int64):
        if (word & ((1 << RANGE_COUNT_BITS) - 1)) == 0:
            return
        var slot = Int(self.bounds[index] + self.bounds[index + 1])
        var old = self.values[slot]
        # Pages arrive in order within an interval. Strict comparison
        # retains the first occurrence across both pages and intervals.
        if self.positions[slot] < 0 or (
            value > old if self.largest else value < old
        ):
            self.positions[slot] = Int32(start) + Int32(
                word >> RANGE_COUNT_BITS
            )
            self.values[slot] = value

    def result(
        self, measure: Expr, logical: DataType, pairs: List[UInt32]
    ) raises -> Series:
        var arg = measure._nodes[1].op in [ARG_MIN, ARG_MAX]
        var valid = List[Bool](capacity=len(pairs) // 2)
        var positions = List[UInt32]()
        var small = List[Int32]()
        var wide = List[Int64]()
        var unsigned = List[UInt64]()
        for i in range(0, len(pairs), 2):
            var start = Int(pairs[i])
            var end = Int(pairs[i + 1])
            var winner = Int32(-1)
            var best = Int64(0)
            while start < end:
                var width = _span(start, end)
                var slot = 2 * start + width
                var position = self.positions[slot]
                if position >= 0:
                    var value = self.values[slot]
                    if winner < 0 or (
                        value > best if self.largest else value < best
                    ):
                        winner = position
                        best = value
                start += width
            valid.append(winner >= 0)
            if arg:
                positions.append(
                    UInt32(winner) - pairs[i] if winner >= 0 else UInt32(0)
                )
            elif logical == DataType.UINT64:
                unsigned.append(UInt64(best ^ Int64.min))
            elif logical == DataType.INT32:
                small.append(Int32(best))
            else:
                wide.append(best)
        if arg:
            return Series(measure._name, Column[UInt32](positions^, valid))
        if logical == DataType.UINT64:
            return Series(measure._name, Column[UInt64](unsigned^, valid))
        if logical == DataType.INT32:
            return Series(measure._name, Column[Int32](small^, valid))
        var result = Series(measure._name, Column[Int64](wide^, valid))
        if logical.is_temporal():
            result = result.with_dtype(logical)
        if logical != DataType.INT64:
            return result.cast(logical)
        return result^
