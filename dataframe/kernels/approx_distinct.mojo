"""Estimate distinct counts with a fixed-size cardinality sketch.

Hash values into 256 one-byte registers and retain the largest observed
leading-zero rank in each register. Estimate population from the harmonic
mean of register contributions, with a small-population correction based
on empty registers. The bounded sketch avoids storing every unique value.
"""
from std.bit import count_leading_zeros
from std.math import log
from std.memory import bitcast
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.kernels.distinct_statistics import _mix, _hash_bytes, _hash_value
from dataframe.series import Series
from dataframe.storage.string import StringColumn


# The registers a sketch lists before it holds all 256.
comptime _FEW = 16


struct CardinalitySketch(Copyable, Movable):
    """256 registers, held as a list of those set until more than
    `_FEW` are: a group that meets few values costs no allocation."""

    # The registers set so far, each its index then its rank in the low
    # byte; unused entries, at the end, are 0 (a set register's rank is not).
    var few: SIMD[DType.uint16, _FEW]
    # Every register, once `few` is full; empty before.
    var registers: List[UInt8]

    def __init__(out self):
        self.few = SIMD[DType.uint16, _FEW](0)
        self.registers = List[UInt8]()

    @always_inline
    def insert(mut self, hash: UInt64):
        self._set(
            Int(hash >> 56),
            UInt8(1 + count_leading_zeros((hash << 8) | UInt64(128))),
        )

    @always_inline
    def _set(mut self, index: Int, rank: UInt8):
        if len(self.registers) == 0:
            var entry = (UInt16(index) << 8) | UInt16(rank)
            for k in range(_FEW):
                var held = self.few[k]
                if held == 0:
                    self.few[k] = entry
                    return
                if held >> 8 == UInt16(index):
                    self.few[k] = max(held, entry)
                    return
            self.registers = self.dense()
        self.registers[index] = max(self.registers[index], rank)

    def dense(self) -> List[UInt8]:
        """Every register."""
        if len(self.registers) > 0:
            return self.registers.copy()
        var out = List[UInt8](length=256, fill=0)
        for k in range(_FEW):
            if self.few[k] != 0:
                out[Int(self.few[k] >> 8)] = UInt8(self.few[k] & 255)
        return out^

    def merge(mut self, other: Self):
        if len(other.registers) == 0:
            for k in range(_FEW):
                if other.few[k] == 0:
                    return
                self._set(Int(other.few[k] >> 8), UInt8(other.few[k] & 255))
            return
        if len(self.registers) == 0:
            self.registers = self.dense()
        var into = self.registers.unsafe_ptr()
        var add = other.registers.unsafe_ptr()
        for k in range(256):
            into[unsafe_offset=k] = max(
                into[unsafe_offset=k], add[unsafe_offset=k]
            )

    def estimate(self) -> Int:
        var zeros = 0
        var sum = Float64(0)
        for rank in self.dense():
            zeros += Int(rank == 0)
            sum += bitcast[DType.float64]((UInt64(1023) - UInt64(rank)) << 52)
        if zeros == 256:
            return 0
        var m = Float64(256)
        var estimate = (0.7213 / (1.0 + 1.079 / m)) * m * m / sum
        if estimate <= 2.5 * m and zeros > 0:
            estimate = m * log(m / Float64(zeros))
        return max(1, Int(min(Float64(UInt32.max), estimate + 0.5)))


@always_inline
def _group(grouped: Bool, groups: List[Int], row: Int) -> Int:
    return groups[row] if grouped else 0


def _wide_hash(value: Int128) -> UInt64:
    var low = UInt64(UInt128(value) & UInt128(0xFFFFFFFFFFFFFFFF))
    var high = UInt64(UInt128(value) >> 64)
    return _mix(low ^ _mix(high + UInt64(0x9E3779B97F4A7C15)))


def update_sketches(
    mut sketches: List[CardinalitySketch],
    input: Series,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
) raises:
    if input.dtype().is_categorical():
        update_sketches(
            sketches, input.cast(DataType.STRING), offset, grouped, groups
        )
        return
    comptime NULL_HASH = UInt64(0xA2B8452D38EAF631)
    comptime VALUE_SALT = UInt64(0xCB9F145237A051ED)
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if input._data.isa[Column[Scalar[D]]]():
            ref column = input._data[Column[Scalar[D]]]
            for row in range(len(input)):
                var hash = _mix(
                    _hash_value[D](column._get(row)) ^ VALUE_SALT
                ) if column._valid(row) else NULL_HASH
                sketches[_group(grouped, groups, offset + row)].insert(hash)
            return
    if input._data.isa[Column[Int128]]():
        ref column = input._data[Column[Int128]]
        for row in range(len(input)):
            var hash = _mix(
                _wide_hash(column._get(row)) ^ VALUE_SALT
            ) if column._valid(row) else NULL_HASH
            sketches[_group(grouped, groups, offset + row)].insert(hash)
        return
    if input._data.isa[StringColumn]():
        ref column = input._data[StringColumn]
        for row in range(len(input)):
            var hash = _mix(
                _hash_bytes(column._row_bytes(row)) ^ VALUE_SALT
            ) if column._valid(row) else NULL_HASH
            sketches[_group(grouped, groups, offset + row)].insert(hash)
        return
    if input._data.isa[BoolColumn]():
        ref column = input._data[BoolColumn]
        for row in range(len(input)):
            var hash = _mix(
                UInt64(column._get(row)) ^ VALUE_SALT
            ) if column._valid(row) else NULL_HASH
            sketches[_group(grouped, groups, offset + row)].insert(hash)
        return
    raise Error("approx_n_unique does not support " + input.dtype().name())
