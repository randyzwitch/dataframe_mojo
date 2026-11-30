"""Flat native grouped output columns, independent of input owners."""
from std.memory import bitcast
from dataframe import Column, DataType, Series
from dataframe.expr import COUNT, MEAN, MIN, MAX
from .multi_plan import ReductionOutput
from .extrema_value import float_extrema_bits
from .accelerator.faults import data_fault


struct GroupOutput(Movable):
    var output: ReductionOutput
    var dtype: DataType
    var row_count: Bool
    var narrow: List[Int32]
    var wide: List[Int64]
    var single: List[Float32]
    var double: List[Float64]
    var valid: List[Bool]

    def __init__(
        out self,
        output: ReductionOutput,
        dtype: DataType,
        row_count: Bool,
        capacity: Int = 0,
    ):
        self.output = output.copy()
        self.dtype = dtype
        self.row_count = row_count
        self.narrow = List[Int32]()
        self.wide = List[Int64]()
        self.single = List[Float32]()
        self.double = List[Float64]()
        self.valid = List[Bool]()
        if row_count or output.op == COUNT:
            self.wide.reserve(capacity)
        else:
            self.valid.reserve(capacity)
            if output.op == MEAN:
                self.double.reserve(capacity)
            elif dtype == DataType.FLOAT32:
                self.single.reserve(capacity)
            elif dtype == DataType.INT32:
                self.narrow.reserve(capacity)
            else:
                self.wide.reserve(capacity)

    def append(
        mut self,
        integer: Int128,
        floating: Float64,
        count: Int,
        minimum: Int64,
        maximum: Int64,
        numeric_count: Int,
        flags: UInt32,
        rows: Int,
    ) raises:
        var op = self.output.op
        if self.row_count or op == COUNT:
            self.wide.append(Int64(rows if self.row_count else count))
            return
        if op == MEAN:
            var total = (
                floating if self.dtype
                == DataType.FLOAT32 else integer.cast[DType.float64]()
            )
            self.double.append(total / Float64(count) if count else Float64(0))
            self.valid.append(count > 0)
            return
        var present = count >= self.output.min_count
        if op == MIN or op == MAX:
            present = numeric_count != 0
            var value = minimum if op == MIN else maximum
            if self.dtype == DataType.FLOAT32:
                self.single.append(
                    bitcast[DType.float32](
                        float_extrema_bits(value, present, flags)
                    )
                )
            elif self.dtype == DataType.INT32:
                self.narrow.append(Int32(value) if present else Int32(0))
            else:
                self.wide.append(value if present else Int64(0))
        elif self.dtype == DataType.FLOAT32:
            self.single.append(Float32(floating))
        else:
            # A sum below min_count is null even when a mean over the same
            # wide accumulator is valid. Only a returned sum must fit.
            var total = integer if present else Int128(0)
            if self.dtype == DataType.INT32:
                if total > Int128(Int32.max) or total < Int128(Int32.min):
                    raise data_fault("int32 expression sum overflow")
                self.narrow.append(total.cast[DType.int32]())
            else:
                if total > Int128(Int64.max) or total < Int128(Int64.min):
                    raise data_fault("int64 expression sum overflow")
                self.wide.append(total.cast[DType.int64]())
        self.valid.append(present)

    def finish(deinit self) raises -> Series:
        if self.row_count or self.output.op == COUNT:
            return Series(self.output.name, Column[Int64](self.wide^))
        if self.output.op == MEAN:
            return Series(
                self.output.name, Column[Float64](self.double^, self.valid)
            )
        if self.dtype == DataType.FLOAT32:
            return Series(
                self.output.name, Column[Float32](self.single^, self.valid)
            )
        if self.dtype == DataType.INT32:
            return Series(
                self.output.name, Column[Int32](self.narrow^, self.valid)
            )
        return Series(self.output.name, Column[Int64](self.wide^, self.valid))


def group_order(first: List[UInt32]) -> List[Int]:
    return group_order_words(Span(first))


def group_order_words(first: Span[UInt32, _]) -> List[Int]:
    """Order occupied slots by unsigned first row, retaining slot order on ties."""
    var order = List[Int]()
    var lowest = UInt32.max
    var highest = UInt32(0)
    for slot in range(len(first)):
        var row = first[slot]
        if row != UInt32.max:
            order.append(slot)
            lowest = min(lowest, row)
            highest = max(highest, row)

    def before(a: Int, b: Int) {imm first} -> Bool:
        return first[a] < first[b]

    # For fewer entries than a byte histogram, keep the small comparison sort.
    if len(order) < 256:
        sort[stable=True](order, before)
        return order^

    # Stable low-to-high byte passes stop at the highest differing bit.
    # Scratch scales with occupied slots even if first-row positions are sparse.
    var differing = lowest ^ highest
    var scratch = List[Int](length=len(order), fill=0)
    var shift = UInt32(0)
    while differing:
        var offsets = List[Int](length=256, fill=0)
        for slot in order:
            offsets[Int((first[slot] >> shift) & 255)] += 1
        var pos = 0
        for digit in range(256):
            var count = offsets[digit]
            offsets[digit] = pos
            pos += count
        for slot in order:
            var digit = Int((first[slot] >> shift) & 255)
            scratch[offsets[digit]] = slot
            offsets[digit] += 1
        var old = order^
        order = scratch^
        scratch = old^
        differing >>= 8
        shift += 8
    return order^
