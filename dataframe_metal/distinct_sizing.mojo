"""Size the independent group and value hash tables from a bounded row sample."""
from std.bit import next_power_of_two
from std.collections import Dict
from std.memory import bitcast
from std.random.philox import Random
from dataframe import AnyValue, DataFrame, DataType, Series
from .accelerator.gpu.distinct_value import distinct_canonical
from .distinct_layout import MAX_DISTINCT_CAPACITY
from .group_layout import GENERAL_TABLE_LIMIT, GROUP_CAPACITY_FAULT
from .group_properties import GroupSample


struct _RowSample(Movable):
    """Read increasing row positions, reusing each physical chunk view."""

    var source: Series
    var part: Series
    var start: Int
    var end: Int

    def __init__(out self, var source: Series):
        self.start = 0
        self.end = 0 if source.is_chunked() else len(source)
        self.part = source.copy()
        self.source = source^

    def get(mut self, row: Int) raises -> AnyValue:
        if row >= self.end:
            var current = self.source._chunk_at(row)
            self.start = row - current[1]
            self.part = current[0].copy()
            self.end = self.start + len(self.part)
        return self.part.get(row - self.start)


struct _SampleFrequencies:
    var singles: Int
    var doubles: Int

    def __init__(out self):
        self.singles = 0
        self.doubles = 0

    @always_inline
    def observe(mut self, mut frequency: UInt8):
        # Cardinality estimation only distinguishes one, two and three or more.
        if frequency < 3:
            frequency += 1
            self.singles += Int(frequency == 1) - Int(frequency == 2)
            self.doubles += Int(frequency == 2) - Int(frequency == 3)

    def estimate(self, observed: Int, samples: Int, rows: Int) -> Int:
        if samples == rows:
            return observed
        if self.singles == samples:
            return rows
        # Bias-corrected Chao1 estimates unseen groups or pairs from the
        # frequencies of rarely seen entries. Actual GPU inserts remain checked.
        var unseen = (
            self.singles * (self.singles - 1) // (2 * (self.doubles + 1))
        )
        return min(rows, observed + unseen)


def _group_capacity_for_sample(
    floor: Int,
    estimated: Int,
    value_words: Int,
    aggregate_stride: Int,
    available: Int,
) -> Int:
    var slots = next_power_of_two(
        min(GENERAL_TABLE_LIMIT, max(floor, 2 * estimated))
    )
    # Optional headroom for unseen groups must fit after the value table and
    # current input owners. The allocator enforces the budget on every attempt.
    if available >= 0:
        while (
            slots > floor
            and 4 * (4 + value_words + (4 + aggregate_stride) * slots)
            > available
        ):
            slots //= 2
    return slots


def retry_chunked_distinct_capacities(
    groups: Int, values: Int, fault: UInt32, rows: Int, final: Bool
) -> Tuple[Int, Int]:
    """Choose one intermediate allocation before the final capacity fallback."""
    var group_fault = Bool(fault & GROUP_CAPACITY_FAULT)
    var max_groups = GENERAL_TABLE_LIMIT if group_fault else groups
    if final:
        return (max_groups, MAX_DISTINCT_CAPACITY)
    # A group fault proves the current table filled, but it can hide unseen
    # values as well. Double the group table and grow the value table toward
    # its row-count bound. A power-of-two midpoint balances oversizing with
    # the risk of a second value-table retry.
    var next_groups = min(2 * groups, max_groups)
    var upper = min(MAX_DISTINCT_CAPACITY, next_power_of_two(2 * rows))
    var next_values = max(values, upper)
    if group_fault:
        next_values = values
        while next_values < upper:
            next_values *= 2
            upper //= 2
    # The pair probe limit can be reached even below half occupancy. If the
    # row-bound allocation is already in use, progress to the final table.
    if next_groups == groups and next_values == values:
        return (max_groups, MAX_DISTINCT_CAPACITY)
    return (next_groups, next_values)


def chunked_distinct_capacities(
    frame: DataFrame,
    key: String,
    field: String,
    *,
    aggregate_stride: Int = 0,
    available: Int = -1,
    keyed: Bool = True,
) raises -> Tuple[Int, Int, Int]:
    var keys = _RowSample(frame.column(key))
    var vals = _RowSample(frame.column(field))
    var dtype = vals.source.dtype()
    var rows = frame.height()
    var samples = min(4096, rows)
    var groups = Dict[Int64, UInt8]()
    var pairs = Dict[UInt128, UInt8]()
    var random = Random(seed=0x9E3779B97F4A7C15)
    var key_frequencies = _SampleFrequencies()
    var pair_frequencies = _SampleFrequencies()
    for i in range(samples):
        var row = i
        if samples < rows:
            var draw = random.step()
            var word = (UInt64(draw[0]) << 32) | UInt64(draw[1])
            # One random position in each stratum, in increasing row order.
            var start = i * rows // samples
            var stop = (i + 1) * rows // samples
            row = start + Int(word % UInt64(stop - start))
        # 2^32 is distinct from every valid unsigned 32-bit key.
        var key_id = Int64(1) << 32
        if keyed:
            var k = keys.get(row)
            if not k.is_null():
                key_id = Int64(bitcast[DType.uint32](k.int32()))
        ref key_seen = groups.setdefault(key_id, UInt8(0))
        key_frequencies.observe(key_seen)
        var v = vals.get(row)
        var pair = UInt128(key_id) << 65
        if not v.is_null():
            pair |= UInt128(1) << 64
            var value: UInt64
            if dtype == DataType.INT64:
                value = bitcast[DType.uint64](v.int64())
            elif dtype == DataType.INT32:
                value = UInt64(bitcast[DType.uint32](v.int32()))
            elif dtype == DataType.FLOAT64:
                value = distinct_canonical(
                    bitcast[DType.uint64](v.float64()), UInt32(4)
                )
            elif dtype == DataType.FLOAT32:
                value = distinct_canonical(
                    UInt64(bitcast[DType.uint32](v.float32())), UInt32(2)
                )
            else:
                value = UInt64(v.bool())
            pair |= UInt128(value)
        ref pair_seen = pairs.setdefault(pair, UInt8(0))
        pair_frequencies.observe(pair_seen)

    var estimated = pair_frequencies.estimate(len(pairs), samples, rows)
    var nvalues = next_power_of_two(
        max(
            512,
            min(
                min(2 * rows, MAX_DISTINCT_CAPACITY), max(16384, 2 * estimated)
            ),
        )
    )
    var ngroups = GroupSample(len(groups), 0, 0, samples, rows).capacity()
    var wanted = key_frequencies.estimate(len(groups), samples, rows)
    ngroups = _group_capacity_for_sample(
        ngroups,
        wanted,
        (3 + Int(dtype == DataType.INT64 or dtype == DataType.FLOAT64))
        * nvalues,
        aggregate_stride,
        available,
    )
    return (ngroups if keyed else 1, nvalues, len(groups))
