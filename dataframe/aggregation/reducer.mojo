"""Per-group reduction state, updated one evaluated batch at a time.

A Reducer owns one state per group for one reduction node. Batches arrive in
row order with their offset, so group ids come from the shared mapping.
Mergeable states (sums, counts, min/max, moments, logic, distinct sets) could
be kept per worker and merged; first/last need partition order, and
median/quantile keep every valid value of a group.
"""
from std.bit import bit_width
from std.collections import Dict, Optional
from std.sys import size_of
from std.math import ceil, floor, isfinite, isnan, log, sqrt
from std.memory import ArcPointer, Pointer, bitcast
from dataframe.kernels.tdigest import TDigest
from dataframe.kernels.approx_distinct import CardinalitySketch, update_sketches
from dataframe.kernels.nested_keys import encode_nested_keys
from dataframe.storage.boolean import BoolColumn, true_count
from dataframe.storage.column import Column, _validity_at
from dataframe.storage.column import _count_valid as _valid_count
from dataframe.storage.string import StringColumn, escape_bytes
from dataframe.dtype import DataType, NUMERIC_DTYPES, is_wide
from dataframe.decimal import (
    add_total,
    check_limit,
    decimal_mean,
    pow10,
    precision_limit,
)
from dataframe.series import Series
from dataframe.checked import OVERFLOW, wide_mul
from dataframe.kernels.wide_bits import (
    from_ordered_bits,
    ordered_bits,
    signed_bits,
    unsigned_bits,
)
from dataframe.expr import (
    SUM,
    COUNT,
    ANY,
    ALL,
    NULL_COUNT,
    MIN,
    MAX,
    MEAN,
    FIRST,
    LAST,
    N_UNIQUE,
    APPROX_N_UNIQUE,
    EXPR_MAX_BY,
    EXPR_MIN_BY,
    STD,
    VAR,
    MEDIAN,
    QUANTILE,
    LEN,
    ARG_MIN,
    ARG_MAX,
    IMPLODE,
    MODE,
    SKEW,
    KURTOSIS,
    CORR,
    COV,
    VALUE_COUNTS,
    PRODUCT,
    BITWISE_AND,
    BITWISE_OR,
    NAN_MAX,
    ENTROPY,
    APPROX_QUANTILE,
    is_value_reduction,
    is_bitwise_reduction,
    split_names,
)
from dataframe.aggregation.scalar_states import (
    CoMomentState,
    FloatSumState,
    IntSumState,
    LogicState,
    MOMENT_BAND_ONE,
    MomentState,
    VarState,
    squares_trusted,
)
from dataframe.aggregation.value_counts import ValueCounts
from dataframe.storage.nested import ListColumn, StructColumn
from dataframe.parallel import Job, Pool, worker_count
from dataframe.vector.types import (
    PHYSICAL_BOOL,
    PHYSICAL_VARCHAR,
    StringT,
    UnifiedVectorFormat,
    physical_of,
    string_data,
)


# Values per variance block: compute a block's mean and
# squared deviations take two passes over values still in cache, and Chan's
# update merges the block into the running moments.
comptime _VARIANCE_BLOCK = 128


def _block_moments[
    D: DType
](values: Pointer[Scalar[D], MutAnyOrigin], count: Int) -> VarState:
    """Moments of `count` values: their mean, then the squared deviations
    from it."""
    var lanes = SIMD[DType.float64, 8](0)
    var i = 0
    while i + 8 <= count:
        lanes += values.unsafe_load[width=8](i).cast[DType.float64]()
        i += 8
    var total = lanes.reduce_add()
    for j in range(i, count):
        total += values.unsafe_load(j).cast[DType.float64]()
    var state = VarState()
    state.count = Int64(count)
    state.mean = total / Float64(count)
    var centre = SIMD[DType.float64, 8](state.mean)
    lanes = SIMD[DType.float64, 8](0)
    i = 0
    while i + 8 <= count:
        var delta = (
            values.unsafe_load[width=8](i).cast[DType.float64]() - centre
        )
        lanes += delta * delta
        i += 8
    state.m2 = lanes.reduce_add()
    for j in range(i, count):
        var delta = values.unsafe_load(j).cast[DType.float64]() - state.mean
        state.m2 += delta * delta
    state.band = MOMENT_BAND_ONE
    # Only Float64 reaches magnitudes whose squares overflow or vanish.
    comptime if D == DType.float64:
        if not squares_trusted(state.m2, state.mean):
            return _block_moments_scaled(
                Pointer[Float64, MutAnyOrigin](unsafe_from_address=Int(values)),
                count,
            )
    return state^


@no_inline
def _block_moments_scaled(
    values: Pointer[Float64, MutAnyOrigin], count: Int
) -> VarState:
    """Moments of a block whose squared deviations left Float64's range, or
    came to zero around a centre too small to trust: each value is added at
    the scale its magnitude needs."""
    var state = VarState()
    for j in range(count):
        state.add(values.unsafe_load(j))
    return state^


def _variance_blocks[
    D: DType
](mut state: VarState, column: Column[Scalar[D]], start: Int, end: Int):
    """Accumulate the valid values of [start, end) into `state` a block at a
    time: an all-valid interval is read in place, and a
    nullable one gathers its valid values into a block first. Every ungrouped
    variance takes this path, so each route over the same rows adds them in
    the same order."""
    var values = column.unsafe_values()
    if (
        _valid_count(column._bits[], column._offset + start, end - start)
        == end - start
    ):
        var i = start
        while i < end:
            var count = min(_VARIANCE_BLOCK, end - i)
            state.merge(_block_moments[D](values.unsafe_offset(i), count))
            i += count
        return
    var buffer = List[Scalar[D]](length=_VARIANCE_BLOCK, fill=0)
    var block = buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var count = 0
    for i in range(start, end):
        if not column._valid(i):
            continue
        block.unsafe_store(count, values.unsafe_load(i))
        count += 1
        if count == _VARIANCE_BLOCK:
            state.merge(_block_moments[D](block, count))
            count = 0
    if count > 0:
        state.merge(_block_moments[D](block, count))
    _ = buffer^


def _group(grouped: Bool, groups: List[Int], row: Int) -> Int:
    return groups[row] if grouped else 0


def _count_valid[
    T: Copyable & Deinitable
](
    column: Column[T],
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    nulls: Bool,
    mut counts: List[Int64],
):
    var n = len(column)
    var has_nulls = column.null_count() > 0
    if not has_nulls:
        # Every row is valid: all count, or none (#382).
        if nulls:
            return
        if not grouped:
            counts[0] += Int64(n)
            return
        var g = groups.unsafe_ptr().unsafe_offset(offset)
        var c = counts.unsafe_ptr()
        for i in range(n):
            c.unsafe_offset(g.unsafe_offset(i)[])[] += 1
        return
    for i in range(n):
        if column._valid(i) != nulls:
            counts[_group(grouped, groups, offset + i)] += 1


def _sum_decimals[
    D: DType
](
    column: Column[Scalar[D]],
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    mut sums: List[Int128],
    mut counts: List[Int64],
):
    """Decimal32 or decimal64 values added into 128-bit sums and counts of
    the valid rows, read at the column's own width."""
    var n = len(column)
    var values = column._ptr()
    var totals = sums.unsafe_ptr()
    var seen = counts.unsafe_ptr()
    var ids = groups.unsafe_ptr().unsafe_offset(offset)
    if column.null_count() == 0:
        if not grouped:
            var total = Int128(0)
            for i in range(n):
                total += values.unsafe_offset(i)[].cast[DType.int128]()
            totals[unsafe_offset=0] += total
            seen[unsafe_offset=0] += Int64(n)
            return
        for i in range(n):
            var g = ids[unsafe_offset=i]
            totals[unsafe_offset=g] += values.unsafe_offset(i)[].cast[
                DType.int128
            ]()
            seen[unsafe_offset=g] += 1
        return
    var bits = column._bits[].unsafe_ptr()
    var bit_offset = column._offset
    for i in range(n):
        if not _validity_at(bits, bit_offset + i):
            continue
        var g = ids[unsafe_offset=i] if grouped else 0
        totals[unsafe_offset=g] += values.unsafe_offset(i)[].cast[
            DType.int128
        ]()
        seen[unsafe_offset=g] += 1


def _sum_int_rows[
    D: DType, I: DType
](
    column: Column[Scalar[D]],
    at: Pointer[Scalar[I], MutAnyOrigin],
    members: Pointer[Scalar[I], MutAnyOrigin],
    first: Int,
    last: Int,
    mut sums: List[IntSumState],
):
    """Each group's integer total over its row list, in 128 bits."""
    var data = column._ptr()
    var out = sums.unsafe_ptr()
    if column.null_count() == 0:
        for g in range(first, last):
            var total = Int128(0)
            var lo = Int(at[unsafe_offset=g])
            var hi = Int(at[unsafe_offset=g + 1])
            for j in range(lo, hi):
                total += data.unsafe_offset(
                    Int(members[unsafe_offset=j])
                )[].cast[DType.int128]()
            ref state = out.unsafe_offset(g - first)[]
            state.total += total
            state.count += Int64(hi - lo)
        return
    var bits = column._bits[].unsafe_ptr()
    var bit_offset = column._offset
    for g in range(first, last):
        var total = Int128(0)
        var count = 0
        for j in range(Int(at[unsafe_offset=g]), Int(at[unsafe_offset=g + 1])):
            var row = Int(members[unsafe_offset=j])
            if _validity_at(bits, bit_offset + row):
                total += data.unsafe_offset(row)[].cast[DType.int128]()
                count += 1
        ref state = out.unsafe_offset(g - first)[]
        state.total += total
        state.count += Int64(count)


def _sum_float_rows[
    D: DType, I: DType
](
    column: Column[Scalar[D]],
    at: Pointer[Scalar[I], MutAnyOrigin],
    members: Pointer[Scalar[I], MutAnyOrigin],
    first: Int,
    last: Int,
    mut sums: List[FloatSumState],
):
    """Each group's float total over its row list, added as Float64 in row
    order."""
    var data = column._ptr()
    var out = sums.unsafe_ptr()
    var nulls = column.null_count() > 0
    var bits = column._bits[].unsafe_ptr()
    var bit_offset = column._offset
    for g in range(first, last):
        var total = Float64(0)
        var count = 0
        for j in range(Int(at[unsafe_offset=g]), Int(at[unsafe_offset=g + 1])):
            var row = Int(members[unsafe_offset=j])
            if nulls and not _validity_at(bits, bit_offset + row):
                continue
            total += data.unsafe_offset(row)[].cast[DType.float64]()
            count += 1
        ref state = out.unsafe_offset(g - first)[]
        state.total += total
        state.count += Int64(count)


def _sum_decimal_rows[
    D: DType, I: DType
](
    column: Column[Scalar[D]],
    at: Pointer[Scalar[I], MutAnyOrigin],
    members: Pointer[Scalar[I], MutAnyOrigin],
    first: Int,
    last: Int,
    mut sums: List[Int128],
    mut counts: List[Int64],
    dtype: DataType,
) raises:
    """Each group's unscaled decimal total over its row list, in 128 bits.
    Values of at most 64 bits stay under 10^18, so their totals cannot
    reach 10^38 before 10^20 rows and need no check; 128-bit values are
    checked against the precision after every addition."""
    var data = column._ptr()
    var totals = sums.unsafe_ptr()
    var seen = counts.unsafe_ptr()
    var nulls = column.null_count() > 0
    var bits = column._bits[].unsafe_ptr()
    var bit_offset = column._offset
    var limit = precision_limit(dtype.precision())
    for g in range(first, last):
        var total = Int128(0)
        var count = 0
        for j in range(Int(at[unsafe_offset=g]), Int(at[unsafe_offset=g + 1])):
            var row = Int(members[unsafe_offset=j])
            if nulls and not _validity_at(bits, bit_offset + row):
                continue
            comptime if D == DType.int128:
                total = add_total(
                    total,
                    data.unsafe_offset(row)[].cast[DType.int128](),
                    limit,
                    dtype,
                )
            else:
                total += data.unsafe_offset(row)[].cast[DType.int128]()
            count += 1
        comptime if D == DType.int128:
            totals[unsafe_offset=g - first] = add_total(
                totals[unsafe_offset=g - first], total, limit, dtype
            )
        else:
            totals[unsafe_offset=g - first] += total
        seen[unsafe_offset=g - first] += Int64(count)


def _sum_ints[
    D: DType
](
    column: Column[Scalar[D]],
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    mut sums: List[IntSumState],
):
    """Integer sums of any width, read at the column's own type and added
    in 128 bits, so a narrow or unsigned column needs no Int64 copy first.
    Separate grouped and ungrouped loops, a no-nulls loop without validity
    reads, and an ungrouped total kept in a local (#382)."""
    var n = len(column)
    var values = column._ptr()
    var nulls = column.null_count() > 0
    if not grouped:
        var total = Int128(0)
        var count = 0
        if nulls:
            var bits = column._bits[].unsafe_ptr()
            var bit_offset = column._offset
            for i in range(n):
                if not _validity_at(bits, bit_offset + i):
                    continue
                total += values.unsafe_offset(i)[].cast[DType.int128]()
                count += 1
        else:
            for i in range(n):
                total += values.unsafe_offset(i)[].cast[DType.int128]()
                count += 1
        sums[0].total += total
        sums[0].count += Int64(count)
        return
    var g = groups.unsafe_ptr().unsafe_offset(offset)
    var s = sums.unsafe_ptr()
    if nulls:
        var bits = column._bits[].unsafe_ptr()
        var bit_offset = column._offset
        for i in range(n):
            if not _validity_at(bits, bit_offset + i):
                continue
            ref state = s.unsafe_offset(g.unsafe_offset(i)[])[]
            state.total += values.unsafe_offset(i)[].cast[DType.int128]()
            state.count += 1
    else:
        for i in range(n):
            ref state = s.unsafe_offset(g.unsafe_offset(i)[])[]
            state.total += values.unsafe_offset(i)[].cast[DType.int128]()
            state.count += 1


def _checked_product(
    a: Int128, b: Int128, unsigned: Bool, wide: Bool = False
) raises -> Int128:
    """a * b, raising when it leaves Int64 (or UInt64 when `unsigned`, or
    Int128 when `wide`, or UInt128 by its bits when both); both factors of a narrow product are within 64
    bits, so the bound test cannot overflow."""
    if wide and unsigned:
        var bits = wide_mul(a.cast[DType.uint128](), b.cast[DType.uint128]())
        if bits[1]:
            raise Error("UInt128 product overflow")
        return bits[0].cast[DType.int128]()
    if wide:
        var product = wide_mul(a, b)
        if product[1]:
            raise Error("Int128 product overflow")
        return product[0]
    var widest = UInt64.max.cast[DType.int128]()
    var high = widest if unsigned else Int64.max.cast[DType.int128]()
    var low = Int128(0) if unsigned else Int64.min.cast[DType.int128]()
    if a != 0 and b != 0 and abs(a) > widest // abs(b):
        raise Error(("UInt64" if unsigned else "Int64") + " product" + OVERFLOW)
    var product = a * b
    if product > high or product < low:
        raise Error(("UInt64" if unsigned else "Int64") + " product" + OVERFLOW)
    return product


def _sum_bools(
    column: BoolColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    mut sums: List[IntSumState],
):
    """Booleans summed as zeros and ones: per valid row, one added to its
    group's count and its value bit to the total. Ungrouped, both are
    counts of set bits, 64 rows at a time (`true_count`)."""
    var n = len(column)
    if not grouped:
        sums[0].total += Int128(true_count(column))
        sums[0].count += Int64(n - column.null_count())
        return
    var values = column._data[].unsafe_ptr()
    var bits = column._bits[].unsafe_ptr()
    var nulls = column.null_count() > 0
    var at = column._offset
    var g = groups.unsafe_ptr().unsafe_offset(offset)
    var s = sums.unsafe_ptr()
    for i in range(n):
        if nulls and not _validity_at(bits, at + i):
            continue
        ref state = s.unsafe_offset(g.unsafe_offset(i)[])[]
        if _validity_at(values, at + i):
            state.total += 1
        state.count += 1


def _sum_floats[
    D: DType
](
    column: Column[Scalar[D]],
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    mut sums: List[FloatSumState],
):
    """Float sums of either width, added as Float64, as `_sum_ints` (#382)."""
    var n = len(column)
    var values = column._ptr()
    var nulls = column.null_count() > 0
    if not grouped:
        var total = Float64(0)
        var count = 0
        if nulls:
            var bits = column._bits[].unsafe_ptr()
            var bit_offset = column._offset
            for i in range(n):
                if not _validity_at(bits, bit_offset + i):
                    continue
                total += values.unsafe_offset(i)[].cast[DType.float64]()
                count += 1
        else:
            for i in range(n):
                total += values.unsafe_offset(i)[].cast[DType.float64]()
                count += 1
        sums[0].total += total
        sums[0].count += Int64(count)
        return
    var g = groups.unsafe_ptr().unsafe_offset(offset)
    var s = sums.unsafe_ptr()
    if nulls:
        var bits = column._bits[].unsafe_ptr()
        var bit_offset = column._offset
        for i in range(n):
            if not _validity_at(bits, bit_offset + i):
                continue
            ref state = s.unsafe_offset(g.unsafe_offset(i)[])[]
            state.total += values.unsafe_offset(i)[].cast[DType.float64]()
            state.count += 1
    else:
        for i in range(n):
            ref state = s.unsafe_offset(g.unsafe_offset(i)[])[]
            state.total += values.unsafe_offset(i)[].cast[DType.float64]()
            state.count += 1


def _extreme[
    T: Copyable & Deinitable & Comparable
](
    column: Column[T],
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    is_max: Bool,
    mut seen: List[Bool],
    mut best: List[T],
):
    """Track the extreme valid value; ties keep the earlier value."""
    var nulls = column.null_count() > 0
    var g_ptr = groups.unsafe_ptr().unsafe_offset(offset if grouped else 0)
    for i in range(len(column)):
        if nulls and not column._valid(i):
            continue
        var g = g_ptr.unsafe_offset(i)[] if grouped else 0
        ref value = column._get(i)
        if (
            not seen[g]
            or (is_max and value > best[g])
            or (not is_max and value < best[g])
        ):
            best[g] = value.copy()
            seen[g] = True


def _pick[
    T: Copyable & Deinitable
](
    column: Column[T],
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    last: Bool,
    mut seen: List[Bool],
    mut valid: List[Bool],
    mut best: List[T],
):
    for i in range(len(column)):
        var g = _group(grouped, groups, offset + i)
        if last or not seen[g]:
            seen[g] = True
            valid[g] = column._valid(i)
            best[g] = column._get(i).copy()


def _distinct[
    T: Copyable & Deinitable & Hashable & Equatable
](
    column: Column[T],
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    mut sets: List[Dict[T, Bool]],
    mut nulls: List[Bool],
):
    for i in range(len(column)):
        var g = _group(grouped, groups, offset + i)
        if column._valid(i):
            sets[g][column._get(i).copy()] = True
        else:
            nulls[g] = True


# BoolColumn overloads (bit-packed values).


def _count_valid(
    column: BoolColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    nulls: Bool,
    mut counts: List[Int64],
):
    for i in range(len(column)):
        if column._valid(i) != nulls:
            counts[_group(grouped, groups, offset + i)] += 1


def _extreme(
    column: BoolColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    is_max: Bool,
    mut seen: List[Bool],
    mut best: List[Bool],
):
    for i in range(len(column)):
        if not column._valid(i):
            continue
        var g = _group(grouped, groups, offset + i)
        var value = column._get(i)
        if (
            not seen[g]
            or (is_max and value and not best[g])
            or (not is_max and not value and best[g])
        ):
            best[g] = value
            seen[g] = True


def _pick(
    column: BoolColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    last: Bool,
    mut seen: List[Bool],
    mut valid: List[Bool],
    mut best: List[Bool],
):
    for i in range(len(column)):
        var g = _group(grouped, groups, offset + i)
        if last or not seen[g]:
            seen[g] = True
            valid[g] = column._valid(i)
            best[g] = column._get(i)


# StringColumn overloads: rows are borrowed slices; per-group state owns
# Strings, so copies happen only when a group's value changes.


def _count_valid(
    column: StringColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    nulls: Bool,
    mut counts: List[Int64],
):
    for i in range(len(column)):
        if column._valid(i) != nulls:
            counts[_group(grouped, groups, offset + i)] += 1


def _extreme(
    column: StringColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    is_max: Bool,
    mut seen: List[Bool],
    mut best: List[String],
):
    """Track the extreme valid value; ties keep the earlier value."""
    for i in range(len(column)):
        if not column._valid(i):
            continue
        var g = _group(grouped, groups, offset + i)
        var value = column._get(i)
        if (
            not seen[g]
            or (is_max and value > best[g])
            or (not is_max and value < best[g])
        ):
            best[g] = String(value)
            seen[g] = True


def _pick(
    column: StringColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    last: Bool,
    mut seen: List[Bool],
    mut valid: List[Bool],
    mut best: List[String],
):
    # Scan backwards for `last` so each group copies at most once per chunk.
    var n = len(column)
    var taken = Dict[Int, Bool]()
    for k in range(n):
        var i = n - 1 - k if last else k
        var g = _group(grouped, groups, offset + i)
        if last:
            if g in taken:
                continue
            taken[g] = True
        elif seen[g]:
            continue
        seen[g] = True
        valid[g] = column._valid(i)
        best[g] = String(column._get(i))


def _distinct(
    column: StringColumn,
    offset: Int,
    grouped: Bool,
    groups: List[Int],
    mut sets: List[Dict[String, Bool]],
    mut nulls: List[Bool],
):
    for i in range(len(column)):
        var g = _group(grouped, groups, offset + i)
        if column._valid(i):
            var value = column._get(i)
            if String(value) not in sets[g]:
                sets[g][String(value)] = True
        else:
            nulls[g] = True


comptime _UINT64_BIAS = UInt64(1) << 63


def _float_values(chunk: Series) raises -> Tuple[List[Float64], List[Bool]]:
    """Any numeric chunk as Float64 values and validity (UInt64 unbiased)."""
    if chunk.dtype().is_decimal():
        return _float_values(chunk.cast(DataType.FLOAT64))
    var values = List[Float64](capacity=len(chunk))
    var valid = List[Bool](capacity=len(chunk))
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if chunk._data.isa[Column[Scalar[D]]]():
            ref column = chunk._data[Column[Scalar[D]]]
            for i in range(len(column)):
                values.append(column._get(i).cast[DType.float64]())
                valid.append(column._valid(i))
            return (values^, valid^)
    raise Error("expected a numeric column")


def _wide(dtype: DataType) -> Bool:
    """Whether a state holds 128-bit integers: a decimal's unscaled values
    or 128-bit integer values, which no Int64 state holds. A UInt128 sum or
    product is held by its bits, and any other UInt128 state by the word
    that orders as the value does (`ordered_bits`)."""
    return (
        dtype.is_decimal()
        or dtype == DataType.INT128
        or dtype == DataType.UINT128
    )


def _state_type(dtype: DataType) -> DataType:
    if dtype == DataType.INT128 or dtype == DataType.UINT128:
        return dtype
    if dtype.is_integer():
        return DataType.INT64
    if dtype.is_float():
        return DataType.FLOAT64
    return dtype


def _decimal_keys(chunk: Series) raises -> Series:
    """A decimal column's scaled integers as Int64, for counting distinct
    values: two decimals of one type are equal exactly when their scaled
    integers are. Decimals stored at 32 or 64 bits always fit. A 128-bit
    one whose value needs more than 64 bits is an error for now; none can
    arise from a column declared at precision 18 or less."""
    if chunk._data.isa[Column[Int64]]():
        return Series("", chunk._data[Column[Int64]].copy())
    var n = len(chunk)
    var values = List[Int64](unsafe_uninit_length=n)
    var valid = List[Bool](capacity=n)
    if chunk._data.isa[Column[Int32]]():
        ref narrow = chunk._data[Column[Int32]]
        for i in range(n):
            values[i] = Int64(narrow._get(i))
            valid.append(narrow._valid(i))
        return Series("", Column[Int64](values^, valid))
    ref wide = chunk._data[Column[Int128]]
    for i in range(n):
        var ok = wide._valid(i)
        var value = wide._get(i) if ok else Int128(0)
        if value > Int128(Int64.max) or value < Int128(Int64.min):
            raise Error(
                "n_unique of a decimal value beyond 64 bits is not supported"
            )
        values[i] = Int64(value)
        valid.append(ok)
    return Series("", Column[Int64](values^, valid))


def _canonical(chunk: Series) raises -> Series:
    """Narrow integers as Int64 (UInt64 biased to keep order), Float32 as
    Float64; exact in every case."""
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        # 128-bit integers keep 128-bit states and are never narrowed.
        comptime if D != DType.int64 and D != DType.float64 and not is_wide(D):
            if chunk._data.isa[Column[Scalar[D]]]():
                ref column = chunk._data[Column[Scalar[D]]]
                var valid = List[Bool](capacity=len(column))
                comptime if D.is_floating_point():
                    var values = List[Float64](capacity=len(column))
                    for i in range(len(column)):
                        values.append(column._get(i).cast[DType.float64]())
                        valid.append(column._valid(i))
                    return Series("", Column[Float64](values^, valid))
                else:
                    var values = List[Int64](capacity=len(column))
                    for i in range(len(column)):
                        comptime if D == DType.uint64:
                            values.append(
                                (
                                    column._get(i).cast[DType.uint64]()
                                    ^ _UINT64_BIAS
                                ).cast[DType.int64]()
                            )
                        else:
                            values.append(column._get(i).cast[DType.int64]())
                        valid.append(column._valid(i))
                    return Series("", Column[Int64](values^, valid))
    return chunk.copy()


def _from_canonical(result: Series, dtype: DataType) raises -> Series:
    """Undo _canonical for min/max/first/last/sum results."""
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if dtype == DataType.of(D):
            var valid = validity_of(result)
            var values = List[Scalar[D]](capacity=len(result))
            comptime if D.is_floating_point():
                ref column = result._data[Column[Float64]]
                for i in range(len(column)):
                    values.append(column._get(i).cast[D]())
            else:
                ref column = result._data[Column[Int64]]
                for i in range(len(column)):
                    comptime if D == DType.uint64:
                        values.append(
                            (
                                column._get(i).cast[DType.uint64]()
                                ^ _UINT64_BIAS
                            ).cast[D]()
                        )
                    else:
                        values.append(column._get(i).cast[D]())
            return Series("", Column[Scalar[D]](values^, valid))
    return result.copy()


def _bisect(sorted: List[Float64], value: Float64, right: Bool) -> Int:
    """First index whose value is > (right) or >= (left) `value`."""
    var lo = 0
    var hi = len(sorted)
    while lo < hi:
        var mid = (lo + hi) // 2
        if sorted[mid] < value or (right and sorted[mid] == value):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _average_ranks(values: List[Float64]) -> List[Float64]:
    """1-based ranks; ties share the average of the ranks they span."""
    var ordered = values.copy()
    sort(ordered)
    var ranks = List[Float64](capacity=len(values))
    for value in values:
        var first = _bisect(ordered, value, False)
        var last = _bisect(ordered, value, True)
        ranks.append(Float64(first + last + 1) / 2)
    return ranks^


def _spearman(xs: List[Float64], ys: List[Float64]) -> Float64:
    """Pearson's r on average ranks; NaN below two pairs or with a NaN."""
    for i in range(len(xs)):
        if isnan(xs[i]) or isnan(ys[i]):
            return Float64(0) / Float64(0)
    var rx = _average_ranks(xs)
    var ry = _average_ranks(ys)
    var state = CoMomentState()
    for i in range(len(rx)):
        state.add(rx[i], ry[i])
    return state.correlation()


def validity_of(series: Series) -> List[Bool]:
    var valid = List[Bool](capacity=len(series))
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if series._data.isa[Column[Scalar[D]]]():
            ref column = series._data[Column[Scalar[D]]]
            for i in range(len(column)):
                valid.append(column._valid(i))
    return valid^


def float_key(value: Float64) -> UInt64:
    """Equality key where every NaN is one value and -0.0 equals 0.0."""
    if isnan(value):
        return 0x7FF8000000000000
    if value == 0:
        return 0
    return bitcast[DType.uint64](value)


def _select(mut values: List[Float64], k: Int):
    """Reorder `values` (no NaN) so values[k] is what sorting would put
    there, with nothing larger before it and nothing smaller after (#337).

    Quickselect with a median-of-three pivot and a three-way partition, so
    runs of equal values finish in one pass; after more rounds than a
    balanced split would need, the remaining range is sorted instead,
    which bounds the worst case at a sort's.
    """
    var data = values.unsafe_ptr()
    var lo = 0
    var hi = len(values)
    var rounds = 0
    var limit = 2 * bit_width(hi) + 8
    while hi - lo > 24:
        if rounds == limit:
            sort(Span(values)[lo:hi])
            return
        rounds += 1
        var a = data[unsafe_offset=lo]
        var b = data[unsafe_offset=(lo + hi) // 2]
        var c = data[unsafe_offset=hi - 1]
        var pivot = max(min(a, b), min(max(a, b), c))
        var lt = lo
        var i = lo
        var gt = hi
        while i < gt:
            var x = data[unsafe_offset=i]
            if x < pivot:
                data[unsafe_offset=i] = data[unsafe_offset=lt]
                data[unsafe_offset=lt] = x
                lt += 1
                i += 1
            elif x > pivot:
                gt -= 1
                data[unsafe_offset=i] = data[unsafe_offset=gt]
                data[unsafe_offset=gt] = x
            else:
                i += 1
        if k < lt:
            hi = lt
        elif k >= gt:
            lo = gt
        else:
            return
    for i in range(lo + 1, hi):
        var x = data[unsafe_offset=i]
        var j = i
        while j > lo and data[unsafe_offset=j - 1] > x:
            data[unsafe_offset=j] = data[unsafe_offset=j - 1]
            j -= 1
        data[unsafe_offset=j] = x


def half_output(var result: Series, op: Int, input: DataType) raises -> Series:
    """A statistic of a Float16 column as Float16. Float16 is a storage
    format: sums, means and moments accumulate in Float64, where 10 bits of
    mantissa would lose most of the digits, and the finished value is
    rounded once to the column's type, so a total above 65504 becomes
    infinity. Reductions that pick a value (min, max, first) and those of
    other types are unchanged."""
    if (
        input == DataType.FLOAT16
        and (
            op == SUM
            or op == MEAN
            or op == STD
            or op == VAR
            or op == MEDIAN
            or op == QUANTILE
            or op == PRODUCT
        )
        and result.dtype().is_float()
        and result.dtype() != DataType.FLOAT16
    ):
        return result.cast(DataType.FLOAT16)
    return result^


def quantile_output(var result: Series, input: DataType) raises -> Series:
    """A median or quantile, computed in Float64, as its result type:
    Float32 for a Float32 input (it lies among or between Float32 values),
    Float16 for a Float16 input (rounded once), Float64 otherwise."""
    if input == DataType.FLOAT32 or input == DataType.FLOAT16:
        return result.cast(input)
    return result^


@no_inline
def quantile_position(q: Float64, n: Int) -> Tuple[Float64, Int, Int, Float64]:
    """Where quantile `q` falls among `n` ordered values: the position
    `q * (n - 1)`, the whole ranks just below and above it, and the
    fraction of the way from the lower rank to the upper one.

    Every exact quantile takes its ranks from here, so an answer computed
    in two parts (ranks first, then interpolation between the two values
    found) rounds exactly as one computed in one pass. The function stays
    out of line because the multiply and subtract may be fused into one
    rounding in one compiled copy and not in another, which moves the
    last bit of an interpolated result.
    """
    var position = q * Float64(n - 1)
    var lower = Int(floor(position))
    var upper = min(Int(ceil(position)), n - 1)
    return (position, lower, upper, position - Float64(lower))


def quantile_of(
    var values: List[Float64], q: Float64, method: String
) -> Optional[Float64]:
    """Order statistic with NaN sorted above every number."""
    return quantile_in(Span(values), q, method)


def quantile_in(
    values: Span[Float64, _], q: Float64, method: String
) -> Optional[Float64]:
    """Order statistic of `values`, which are left unchanged, with NaN
    sorted above every number.

    Only the one or two positions the method reads are found, by selection
    rather than sorting every value (#337); each is the value a sort would
    put there, so results are those of the sort.
    """
    var n = len(values)
    if n == 0:
        return None
    var ordered = List[Float64](capacity=n)
    for value in values:
        if not isnan(value):
            ordered.append(value)
    var numbers = len(ordered)
    var ranks = quantile_position(q, n)
    var position = ranks[0]
    var lower = ranks[1]
    var upper = ranks[2]
    var fraction = ranks[3]
    var wanted = lower
    if method == "higher":
        wanted = upper
    elif method == "nearest":
        wanted = min(Int(floor(position + 0.5)), n - 1)
    elif method == "equiprobable":
        # The smallest value with at least the fraction q of the values at
        # or below it: the first of them in order once ceil(q * n) are.
        wanted = min(max(Int(ceil(q * Float64(n))), 1) - 1, n - 1)
    if wanted < numbers:
        _select(ordered, wanted)
        if upper == wanted + 1 and upper < numbers:
            # The next value up is the least of what follows; move it
            # next to the selected one, where the sort would have put it.
            var least = upper
            for i in range(upper + 1, numbers):
                if ordered[i] < ordered[least]:
                    least = i
            var held = ordered[upper]
            ordered[upper] = ordered[least]
            ordered[least] = held
    # NaN sorts above every number. With the positions read now holding
    # what a sort would put there, the arithmetic below is the sort-based
    # version's, operation for operation, so results match to the bit.
    for _ in range(n - numbers):
        ordered.append(Float64(0) / Float64(0))
    if method == "lower":
        return ordered[lower]
    if method == "higher":
        return ordered[upper]
    if method == "nearest" or method == "equiprobable":
        return ordered[wanted]
    # Two equal values give that value: interpolating between two equal
    # infinities would compute inf - inf, which is NaN.
    if lower == upper or fraction == 0 or ordered[lower] == ordered[upper]:
        return ordered[lower]
    if method == "midpoint":
        return (ordered[lower] + ordered[upper]) / 2
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


struct _QuantileJob(Job):
    """quantile_of for groups [first, last), written to their slots."""

    var samples: Int
    var output: Int
    var valid: Int
    var first: Int
    var last: Int
    var q: Float64
    var method: String

    def __init__(
        out self,
        samples: Int,
        output: Int,
        valid: Int,
        first: Int,
        last: Int,
        q: Float64,
        method: String,
    ):
        self.samples = samples
        self.output = output
        self.valid = valid
        self.first = first
        self.last = last
        self.q = q
        self.method = method

    def run(mut self) raises:
        ref samples = Pointer[List[List[Float64]], MutAnyOrigin](
            unsafe_from_address=self.samples
        )[]
        var output = Pointer[List[Float64], MutAnyOrigin](
            unsafe_from_address=self.output
        )[].unsafe_ptr()
        var valid = Pointer[List[Bool], MutAnyOrigin](
            unsafe_from_address=self.valid
        )[].unsafe_ptr()
        for g in range(self.first, self.last):
            var result = quantile_in(Span(samples[g]), self.q, self.method)
            valid[unsafe_offset=g] = Bool(result)
            if result:
                output[unsafe_offset=g] = result.value()


def _group_quantiles(
    samples: List[List[Float64]],
    q: Float64,
    method: String,
    mut output: List[Float64],
    mut valid: List[Bool],
) raises:
    """Each group's quantile, groups finished in parallel (#337).

    Groups are dealt out as contiguous ranges of about equal sample counts,
    several per worker and claimed dynamically, so a few large groups do
    not leave the other workers idle behind them.
    """
    var n = len(samples)
    var total = 0
    for g in range(n):
        total += len(samples[g])
    var workers = worker_count(total)
    var jobs = List[_QuantileJob]()
    var share = max(1, total // (4 * workers))
    var first = 0
    var rows = 0
    for g in range(n):
        rows += len(samples[g])
        if rows >= share or g == n - 1:
            jobs.append(
                _QuantileJob(
                    Int(Pointer(to=samples)),
                    Int(Pointer(to=output)),
                    Int(Pointer(to=valid)),
                    first,
                    g + 1,
                    q,
                    method,
                )
            )
            first = g + 1
            rows = 0
    var pool = Pool(min(workers, len(jobs)))
    pool.run(jobs, claim=True)
    pool.release()


# The number types a vector holds: every integer and float width, and the
# 128-bit integers wide decimals are stored as.
comptime _VECTOR_NUMBERS = [
    DType.int64,
    DType.float64,
    DType.int8,
    DType.int16,
    DType.int32,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
    DType.float32,
    DType.int128,
    DType.float16,
]


def reads_vectors(op: Int, dtype: DataType) -> Bool:
    """Whether a `Reducer` of `op` over values of `dtype` updates straight
    from a vector's unified format (`Reducer.update_vector`): numbers,
    decimals, Booleans and strings, for the reductions whose state takes
    one value at a time. Categorical labels (whose codes need the column's
    dictionary), nested values and binary strings are read as a column."""
    if dtype == DataType.UINT128:
        # Values above 2^127 reach a state as a column (`Reducer.update`).
        return op == LEN or op == COUNT or op == NULL_COUNT
    var number = dtype.is_integer() or dtype.is_float() or dtype.is_decimal()
    var logic = dtype == DataType.BOOL
    var text = dtype == DataType.STRING
    if op in [LEN, COUNT, NULL_COUNT, MODE, VALUE_COUNTS]:
        return number or logic or text
    if op == MIN or op == MAX:
        return number or logic or text
    if op == SUM or op == MEAN or op == PRODUCT:
        return number or logic
    if op in [STD, VAR, SKEW, KURTOSIS, MEDIAN, QUANTILE, CORR, COV]:
        return number
    if op == ANY or op == ALL:
        return logic
    return False


@always_inline
def _vector_valid(format: UnifiedVectorFormat, count: Int) -> List[Bool]:
    """Whether each of the `count` rows `format` reads is valid."""
    if format.validity.all_valid():
        return List[Bool](length=count, fill=True)
    var valid = List[Bool](unsafe_uninit_length=count)
    for i in range(count):
        valid[i] = format.validity.row_is_valid_unsafe(format.sel.get_index(i))
    return valid^


def _vector_floats(
    format: UnifiedVectorFormat, count: Int, dtype: DataType
) raises -> List[Float64]:
    """The `count` numbers `format` reads as Float64: a decimal's unscaled
    integer over 10^scale, any other number converted as it is (an
    unsigned 64-bit value unbiased). A null row reads 0."""
    var values = List[Float64](unsafe_uninit_length=count)
    var out = values.unsafe_ptr()
    var divisor = Float64(pow10(dtype.scale())) if dtype.is_decimal() else 1.0
    var decimal = dtype.is_decimal()
    comptime for k in range(len(_VECTOR_NUMBERS)):
        comptime D = _VECTOR_NUMBERS[k]
        if format.physical == physical_of[D]():
            var data = format.values[D]()
            for i in range(count):
                var value = data[unsafe_offset=format.sel.get_index(i)].cast[
                    DType.float64
                ]()
                if decimal:
                    value = value / divisor
                out[unsafe_offset=i] = value
            return values^
    if format.physical == PHYSICAL_BOOL:
        var data = format.values[DType.uint8]()
        for i in range(count):
            out[unsafe_offset=i] = Float64(
                data[unsafe_offset=format.sel.get_index(i)]
            )
        return values^
    raise Error("expected a numeric column")


def _vector_wide(
    format: UnifiedVectorFormat, count: Int
) raises -> List[Int128]:
    """The `count` integers `format` reads as Int128, exactly (a decimal's
    unscaled integer, an unsigned 64-bit value unbiased, a Boolean as 0 or
    1). A null row reads what its slot holds."""
    var values = List[Int128](unsafe_uninit_length=count)
    var out = values.unsafe_ptr()
    comptime for k in range(len(_VECTOR_NUMBERS)):
        comptime D = _VECTOR_NUMBERS[k]
        comptime if not D.is_floating_point():
            if format.physical == physical_of[D]():
                var data = format.values[D]()
                for i in range(count):
                    out[unsafe_offset=i] = data[
                        unsafe_offset=format.sel.get_index(i)
                    ].cast[DType.int128]()
                return values^
    if format.physical == PHYSICAL_BOOL:
        var data = format.values[DType.uint8]()
        for i in range(count):
            out[unsafe_offset=i] = Int128(
                data[unsafe_offset=format.sel.get_index(i)] != 0
            )
        return values^
    raise Error("expected an integer column")


@always_inline
def _canonical_key(value: Int128, unsigned: Bool) -> Int64:
    """An integer as the Int64 a state orders and compares it by: an
    unsigned 64-bit value biased by 2^63, so its order survives the
    signed compare (`_canonical`)."""
    if unsigned:
        return bitcast[DType.int64](UInt64(value) ^ _UINT64_BIAS)
    return Int64(value)


@always_inline
def _vector_string(
    format: UnifiedVectorFormat, i: Int
) -> StringSpan[ImmAnyOrigin]:
    """Row i's string, read in place from its string_t."""
    var entry = format.data + 16 * format.sel.get_index(i)
    var s = Pointer[StringT, MutAnyOrigin](unsafe_from_address=entry)[]
    return StringSpan[ImmAnyOrigin](
        unsafe_from_utf8=Span[UInt8, ImmAnyOrigin](
            unsafe_ptr=Pointer[UInt8, ImmAnyOrigin](
                unsafe_from_address=string_data(entry)
            ),
            length=Int(s.length),
        )
    )


struct Reducer(Movable):
    """Per-group reduction state for one expression.

    State is kept in a canonical type: every integer width as Int64 (UInt64
    re-encoded order-preservingly, or summed exactly in 128 bits) and Float32
    as Float64. `update` converts input batches and `finish` converts the
    result back to the output type.
    """

    var op: Int
    var input: DataType  # the physical input type
    var dtype: DataType  # the canonical state type
    var group_count: Int
    var min_count: Int
    var integer: Int64
    var floating: Float64
    var text: String
    var counts: List[Int64]
    var int_sums: List[IntSumState]
    var float_sums: List[FloatSumState]
    var logic: List[LogicState]
    var moments: List[VarState]
    var samples: List[List[Float64]]
    var seen: List[Bool]
    var nan_seen: List[Bool]
    var picked_valid: List[Bool]
    var ints: List[Int64]
    var floats: List[Float64]
    var decimals: List[Int128]
    var bools: List[Bool]
    var strings: List[String]
    # A first or last of list or struct values: the rows picked, each as
    # (chunk index << 32) | row into `nested_chunks` (-1 for none), read out
    # whole at the finish.
    var nested_chunks: List[Series]
    var nested_picks: List[Int]
    var nested_base: Int
    var int_sets: List[Dict[Int64, Bool]]
    var float_sets: List[Dict[UInt64, Bool]]
    # A group's first distinct number is held here, and its set is used only
    # from the second (see `_add_distinct`): 0 none, 1 one, 2 in the set.
    var distinct_first: List[UInt64]
    var distinct_state: List[UInt8]
    var string_sets: List[Dict[String, Bool]]
    # arg_min/arg_max: index of the best value and of the first NaN, within
    # each group; `counts` holds the rows seen per group.
    var positions: List[Int64]
    var nan_positions: List[Int64]
    var moments4: List[MomentState]
    var comoments: List[CoMomentState]
    # Spearman keeps the pairs, since ranks need every value of a group.
    var pair_x: List[List[Float64]]
    var pair_y: List[List[Float64]]
    # mode and value_counts: occurrences per canonical value (bools as 0/1)
    # and nulls.
    var values: ValueCounts
    # The logical input type, for results (mode) that carry input values.
    var logical: DataType
    # product: running products per group, exact integers in 128 bits
    # (each kept within the result type) or Float64.
    var int_products: List[Int128]
    var float_products: List[Float64]
    # Already-finalized result from the aggregate table's group rows;
    # `finish` returns it without retaining the partial states above.
    var finished: Optional[Series]
    # An implode's input field metadata (Arrow application metadata), which
    # its lists' child keeps, as the evaluator's implode keeps it.
    var metadata: Optional[ArcPointer[List[UInt8]]]
    var sketches: List[CardinalitySketch]
    # bitwise_and, bitwise_or and bitwise_xor: each group's folded bits
    # (values widened to 64 bits, signed ones with copies of their sign bit,
    # and cut back to the input's width at the finish) and whether a valid
    # value reached it.
    var bit_values: List[UInt64]
    var bit_seen: List[Bool]
    # nan_max and nan_min: each group's extreme of its non-NaN values and
    # whether a NaN was seen (`counts` holds its valid values, and for
    # entropy those that are not 0). entropy:
    # each group's sum of values and of `x * log(x)` over its nonzero
    # values (also with `counts`).
    var value_first: List[Float64]
    var value_second: List[Float64]
    var value_nan: List[Bool]
    # approx_quantile: each group's sketch.
    var digests: List[TDigest]

    def __init__(
        out self,
        op: Int,
        input_dtype: DataType,
        group_count: Int,
        min_count: Int,
        integer: Int64,
        floating: Float64 = 0,
        text: String = "",
        logical: Optional[DataType] = None,
    ):
        self.op = op
        self.input = input_dtype
        self.logical = logical.value() if logical else input_dtype
        if (op == SUM or op == MEAN) and input_dtype == DataType.BOOL:
            # A sum of Booleans counts the true values as UInt32 zeros and
            # ones; the bits are read as they are, never widened
            # (`_sum_bools`). The logical type stays Bool, which is how a
            # reducer made from this one's types knows its total is that
            # UInt32 count and not a UInt32 column's sum (`sum_dtype`).
            self.input = DataType.UINT32
            self.logical = DataType.BOOL
        self.dtype = self.logical if _wide(self.logical) else _state_type(
            self.input
        )
        if self.dtype.is_decimal() and (
            self.dtype.decimal_width() != 128 or op == MEAN
        ):
            # Decimal states are 128-bit. A narrow decimal's sum widens to
            # precision 38 (`sum_type`); its min, max, first and last keep
            # its precision and narrow back to its width when finished.
            try:
                self.dtype = DataType.decimal(
                    # A mean adds up the same total as a sum does.
                    38 if op == SUM or op == MEAN else self.dtype.precision(),
                    self.dtype.scale(),
                )
            except:
                pass
        if op == N_UNIQUE and self.logical.is_decimal():
            # Distinct decimals of one type are distinct scaled integers:
            # counted as Int64 (`_decimal_keys`).
            self.dtype = DataType.INT64
        if op == MEAN and self.logical == DataType.UINT128:
            # A total of a few large values leaves 128 bits; the mean is a
            # Float64 anyway.
            self.dtype = DataType.FLOAT64
        self.group_count = group_count
        self.min_count = min_count
        self.integer = integer
        self.floating = floating
        self.text = text
        var n = group_count
        var is_int = self.dtype == DataType.INT64
        var is_float = self.dtype == DataType.FLOAT64
        var summing = op == SUM or op == MEAN
        var arg = op == ARG_MIN or op == ARG_MAX
        var picking = op == MIN or op == MAX or op == FIRST or op == LAST or arg
        var mode = op == MODE or op == VALUE_COUNTS
        var spearman = op == CORR and text == "spearman"
        var distinct = op == N_UNIQUE
        self.counts = List[Int64](length=n, fill=0)
        self.int_sums = List[IntSumState](
            length=n if summing and is_int else 0, fill=IntSumState()
        )
        self.float_sums = List[FloatSumState](
            length=n if summing and is_float else 0, fill=FloatSumState()
        )
        self.logic = List[LogicState](
            length=n if op == ANY
            or op == ALL
            or (distinct and input_dtype == DataType.BOOL) else 0,
            fill=LogicState(),
        )
        self.moments = List[VarState](
            length=n if op == STD or op == VAR else 0, fill=VarState()
        )
        self.samples = List[List[Float64]](
            length=n if op == MEDIAN or op == QUANTILE else 0,
            fill=List[Float64](),
        )
        self.seen = List[Bool](length=n if picking else 0, fill=False)
        self.nan_seen = List[Bool](length=n if picking else 0, fill=False)
        self.picked_valid = List[Bool](
            length=n if picking or distinct else 0, fill=False
        )
        self.ints = List[Int64](length=n if picking and is_int else 0, fill=0)
        self.floats = List[Float64](
            length=n if picking and is_float else 0, fill=0
        )
        self.decimals = List[Int128](
            length=n if (picking or summing) and _wide(self.dtype) else 0,
            fill=0,
        )
        self.bools = List[Bool](
            length=n if picking and input_dtype == DataType.BOOL else 0,
            fill=False,
        )
        self.strings = List[String](
            length=n if picking
            and input_dtype.physical() == DataType.STRING else 0,
            fill="",
        )
        self.nested_chunks = List[Series]()
        self.nested_base = 0
        self.nested_picks = List[Int](
            length=n if (op == FIRST or op == LAST)
            and self.logical.is_nested() else 0,
            fill=-1,
        )
        self.int_sets = List[Dict[Int64, Bool]](
            length=n if distinct and is_int else 0, fill=Dict[Int64, Bool]()
        )
        self.float_sets = List[Dict[UInt64, Bool]](
            length=n if distinct and is_float else 0,
            fill=Dict[UInt64, Bool](),
        )
        self.distinct_first = List[UInt64](
            length=n if distinct and (is_int or is_float) else 0, fill=0
        )
        self.distinct_state = List[UInt8](
            length=n if distinct and (is_int or is_float) else 0, fill=0
        )
        self.string_sets = List[Dict[String, Bool]](
            length=n if distinct
            and (
                input_dtype.physical() == DataType.STRING
                or input_dtype.is_nested()
                or input_dtype == DataType.INT128
                or input_dtype == DataType.UINT128
            ) else 0,
            fill=Dict[String, Bool](),
        )
        self.positions = List[Int64](length=n if arg else 0, fill=0)
        self.nan_positions = List[Int64](length=n if arg else 0, fill=0)
        self.moments4 = List[MomentState](
            length=n if op == SKEW or op == KURTOSIS else 0, fill=MomentState()
        )
        self.comoments = List[CoMomentState](
            length=n if (op == CORR and not spearman) or op == COV else 0,
            fill=CoMomentState(),
        )
        self.pair_x = List[List[Float64]](
            length=n if spearman else 0, fill=List[Float64]()
        )
        self.pair_y = List[List[Float64]](
            length=n if spearman else 0, fill=List[Float64]()
        )
        self.values = ValueCounts(n if mode else 0)
        var exact = op == PRODUCT and self.logical.product_type().is_integer()
        self.int_products = List[Int128](length=n if exact else 0, fill=1)
        self.float_products = List[Float64](
            length=n if op == PRODUCT and not exact else 0, fill=1
        )
        self.finished = None
        self.metadata = None
        self.sketches = List[CardinalitySketch]()
        if op == APPROX_N_UNIQUE:
            for _ in range(n):
                self.sketches.append(CardinalitySketch())
        var bits = is_bitwise_reduction(op)
        # AND starts from every bit set, OR and XOR from none.
        self.bit_values = List[UInt64](
            length=n if bits else 0, fill=~UInt64(0) if op == BITWISE_AND else 0
        )
        self.bit_seen = List[Bool](length=n if bits else 0, fill=False)
        var valued = is_value_reduction(op)
        # An extreme starts from the infinity every value beats or ties.
        var start = Float64(0)
        if op == NAN_MAX:
            start = -Float64(1) / Float64(0)
        elif op != ENTROPY:
            start = Float64(1) / Float64(0)
        self.value_first = List[Float64](length=n if valued else 0, fill=start)
        self.value_second = List[Float64](
            length=n if op == ENTROPY else 0, fill=0
        )
        self.value_nan = List[Bool](length=n if valued else 0, fill=False)
        self.digests = List[TDigest]()
        if op == APPROX_QUANTILE:
            for _ in range(n):
                self.digests.append(TDigest())

    def sum_group_rows[
        I: DType
    ](
        mut self, values: Series, offsets: Int, rows: Int, first: Int, last: Int
    ) raises -> Bool:
        """Sums (and means) of groups [first, last), whose rows are
        `rows[offsets[g]:offsets[g + 1]]` (addresses of `I` row indices),
        read through the row
        lists into one running total per group. No gathered copy of the
        values and no per-row group numbers are made, and each group's
        state is written once. Integers add in 128 bits, floats in Float64
        and decimals in their 128-bit unscaled sums, each in the same state
        a row-by-row update fills; null rows are skipped and not counted.
        Each group's rows are ascending, so every total adds its values in
        row order, as a sequential pass would. Returns False, changing
        nothing, for any other reduction or a chunked column."""
        if not (self.op == SUM or self.op == MEAN) or values.is_chunked():
            return False
        if values.dtype() == DataType.UINT128:
            # The state's type tells the totals' sign (`add_total`).
            return self.sum_group_rows[I](
                signed_bits(values), offsets, rows, first, last
            )
        var n = last - first
        var at = Pointer[Scalar[I], MutAnyOrigin](unsafe_from_address=offsets)
        var members = Pointer[Scalar[I], MutAnyOrigin](unsafe_from_address=rows)
        if _wide(values.dtype()):
            if not _wide(self.dtype) or len(self.decimals) < n:
                return False
            comptime for k in range(3):
                comptime D = (DType.int32, DType.int64, DType.int128)[k]
                if values._data.isa[Column[Scalar[D]]]():
                    _sum_decimal_rows[D, I](
                        values._data[Column[Scalar[D]]],
                        at,
                        members,
                        first,
                        last,
                        self.decimals,
                        self.counts,
                        self.dtype,
                    )
                    return True
            return False
        if _wide(self.logical):
            return False
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if values._data.isa[Column[Scalar[D]]]():
                comptime if D.is_floating_point():
                    if len(self.float_sums) < n:
                        return False
                    _sum_float_rows[D, I](
                        values._data[Column[Scalar[D]]],
                        at,
                        members,
                        first,
                        last,
                        self.float_sums,
                    )
                else:
                    if len(self.int_sums) < n:
                        return False
                    _sum_int_rows[D, I](
                        values._data[Column[Scalar[D]]],
                        at,
                        members,
                        first,
                        last,
                        self.int_sums,
                    )
                return True
        return False

    def group_sums[
        I: DType
    ](
        self, values: Series, offsets: Int, rows: Int, first: Int, last: Int
    ) raises -> Optional[Series]:
        """The sums of groups [first, last), whose rows are
        `rows[offsets[g]:offsets[g + 1]]` (addresses of `I` row indices),
        each written straight to its place in the result: one value per
        group, with no state kept per group and no pass to finish states.
        The reducer needs no groups of its own (it gives the operation and
        types). Int64 totals add in 128 bits and fail on overflow as the
        states would; Float64 totals add in row order from zero, as the
        states do. A group of fewer rows than the sum's minimum count is
        null. None, computing nothing, for any
        other reduction or type, null values or a chunked column."""
        if (
            self.op != SUM
            or values.is_chunked()
            or values.null_count() > 0
            or _wide(self.logical)
            or self.input != self.dtype
        ):
            return None
        var at = Pointer[Scalar[I], MutAnyOrigin](unsafe_from_address=offsets)
        var members = Pointer[Scalar[I], MutAnyOrigin](unsafe_from_address=rows)
        if self.dtype == DataType.INT64 and values._data.isa[Column[Int64]]():
            return self._group_sums[DType.int64, I](
                values._data[Column[Int64]], at, members, first, last
            )
        if (
            self.dtype == DataType.FLOAT64
            and values._data.isa[Column[Float64]]()
        ):
            return self._group_sums[DType.float64, I](
                values._data[Column[Float64]], at, members, first, last
            )
        return None

    def _group_sums[
        D: DType, I: DType
    ](
        self,
        column: Column[Scalar[D]],
        at: Pointer[Scalar[I], MutAnyOrigin],
        members: Pointer[Scalar[I], MutAnyOrigin],
        first: Int,
        last: Int,
    ) raises -> Series:
        var n = last - first
        var data = column._ptr()
        var out = List[Scalar[D]](unsafe_uninit_length=n)
        var to = out.unsafe_ptr()
        var short = False
        for g in range(first, last):
            var lo = Int(at[unsafe_offset=g])
            var hi = Int(at[unsafe_offset=g + 1])
            short = short or hi - lo < self.min_count
            comptime if D.is_floating_point():
                var total = Float64(0)
                for j in range(lo, hi):
                    total += data.unsafe_offset(
                        Int(members[unsafe_offset=j])
                    )[].cast[DType.float64]()
                # A state starts at zero and takes the total, so a total of
                # -0.0 finishes as 0.0.
                to[unsafe_offset=g - first] = (Float64(0) + total).cast[D]()
            else:
                var total = Int128(0)
                for j in range(lo, hi):
                    total += data.unsafe_offset(
                        Int(members[unsafe_offset=j])
                    )[].cast[DType.int128]()
                if total > Int128(Int64.max) or total < Int128(Int64.min):
                    raise Error("Int64 expression sum" + OVERFLOW)
                to[unsafe_offset=g - first] = total.cast[D]()
        if short:
            var valid = List[Bool](length=n, fill=True)
            for g in range(first, last):
                var size = Int(at[unsafe_offset=g + 1]) - Int(
                    at[unsafe_offset=g]
                )
                if size < self.min_count:
                    valid[g - first] = False
                    to[unsafe_offset=g - first] = Scalar[D](0)
            return Series("", Column[Scalar[D]](out^, valid))
        return Series("", Column[Scalar[D]](out^))

    def update(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        # Batch slicing can span physical arrays.  State kernels operate on
        # one contiguous typed buffer, so advance the global group offset for
        # each array instead of silently reading chunk zero.
        if chunk.is_chunked():
            var part_offset = offset
            for part in chunk.chunks():
                self.update(part, part_offset, grouped, groups)
                part_offset += len(part)
            return
        if chunk.dtype().is_nested() and self.op in [COUNT, NULL_COUNT, LEN]:
            if not grouped:
                var n = len(chunk)
                var nulls = chunk.null_count()
                self.counts[0] += Int64(
                    n if self.op
                    == LEN else nulls if self.op
                    == NULL_COUNT else n - nulls
                )
            else:
                for row in range(len(chunk)):
                    var valid = (
                        chunk._data[ListColumn]
                        ._valid(row) if chunk._data.isa[
                            ListColumn
                        ]() else chunk._data[StructColumn]
                        ._valid(row)
                    )
                    if self.op == LEN or valid == (self.op == COUNT):
                        self.counts[groups[offset + row]] += 1
            return
        if self.op == APPROX_N_UNIQUE:
            update_sketches(self.sketches, chunk, offset, grouped, groups)
            return
        if is_bitwise_reduction(self.op):
            self._update_bits(chunk, offset, grouped, groups)
            return
        if is_value_reduction(self.op):
            self._update_values(chunk, offset, grouped, groups)
            return
        if self.op == APPROX_QUANTILE:
            self._update_digests(chunk, offset, grouped, groups)
            return
        if self.op == PRODUCT:
            self._update_product(chunk, offset, grouped, groups)
            return
        if self.op == MEDIAN or self.op == QUANTILE:
            # Quantiles order numeric samples, not the biased UInt64 ordering
            # keys or the raw scaled decimal payloads used by other states.
            var values = chunk.cast(DataType.FLOAT64).float64()
            for i in range(len(values)):
                if values._valid(i):
                    self.samples[_group(grouped, groups, offset + i)].append(
                        values._get(i)
                    )
            return
        if self.op == N_UNIQUE and chunk.dtype().is_decimal():
            self._update(_decimal_keys(chunk), offset, grouped, groups)
            return
        if self.op == N_UNIQUE and (
            chunk.dtype() == DataType.INT128
            or chunk.dtype() == DataType.UINT128
        ):
            # Counted by their decimal text, equal exactly when the values
            # are.
            self._update(chunk.cast(DataType.STRING), offset, grouped, groups)
            return
        if self.op == N_UNIQUE and chunk.dtype().is_nested():
            # Lists and structs are counted by their key bytes, equal
            # exactly when the values are, written as printable text so a
            # string set holds them whole.
            var keys = encode_nested_keys(chunk)
            ref bytes = keys._data[StringColumn]
            var text = List[String](capacity=len(bytes))
            var valid = List[Bool](capacity=len(bytes))
            for i in range(len(bytes)):
                valid.append(bytes._valid(i))
                text.append(
                    escape_bytes(bytes._row_bytes(i)) if valid[i] else ""
                )
            self._update(
                Series("", StringColumn(text, valid)), offset, grouped, groups
            )
            return
        if (
            (self.op == SUM or self.op == MEAN)
            and self.dtype.is_decimal()
            and chunk.dtype().is_decimal()
            and chunk.dtype().decimal_width() != 128
        ):
            # A decimal32 or decimal64 sum adds at the column's own width
            # into its 128-bit state: values
            # under 10^18 cannot reach 10^38 before 10^20 rows, so neither
            # a widened copy nor a check per row.
            if chunk._data.isa[Column[Int64]]():
                _sum_decimals[DType.int64](
                    chunk._data[Column[Int64]],
                    offset,
                    grouped,
                    groups,
                    self.decimals,
                    self.counts,
                )
            else:
                _sum_decimals[DType.int32](
                    chunk._data[Column[Int32]],
                    offset,
                    grouped,
                    groups,
                    self.decimals,
                    self.counts,
                )
            return
        if chunk.dtype().is_decimal() and chunk.dtype().decimal_width() != 128:
            # Decimal states are 128-bit: widen a narrow decimal input.
            self.update(chunk._decimal128(), offset, grouped, groups)
            return
        if (self.op == STD or self.op == VAR) and (
            self.input == DataType.UINT64 or _wide(chunk.dtype())
        ):
            # Ordering uses biased Int64 keys for UInt64, but converting
            # those keys to Float64 destroys variance among small values.
            var floats = _float_values(chunk)
            if not grouped:
                var values = Column[Float64](floats[0].copy(), floats[1].copy())
                _variance_blocks(self.moments[0], values, 0, len(values))
                return
            for i in range(len(floats[0])):
                if floats[1][i]:
                    self.moments[_group(grouped, groups, offset + i)].add(
                        floats[0][i]
                    )
            return
        if self.op == SKEW or self.op == KURTOSIS:
            var floats = _float_values(chunk)
            for i in range(len(floats[0])):
                if floats[1][i]:
                    self.moments4[_group(grouped, groups, offset + i)].add(
                        floats[0][i]
                    )
            return
        if chunk.dtype() == DataType.UINT128:
            if self.op == MEAN:
                self._update(
                    chunk.cast(DataType.FLOAT64), offset, grouped, groups
                )
            elif self.op == SUM:
                self._update(signed_bits(chunk), offset, grouped, groups)
            else:
                self._update(ordered_bits(chunk), offset, grouped, groups)
            return
        if _wide(self.logical):
            self._update(chunk, offset, grouped, groups)
            return
        if self.input == self.dtype:
            self._update(chunk, offset, grouped, groups)
            return
        if (self.op == SUM or self.op == MEAN) and chunk._data.isa[
            BoolColumn
        ]():
            _sum_bools(
                chunk._data[BoolColumn], offset, grouped, groups, self.int_sums
            )
            return
        if self.op == SUM or self.op == MEAN:
            # A narrow, unsigned or Float32 column sums at its own type:
            # no widened copy of the rows, so a caller may pass an interval
            # of any length.
            comptime for k in range(len(NUMERIC_DTYPES)):
                comptime D = NUMERIC_DTYPES[k]
                if chunk._data.isa[Column[Scalar[D]]]():
                    comptime if D.is_floating_point():
                        _sum_floats[D](
                            chunk._data[Column[Scalar[D]]],
                            offset,
                            grouped,
                            groups,
                            self.float_sums,
                        )
                    else:
                        _sum_ints[D](
                            chunk._data[Column[Scalar[D]]],
                            offset,
                            grouped,
                            groups,
                            self.int_sums,
                        )
                    return
        self._update(_canonical(chunk), offset, grouped, groups)

    def _update_values(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        """Fold each valid value, read as Float64, into its group's
        nan_max, nan_min or entropy state."""
        var source = chunk.copy()
        if self.logical.is_decimal() and not source.dtype().is_decimal():
            source = source.with_dtype(self.logical)
        var values = source.cast(DataType.FLOAT64).rechunk()
        ref column = values._data[Column[Float64]]
        for i in range(len(column)):
            if not column._valid(i):
                continue
            var g = _group(grouped, groups, offset + i)
            var x = column._get(i)
            self.counts[g] += Int64(Int(self.op != ENTROPY or x != 0))
            if self.op == ENTROPY:
                self.value_first[g] += x
                if x != 0:
                    # A negative value's log is NaN, which carries through.
                    self.value_second[g] += x * log(x)
            elif isnan(x):
                self.value_nan[g] = True
            elif self.op == NAN_MAX:
                self.value_first[g] = max(self.value_first[g], x)
            else:
                self.value_first[g] = min(self.value_first[g], x)

    def _update_digests(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        """Add each valid value, read as Float64, to its group's sketch."""
        var source = chunk.copy()
        if self.logical.is_decimal() and not source.dtype().is_decimal():
            source = source.with_dtype(self.logical)
        var values = source.cast(DataType.FLOAT64).rechunk()
        ref column = values._data[Column[Float64]]
        for i in range(len(column)):
            if column._valid(i):
                self.digests[_group(grouped, groups, offset + i)].add(
                    column._get(i)
                )

    def _finish_digests(self) raises -> Series:
        """Each group's quantile in the input's type; null for a group
        with no values."""
        var values = List[Float64](capacity=self.group_count)
        var valid = List[Bool](capacity=self.group_count)
        var integral = self.logical.is_integer() or self.logical.is_decimal()
        for g in range(self.group_count):
            var digest = self.digests[g].copy()
            valid.append(digest.count() > 0)
            var value = digest.quantile(self.floating)
            if integral and value == value:
                value = round(value)
            values.append(value)
        var result = Series("", Column[Float64](values^, valid))
        if self.logical.is_decimal():
            return result.cast(self.logical, strict=False)
        if self.logical != DataType.FLOAT64:
            # A rounded value lies between two of the input's values, so it
            # fits the input's type.
            return result.cast(self.logical)
        return result^

    def _finish_values(self) raises -> Series:
        var n = self.group_count
        var values = List[Float64](capacity=n)
        var valid = List[Bool](capacity=n)
        for g in range(n):
            var seen = self.counts[g] > 0
            if self.op == ENTROPY:
                valid.append(True)
                var total = self.value_first[g]
                var terms = self.value_second[g]
                var normalize = self.integer != 0
                var h: Float64
                if not seen:
                    h = 0
                elif normalize and self.counts[g] == 1 and isfinite(total):
                    # One value is the whole total: its share is 1, whose log
                    # is 0, which the sums below reach only to a rounding.
                    h = 0
                elif normalize:
                    # -sum(x/S * log(x/S)) = log(S) - sum(x log x) / S.
                    h = log(total) - terms / total
                else:
                    h = -terms
                values.append(h / log(self.floating))
            else:
                valid.append(seen)
                var nan = Float64(0) / Float64(0)
                values.append(nan if self.value_nan[g] else self.value_first[g])
        var result = Series("", Column[Float64](values^, valid))
        if self.op == ENTROPY:
            if self.logical == DataType.FLOAT32:
                return result.cast(DataType.FLOAT32)
            return result^
        if self.logical != DataType.FLOAT64:
            return result.cast(self.logical)
        return result^

    @always_inline
    def _fold_bits(mut self, g: Int, value: UInt64):
        if self.op == BITWISE_AND:
            self.bit_values[g] &= value
        elif self.op == BITWISE_OR:
            self.bit_values[g] |= value
        else:
            self.bit_values[g] ^= value

    def _update_bits(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        """Fold each valid value's bits into its group's."""
        var values = chunk.copy()
        if values._data.isa[BoolColumn]():
            values = values.cast(DataType.UINT8)
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            comptime if D.is_integral() and size_of[Scalar[D]]() <= 8:
                if values._data.isa[Column[Scalar[D]]]():
                    ref column = values._data[Column[Scalar[D]]]
                    for i in range(len(column)):
                        if not column._valid(i):
                            continue
                        var g = _group(grouped, groups, offset + i)
                        self._fold_bits(g, column._get(i).cast[DType.uint64]())
                        self.bit_seen[g] = True
                    return
        raise Error(
            "bitwise reductions require integers of at most 64 bits or Bool"
        )

    def _update_product(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        """Multiply each group's product by its valid values, read at their
        own type (UInt64 raw, not as the biased keys of other states)."""
        var values = chunk.copy()
        if self.logical.is_decimal():
            # A decimal's product is Float64.
            if not values.dtype().is_decimal():
                values = values.with_dtype(self.logical)
            values = values.cast(DataType.FLOAT64)
        elif values._data.isa[BoolColumn]():
            values = values.cast(DataType.INT64)
        var product = self.logical.product_type()
        var unsigned = product.is_unsigned()
        var wide_product = product.bit_width() == 128
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if values._data.isa[Column[Scalar[D]]]():
                ref column = values._data[Column[Scalar[D]]]
                for i in range(len(column)):
                    if not column._valid(i):
                        continue
                    var g = _group(grouped, groups, offset + i)
                    comptime if D.is_floating_point():
                        self.float_products[g] *= column._get(i).cast[
                            DType.float64
                        ]()
                    else:
                        self.int_products[g] = _checked_product(
                            self.int_products[g],
                            column._get(i).cast[DType.int128](),
                            unsigned,
                            wide_product,
                        )
                return
        raise Error("product requires a numeric expression")

    def update_pair(
        mut self,
        left: Series,
        right: Series,
        offset: Int,
        grouped: Bool,
        groups: List[Int],
    ) raises:
        """Feed (left, right) rows to corr/cov; a null on either side drops
        the pair."""
        var xs = _float_values(left.rechunk())
        var ys = _float_values(right.rechunk())
        if len(xs[0]) != len(ys[0]):
            if len(ys[0]) == 1:
                var value = ys[0][0]
                var valid = ys[1][0]
                ys = (
                    List[Float64](length=len(xs[0]), fill=value),
                    List[Bool](length=len(xs[0]), fill=valid),
                )
            elif len(xs[0]) == 1:
                var value = xs[0][0]
                var valid = xs[1][0]
                xs = (
                    List[Float64](length=len(ys[0]), fill=value),
                    List[Bool](length=len(ys[0]), fill=valid),
                )
            else:
                raise Error("corr and cov inputs differ in length")
        var spearman = len(self.pair_x) > 0
        for i in range(len(xs[0])):
            if not (xs[1][i] and ys[1][i]):
                continue
            var g = _group(grouped, groups, offset + i)
            if spearman:
                self.pair_x[g].append(xs[0][i])
                self.pair_y[g].append(ys[0][i])
            else:
                self.comoments[g].add(xs[0][i], ys[0][i])

    def update_vector(
        mut self,
        format: UnifiedVectorFormat,
        count: Int,
        dtype: DataType,
        groups: List[Int] = List[Int](),
    ) raises:
        """The `count` rows `format` reads (values of `dtype`) into the
        states straight from the vector: row i into group `groups[i]`, or
        every row into group 0 when `groups` is empty. Each row is read
        through its selection, a null skipped by validity, and every value
        converted exactly as the column update converts it (`update`), so
        either route leaves the same states. Only for a reduction
        `reads_vectors` admits."""
        var op = self.op
        var grouped = len(groups) > 0
        var ids = groups.unsafe_ptr()
        if op == LEN:
            if not grouped:
                self.counts[0] += Int64(count)
                return
            for i in range(count):
                self.counts[ids[unsafe_offset=i]] += 1
            return
        var valid = _vector_valid(format, count)
        if op == COUNT or op == NULL_COUNT:
            if not grouped:
                var seen = 0
                for i in range(count):
                    seen += Int(valid[i])
                self.counts[0] += Int64(seen if op == COUNT else count - seen)
                return
            for i in range(count):
                if valid[i] == (op == COUNT):
                    self.counts[ids[unsafe_offset=i]] += 1
            return
        if format.physical == PHYSICAL_VARCHAR:
            self._update_vector_strings(format, count, valid, groups)
            return
        if format.physical == PHYSICAL_BOOL:
            self._update_vector_bools(format, count, valid, groups)
            return
        var floating = dtype.is_float()
        var decimal = _wide(dtype)
        if (
            op in [STD, VAR, SKEW, KURTOSIS, MEDIAN, QUANTILE]
            or (op == PRODUCT and (floating or dtype.is_decimal()))
            or ((op == SUM or op == MEAN) and floating)
            or (op in [MIN, MAX, MODE, VALUE_COUNTS] and floating)
        ):
            var values = _vector_floats(format, count, dtype)
            self._update_vector_floats(values, valid, count, groups)
            return
        var wide = _vector_wide(format, count)
        if op == SUM or op == MEAN:
            if decimal:
                # A narrow decimal adds without a check per row: values
                # under 10^18 cannot carry a 128-bit total past 10^38
                # before 10^20 rows. A 128-bit one is held to the
                # result's precision on every add.
                var checked = dtype.decimal_width() == 128 or (
                    dtype == DataType.INT128
                )
                var limit = precision_limit(self.dtype.precision())
                if grouped:
                    for i in range(count):
                        if not valid[i]:
                            continue
                        var g = ids[unsafe_offset=i]
                        var total: Int128
                        if checked:
                            total = add_total(
                                self.decimals[g], wide[i], limit, self.dtype
                            )
                        else:
                            total = self.decimals[g] + wide[i]
                        self.decimals[g] = total
                        self.counts[g] += 1
                    return
                var total = self.decimals[0]
                var seen = 0
                for i in range(count):
                    if not valid[i]:
                        continue
                    if checked:
                        total = add_total(total, wide[i], limit, self.dtype)
                    else:
                        total = total + wide[i]
                    seen += 1
                self.decimals[0] = total
                self.counts[0] += Int64(seen)
                return
            if grouped:
                var sums = self.int_sums.unsafe_ptr()
                for i in range(count):
                    if valid[i]:
                        ref state = sums.unsafe_offset(ids[unsafe_offset=i])[]
                        state.total += wide[i]
                        state.count += 1
                return
            var total = Int128(0)
            var seen = 0
            for i in range(count):
                if valid[i]:
                    total += wide[i]
                    seen += 1
            self.int_sums[0].total += total
            self.int_sums[0].count += Int64(seen)
            return
        if op == PRODUCT:
            var product = self.logical.product_type()
            var unsigned = product.is_unsigned()
            var wide_product = product.bit_width() == 128
            for i in range(count):
                if valid[i]:
                    var g = ids[unsafe_offset=i] if grouped else 0
                    self.int_products[g] = _checked_product(
                        self.int_products[g], wide[i], unsigned, wide_product
                    )
            return
        var counting = op == MODE or op == VALUE_COUNTS
        if decimal:
            for i in range(count):
                var g = ids[unsafe_offset=i] if grouped else 0
                if counting and not valid[i]:
                    self.values.nulls[g] += 1
                    continue
                if not valid[i]:
                    continue
                var value = wide[i]
                if counting:
                    self.values.add(g, value)
                elif (
                    not self.seen[g]
                    or (op == MAX and value > self.decimals[g])
                    or (op == MIN and value < self.decimals[g])
                ):
                    self.decimals[g] = value
                    self.seen[g] = True
            return
        var unsigned = dtype == DataType.UINT64
        for i in range(count):
            var g = ids[unsafe_offset=i] if grouped else 0
            if counting and not valid[i]:
                self.values.nulls[g] += 1
                continue
            if not valid[i]:
                continue
            var key = _canonical_key(wide[i], unsigned)
            if counting:
                self.values.add(g, Int128(key))
            elif (
                not self.seen[g]
                or (op == MAX and key > self.ints[g])
                or (op == MIN and key < self.ints[g])
            ):
                self.ints[g] = key
                self.seen[g] = True

    def _update_vector_floats(
        mut self,
        values: List[Float64],
        valid: List[Bool],
        count: Int,
        groups: List[Int],
    ) raises:
        """The states from a vector's numbers read as Float64
        (`update_vector`)."""
        var op = self.op
        var counting = op == MODE or op == VALUE_COUNTS
        var grouped = len(groups) > 0
        var ids = groups.unsafe_ptr()
        if (op == STD or op == VAR) and not grouped:
            # Valid values a block at a time, as the column update adds an
            # ungrouped variance, so both routes round alike.
            var block = List[Float64](length=_VARIANCE_BLOCK, fill=0)
            var at = block.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var held = 0
            for i in range(count):
                if not valid[i]:
                    continue
                at.unsafe_store(held, values[i])
                held += 1
                if held == _VARIANCE_BLOCK:
                    self.moments[0].merge(
                        _block_moments[DType.float64](at, held)
                    )
                    held = 0
            if held > 0:
                self.moments[0].merge(_block_moments[DType.float64](at, held))
            _ = block^
            return
        if (op == SUM or op == MEAN) and not grouped:
            var total = Float64(0)
            var seen = 0
            for i in range(count):
                if valid[i]:
                    total += values[i]
                    seen += 1
            self.float_sums[0].total += total
            self.float_sums[0].count += Int64(seen)
            return
        for i in range(count):
            var g = ids[unsafe_offset=i] if grouped else 0
            if counting and not valid[i]:
                self.values.nulls[g] += 1
                continue
            if not valid[i]:
                continue
            var value = values[i]
            if op == SUM or op == MEAN:
                # A group's total takes its rows one at a time, in order,
                # as the column update adds them.
                self.float_sums[g].total += value
                self.float_sums[g].count += 1
            elif op == STD or op == VAR:
                self.moments[g].add(value)
            elif op == MEDIAN or op == QUANTILE:
                self.samples[g].append(value)
            elif op == SKEW or op == KURTOSIS:
                self.moments4[g].add(value)
            elif op == PRODUCT:
                self.float_products[g] *= value
            elif counting:
                self.values.add_float(g, value)
            elif isnan(value):
                self.nan_seen[g] = True
            elif (
                not self.seen[g]
                or (op == MAX and value > self.floats[g])
                or (op == MIN and value < self.floats[g])
            ):
                self.floats[g] = value
                self.seen[g] = True

    def _update_vector_bools(
        mut self,
        format: UnifiedVectorFormat,
        count: Int,
        valid: List[Bool],
        groups: List[Int],
    ) raises:
        """The states from a vector of Booleans (`update_vector`)."""
        var op = self.op
        var counting = op == MODE or op == VALUE_COUNTS
        var grouped = len(groups) > 0
        var ids = groups.unsafe_ptr()
        var data = format.values[DType.uint8]()
        if (op == SUM or op == MEAN) and not grouped:
            var trues = 0
            var seen = 0
            for i in range(count):
                if valid[i]:
                    trues += Int(
                        data[unsafe_offset=format.sel.get_index(i)] != 0
                    )
                    seen += 1
            self.int_sums[0].total += Int128(trues)
            self.int_sums[0].count += Int64(seen)
            return
        for i in range(count):
            var g = ids[unsafe_offset=i] if grouped else 0
            var value = data[unsafe_offset=format.sel.get_index(i)] != 0
            if op == ANY or op == ALL:
                self.logic[g].add(valid[i], value)
                continue
            if counting and not valid[i]:
                self.values.nulls[g] += 1
                continue
            if not valid[i]:
                continue
            if op == SUM or op == MEAN:
                self.int_sums[g].total += Int128(value)
                self.int_sums[g].count += 1
            elif counting:
                self.values.add(g, Int128(Int(value)))
            elif op == PRODUCT:
                self.int_products[g] = _checked_product(
                    self.int_products[g], Int128(value), False
                )
            elif (
                not self.seen[g]
                or (op == MAX and value and not self.bools[g])
                or (op == MIN and not value and self.bools[g])
            ):
                self.bools[g] = value
                self.seen[g] = True

    def _update_vector_strings(
        mut self,
        format: UnifiedVectorFormat,
        count: Int,
        valid: List[Bool],
        groups: List[Int],
    ) raises:
        """The states from a vector of strings (`update_vector`): a value
        is copied into a state only when the state keeps it."""
        var op = self.op
        var counting = op == MODE or op == VALUE_COUNTS
        var grouped = len(groups) > 0
        var ids = groups.unsafe_ptr()
        for i in range(count):
            var g = ids[unsafe_offset=i] if grouped else 0
            if counting and not valid[i]:
                self.values.nulls[g] += 1
                continue
            if not valid[i]:
                continue
            var value = _vector_string(format, i)
            if counting:
                self.values.add_text(g, value)
            elif (
                not self.seen[g]
                or (op == MAX and value > self.strings[g])
                or (op == MIN and value < self.strings[g])
            ):
                self.strings[g] = String(value)
                self.seen[g] = True

    def update_pair_vector(
        mut self,
        left: UnifiedVectorFormat,
        right: UnifiedVectorFormat,
        count: Int,
        left_type: DataType,
        right_type: DataType,
        groups: List[Int] = List[Int](),
    ) raises:
        """Correlation or covariance rows (left, right) straight from two
        vectors, read as Float64 (`update_pair`): row i into group
        `groups[i]`, or group 0 when `groups` is empty; a null on either
        side drops the pair."""
        var xs = _vector_floats(left, count, left_type)
        var ys = _vector_floats(right, count, right_type)
        var x_valid = _vector_valid(left, count)
        var y_valid = _vector_valid(right, count)
        var spearman = len(self.pair_x) > 0
        var grouped = len(groups) > 0
        var ids = groups.unsafe_ptr()
        for i in range(count):
            if not (x_valid[i] and y_valid[i]):
                continue
            var g = ids[unsafe_offset=i] if grouped else 0
            if spearman:
                self.pair_x[g].append(xs[i])
                self.pair_y[g].append(ys[i])
            else:
                self.comoments[g].add(xs[i], ys[i])

    def _update(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        var op = self.op
        if op == ARG_MIN or op == ARG_MAX:
            self._update_arg(chunk, offset, grouped, groups)
            return
        if op == MODE or op == VALUE_COUNTS:
            self._update_mode(chunk, offset, grouped, groups)
            return
        if op == COUNT or op == NULL_COUNT:
            var nulls = op == NULL_COUNT
            if chunk._data.isa[Column[Int128]]():
                _count_valid(
                    chunk._data[Column[Int128]],
                    offset,
                    grouped,
                    groups,
                    nulls,
                    self.counts,
                )
                return
            if chunk._data.isa[Column[Int64]]():
                _count_valid(
                    chunk._data[Column[Int64]],
                    offset,
                    grouped,
                    groups,
                    nulls,
                    self.counts,
                )
            elif chunk._data.isa[Column[Float64]]():
                _count_valid(
                    chunk._data[Column[Float64]],
                    offset,
                    grouped,
                    groups,
                    nulls,
                    self.counts,
                )
            elif chunk._data.isa[BoolColumn]():
                _count_valid(
                    chunk._data[BoolColumn],
                    offset,
                    grouped,
                    groups,
                    nulls,
                    self.counts,
                )
            else:
                _count_valid(
                    chunk._data[StringColumn],
                    offset,
                    grouped,
                    groups,
                    nulls,
                    self.counts,
                )
        elif op == LEN:
            for i in range(len(chunk)):
                self.counts[_group(grouped, groups, offset + i)] += 1
        elif (op == SUM or op == MEAN) and _wide(self.dtype):
            ref column = chunk._data[Column[Int128]]
            var limit = precision_limit(self.dtype.precision())
            var sums = self.decimals.unsafe_ptr()
            var counts = self.counts.unsafe_ptr()
            if column.null_count() == 0:
                # No validity to read: values and group ids through
                # pointers, as the integer and float sums do (#382).
                var values = (
                    column._data[].unsafe_ptr().unsafe_offset(column._offset)
                )
                var ids = groups.unsafe_ptr().unsafe_offset(offset)
                for i in range(len(column)):
                    var g = ids[unsafe_offset=i] if grouped else 0
                    sums[unsafe_offset=g] = add_total(
                        sums[unsafe_offset=g],
                        values[unsafe_offset=i],
                        limit,
                        self.dtype,
                    )
                    counts[unsafe_offset=g] += 1
            else:
                for i in range(len(column)):
                    if column._valid(i):
                        var g = _group(grouped, groups, offset + i)
                        sums[unsafe_offset=g] = add_total(
                            sums[unsafe_offset=g],
                            column._get(i),
                            limit,
                            self.dtype,
                        )
                        counts[unsafe_offset=g] += 1
        elif (op == SUM or op == MEAN) and self.dtype == DataType.INT64:
            _sum_ints[DType.int64](
                chunk._data[Column[Int64]],
                offset,
                grouped,
                groups,
                self.int_sums,
            )
        elif op == SUM or op == MEAN:
            _sum_floats[DType.float64](
                chunk._data[Column[Float64]],
                offset,
                grouped,
                groups,
                self.float_sums,
            )
        elif op == ANY or op == ALL:
            ref column = chunk._data[BoolColumn]
            for i in range(len(column)):
                self.logic[_group(grouped, groups, offset + i)].add(
                    column._valid(i), column._get(i)
                )
        elif (op == STD or op == VAR) and not grouped:
            if chunk._data.isa[Column[Int64]]():
                _variance_blocks(
                    self.moments[0], chunk._data[Column[Int64]], 0, len(chunk)
                )
            else:
                _variance_blocks(
                    self.moments[0], chunk._data[Column[Float64]], 0, len(chunk)
                )
        elif op == STD or op == VAR or op == MEDIAN or op == QUANTILE:
            for i in range(len(chunk)):
                var value: Float64
                if chunk._data.isa[Column[Int64]]():
                    if not chunk._data[Column[Int64]]._valid(i):
                        continue
                    value = Float64(chunk._data[Column[Int64]]._get(i))
                else:
                    if not chunk._data[Column[Float64]]._valid(i):
                        continue
                    value = chunk._data[Column[Float64]]._get(i)
                var g = _group(grouped, groups, offset + i)
                if op == STD or op == VAR:
                    self.moments[g].add(value)
                else:
                    self.samples[g].append(value)
        elif op == MIN or op == MAX:
            var is_max = op == MAX
            if chunk._data.isa[Column[Int128]]():
                ref column = chunk._data[Column[Int128]]
                for i in range(len(column)):
                    if not column._valid(i):
                        continue
                    var g = _group(grouped, groups, offset + i)
                    var value = column._get(i)
                    if (
                        not self.seen[g]
                        or (is_max and value > self.decimals[g])
                        or (not is_max and value < self.decimals[g])
                    ):
                        self.decimals[g] = value
                        self.seen[g] = True
                return
            if chunk._data.isa[Column[Int64]]():
                _extreme(
                    chunk._data[Column[Int64]],
                    offset,
                    grouped,
                    groups,
                    is_max,
                    self.seen,
                    self.ints,
                )
            elif chunk._data.isa[Column[Float64]]():
                ref column = chunk._data[Column[Float64]]
                for i in range(len(column)):
                    if not column._valid(i):
                        continue
                    var g = _group(grouped, groups, offset + i)
                    var value = column._get(i)
                    if isnan(value):
                        self.nan_seen[g] = True
                    elif (
                        not self.seen[g]
                        or (is_max and value > self.floats[g])
                        or (not is_max and value < self.floats[g])
                    ):
                        self.floats[g] = value
                        self.seen[g] = True
            elif chunk._data.isa[BoolColumn]():
                _extreme(
                    chunk._data[BoolColumn],
                    offset,
                    grouped,
                    groups,
                    is_max,
                    self.seen,
                    self.bools,
                )
            else:
                _extreme(
                    chunk._data[StringColumn],
                    offset,
                    grouped,
                    groups,
                    is_max,
                    self.seen,
                    self.strings,
                )
        elif (op == FIRST or op == LAST) and self.logical.is_nested():
            var last = op == LAST
            var at = len(self.nested_chunks)
            var used = False
            for i in range(len(chunk)):
                var g = _group(grouped, groups, offset + i)
                if last or not self.seen[g]:
                    self.seen[g] = True
                    self.nested_picks[g] = (at << 32) | i
                    used = True
            if used:
                self.nested_chunks.append(chunk.copy())
        elif op == FIRST or op == LAST:
            var last = op == LAST
            if chunk._data.isa[Column[Int128]]():
                _pick(
                    chunk._data[Column[Int128]],
                    offset,
                    grouped,
                    groups,
                    last,
                    self.seen,
                    self.picked_valid,
                    self.decimals,
                )
                return
            if chunk._data.isa[Column[Int64]]():
                _pick(
                    chunk._data[Column[Int64]],
                    offset,
                    grouped,
                    groups,
                    last,
                    self.seen,
                    self.picked_valid,
                    self.ints,
                )
            elif chunk._data.isa[Column[Float64]]():
                _pick(
                    chunk._data[Column[Float64]],
                    offset,
                    grouped,
                    groups,
                    last,
                    self.seen,
                    self.picked_valid,
                    self.floats,
                )
            elif chunk._data.isa[BoolColumn]():
                _pick(
                    chunk._data[BoolColumn],
                    offset,
                    grouped,
                    groups,
                    last,
                    self.seen,
                    self.picked_valid,
                    self.bools,
                )
            else:
                _pick(
                    chunk._data[StringColumn],
                    offset,
                    grouped,
                    groups,
                    last,
                    self.seen,
                    self.picked_valid,
                    self.strings,
                )
        elif op == N_UNIQUE:
            if chunk._data.isa[Column[Int64]]():
                ref column = chunk._data[Column[Int64]]
                for i in range(len(column)):
                    var g = _group(grouped, groups, offset + i)
                    if column._valid(i):
                        self._add_distinct(
                            g, bitcast[DType.uint64](column._get(i))
                        )
                    else:
                        self.picked_valid[g] = True
            elif chunk._data.isa[Column[Float64]]():
                ref column = chunk._data[Column[Float64]]
                for i in range(len(column)):
                    var g = _group(grouped, groups, offset + i)
                    if column._valid(i):
                        self._add_distinct(g, float_key(column._get(i)))
                    else:
                        self.picked_valid[g] = True
            elif chunk._data.isa[BoolColumn]():
                ref column = chunk._data[BoolColumn]
                for i in range(len(column)):
                    self.logic[_group(grouped, groups, offset + i)].add(
                        column._valid(i), column._get(i)
                    )
            else:
                _distinct(
                    chunk._data[StringColumn],
                    offset,
                    grouped,
                    groups,
                    self.string_sets,
                    self.picked_valid,
                )
        else:
            raise Error("Unsupported reduction")

    def _update_arg(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        """Track the first best value and its index within each group, and
        the first NaN, which counts only when a group has nothing else."""
        var is_max = self.op == ARG_MAX
        if _wide(self.dtype):
            # Decimal32/64 inputs are widened by update(), preserving their
            # exact scaled integer order without converting through Float64.
            ref column = chunk._data[Column[Int128]]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                var at = self.counts[g]
                self.counts[g] += 1
                if not column._valid(i):
                    continue
                var value = column._get(i)
                if (
                    not self.seen[g]
                    or (is_max and value > self.decimals[g])
                    or (not is_max and value < self.decimals[g])
                ):
                    self.decimals[g] = value
                    self.positions[g] = at
                    self.seen[g] = True
        elif chunk._data.isa[Column[Int64]]():
            ref column = chunk._data[Column[Int64]]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                var at = self.counts[g]
                self.counts[g] += 1
                if not column._valid(i):
                    continue
                var value = column._get(i)
                if (
                    not self.seen[g]
                    or (is_max and value > self.ints[g])
                    or (not is_max and value < self.ints[g])
                ):
                    self.ints[g] = value
                    self.positions[g] = at
                    self.seen[g] = True
        elif chunk._data.isa[Column[Float64]]():
            ref column = chunk._data[Column[Float64]]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                var at = self.counts[g]
                self.counts[g] += 1
                if not column._valid(i):
                    continue
                var value = column._get(i)
                if isnan(value):
                    if not self.nan_seen[g]:
                        self.nan_seen[g] = True
                        self.nan_positions[g] = at
                elif (
                    not self.seen[g]
                    or (is_max and value > self.floats[g])
                    or (not is_max and value < self.floats[g])
                ):
                    self.floats[g] = value
                    self.positions[g] = at
                    self.seen[g] = True
        elif chunk._data.isa[BoolColumn]():
            ref column = chunk._data[BoolColumn]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                var at = self.counts[g]
                self.counts[g] += 1
                if not column._valid(i):
                    continue
                var value = column._get(i)
                if (
                    not self.seen[g]
                    or (is_max and value and not self.bools[g])
                    or (not is_max and not value and self.bools[g])
                ):
                    self.bools[g] = value
                    self.positions[g] = at
                    self.seen[g] = True
        else:
            ref column = chunk._data[StringColumn]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                var at = self.counts[g]
                self.counts[g] += 1
                if not column._valid(i):
                    continue
                var value = column._get(i)
                if (
                    not self.seen[g]
                    or (is_max and value > self.strings[g])
                    or (not is_max and value < self.strings[g])
                ):
                    self.strings[g] = String(value)
                    self.positions[g] = at
                    self.seen[g] = True

    def _update_mode(
        mut self, chunk: Series, offset: Int, grouped: Bool, groups: List[Int]
    ) raises:
        if _wide(self.dtype):
            ref column = chunk._data[Column[Int128]]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                if not column._valid(i):
                    self.values.nulls[g] += 1
                    continue
                self.values.add(g, column._get(i))
        elif chunk._data.isa[Column[Int64]]():
            ref column = chunk._data[Column[Int64]]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                if not column._valid(i):
                    self.values.nulls[g] += 1
                    continue
                self.values.add(g, Int128(column._get(i)))
        elif chunk._data.isa[Column[Float64]]():
            ref column = chunk._data[Column[Float64]]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                if not column._valid(i):
                    self.values.nulls[g] += 1
                    continue
                self.values.add_float(g, column._get(i))
        elif chunk._data.isa[BoolColumn]():
            ref column = chunk._data[BoolColumn]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                if not column._valid(i):
                    self.values.nulls[g] += 1
                    continue
                self.values.add(g, Int128(Int(column._get(i))))
        else:
            ref column = chunk._data[StringColumn]
            for i in range(len(column)):
                var g = _group(grouped, groups, offset + i)
                if not column._valid(i):
                    self.values.nulls[g] += 1
                    continue
                self.values.add_text(g, column._get(i))

    def _better(self, other: Self, g: Int, source: Int, is_max: Bool) -> Bool:
        """Whether other's value for `source` strictly beats ours for `g`."""
        if _wide(self.dtype):
            return (
                other.decimals[source]
                > self.decimals[g] if is_max else other.decimals[source]
                < self.decimals[g]
            )
        if self.dtype == DataType.INT64:
            return (
                other.ints[source]
                > self.ints[g] if is_max else other.ints[source]
                < self.ints[g]
            )
        if self.dtype == DataType.FLOAT64:
            return (
                other.floats[source]
                > self.floats[g] if is_max else other.floats[source]
                < self.floats[g]
            )
        if self.dtype == DataType.BOOL:
            return (
                other.bools[source]
                > self.bools[g] if is_max else other.bools[source]
                < self.bools[g]
            )
        return (
            other.strings[source]
            > self.strings[g] if is_max else other.strings[source]
            < self.strings[g]
        )

    @always_inline
    def _add_distinct(mut self, g: Int, key: UInt64):
        """Count `key` (a number's equality key) among group g's distinct
        values. The first is held in `distinct_first` and the group's set
        is used only from a second: a set's first insertion allocates it,
        about 350 ns, which was nearly all of n_unique over 1.5M groups
        that each hold one value (#326)."""
        var state = self.distinct_state[g]
        if state == 0:
            self.distinct_first[g] = key
            self.distinct_state[g] = 1
        elif state == 1:
            if self.distinct_first[g] != key:
                self._spill_distinct(g, self.distinct_first[g])
                self._spill_distinct(g, key)
                self.distinct_state[g] = 2
        else:
            self._spill_distinct(g, key)

    @always_inline
    def _spill_distinct(mut self, g: Int, key: UInt64):
        if self.dtype == DataType.INT64:
            self.int_sets[g][bitcast[DType.int64](key)] = True
        else:
            self.float_sets[g][key] = True

    def merge(
        mut self,
        other: Self,
        groups: List[Int] = List[Int](),
        sources: List[Int] = List[Int](),
    ) raises:
        """Fold in the state of the next, disjoint row partition.

        Partitions are merged in row order, so first/last and tie-breaking
        (ties keep the earlier value) match a single-threaded pass. `groups`
        maps other's group ids to this reducer's. `sources` instead selects
        other's groups in order, into this reducer's groups 0, 1, ...; a
        streaming state uses it to copy one hash part's groups (#326). Both
        merge other's group `sources[k]` into this one's `groups[k]` (the
        aggregate table's states by address, `_K_STATE`).
        """
        var op = self.op
        var is_max = op == MAX
        var limit = precision_limit(
            self.dtype.precision()
        ) if self.dtype.is_decimal() else Int128(0)
        var steps = len(sources) if len(sources) else other.group_count
        if len(self.nested_picks) > 0:
            # Other's picked chunks are shared (not copied) after this one's.
            self.nested_base = len(self.nested_chunks)
            for chunk in other.nested_chunks:
                self.nested_chunks.append(chunk.copy())
        for step in range(steps):
            var source = sources[step] if len(sources) else step
            var g: Int
            if len(sources):
                g = groups[step] if len(groups) else step
            else:
                g = groups[source] if len(groups) else source
            if op == APPROX_N_UNIQUE:
                self.sketches[g].merge(other.sketches[source])
            elif op == APPROX_QUANTILE:
                self.digests[g].merge(other.digests[source])
            elif is_value_reduction(op):
                self.counts[g] += other.counts[source]
                self.value_nan[g] = self.value_nan[g] or other.value_nan[source]
                if op == ENTROPY:
                    self.value_first[g] += other.value_first[source]
                    self.value_second[g] += other.value_second[source]
                elif op == NAN_MAX:
                    self.value_first[g] = max(
                        self.value_first[g], other.value_first[source]
                    )
                else:
                    self.value_first[g] = min(
                        self.value_first[g], other.value_first[source]
                    )
            elif is_bitwise_reduction(op):
                if other.bit_seen[source]:
                    self._fold_bits(g, other.bit_values[source])
                    self.bit_seen[g] = True
            elif op == COUNT or op == NULL_COUNT or op == LEN:
                self.counts[g] += other.counts[source]
            elif op == PRODUCT:
                if len(self.int_products) > 0:
                    self.int_products[g] = _checked_product(
                        self.int_products[g],
                        other.int_products[source],
                        self.logical.product_type().is_unsigned(),
                        self.logical.product_type().bit_width() == 128,
                    )
                else:
                    self.float_products[g] *= other.float_products[source]
            elif op == SUM or op == MEAN:
                if _wide(self.dtype):
                    self.decimals[g] = add_total(
                        self.decimals[g],
                        other.decimals[source],
                        limit,
                        self.dtype,
                    )
                    self.counts[g] += other.counts[source]
                    continue
                if self.dtype == DataType.INT64:
                    self.int_sums[g].merge(other.int_sums[source])
                else:
                    self.float_sums[g].merge(other.float_sums[source])
            elif op == STD or op == VAR:
                self.moments[g].merge(other.moments[source])
            elif op == ARG_MIN or op == ARG_MAX:
                # Other's indices count from the start of its partition,
                # which follows every row this state has seen for g.
                var shift = self.counts[g]
                if other.nan_seen[source] and not self.nan_seen[g]:
                    self.nan_seen[g] = True
                    self.nan_positions[g] = shift + other.nan_positions[source]
                if other.seen[source] and (
                    not self.seen[g]
                    or self._better(other, g, source, op == ARG_MAX)
                ):
                    self._take_value(other, g, source)
                    self.positions[g] = shift + other.positions[source]
                self.counts[g] += other.counts[source]
            elif op == SKEW or op == KURTOSIS:
                self.moments4[g].merge(other.moments4[source])
            elif op == CORR or op == COV:
                if len(self.pair_x) > 0:
                    for value in other.pair_x[source]:
                        self.pair_x[g].append(value)
                    for value in other.pair_y[source]:
                        self.pair_y[g].append(value)
                else:
                    self.comoments[g].merge(other.comoments[source])
            elif op == MODE or op == VALUE_COUNTS:
                self.values.merge(g, other.values, source)
            elif op == MEDIAN or op == QUANTILE:
                self.samples[g].extend(Span(other.samples[source]))
            elif op == ANY or op == ALL:
                self.logic[g].merge(other.logic[source])
            elif op == N_UNIQUE:
                if self.dtype == DataType.BOOL:
                    self.logic[g].merge(other.logic[source])
                    continue
                self.picked_valid[g] = (
                    self.picked_valid[g] or other.picked_valid[source]
                )
                if (
                    self.dtype == DataType.INT64
                    or self.dtype == DataType.FLOAT64
                ):
                    var state = other.distinct_state[source]
                    if state == 1:
                        self._add_distinct(g, other.distinct_first[source])
                    elif state == 2 and self.dtype == DataType.INT64:
                        for key in other.int_sets[source].keys():
                            self._add_distinct(g, bitcast[DType.uint64](key))
                    elif state == 2:
                        for key in other.float_sets[source].keys():
                            self._add_distinct(g, key)
                else:
                    for key in other.string_sets[source].keys():
                        self.string_sets[g][key] = True
            elif op == MIN or op == MAX:
                if self.dtype == DataType.FLOAT64:
                    self.nan_seen[g] = (
                        self.nan_seen[g] or other.nan_seen[source]
                    )
                if not other.seen[source]:
                    continue
                var take = not self.seen[g]
                if not take:
                    if _wide(self.dtype):
                        take = (
                            other.decimals[source]
                            > self.decimals[g] if is_max else other.decimals[
                                source
                            ]
                            < self.decimals[g]
                        )
                    elif self.dtype == DataType.INT64:
                        take = (
                            other.ints[source]
                            > self.ints[g] if is_max else other.ints[source]
                            < self.ints[g]
                        )
                    elif self.dtype == DataType.FLOAT64:
                        take = (
                            other.floats[source]
                            > self.floats[g] if is_max else other.floats[source]
                            < self.floats[g]
                        )
                    elif self.dtype == DataType.BOOL:
                        take = (
                            other.bools[source]
                            > self.bools[g] if is_max else other.bools[source]
                            < self.bools[g]
                        )
                    else:
                        take = (
                            other.strings[source]
                            > self.strings[g] if is_max else other.strings[
                                source
                            ]
                            < self.strings[g]
                        )
                if take:
                    self._take_value(other, g, source)
            elif op == FIRST or op == LAST:
                if other.seen[source] and (op == LAST or not self.seen[g]):
                    self._take_value(other, g, source)
                    self.picked_valid[g] = other.picked_valid[source]

    def _take_value(mut self, other: Self, g: Int, source: Int):
        self.seen[g] = True
        if len(self.nested_picks) > 0:
            # Other's chunks follow this one's from `nested_base` (`merge`).
            self.nested_picks[g] = other.nested_picks[source] + (
                self.nested_base << 32
            )
            return
        if _wide(self.dtype):
            self.decimals[g] = other.decimals[source]
        elif self.dtype == DataType.INT64:
            self.ints[g] = other.ints[source]
        elif self.dtype == DataType.FLOAT64:
            self.floats[g] = other.floats[source]
        elif self.dtype == DataType.BOOL:
            self.bools[g] = other.bools[source]
        else:
            self.strings[g] = other.strings[source]

    def grow(mut self, count: Int):
        """Add empty states for groups [group_count, count), in place.

        Existing states are neither copied nor rebuilt: a reducer for just
        the new groups supplies their empty states, and each per-group list
        is extended with a copy of its counterpart, which holds only the new
        groups. Lists this operation does not use
        are empty in both, so they stay empty. Rebuilding the reducer and
        merging the old state into it (as this used to) re-inserted every
        n_unique set whenever a streaming batch brought a new group (#326).
        """
        if count <= self.group_count:
            return
        var added = Self(
            self.op,
            self.input,
            count - self.group_count,
            self.min_count,
            self.integer,
            self.floating,
            self.text,
            self.logical,
        )
        self.sketches.extend(added.sketches.copy())
        self.bit_values.extend(added.bit_values.copy())
        self.value_first.extend(added.value_first.copy())
        self.value_second.extend(added.value_second.copy())
        self.value_nan.extend(added.value_nan.copy())
        self.digests.extend(added.digests.copy())
        self.bit_seen.extend(added.bit_seen.copy())
        self.counts.extend(added.counts.copy())
        self.int_sums.extend(added.int_sums.copy())
        self.float_sums.extend(added.float_sums.copy())
        self.logic.extend(added.logic.copy())
        self.moments.extend(added.moments.copy())
        self.samples.extend(added.samples.copy())
        self.seen.extend(added.seen.copy())
        self.nan_seen.extend(added.nan_seen.copy())
        self.picked_valid.extend(added.picked_valid.copy())
        self.ints.extend(added.ints.copy())
        self.floats.extend(added.floats.copy())
        self.decimals.extend(added.decimals.copy())
        self.bools.extend(added.bools.copy())
        self.strings.extend(added.strings.copy())
        self.nested_picks.extend(added.nested_picks.copy())
        self.int_sets.extend(added.int_sets.copy())
        self.float_sets.extend(added.float_sets.copy())
        self.distinct_first.extend(added.distinct_first.copy())
        self.distinct_state.extend(added.distinct_state.copy())
        self.string_sets.extend(added.string_sets.copy())
        self.positions.extend(added.positions.copy())
        self.nan_positions.extend(added.nan_positions.copy())
        self.moments4.extend(added.moments4.copy())
        self.comoments.extend(added.comoments.copy())
        self.pair_x.extend(added.pair_x.copy())
        self.pair_y.extend(added.pair_y.copy())
        if self.op == MODE or self.op == VALUE_COUNTS:
            self.values.grow(count)
        self.int_products.extend(added.int_products.copy())
        self.float_products.extend(added.float_products.copy())
        self.group_count = count

    def finish(self) raises -> Series:
        return half_output(self._finish_states(), self.op, self.logical)

    def _finish_states(self) raises -> Series:
        if self.finished:
            return self.finished.value().copy()
        if self.op == EXPR_MAX_BY or self.op == EXPR_MIN_BY:
            # No rows reached the groups (the aggregate table fills
            # `finished` for groups that have rows): each picks no value.
            return Series.full_null("", self.logical, self.group_count)
        if self.op == IMPLODE:
            # No rows reached the groups' lists (the aggregate table fills
            # `finished` for groups that have rows): each list is empty.
            var child = Series.full_null("item", self.logical, 0)
            child._field_metadata = self.metadata
            return Series(
                "",
                ListColumn(
                    List[Int64](length=self.group_count + 1, fill=0), child^
                ),
            )
        if (self.op == FIRST or self.op == LAST) and self.logical.is_nested():
            # Each group's picked row, read out of its chunk; null where
            # no row reached the group.
            if len(self.nested_chunks) == 0:
                return Series.full_null("", self.logical, self.group_count)
            # Only the chunks some group picked from are joined.
            var starts = List[Int](length=len(self.nested_chunks), fill=-1)
            var used = List[Series]()
            var total = 0
            var rows = List[Int](capacity=self.group_count)
            for g in range(self.group_count):
                var pick = (
                    self.nested_picks[g] if g < len(self.nested_picks) else -1
                )
                if pick < 0:
                    rows.append(-1)
                    continue
                var c = pick >> 32
                if starts[c] < 0:
                    starts[c] = total
                    total += len(self.nested_chunks[c])
                    used.append(self.nested_chunks[c].copy())
                rows.append(starts[c] + (pick & 0xFFFFFFFF))
            if len(used) == 0:
                return Series.full_null("", self.logical, self.group_count)
            var values = (
                Series._from_chunks(used).rechunk() if len(used)
                > 1 else used[0].copy()
            )
            return values.take_or_null(rows).rename("")
        var op = self.op
        if op == APPROX_N_UNIQUE:
            var counts = List[UInt32](capacity=self.group_count)
            for sketch in self.sketches:
                counts.append(UInt32(min(Int(UInt32.max), sketch.estimate())))
            return Series("", Column[UInt32](counts^))
        if is_bitwise_reduction(op):
            return self._finish_bits()
        if is_value_reduction(op):
            return self._finish_values()
        if op == APPROX_QUANTILE:
            return self._finish_digests()
        if op == PRODUCT:
            # Never null: an empty or all-null group's product is 1.
            var dtype = self.logical.product_type()
            if len(self.int_products) > 0:
                if dtype == DataType.INT128 or dtype == DataType.UINT128:
                    var wide = Series(
                        "", Column[Int128](self.int_products.copy())
                    )
                    if dtype == DataType.UINT128:
                        return unsigned_bits(wide)
                    return wide^
                if dtype == DataType.UINT64:
                    var unsigned = List[UInt64](capacity=self.group_count)
                    for value in self.int_products:
                        unsigned.append(value.cast[DType.uint64]())
                    return Series("", Column[UInt64](unsigned^))
                var signed = List[Int64](capacity=self.group_count)
                for value in self.int_products:
                    signed.append(value.cast[DType.int64]())
                return Series("", Column[Int64](signed^))
            if dtype == DataType.FLOAT32 or dtype == DataType.FLOAT16:
                return Series(
                    "", Column[Float64](self.float_products.copy())
                ).cast(dtype)
            return Series("", Column[Float64](self.float_products.copy()))
        if op == MODE:
            return self._finish_mode()
        if op == VALUE_COUNTS:
            return self._finish_value_counts()
        if (
            op == ARG_MIN
            or op == ARG_MAX
            or op == SKEW
            or op == KURTOSIS
            or op == CORR
            or op == COV
        ):
            return self._finish()
        if _wide(self.logical):
            return self._finish()
        if self.input == self.dtype:
            return self._finish()
        if op == SUM and self.input.is_integer():
            return self._integer_sum()
        var result = self._finish()
        if op == SUM or op == MIN or op == MAX or op == FIRST or op == LAST:
            return _from_canonical(result, self.input)
        return result^

    def _finish_bits(self) raises -> Series:
        """Each group's folded bits in the input's type; null where no
        valid value reached the group."""
        var target = self.logical
        var storage = DataType.UINT8 if target == DataType.BOOL else target
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            comptime if D.is_integral() and size_of[Scalar[D]]() <= 8:
                if storage == DataType.of(D):
                    var values = List[Scalar[D]](capacity=self.group_count)
                    for g in range(self.group_count):
                        # The narrowing cast keeps the input's own bits.
                        values.append(self.bit_values[g].cast[D]())
                    var result = Series(
                        "", Column[Scalar[D]](values^, self.bit_seen.copy())
                    )
                    if target == DataType.BOOL:
                        return result.cast(DataType.BOOL)
                    return result^
        raise Error("Unsupported bitwise reduction type: " + target.name())

    def _finish_mode(self) raises -> Series:
        """Each group's most frequent values as a list: ascending, NaN above
        numbers, null last. A group with no rows has an empty list."""
        var offsets = List[Int64](capacity=self.group_count + 1)
        offsets.append(0)
        var picks = List[Int]()
        for g in range(self.group_count):
            picks.extend(self.values.most_frequent(g))
            offsets.append(Int64(len(picks)))
        return Series(
            "", ListColumn(offsets^, self._counted(picks).rename("item"))
        )

    def _finish_value_counts(self) raises -> Series:
        """Per group, a list of {value, count} structs: every distinct value
        (null last), ascending by value, or by count descending when sorted
        (ties by value)."""
        var names = split_names(self.text)
        var by_count = (self.integer & 1) != 0
        var normalize = (self.integer & 2) != 0
        var offsets = List[Int64](capacity=self.group_count + 1)
        offsets.append(0)
        var picks = List[Int]()
        var counts = List[UInt32]()
        var shares = List[Float64]()
        for g in range(self.group_count):
            var first = len(picks)
            picks.extend(self.values.every(g, by_count))
            var total = Int64(0)
            for k in range(first, len(picks)):
                total += self.values.counts_of(g, picks[k])
            for k in range(first, len(picks)):
                var count = self.values.counts_of(g, picks[k])
                if normalize:
                    shares.append(Float64(count) / Float64(total))
                else:
                    counts.append(UInt32(count))
            offsets.append(Int64(len(picks)))
        var tally = Series(
            names[1], Column[Float64](shares^)
        ) if normalize else Series(names[1], Column[UInt32](counts^))
        var fields: List[Series] = [
            self._counted(picks).rename(names[0]),
            tally^,
        ]
        var structs = Series("", StructColumn(fields^))
        return Series("", ListColumn(offsets^, structs.rename("item")))

    def _counted(self, picks: List[Int]) raises -> Series:
        """The values of the pairs `picks` of `values` (-1 a null), in the
        input's type."""
        var n = len(picks)
        var valid = List[Bool](capacity=n)
        for pair in picks:
            valid.append(pair >= 0)
        var out: Series
        if _wide(self.dtype):
            var values = List[Int128](length=n, fill=0)
            for k in range(n):
                if picks[k] >= 0:
                    values[k] = self.values.pairs[picks[k]].key
            out = self._decimal_distribution(values^, valid^)
        elif self.input == DataType.BOOL:
            var flags = List[Bool](length=n, fill=False)
            for k in range(n):
                if picks[k] >= 0:
                    flags[k] = self.values.pairs[picks[k]].key != 0
            out = Series("", BoolColumn(flags, valid))
        elif self.dtype == DataType.INT64:
            var values = List[Int64](length=n, fill=0)
            for k in range(n):
                if picks[k] >= 0:
                    values[k] = Int64(self.values.pairs[picks[k]].key)
            out = _from_canonical(
                Series("", Column[Int64](values^, valid)), self.input
            )
        elif self.dtype == DataType.FLOAT64:
            var values = List[Float64](length=n, fill=0)
            for k in range(n):
                if picks[k] >= 0:
                    values[k] = self.values.floats[picks[k]]
            out = _from_canonical(
                Series("", Column[Float64](values^, valid)), self.input
            )
        else:
            var values = List[String](length=n, fill="")
            for k in range(n):
                if picks[k] >= 0:
                    values[k] = self.values.texts[picks[k]]
            out = Series("", StringColumn(values, valid))
        if self.logical.is_temporal() or self.logical._is_bytes():
            out = out.with_dtype(self.logical)
        return out^

    def _decimal_distribution(
        self, var values: List[Int128], var valid: List[Bool]
    ) raises -> Series:
        """Restore the original decimal storage without rescaling or rounding."""
        if self.logical == DataType.UINT128:
            return from_ordered_bits(Series("", Column[Int128](values^, valid)))
        if self.logical.decimal_width() == 32:
            var narrow = List[Int32](capacity=len(values))
            for value in values:
                narrow.append(Int32(value))
            return Series("", Column[Int32](narrow^, valid)).with_dtype(
                self.logical
            )
        if self.logical.decimal_width() == 64:
            var narrow = List[Int64](capacity=len(values))
            for value in values:
                narrow.append(Int64(value))
            return Series("", Column[Int64](narrow^, valid)).with_dtype(
                self.logical
            )
        return Series("", Column[Int128](values^, valid)).with_dtype(
            self.logical
        )

    def sum_dtype(self) -> DataType:
        """The type an integer sum is finished as: UInt32 for a count of
        true Booleans, else the input's `sum_type`."""
        if self.logical == DataType.BOOL:
            return DataType.UINT32
        return self.input.sum_type()

    def _integer_sum(self) raises -> Series:
        """Exact sums of narrow or unsigned integers in their sum type."""
        var n = self.group_count
        var target = self.sum_dtype()
        var valid = List[Bool](length=n, fill=False)
        for g in range(n):
            valid[g] = self.int_sums[g].count >= Int64(self.min_count)
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            comptime if D.is_integral():
                if target == DataType.of(D):
                    var output = List[Scalar[D]](length=n, fill=0)
                    for g in range(n):
                        if not valid[g]:
                            continue
                        var total = self.int_sums[g].total
                        if (
                            total > Scalar[D].max.cast[DType.int128]()
                            or total < Scalar[D].min.cast[DType.int128]()
                        ):
                            raise Error(
                                target.name() + " expression sum" + OVERFLOW
                            )
                        output[g] = total.cast[D]()
                    return Series("", Column[Scalar[D]](output^, valid))
        raise Error("Unsupported sum type " + target.name())

    def _finish(self) raises -> Series:
        var op = self.op
        var n = self.group_count
        var valid = List[Bool](length=n, fill=True)
        if op == ARG_MIN or op == ARG_MAX:
            var output = List[UInt32](length=n, fill=0)
            for g in range(n):
                valid[g] = self.seen[g] or self.nan_seen[g]
                output[g] = UInt32(
                    self.positions[g] if self.seen[g] else self.nan_positions[g]
                )
            return Series("", Column[UInt32](output^, valid))
        if op == SKEW or op == KURTOSIS:
            var output = List[Float64](length=n, fill=0)
            var bias = (self.integer & 1) != 0
            var fisher = (self.integer & 2) != 0
            for g in range(n):
                var value = self.moments4[g].skew(
                    bias
                ) if op == SKEW else self.moments4[g].kurtosis(fisher, bias)
                valid[g] = Bool(value)
                if value:
                    output[g] = value.value()
            return Series("", Column[Float64](output^, valid))
        if op == CORR or op == COV:
            var output = List[Float64](length=n, fill=0)
            for g in range(n):
                if len(self.pair_x) > 0:
                    output[g] = _spearman(self.pair_x[g], self.pair_y[g])
                elif op == CORR:
                    output[g] = self.comoments[g].correlation()
                else:
                    var value = self.comoments[g].covariance(Int(self.integer))
                    valid[g] = Bool(value)
                    if value:
                        output[g] = value.value()
            return Series("", Column[Float64](output^, valid))
        if op == COUNT or op == NULL_COUNT or op == LEN:
            return Series("", Column[Int64](self.counts.copy()))
        if op == MEAN and _wide(self.dtype):
            var means = List[Float64](length=n, fill=0)
            for g in range(n):
                valid[g] = self.counts[g] > 0
                if valid[g]:
                    means[g] = decimal_mean(
                        self.decimals[g], self.counts[g], self.dtype.scale()
                    )
            return Series("", Column[Float64](means^, valid))
        if op == SUM and _wide(self.dtype):
            var decimal_valid = List[Bool](length=n, fill=False)
            for g in range(n):
                decimal_valid[g] = self.counts[g] >= Int64(self.min_count)
            var totals = Series(
                "", Column[Int128](self.decimals.copy(), decimal_valid)
            )
            if self.dtype == DataType.UINT128:
                return unsigned_bits(totals)
            return totals.with_dtype(self.dtype)
        if op == SUM and self.dtype == DataType.INT64:
            var output = List[Int64](length=n, fill=0)
            for g in range(n):
                valid[g] = self.int_sums[g].count >= Int64(self.min_count)
                if valid[g]:
                    output[g] = self.int_sums[g].value()
            return Series("", Column[Int64](output^, valid))
        if op == SUM:
            var output = List[Float64](length=n, fill=0)
            for g in range(n):
                valid[g] = self.float_sums[g].count >= Int64(self.min_count)
                if valid[g]:
                    output[g] = self.float_sums[g].total
            return Series("", Column[Float64](output^, valid))
        if op == MEAN:
            var output = List[Float64](length=n, fill=0)
            for g in range(n):
                if self.dtype == DataType.INT64:
                    ref state = self.int_sums[g]
                    valid[g] = state.count > 0
                    if valid[g]:
                        output[g] = state.total.cast[DType.float64]() / Float64(
                            state.count
                        )
                else:
                    ref state = self.float_sums[g]
                    valid[g] = state.count > 0
                    if valid[g]:
                        output[g] = state.total / Float64(state.count)
            return Series("", Column[Float64](output^, valid))
        if op == STD or op == VAR:
            var output = List[Float64](length=n, fill=0)
            for g in range(n):
                # The root is taken inside the state: a standard deviation
                # is in range whenever the values are, and its square may
                # not be.
                var value = self.moments[g].std(
                    Int(self.integer)
                ) if op == STD else self.moments[g].variance(Int(self.integer))
                valid[g] = Bool(value)
                if value:
                    output[g] = value.value()
            return Series("", Column[Float64](output^, valid))
        if op == MEDIAN or op == QUANTILE:
            var output = List[Float64](length=n, fill=0)
            _group_quantiles(
                self.samples, self.floating, self.text, output, valid
            )
            return quantile_output(
                Series("", Column[Float64](output^, valid)), self.logical
            )
        if op == N_UNIQUE:
            var output = List[Int64](length=n, fill=0)
            var include_nulls = self.integer == 0
            for g in range(n):
                var count: Int
                if (
                    self.dtype == DataType.INT64
                    or self.dtype == DataType.FLOAT64
                ):
                    var state = self.distinct_state[g]
                    count = Int(include_nulls and self.picked_valid[g]) + (
                        Int(state) if state
                        < 2 else (
                            len(self.int_sets[g]) if self.dtype
                            == DataType.INT64 else len(self.float_sets[g])
                        )
                    )
                elif self.dtype == DataType.BOOL:
                    ref state = self.logic[g]
                    count = (
                        Int(state.saw_true)
                        + Int(state.saw_false)
                        + Int(include_nulls and state.saw_null)
                    )
                else:
                    count = len(self.string_sets[g]) + Int(
                        include_nulls and self.picked_valid[g]
                    )
                output[g] = Int64(count)
            return Series("", Column[Int64](output^))
        if op == MIN or op == MAX or op == FIRST or op == LAST:
            var picked = op == FIRST or op == LAST
            for g in range(n):
                valid[g] = self.seen[g] and (not picked or self.picked_valid[g])
            if _wide(self.dtype):
                var width = self.logical.decimal_width()
                if width == 64:
                    var narrow = List[Int64](capacity=n)
                    for v in self.decimals:
                        narrow.append(Int64(v))
                    return Series("", Column[Int64](narrow^, valid)).with_dtype(
                        self.logical
                    )
                if width == 32:
                    var narrow = List[Int32](capacity=n)
                    for v in self.decimals:
                        narrow.append(Int32(v))
                    return Series("", Column[Int32](narrow^, valid)).with_dtype(
                        self.logical
                    )
                var picks = Series(
                    "", Column[Int128](self.decimals.copy(), valid)
                )
                if self.dtype == DataType.UINT128:
                    return from_ordered_bits(picks)
                return picks.with_dtype(self.dtype)
            if self.dtype == DataType.INT64:
                return Series("", Column[Int64](self.ints.copy(), valid))
            if self.dtype == DataType.FLOAT64:
                var output = self.floats.copy()
                if not picked:
                    for g in range(n):
                        # NaN is the result only when it is all a group
                        # has (#816); return NaN only when no numeric value exists.
                        if self.nan_seen[g] and not self.seen[g]:
                            output[g] = Float64(0) / Float64(0)
                            valid[g] = True
                return Series("", Column[Float64](output^, valid))
            if self.dtype == DataType.BOOL:
                return Series("", BoolColumn(self.bools.copy(), valid))
            return Series("", StringColumn(self.strings, valid))
        if op != ANY and op != ALL:
            raise Error("Unsupported reduction")
        var output = List[Bool](length=n, fill=False)
        var ignore_nulls = self.integer != 0
        for g in range(n):
            var result = self.logic[g].any(
                ignore_nulls
            ) if op == ANY else self.logic[g].all(ignore_nulls)
            valid[g] = Bool(result)
            if result:
                output[g] = result.value()
        return Series("", BoolColumn(output, valid))
