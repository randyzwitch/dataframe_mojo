"""Decode bounded GPU partial states; never discover groups on the CPU."""
from std.bit import bit_width
from std.memory import bitcast
from dataframe import Column, DataFrame, DataType, Series
from dataframe.kernels.scalar_gather import gather_scalars
from dataframe.storage.column import _validity_bit
from .group_plan import GroupedComposition
from .group_key_format import KEY_TYPES
from .group_output import GroupOutput, group_order_words
from dataframe.expr import MIN, MAX, NULL_COUNT
from .accelerator.faults import data_fault
from .accelerator.gpu.group_state import GROUP_STATE_WORDS


comptime GROUP_NONFINITE_FLOAT = "grouped non-finite Float32 sums require CPU adjudication"
comptime GROUP_ROUNDED_FLOAT = "grouped Float32 sum needs CPU accumulation order"


def _finish_group_float(
    bins: List[Int128], count: Int, least: Int, greatest: Int, special: UInt32
) raises -> Float64:
    if special & 7:
        raise data_fault(GROUP_NONFINITE_FLOAT)
    var growth = Int(bit_width(UInt64(max(1, count) - 1)))
    if least < 512 and greatest - least + 1 + growth > 53:
        raise data_fault(GROUP_ROUNDED_FLOAT)
    # Every input is a multiple of 2**(least - 149). The bound
    # above proves even the sum of their absolute magnitudes fits
    # in 53 bits at that scale. Splitting each input into same-sign
    # radix digits preserves this bound for every partial sum.
    var result = Float64(0)
    for bin in range(least // 32, greatest // 32 + 1):
        var scale = bitcast[DType.float64](UInt64(1023 - 149 + 32 * bin) << 52)
        result += bins[bin].cast[DType.float64]() * scale
    return result


@always_inline
def _float_group_key[D: DType](value: Scalar[D]) -> Scalar[D]:
    """All NaN keys share one output encoding. Keep both signs of zero."""
    comptime U = DType.uint16 if D == DType.float16 else DType.uint32 if D == DType.float32 else DType.uint64
    comptime infinity = Scalar[U](
        0x7C00 if D
        == DType.float16 else 0x7F80_0000 if D
        == DType.float32 else 0x7FF0_0000_0000_0000
    )
    var magnitude = bitcast[U](value) & (Scalar[U].max >> 1)
    if magnitude > infinity:
        comptime canonical = Scalar[U](
            0x7E00 if D
            == DType.float16 else 0x7FC0_0000 if D
            == DType.float32 else 0x7FF8_0000_0000_0000
        )
        return bitcast[D](canonical)
    return value


def _constant_group_keys[
    D: DType
](column: Column[Scalar[D]], rows: Int) -> Column[Scalar[D]]:
    comptime if D.is_floating_point():
        if column.constant_valid():
            return Column[Scalar[D]]._repeated(
                _float_group_key[D](column.constant_value()), rows, True
            )
    return column._resized(rows)


def _gather_keys[D: DType](source: Series, indices: List[Int]) raises -> Series:
    """Gather first-seen rows into owned storage, walking each key's own chunks."""
    var parts = List[Series]()
    var first = 0
    var base = 0
    for part in source.chunks():
        var end = base + len(part)
        var last = first
        while last < len(indices) and indices[last] < end:
            last += 1
        if first < last:
            ref column = part._data[Column[Scalar[D]]]
            if column.is_constant():
                parts.append(
                    Series(
                        source.name(),
                        _constant_group_keys[D](column, last - first),
                    )
                )
            else:
                var gathered = gather_scalars[D](
                    column, indices, False, first, last, base
                )
                comptime if D.is_floating_point():
                    # gather_scalars owns these result-sized buffers. No input
                    # window or aggregate-value payload is written through.
                    ref bits = gathered._bits[]
                    ref values = gathered._data.writable()
                    for i in range(len(values)):
                        if _validity_bit(bits, i):
                            values[i] = _float_group_key[D](values[i])
                parts.append(Series(source.name(), gathered^))
        first = last
        base = end
        if first == len(indices):
            break
    if first != len(indices):
        raise Error("Grouped first row exceeds key column length")
    if not parts:
        return Series(source.name(), Column[Scalar[D]](List[Scalar[D]]()))
    if len(parts) == 1:
        return parts.pop()
    return Series._from_chunks(parts).rechunk()


def gather_native_key(source: Series, indices: List[Int]) raises -> Series:
    if source.dtype() == DataType.BOOL:
        # A gather is result-sized even when the source has independent chunks.
        if source.is_chunked():
            return source._take_from_chunks(indices)
        return source.take(indices)
    comptime for i in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[i]
        comptime if D != DType.bool:
            if source.dtype() == DataType.of(D):
                return _gather_keys[D](source, indices)
    raise Error("Unsupported Metal group key output dtype")


def finish_grouped(
    plan: GroupedComposition,
    frame: DataFrame,
    blocks: Int,
    first: List[UInt32],
    rows: List[UInt32],
    states: List[UInt32],
    resolved: List[Int64],
) raises -> DataFrame:
    return finish_grouped_words(
        plan, frame, blocks, Span(first), Span(rows), Span(states), resolved
    )


def finish_grouped_words(
    plan: GroupedComposition,
    frame: DataFrame,
    blocks: Int,
    first: Span[UInt32, _],
    rows: Span[UInt32, _],
    states: Span[UInt32, _],
    resolved: List[Int64],
) raises -> DataFrame:
    var order = group_order_words(first)
    var answer = gather_group_keys(plan, frame, order, first)
    append_group_values(
        answer, plan, Span(order), blocks, rows, states, resolved
    )
    return DataFrame(answer^)


def gather_group_keys(
    plan: GroupedComposition,
    frame: DataFrame,
    order: List[Int],
    first: Span[UInt32, _],
) raises -> List[Series]:
    var indices = List[Int](capacity=len(order))
    for slot in order:
        indices.append(Int(first[slot]))
    var answer = List[Series](capacity=len(plan.keys.names) + len(plan.outputs))
    for i in range(len(plan.keys.names)):
        var source = frame.column(plan.keys.names[i])
        answer.append(gather_native_key(source, indices))
    return answer^


def append_group_values[
    state_words: Int = GROUP_STATE_WORDS
](
    mut answer: List[Series],
    plan: GroupedComposition,
    order: Span[Int, _],
    blocks: Int,
    rows: Span[UInt32, _],
    states: Span[UInt32, _],
    resolved: List[Int64],
) raises:
    ref bundle = plan.selected.bundle
    var nf = len(bundle.fields)
    var columns = List[GroupOutput](capacity=len(plan.outputs))
    var needs_extrema = List[Bool](length=nf, fill=False)
    var needs_rows = Bool(plan.row_counts)
    for output in plan.outputs:
        needs_rows |= output.op == NULL_COUNT
        if output.op == MIN or output.op == MAX:
            needs_extrema[output.field] = True
        columns.append(
            GroupOutput(
                output,
                DataType.INT64 if output.field
                < 0 else bundle.fields[output.field].dtype,
                output.name in plan.row_counts or output.op == NULL_COUNT,
                len(order),
            )
        )
    var integers = List[Int128](length=nf, fill=0)
    var floating = List[Float64](length=nf, fill=0)
    var counts = List[Int](length=nf, fill=0)
    var extrema = List[Int64](length=nf * 4, fill=0)
    var bins = List[Int128](length=9, fill=0)
    for slot in order:
        var kept = 0
        if needs_rows:
            for block in range(blocks):
                kept += Int(rows[slot * blocks + block])
        for field in range(nf):
            integers[field] = 0
            floating[field] = 0
            counts[field] = 0
            var needs_sum = bundle.fields[field].needs_sum
            var extrema_used = needs_extrema[field]
            if needs_sum and bundle.fields[field].dtype == DataType.FLOAT32:
                for bin in range(9):
                    bins[bin] = 0
            var special = UInt32(0)
            var least = 512
            var greatest = 0
            var minimum = Int64.max
            var maximum = Int64.min
            var numeric = 0
            var dtype = bundle.fields[field].dtype
            for block in range(blocks):
                var index = (slot * blocks + block) * nf + field
                var at = index * state_words
                var count = Int(states[at])
                counts[field] += count
                if dtype == DataType.FLOAT32:
                    if needs_sum or extrema_used:
                        special |= states[at + 6]
                    if needs_sum:
                        var lo = Int(states[at + 8])
                        var hi = Int(states[at + 9])
                        least = min(least, lo)
                        greatest = max(greatest, hi)
                        for bin in range(lo // 32, hi // 32 + 1):
                            var raw = UInt64(states[at + 10 + bin * 2]) | (
                                UInt64(states[at + 11 + bin * 2]) << 32
                            )
                            bins[bin] += Int128(bitcast[DType.int64](raw))
                    if extrema_used and states[at + 7]:
                        minimum = min(minimum, Int64(states[at + 4]))
                        maximum = max(maximum, Int64(~states[at + 5]))
                        numeric += Int(states[at + 7])
                else:
                    if needs_sum:
                        var lower = UInt64(states[at + 1]) | (
                            UInt64(states[at + 2]) << 32
                        )
                        integers[field] += (
                            Int128(bitcast[DType.int32](states[at + 3])) << 64
                        ) + Int128(lower)
                    if not extrema_used:
                        continue
                    if dtype == DataType.INT32 and states[at + 7]:
                        minimum = min(
                            minimum,
                            Int64(
                                bitcast[DType.int32](
                                    states[at + 4] ^ 0x80000000
                                )
                            ),
                        )
                        maximum = max(
                            maximum,
                            Int64(
                                bitcast[DType.int32](
                                    (~states[at + 5]) ^ 0x80000000
                                )
                            ),
                        )
                        numeric += Int(states[at + 7])
                    elif dtype == DataType.INT64 and count:
                        if states[at + 4] != UInt32.max:
                            minimum = min(minimum, resolved[index * 2])
                            maximum = max(maximum, resolved[index * 2 + 1])
                            numeric += count
            if dtype == DataType.FLOAT32 and needs_sum:
                floating[field] = _finish_group_float(
                    bins, counts[field], least, greatest, special
                )
            extrema[field * 4] = minimum
            extrema[field * 4 + 1] = maximum
            extrema[field * 4 + 2] = Int64(numeric)
            extrema[field * 4 + 3] = Int64(
                (special & 1)
                | (UInt32(Bool(special & 8)) << 1)
                | (UInt32(Bool(special & 16)) << 2)
            )
        for i in range(len(plan.outputs)):
            var field = plan.outputs[i].field
            if field < 0:
                columns[i].append(0, 0, 0, 0, 0, 0, 0, kept)
                continue
            if plan.outputs[i].op == NULL_COUNT:
                if counts[field] > kept:
                    raise Error(
                        "Metal grouped valid count exceeds selected rows"
                    )
                columns[i].append(0, 0, 0, 0, 0, 0, 0, kept - counts[field])
                continue
            columns[i].append(
                integers[field],
                floating[field],
                counts[field],
                extrema[field * 4],
                extrema[field * 4 + 1],
                Int(extrema[field * 4 + 2]),
                UInt32(extrema[field * 4 + 3]),
                kept,
            )
    while columns:
        answer.append(columns.pop(0).finish())
