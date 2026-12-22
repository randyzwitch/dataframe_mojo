"""Submit dictionary key and value chunks into one bounded table and decode its sums."""
from max.gpu.host import DeviceBuffer
from std.ffi import external_call
from std.memory import ArcPointer, Pointer, bitcast
from std.time import perf_counter_ns
from std.random.philox import Random
from dataframe import Column, DataFrame, DataType, Series
from dataframe.execution_observation import DeviceObservation
from dataframe.expr import MAX, MEAN, MIN, SUM
from .accelerator.faults import data_fault
from .accelerator.gpu.dictionary_pair import (
    PAIR_WORDS,
    DICTIONARY_STRIPE,
    SIMD_WIDTH,
    dictionary_span_lanes,
    dictionary_pair_sum,
    dictionary_pair_sum_two_spans,
    dictionary_fused,
    dictionary_fused_two_spans,
    FUSED_LOW_WORDS,
    FUSED_SPARSE_TABLE,
    FUSED_SPAN_WORDS,
    FUSED_PAIR_HEADER,
    FUSED_MAPPED_SPAN_WORDS,
)
from .accelerator.gpu.dictionary_filter import dictionary_filtered
from .accelerator.gpu.erased_input import numeric_views
from .accelerator.gpu.native_page_inputs import NativePageInputs
from .accelerator.gpu.numeric_view import NumericView, intersect_numeric_views
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.shared_pages import SharedPages
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .dictionary_projection import DictionaryProjection
from .filter_plan import FilterSum
from .dictionary_domain import DictionaryCodeMap
from .group_layout import GENERAL_GROUP_LIMIT
from .extrema_value import float_extrema_bits
from .group_output import GroupOutput, group_order
from .multi_plan import ReductionOutput


def _combine_dictionary_stripes(
    keys: Series, lengths: List[Int]
) raises -> Bool:
    """Estimate eliminated global updates in the same stripes the GPU will scan."""
    var rows = len(keys)
    if rows <= SIMD_WIDTH:
        return False
    comptime tile = SIMD_WIDTH * DICTIONARY_STRIPE
    # Limit the inspection to one SIMD group's worth of lane stripes in total.
    # Stratified positions weight every input span by its rows, including tails.
    var samples = min(SIMD_WIDTH, rows)
    var random = Random(seed=0xBADC0FFEE)
    var segment = 0
    var start = 0
    var stop = lengths[0]
    var repeats = 0
    for i in range(samples):
        var lo = rows * i // samples
        var hi = rows * (i + 1) // samples
        var draw = random.step()
        var row = lo + Int(draw[0] % UInt32(hi - lo))
        while row >= stop:
            segment += 1
            start = stop
            stop += lengths[segment]
        var offset = row - start
        var pivot = start + (offset // tile) * tile + offset % SIMD_WIDTH
        var first = keys.get(pivot)
        for step in range(1, DICTIONARY_STRIPE):
            var other = pivot + step * SIMD_WIDTH
            if other >= stop:
                break
            var key = keys.get(other)
            if first.is_null() or key.is_null():
                repeats += Int(first.is_null() and key.is_null())
            else:
                repeats += Int(first.int32() == key.int32())
    # Pay for a register accumulator only when the sample eliminates at least
    # one global first-row/count/sum publication per lane stripe on average.
    return repeats >= samples


@always_inline
def _read_sum(state: Span[UInt32, ImmAnyOrigin], at: Int) -> Int128:
    var low = UInt64(state[at]) | (UInt64(state[at + 1]) << 32)
    return (Int128(bitcast[DType.int32](state[at + 2])) << 64) + Int128(low)


def _read_dictionary_extremum(
    state: Span[UInt32, ImmAnyOrigin], at: Int, wide: Bool, minimum: Bool
) -> Int64:
    var mask = UInt32.max if minimum else UInt32(0)
    var high = state[at] ^ mask ^ UInt32(0x80000000)
    if wide:
        var low = state[at + 1] ^ mask
        return bitcast[DType.int64]((UInt64(high) << 32) | UInt64(low))
    return Int64(bitcast[DType.int32](high))


def _read_dictionary_float_extremum(
    stored: UInt32, minimum: Bool, first_zero: UInt32
) raises -> Float32:
    if not stored:
        # No numeric winner in a non-null group. The CPU reducer emits a
        # quiet NaN through Float64 before casting back to the input width.
        return Float32(Float64(0) / Float64(0))
    var ordered = ~stored if minimum else stored
    var flags = UInt32(4) if first_zero & 1 else UInt32(0)
    return bitcast[DType.float32](
        float_extrema_bits(Int64(ordered), True, flags)
    )


def _descriptor(view: NumericView, flags: UInt64) -> UInt64:
    return (
        (UInt64(view.bit_offset) << 32)
        | (UInt64(view.nullable) << 2)
        | UInt64(view.tag)
        | flags
    )


def _write_span_descriptor[
    single_key: Bool
](
    words: Span[UInt32, MutAnyOrigin],
    segment: List[NumericView],
    bindings: List[Int],
    field_flags: List[UInt64],
    needs_rows: Bool,
):
    ref left = segment[0]
    ref right = segment[0 if single_key else 1]
    words[0] = UInt32(left.bit_offset)
    words[1] = UInt32(right.bit_offset)
    words[2] = (
        UInt32(left.nullable)
        | (UInt32(right.nullable) << 1)
        | (UInt32(needs_rows) << 2)
    )
    words[3] = UInt32(left.rows)
    for field in range(4):
        var descriptor = _descriptor(
            segment[bindings[field]], field_flags[field]
        )
        words[4 + 2 * field] = UInt32(descriptor)
        words[5 + 2 * field] = UInt32(descriptor >> 32)


def _finish_dictionary[
    single_key: Bool, sparse: Bool, fused: Bool
](
    frame: DataFrame,
    output: ReductionOutput,
    left_labels: Int,
    right_labels: Int,
    slots: Int,
    state: Span[UInt32, ImmAnyOrigin],
    stride: Int,
    projection: Optional[DictionaryProjection],
) raises -> DataFrame:
    var first = List[UInt32](capacity=slots)
    for slot in range(slots):
        first.append(~state[slot * stride])
    var left = List[Int32]()
    var right = List[Int32]()
    var left_valid = List[Bool]()
    var right_valid = List[Bool]()
    var sums = GroupOutput(
        output, frame._columns[frame.width() - 1].dtype(), False
    )
    var fields = List[GroupOutput]()
    comptime if fused:
        for item in projection.value().outputs:
            var dtype = DataType.INT64
            if item.field >= 0:
                dtype = frame._columns[
                    (1 if single_key else 2) + item.field
                ].dtype()
            fields.append(GroupOutput(item, dtype, item.field == -1))
    for slot in group_order(first):
        var a = slot // (right_labels + 1)
        var b = slot % (right_labels + 1)
        comptime if sparse:
            var code = state[slots * stride + slot - 1] if slot else UInt32(0)
            var ca = Int(code >> 16)
            var cb = Int(code & 0xFFFF)
            a = ca - 1 if ca else left_labels
            b = cb - 1 if cb else right_labels
        left.append(Int32(a) if a < left_labels else Int32(0))
        comptime if not single_key:
            right.append(Int32(b) if b < right_labels else Int32(0))
            right_valid.append(b < right_labels)
        left_valid.append(a < left_labels)
        var offset = slot * stride
        comptime if fused:
            ref plan = projection.value()
            var rows = Int(state[offset + 1]) if plan.needs_rows else 0
            for i in range(len(fields)):
                ref item = plan.outputs[i]
                var count = rows
                var total = Int128(0)
                var minimum = Int64(0)
                var maximum = Int64(0)
                if item.field >= 0:
                    var at = offset + plan.offsets[item.field]
                    count = Int(state[at]) if plan.needs_count[
                        item.field
                    ] else 0
                    at += Int(plan.needs_count[item.field])
                    if item.op == SUM or item.op == MEAN:
                        total = _read_sum(state, at)
                    elif item.op == MIN or item.op == MAX:
                        at += 3 * Int(plan.needs_sum[item.field])
                        if fields[i].dtype == DataType.FLOAT32:
                            var first_zero = state[at]
                            at += 1 + Int(
                                item.op == MAX and plan.needs_min[item.field]
                            )
                            fields[i].single.append(
                                _read_dictionary_float_extremum(
                                    state[at], item.op == MIN, first_zero
                                ) if count else Float32(0)
                            )
                            fields[i].valid.append(count > 0)
                            continue
                        var wide = fields[i].dtype == DataType.INT64
                        if item.op == MIN:
                            minimum = _read_dictionary_extremum(
                                state, at, wide, True
                            )
                        else:
                            at += (1 + Int(wide)) * Int(
                                plan.needs_min[item.field]
                            )
                            maximum = _read_dictionary_extremum(
                                state, at, wide, False
                            )
                elif item.field == -2 and a == left_labels:
                    count = 0
                elif item.field == -3 and b == right_labels:
                    count = 0
                fields[i].append(
                    total, 0, count, minimum, maximum, count, 0, rows
                )
        else:
            sums.append(
                _read_sum(state, offset + 2),
                0,
                Int(state[offset + 1]),
                0,
                0,
                0,
                0,
                0,
            )
    var columns = List[Series]()
    columns.append(
        Series(frame._columns[0].name(), Column[Int32](left^, left_valid))
    )
    comptime if not single_key:
        columns.append(
            Series(frame._columns[1].name(), Column[Int32](right^, right_valid))
        )
    comptime if fused:
        while fields:
            columns.append(fields.pop(0).finish())
    else:
        columns.append(sums^.finish())
    return DataFrame(columns^)


@always_inline
def _pair_offsets(one: NumericView, two: NumericView) -> UInt64:
    return UInt64(one.bit_offset) | (UInt64(two.bit_offset) << 32)


@always_inline
def _validity_flags(a: NumericView, b: NumericView, v: NumericView) -> UInt32:
    return (
        UInt32(a.nullable)
        | (UInt32(b.nullable) << 1)
        | (UInt32(v.nullable) << 2)
    )


def _submit_dictionary_spans[
    single_key: Bool, sparse: Bool, striped: Bool
](
    ctx: MetalContext,
    scope: Scope,
    segments: List[List[NumericView]],
    state: DeviceBuffer[DType.uint32],
    left_labels: Int,
    right_labels: Int,
    slots: Int,
) raises:
    var base = 0
    var index = 0
    while index < len(segments):
        ref segment = segments[index]
        ref a = segment[0]
        ref b = segment[0 if single_key else 1]
        ref v = segment[1 if single_key else 2]
        var flags = _validity_flags(a, b, v)
        var lanes = dictionary_span_lanes[striped](v.rows)
        if index + 1 < len(segments):
            ref second = segments[index + 1]
            ref c = second[0]
            ref d = second[0 if single_key else 1]
            ref w = second[1 if single_key else 2]
            ctx.enqueue_function[
                dictionary_pair_sum_two_spans[single_key, sparse, striped]
            ](
                a.values,
                b.values,
                v.values,
                a.bits,
                b.bits,
                v.bits,
                c.values,
                d.values,
                w.values,
                c.bits,
                d.bits,
                w.bits,
                _pair_offsets(a, c),
                _pair_offsets(b, d),
                _pair_offsets(v, w),
                flags | (_validity_flags(c, d, w) << 3),
                UInt32(left_labels),
                UInt32(right_labels),
                UInt32(v.tag),
                UInt32(base),
                UInt32(v.rows),
                UInt32(w.rows),
                UInt32(slots),
                state,
                grid_dim=(lanes + dictionary_span_lanes[striped](w.rows) + 255)
                // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            base += v.rows + w.rows
            index += 2
            continue
        ctx.enqueue_function[dictionary_pair_sum[single_key, sparse, striped]](
            a.values,
            b.values,
            v.values,
            a.bits,
            b.bits,
            v.bits,
            UInt32(a.bit_offset),
            UInt32(b.bit_offset),
            UInt32(v.bit_offset),
            flags,
            UInt32(left_labels),
            UInt32(right_labels),
            UInt32(v.tag),
            UInt32(base),
            UInt32(v.rows),
            UInt32(slots),
            state,
            grid_dim=(lanes + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        base += v.rows
        index += 1


def _domain_views(
    views: List[NumericView], mapping: DictionaryCodeMap
) raises -> List[NumericView]:
    # Uploaded and coalesced native buffers may both cross dictionary boundaries.
    var parts = List[NumericView]()
    var row = 0
    var span = 0
    for view in views:
        var offset = 0
        while offset < view.rows:
            var length = min(view.rows - offset, mapping.ends[span] - row)
            parts.append(view.view(offset, length))
            row += length
            offset += length
            if row == mapping.ends[span]:
                span += 1
    return parts^


def _domain_descriptor(
    mapping: DictionaryCodeMap, row: Int, labels: Int, base: Int
) -> UInt64:
    if not mapping.ends:
        return UInt64(labels) << 32
    var descriptor = mapping.descriptors[mapping.span(row)]
    return descriptor + UInt64(base) if UInt32(descriptor) else descriptor


def execute_dictionary_sum[
    single_key: Bool, sparse: Bool = False, fused: Bool = False
](
    frame: DataFrame,
    output: ReductionOutput,
    observation: Optional[ArcPointer[DeviceObservation]],
    left_labels: Int,
    right_labels: Int,
    zero_copy: Bool,
    projection: Optional[DictionaryProjection] = None,
    maps: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
    predicate: Optional[FilterSum] = None,
    *,
    budget: Int = -1,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal dictionary grouping requires an Apple compilation target"
        )
    else:
        var timings = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            service=shared_service(),
            budget=budget,
            observation=observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var owners = List[NativeColumnAny]()
        var inputs = List[List[NumericView]]()
        var mappings = Optional[NativePageInputs]()
        for source in frame._columns:
            var mapped = Optional[List[NumericView]]()
            if zero_copy and source.is_chunked():
                if not mappings:
                    mappings = NativePageInputs()
                mapped = mappings.value().views(source, scope, empty)
            var views = mapped.take() if mapped else numeric_views(
                frame,
                source.name(),
                scope,
                zero_copy,
                empty,
                owners,
                coalesce=True,
            )
            var index = len(inputs)
            if index < len(maps) and maps[index][].ends:
                views = _domain_views(views, maps[index][])
            inputs.append(views^)
        var segments = intersect_numeric_views(inputs, frame.height())
        var combine = False
        comptime if single_key and not sparse and not fused:
            if frame.height() > SIMD_WIDTH:
                var lengths = List[Int](capacity=len(segments))
                for segment in segments:
                    lengths.append(segment[0].rows)
                combine = _combine_dictionary_stripes(
                    frame._columns[0], lengths
                )
        var span_count = len(segments)
        var slots = (left_labels + 1) * (right_labels + 1)
        comptime if sparse:
            var capacity = 2
            while capacity < min(frame.height() * 2, GENERAL_GROUP_LIMIT * 2):
                capacity *= 2
            slots = capacity + 1
        var stride = PAIR_WORDS
        var bindings = List[Int]()
        var field_flags = List[UInt64]()
        comptime if fused:
            ref plan = projection.value()
            stride = plan.stride
            for field in range(len(plan.offsets)):
                bindings.append((1 if single_key else 2) + field)
                field_flags.append(
                    (UInt64(plan.offsets[field]) << 8)
                    | (UInt64(plan.needs_sum[field]) << 3)
                    | (UInt64(plan.needs_count[field]) << 4)
                    | (UInt64(plan.needs_min[field]) << 5)
                    | (UInt64(plan.needs_max[field]) << 6)
                )
            while len(bindings) < 4:
                bindings.append(0)
                field_flags.append(0)
        var words = slots * stride + (slots - 1 + 4 if sparse else 2)
        var shared_output = (sparse or fused) and zero_copy
        # Code lookups start immediately after the result and sparse controls.
        # Pair descriptors follow the lookups in the same shared allocation.
        var lookup_words = 0
        for mapping in maps:
            lookup_words += len(mapping[].values)
        var predicate_index = -1
        var low = UInt64(0)
        var high = UInt64(0)
        var inclusive = UInt64(0)
        if predicate:
            ref p = predicate.value()
            predicate_index = frame.columns().index(p.filter_column)
            if p.filter_dtype == DataType.FLOAT32:
                low = UInt64(bitcast[DType.uint32](p.low_float))
                high = UInt64(bitcast[DType.uint32](p.high_float))
                inclusive = UInt64(p.inclusive) << 3
            else:
                low = bitcast[DType.uint64](p.low)
                high = bitcast[DType.uint64](p.high)
        var pairs = (
            span_count // 2 if fused and zero_copy and not predicate else 0
        )
        var span_words = FUSED_MAPPED_SPAN_WORDS if maps else FUSED_SPAN_WORDS
        var pair_words = FUSED_PAIR_HEADER + 2 * span_words
        var metadata_at = words + lookup_words
        var size = (metadata_at + pairs * pair_words) * 4
        var page = 1
        if shared_output:
            page = Int(external_call["getpagesize", Int32]())
            size = ((size + page - 1) // page) * page
        var reservation = _NativeReservation(
            scope,
            size,
            owned=0 if shared_output else size,
            staging=size if shared_output else 0,
        )
        var pages = SharedPages(size if shared_output else 0, page)
        var host = List[UInt32]()
        var address = pages.address
        var state: DeviceBuffer[DType.uint32]
        if shared_output:
            state = ctx.wrap_host_memory[DType.uint32](
                Pointer[UInt32, MutAnyOrigin](unsafe_from_address=address),
                size // 4,
            )
        else:
            state = ctx.enqueue_create_buffer[DType.uint32](
                words + lookup_words
            )
            host = List[UInt32](length=words, fill=0)
            address = Int(host.unsafe_ptr())
        comptime if fused:
            if pairs:
                var descriptors = Pointer[UInt32, MutAnyOrigin](
                    unsafe_from_address=address
                ).unsafe_offset(metadata_at)
                var row = 0
                for pair in range(pairs):
                    var meta = descriptors.unsafe_offset(pair * pair_words)
                    meta[unsafe_offset=0] = UInt32(left_labels)
                    meta[unsafe_offset=1] = UInt32(right_labels)
                    meta[unsafe_offset=2] = UInt32(row)
                    meta[unsafe_offset=3] = UInt32(slots)
                    meta[unsafe_offset=4] = UInt32(stride)
                    for side in range(2):
                        ref segment = segments[2 * pair + side]
                        var span = Span[UInt32, MutAnyOrigin](
                            unsafe_ptr=meta.unsafe_offset(
                                FUSED_PAIR_HEADER + side * span_words
                            ),
                            length=span_words,
                        )
                        _write_span_descriptor[single_key](
                            span,
                            segment,
                            bindings,
                            field_flags,
                            projection.value().needs_rows,
                        )
                        if maps:
                            for key in range(len(maps)):
                                var domain = _domain_descriptor(
                                    maps[key][],
                                    row,
                                    left_labels if key == 0 else right_labels,
                                    0 if key == 0 else len(maps[0][].values),
                                )
                                span[FUSED_SPAN_WORDS + 2 * key] = UInt32(
                                    domain
                                )
                                span[FUSED_SPAN_WORDS + 2 * key + 1] = UInt32(
                                    domain >> 32
                                )
                        row += segment[0].rows
        timings.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            var offset = words
            for mapping in maps:
                var count = len(mapping[].values)
                if count:
                    var tail = state.create_sub_buffer[DType.uint32](
                        offset, count
                    )
                    ctx.enqueue_copy(tail, mapping[].values.unsafe_ptr())
                    scope.record_upload(count * 4)
                    offset += count
            if pairs or lookup_words:
                ctx.enqueue_memset(
                    state.create_sub_buffer[DType.uint32](0, words), UInt32(0)
                )
            else:
                ctx.enqueue_memset(state, UInt32(0))
            comptime if fused:
                # A dispatch boundary orders every high-word update before any
                # low-word candidate is selected, including across span pairs.
                for phase in range(1 + Int(projection.value().wide_extrema)):
                    var phase_flags = FUSED_LOW_WORDS if phase else UInt32(0)
                    var base = 0
                    var index = 0
                    while index < span_count:
                        ref segment = segments[index]
                        ref a = segment[0]
                        ref b = segment[0 if single_key else 1]
                        var key_flags = UInt32(a.nullable) | (
                            UInt32(b.nullable) << 1
                        )
                        ref v0 = segment[bindings[0]]
                        ref v1 = segment[bindings[1]]
                        ref v2 = segment[bindings[2]]
                        ref v3 = segment[bindings[3]]
                        if index < 2 * pairs:
                            ref next_span = segments[index + 1]
                            ref c = next_span[0]
                            ref d = next_span[0 if single_key else 1]
                            ref w0 = next_span[bindings[0]]
                            ref w1 = next_span[bindings[1]]
                            ref w2 = next_span[bindings[2]]
                            ref w3 = next_span[bindings[3]]
                            var at = metadata_at + (index // 2) * pair_words
                            comptime for mode in range(2):
                                comptime translated = mode == 1
                                comptime shared_table = translated and not single_key
                                comptime static_sparse = sparse and not shared_table
                                if translated == Bool(maps):
                                    ctx.enqueue_function[
                                        dictionary_fused_two_spans[
                                            single_key,
                                            static_sparse,
                                            translated,
                                        ]
                                    ](
                                        a.values,
                                        b.values,
                                        a.bits,
                                        b.bits,
                                        v0.values,
                                        v1.values,
                                        v2.values,
                                        v3.values,
                                        v0.bits,
                                        v1.bits,
                                        v2.bits,
                                        v3.bits,
                                        c.values,
                                        d.values,
                                        c.bits,
                                        d.bits,
                                        w0.values,
                                        w1.values,
                                        w2.values,
                                        w3.values,
                                        w0.bits,
                                        w1.bits,
                                        w2.bits,
                                        w3.bits,
                                        phase_flags
                                        | (
                                            FUSED_SPARSE_TABLE if shared_table
                                            and sparse else UInt32(0)
                                        ),
                                        state.create_sub_buffer[DType.uint32](
                                            at, pair_words
                                        ),
                                        state,
                                        grid_dim=(a.rows + c.rows + 255) // 256,
                                        block_dim=256,
                                    )
                            scope.record_launches(1)
                            base += a.rows + c.rows
                            index += 2
                            continue
                        comptime for mode in range(2):
                            comptime translated = mode == 1
                            if translated == Bool(maps):
                                var left_domain = UInt64(0)
                                var right_domain = UInt64(0)
                                comptime if translated:
                                    left_domain = _domain_descriptor(
                                        maps[0][], base, left_labels, 0
                                    )
                                    comptime if not single_key:
                                        right_domain = _domain_descriptor(
                                            maps[1][],
                                            base,
                                            right_labels,
                                            len(maps[0][].values),
                                        )
                                var flags = (
                                    key_flags
                                    | phase_flags
                                    | (
                                        UInt32(projection.value().needs_rows)
                                        << 2
                                    )
                                )
                                if predicate_index >= 0:
                                    ref key = segment[predicate_index]
                                    ctx.enqueue_function[
                                        dictionary_filtered[
                                            single_key, sparse, translated
                                        ]
                                    ](
                                        a.values,
                                        b.values,
                                        a.bits,
                                        b.bits,
                                        v0.values,
                                        v1.values,
                                        v2.values,
                                        v3.values,
                                        v0.bits,
                                        v1.bits,
                                        v2.bits,
                                        v3.bits,
                                        _descriptor(v0, field_flags[0]),
                                        _descriptor(v1, field_flags[1]),
                                        _descriptor(v2, field_flags[2]),
                                        _descriptor(v3, field_flags[3]),
                                        key.values,
                                        key.bits,
                                        _descriptor(key, inclusive),
                                        low,
                                        high,
                                        _pair_offsets(a, b),
                                        flags,
                                        UInt64(left_labels)
                                        | (UInt64(right_labels) << 32),
                                        UInt32(base),
                                        UInt32(a.rows),
                                        UInt32(slots),
                                        UInt32(stride),
                                        state,
                                        left_domain,
                                        right_domain,
                                        grid_dim=(a.rows + 255) // 256,
                                        block_dim=256,
                                    )
                                else:
                                    ctx.enqueue_function[
                                        dictionary_fused[
                                            single_key, sparse, translated
                                        ]
                                    ](
                                        a.values,
                                        b.values,
                                        a.bits,
                                        b.bits,
                                        v0.values,
                                        v1.values,
                                        v2.values,
                                        v3.values,
                                        v0.bits,
                                        v1.bits,
                                        v2.bits,
                                        v3.bits,
                                        _descriptor(v0, field_flags[0]),
                                        _descriptor(v1, field_flags[1]),
                                        _descriptor(v2, field_flags[2]),
                                        _descriptor(v3, field_flags[3]),
                                        UInt32(a.bit_offset),
                                        UInt32(b.bit_offset),
                                        flags,
                                        UInt32(left_labels),
                                        UInt32(right_labels),
                                        UInt32(base),
                                        UInt32(a.rows),
                                        UInt32(slots),
                                        UInt32(stride),
                                        state,
                                        left_domain,
                                        right_domain,
                                        grid_dim=(a.rows + 255) // 256,
                                        block_dim=256,
                                    )
                        scope.record_launches(1)
                        base += a.rows
                        index += 1
            else:
                comptime for mode in range(
                    2 if single_key and not sparse else 1
                ):
                    comptime striped = mode == 1
                    if striped == combine:
                        _submit_dictionary_spans[single_key, sparse, striped](
                            ctx,
                            scope,
                            segments,
                            state,
                            left_labels,
                            right_labels,
                            slots,
                        )
            if not shared_output:
                ctx.enqueue_copy(
                    host.unsafe_ptr(),
                    state.create_sub_buffer[DType.uint32](0, words),
                )
            scope.synchronize()
            if not shared_output:
                scope.record_download(words * 4)
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                state^,
                segments^,
                owners^,
                mappings^,
                pages^,
                host^,
                reservation^,
            )
            raise error^
        _ = (state^, segments^, owners^, mappings^)
        timings.kernel_ns = Int(perf_counter_ns()) - started
        var result_words = Span[UInt32, ImmAnyOrigin](
            unsafe_ptr=Pointer[UInt32, ImmAnyOrigin](
                unsafe_from_address=address
            ),
            length=words,
        )
        var control_at = words - (4 if sparse else 2)
        comptime if sparse:
            if (
                result_words[control_at + 3]
                or Int(result_words[control_at + 2]) + Int(result_words[0] != 0)
                > GENERAL_GROUP_LIMIT
            ):
                raise data_fault("grouped reduction exceeded 65536 groups")
        if result_words[control_at + 1]:
            raise data_fault("dictionary code outside its key domain")
        var expected_scans = span_count
        comptime if fused:
            expected_scans *= 1 + Int(projection.value().wide_extrema)
        if Int(result_words[control_at]) != expected_scans:
            raise Error("Metal dictionary scan did not complete")
        started = Int(perf_counter_ns())
        var result = _finish_dictionary[single_key, sparse, fused](
            frame,
            output,
            left_labels,
            right_labels,
            slots,
            result_words,
            stride,
            projection,
        )
        timings.finish_ns = Int(perf_counter_ns()) - started
        _ = (host^, pages^, reservation^)
        scope.mark_success()
        return (result^, timings^)
