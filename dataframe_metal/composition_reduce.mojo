"""Host orchestration for composed arithmetic and column aggregates."""
from max.gpu.host import DeviceBuffer
from dataframe._native import METAL_OBJECTS, linked
from std.time import perf_counter_ns
from std.memory import bitcast
from std.math import isfinite
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COUNT, MEAN, SUM, MIN, MAX, COL
from .composition_plan import (
    Composition,
    plan_composition,
    single_float_composition,
    shared_native_left,
    has_extrema,
    has_trees,
    needs_general_values,
    simple_conditional_trees,
)
from .exact_float import finish_float_bins
from .expression_format import (
    EXPRESSION_NODE_WORDS,
    TYPED_HEADER,
    TYPED_CHAIN,
    SCALAR_FIELD_SHIFT,
)
from .value_program_metadata import (
    value_program_words,
    pack_value_program,
    predicate_words as predicate_program_words,
    write_predicate,
)
from .extrema_reduce import extrema_column
from .predicate_program import PredicateProgram
from .accelerator.gpu.compound_predicate import (
    PREDICATE_HEADER_WORDS,
    PREDICATE_FIELD_WORDS,
)
from .accelerator.faults import data_fault
from .accelerator.gpu.erased_input import (
    NumericView,
    numeric_views,
    resident_view,
    selection_view,
    single_native_span,
)
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .moment_format import MOMENT_PARTIAL_WORDS, MOMENT_FLAG_SHIFT
from .accelerator.gpu.composed_reduce import (
    composed_partials,
    mixed_partials,
    META_WORDS,
    HEADER_WORDS,
    FIELD_WORDS,
    FLOAT_COUNT_SHIFT,
    INT32_COUNT_SHIFT,
)
from .accelerator.gpu.float_composed_reduce import float_composed_partials
from .accelerator.gpu.native_float_mixed import native_float_mixed_partials
from .accelerator.gpu.filter_sum import BLOCK_SIZE
from .accelerator.gpu.reduction_inputs import (
    HandoffTimings,
    _chunk_partials,
    MAX_PARTIALS,
    MIN_CHUNK_PARTIALS,
    _check_ran,
)
from .accelerator.gpu.query_scope import (
    Scope,
    shared_service,
    checked_add,
    checked_mul,
)
from .accelerator.gpu.target import METAL_TARGET, MetalContext


@fieldwise_init
struct _FloatCarry(Copyable, Movable):
    """Unrounded Float32 sums and the evidence for the CPU order check."""

    var bins: List[Int128]
    var nan: Bool
    var positive: Bool
    var negative: Bool
    var least: Int
    var greatest: Int


struct ComposedScan(Movable):
    var integers: List[Int128]
    var floating: List[Float64]
    var counts: List[Int]
    # Four native words per field: minimum, maximum, numeric count, flags.
    var extrema: List[Int64]
    # Optional mathematical moments: nine sum bins, eighteen square bins and
    # one non-finite flag per value. Integer values use two/four leading bins.
    var moment_data: List[List[Int128]]
    var moment_largest: List[UInt64]
    var pending: Dict[Int, _FloatCarry]

    def __init__(
        out self,
        var integers: List[Int128],
        var floating: List[Float64],
        var counts: List[Int],
        var extrema: List[Int64],
        var moment_data: List[List[Int128]] = List[List[Int128]](),
        var moment_largest: List[UInt64] = List[UInt64](),
    ):
        self.integers = integers^
        self.floating = floating^
        self.counts = counts^
        self.extrema = extrema^
        self.moment_data = moment_data^
        self.moment_largest = moment_largest^
        self.pending = Dict[Int, _FloatCarry]()


comptime _SubmitPartial = def(
    MetalContext,
    List[NumericView],
    NumericView,
    DeviceBuffer[DType.uint64],
    UInt32,
    DeviceBuffer[DType.int64],
    DeviceBuffer[DType.uint64],
    DeviceBuffer[DType.float32],
    DeviceBuffer[DType.float32],
    DeviceBuffer[DType.uint32],
    DeviceBuffer[DType.int64],
    DeviceBuffer[DType.uint32],
    DeviceBuffer[DType.uint32],
    Int,
    Int,
) raises thin -> None


@fieldwise_init
struct _HostMode(Copyable, Movable):
    var precise: Bool
    var wide: Bool
    var arity: Int
    var float_fields: Int
    var int32_fields: Int
    var fast: Bool
    var mixed: Bool
    var compound: Bool
    var trees: Bool
    var moments: Bool


def _submit_partial[
    batched: Bool,
    precise: Bool,
    wide: Bool,
    arity: Int,
    float_fields: Int,
    int32_fields: Int,
    fast: Bool,
    native_predicate: Int = -1,
    mixed: Bool = False,
    native_mixed: Bool = False,
    compound: Bool = False,
    trees: Bool = False,
    cases: Bool = False,
    simple_cases: Bool = False,
    moments: Bool = False,
](
    ctx: MetalContext,
    values: List[NumericView],
    predicate: NumericView,
    metadata: DeviceBuffer[DType.uint64],
    metadata_offset: UInt32,
    high: DeviceBuffer[DType.int64],
    low: DeviceBuffer[DType.uint64],
    sums: DeviceBuffer[DType.float32],
    compensation: DeviceBuffer[DType.float32],
    counts: DeviceBuffer[DType.uint32],
    bins: DeviceBuffer[DType.int64],
    specials: DeviceBuffer[DType.uint32],
    faults: DeviceBuffer[DType.uint32],
    partials: Int,
    fields: Int,
) raises:
    comptime if not METAL_TARGET:
        raise Error("Metal hand-off requires an Apple Metal compilation target")
    else:
        comptime kernel = native_float_mixed_partials[
            precise, wide, batched=batched
        ] if native_mixed else mixed_partials[
            precise,
            wide,
            arity,
            float_fields,
            int32_fields,
            compound=compound,
            trees=trees,
            cases=cases,
            simple_cases=simple_cases,
            moments=moments,
        ] if mixed else float_composed_partials[
            wide, arity, float_fields, native_predicate, batched=batched
        ] if fast and not compound else composed_partials[
            precise,
            wide,
            arity,
            float_fields,
            int32_fields,
            compound=compound,
            trees=trees,
            cases=cases,
            simple_cases=simple_cases,
        ]
        ctx.enqueue_function[kernel](
            values[0].values,
            values[1].values,
            values[2].values,
            values[3].values,
            values[4].values,
            values[5].values,
            values[6].values,
            values[7].values,
            values[0].bits,
            values[1].bits,
            values[2].bits,
            values[3].bits,
            values[4].bits,
            values[5].bits,
            values[6].bits,
            values[7].bits,
            predicate.values,
            predicate.bits,
            metadata,
            metadata_offset,
            high,
            low,
            sums,
            compensation,
            counts,
            bins,
            specials,
            faults,
            grid_dim=partials * fields if trees else partials,
            block_dim=BLOCK_SIZE,
        )


def _scan[
    precise: Bool,
    wide: Bool,
    arity: Int,
    float_fields: Int,
    fast: Bool,
    int32_fields: Int = 0,
    native_predicate: Int = -1,
    mixed: Bool = False,
    native_mixed: Bool = False,
    compound: Bool = False,
    trees: Bool = False,
    cases: Bool = False,
    simple_cases: Bool = False,
    moments: Bool = False,
](
    bundle: Composition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    program: Optional[PredicateProgram] = None,
    moment_mask: UInt32 = 0,
    mean_proof_mask: UInt32 = UInt32.max,
    physical_floats: Int = float_fields,
    physical_int32s: Int = int32_fields,
    resident: Dict[String, NativeColumnAny] = Dict[String, NativeColumnAny](),
    selection: Optional[DeviceBuffer[DType.uint32]] = None,
    var carry: Optional[ComposedScan] = None,
    last_window: Bool = True,
) raises -> ComposedScan:
    comptime assert not moments or (mixed and not native_mixed and not fast)
    comptime assert not native_mixed or (
        mixed and arity == 1 and float_fields == 1 and not fast and not compound
    )
    # The general kernels use the metadata offset to identify a batch.
    # Only the dedicated float kernels have two geometry entry points.
    comptime split_geometry = native_mixed or (
        not mixed and fast and not compound
    )
    # Interpreted programs share one-field workgroups and type metadata.
    # Native arithmetic keeps its typed field prefixes and fast paths.
    comptime field_grid = trees
    comptime shader_arity = 1 if field_grid else arity
    comptime shader_floats = 0 if field_grid else float_fields
    comptime shader_int32s = -1 if field_grid else int32_fields
    if field_grid and (len(bundle.fields) < 1 or len(bundle.fields) > 4):
        raise Error("Metal interpreted field count exceeds its supported range")
    return _scan_host(
        _HostMode(
            precise,
            wide,
            len(bundle.fields) if field_grid else arity,
            float_fields if split_geometry else physical_floats,
            physical_int32s,
            fast,
            mixed,
            compound,
            field_grid,
            moments,
        ),
        _submit_partial[
            split_geometry,
            precise,
            wide,
            shader_arity,
            shader_floats,
            shader_int32s,
            fast,
            native_predicate,
            mixed,
            native_mixed,
            compound,
            field_grid,
            cases,
            simple_cases,
            moments,
        ],
        _submit_partial[
            False,
            precise,
            wide,
            shader_arity,
            shader_floats,
            shader_int32s,
            fast,
            native_predicate,
            mixed,
            native_mixed,
            compound,
            field_grid,
            cases,
            simple_cases,
            moments,
        ],
        bundle,
        frame,
        scope,
        zero_copy,
        timings,
        program,
        moment_mask,
        mean_proof_mask,
        resident,
        selection,
        carry^,
        last_window,
    )


# Placement, metadata and readback are shared across the specialized shaders.
@no_inline
def _scan_host(
    mode: _HostMode,
    submit_batched: _SubmitPartial,
    submit_separate: _SubmitPartial,
    bundle: Composition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    program: Optional[PredicateProgram] = None,
    moment_mask: UInt32 = 0,
    mean_proof_mask: UInt32 = UInt32.max,
    resident: Dict[String, NativeColumnAny] = Dict[String, NativeColumnAny](),
    selection: Optional[DeviceBuffer[DType.uint32]] = None,
    var carry: Optional[ComposedScan] = None,
    last_window: Bool = True,
) raises -> ComposedScan:
    var first_bin = 0 if mode.wide else 3
    var bin_count = 9 if mode.wide else 3
    var nf = mode.arity
    if mode.moments:
        if moment_mask == 0 or (moment_mask >> UInt32(nf)) != 0:
            raise Error("Metal moment mask does not match its value fields")
        for field in range(nf):
            if moment_mask & (UInt32(1) << UInt32(field)):
                if not bundle.fields[field].needs_sum or (
                    field < mode.float_fields and not mode.precise
                ):
                    raise Error(
                        "Metal moment fields need their exact first sums"
                    )
    var integers = List[Int128](length=nf, fill=0)
    var floating = List[Float64](length=nf, fill=0)
    var counts_out = List[Int](length=nf, fill=0)
    var moment_data = List[List[Int128]]()
    var moment_largest = List[UInt64]()
    if mode.moments:
        for _ in range(nf):
            moment_data.append(List[Int128](length=28, fill=0))
            moment_largest.append(0)
    var extrema_out = List[Int64](length=nf * 4 if mode.mixed else 0, fill=0)
    var extrema_fields = UInt32(0)
    if mode.mixed:
        for output in bundle.outputs:
            if output.op == MIN or output.op == MAX:
                extrema_fields |= UInt32(1) << UInt32(output.field)
        for field in range(nf):
            extrema_out[field * 4] = Int64.max
            extrema_out[field * 4 + 1] = Int64.min
    var rows = resident[bundle.inputs[0]].length if resident else frame.height()
    # Only the resident field grid continues across calls. Accumulate
    # raw partials, including integer limbs and both Float32 exponents,
    # before applying a division, rounding, or order check.
    var pending = Dict[Int, _FloatCarry]()
    if carry or not last_window:
        if not (
            resident
            and mode.compound
            and rows
            and mode.mixed
            and (not mode.float_fields or (mode.wide and mode.precise))
            and mode.trees
        ):
            raise Error("Invalid resident reduction window")
        if carry:
            ref previous = carry.value()
            if (
                len(previous.counts) != nf
                or Bool(previous.moment_data) != mode.moments
            ):
                raise Error("Resident summary fields changed between windows")
            swap(integers, previous.integers)
            swap(counts_out, previous.counts)
            swap(moment_data, previous.moment_data)
            swap(moment_largest, previous.moment_largest)
            swap(extrema_out, previous.extrema)
            swap(pending, previous.pending)
    if rows == 0:
        return ComposedScan(
            integers^,
            floating^,
            counts_out^,
            extrema_out^,
            moment_data^,
            moment_largest^,
        )
    comptime if not METAL_TARGET:
        raise Error("Metal hand-off requires an Apple Metal compilation target")
    else:
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        var dummy = _NativeReservation(scope, 1, owned=1)
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var inputs = List[List[NumericView]]()
        # Byte views retain device buffers; typed owners additionally retain
        # the query's checked allocation reservations until completion.
        var owners = List[NativeColumnAny]()
        var names = bundle.inputs.copy()
        if bundle.predicate.filter_column not in names:
            names.append(bundle.predicate.filter_column.copy())
        var batched = zero_copy and not resident
        var fragmented = False
        if batched:
            for name in names:
                var source = frame.column(name)
                fragmented = fragmented or source.is_chunked()
                if not single_native_span(source):
                    batched = False
                    break
        batched = batched and fragmented
        var predicate_input = -1
        for name in names:
            if selection and name == bundle.predicate.filter_column:
                if name in resident:
                    raise Error("Resident selection shadows a summary input")
                inputs.append(
                    [
                        selection_view(
                            selection.value(),
                            empty,
                            bundle.predicate.filter_dtype,
                            rows,
                        )
                    ]
                )
            elif resident:
                inputs.append([resident_view(resident[name], empty)])
            else:
                inputs.append(
                    numeric_views(
                        frame,
                        name,
                        scope,
                        zero_copy,
                        empty,
                        owners,
                        coalesce=batched,
                    )
                )
            if name == bundle.predicate.filter_column:
                predicate_input = len(inputs) - 1
        var lengths = List[List[Int]]()
        for i in range(len(inputs)):
            var sizes = List[Int]()
            if batched:
                for part in frame.column(names[i]).chunks():
                    if len(part):
                        sizes.append(len(part))
            else:
                for part in inputs[i]:
                    sizes.append(part.rows)
            lengths.append(sizes^)
        var positions = List[Int](length=len(inputs), fill=0)
        var offsets = List[Int](length=len(inputs), fill=0)
        var segments = List[List[NumericView]]()
        var starts = List[Int]()
        var consumed = 0
        while consumed < rows:
            var length = rows - consumed
            for i in range(len(inputs)):
                if positions[i] >= len(lengths[i]):
                    raise Error(
                        "Metal reduction columns have different lengths"
                    )
                length = min(length, lengths[i][positions[i]] - offsets[i])
            var segment = List[NumericView]()
            for i in range(len(inputs)):
                if batched:
                    var value = inputs[i][0].copy()
                    value.rows = length
                    segment.append(value^)
                else:
                    segment.append(
                        inputs[i][positions[i]].view(offsets[i], length)
                    )
                offsets[i] += length
                if offsets[i] == lengths[i][positions[i]]:
                    positions[i] += 1
                    offsets[i] = 0
            starts.append(consumed)
            segments.append(segment^)
            consumed += length
        timings.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var total_parts = 0
        for segment in segments:
            total_parts += _chunk_partials(segment[0].rows, rows)
        var size = checked_mul(total_parts, nf)
        var high_words = checked_mul(
            size,
            (5 if mode.mixed else 1)
            + (MOMENT_PARTIAL_WORDS if mode.moments else 0),
        )
        var bin_words = checked_mul(size, bin_count) if mode.precise else 1
        var special_words = checked_mul(size, 6) if mode.precise else 1
        # Field workgroups publish independent faults.
        var fault_words = size if mode.trees else total_parts
        # One immutable metadata block per intersected chunk segment. Its host
        # source and device root stay alive until the final queue drain.
        var prefix = 2 if batched else 0
        var base_words = checked_add(
            prefix, checked_mul(len(segments), META_WORDS)
        )
        var predicate_words = 0
        if mode.compound:
            predicate_words = predicate_program_words(program.value())
        var tree_words = 0
        if mode.trees:
            for value in bundle.fields:
                tree_words += value_program_words(value.tree, value.conditions)
        var tail_words = checked_add(predicate_words, tree_words)
        var metadata_words = checked_add(
            base_words, checked_mul(len(segments), tail_words)
        )
        var bytes = checked_mul(size, 20)  # low, sums, compensation, counts
        bytes = checked_add(bytes, checked_mul(high_words, 8))
        bytes = checked_add(bytes, checked_mul(bin_words, 8))
        bytes = checked_add(bytes, checked_mul(special_words, 4))
        bytes = checked_add(bytes, checked_mul(fault_words, 4))
        bytes = checked_add(bytes, checked_mul(metadata_words, 8))
        var scratch = _NativeReservation(scope, bytes, owned=bytes)
        var high = ctx.enqueue_create_buffer[DType.int64](high_words)
        var low = ctx.enqueue_create_buffer[DType.uint64](size)
        var sums = ctx.enqueue_create_buffer[DType.float32](size)
        var compensation = ctx.enqueue_create_buffer[DType.float32](size)
        var counts = ctx.enqueue_create_buffer[DType.uint32](size)
        var bins = ctx.enqueue_create_buffer[DType.int64](bin_words)
        var specials = ctx.enqueue_create_buffer[DType.uint32](special_words)
        var hp = List[Int64](length=high_words, fill=0)
        var lp = List[UInt64](length=size, fill=0)
        var sp = List[Float32](length=size, fill=0)
        var cp = List[Float32](length=size, fill=0)
        var np = List[UInt32](length=size, fill=0)
        var bp = List[Int64](
            length=size * bin_count if mode.precise else 0, fill=0
        )
        var xp = List[UInt32](length=size * 6 if mode.precise else 0, fill=0)
        var faults = ctx.enqueue_create_buffer[DType.uint32](fault_words)
        var fp = List[UInt32](length=fault_words, fill=0)
        var words = List[UInt64](length=metadata_words, fill=0)
        if batched:
            words[0] = UInt64(len(segments))
        var output_offset = 0
        for index in range(len(segments)):
            ref segment = segments[index]
            var at = prefix + index * META_WORDS
            var predicate = segment[predicate_input].copy()
            var partials = _chunk_partials(segment[0].rows, rows)
            words[at] = UInt64(segment[0].rows)
            words[at + 1] = UInt64(partials * BLOCK_SIZE)
            words[at + 2] = UInt64(output_offset)
            words[at + 4] = UInt64(predicate.tag)
            words[at + 5] = UInt64(predicate.bit_offset)
            words[at + 6] = UInt64(predicate.nullable)
            words[at + 7] = UInt64(
                False if mode.compound else bundle.predicate.filtered
            )
            words[at + 8] = UInt64(bundle.predicate.inclusive)
            words[at + 9] = bitcast[DType.uint64](bundle.predicate.low)
            words[at + 10] = bitcast[DType.uint64](bundle.predicate.high)
            words[at + 11] = UInt64(
                bitcast[DType.uint32](bundle.predicate.low_float)
            )
            words[at + 12] = UInt64(
                bitcast[DType.uint32](bundle.predicate.high_float)
            )
            words[at + 13] = UInt64(starts[index]) if batched else UInt64(
                len(bundle.inputs)
            )
            if mode.moments:
                words[at + 14] |= UInt64(moment_mask) << UInt64(
                    MOMENT_FLAG_SHIFT
                )
            words[at + 15] = UInt64(
                predicate_input + 1 if predicate_input
                < len(bundle.inputs) else 0
            )
            words[at + 14] |= UInt64(nf) << 16
            words[at + 14] |= UInt64(
                nf if mode.fast else mode.float_fields
            ) << UInt64(FLOAT_COUNT_SHIFT)
            words[at + 14] |= UInt64(mode.int32_fields) << UInt64(
                INT32_COUNT_SHIFT
            )
            if shared_native_left(bundle):
                words[at + 14] |= UInt64(1) << 12
            var tree_at = base_words + index * tail_words + predicate_words
            for field in range(nf):
                ref value = bundle.fields[field]
                var tag = 2 if value.dtype == DataType.FLOAT32 else (
                    1 if value.dtype == DataType.INT64 else 0
                )
                words[at + 3] |= UInt64(tag) << UInt64(2 * field)
                if value.needs_sum:
                    words[at + 14] |= UInt64(1) << UInt64(field)
                var base = at + HEADER_WORDS + field * FIELD_WORDS
                words[base] = UInt64(value.op)
                words[base + 1] = UInt64(value.left_input + 1)
                words[base + 2] = UInt64(value.right_input + 1)
                if value.left_input >= 0:
                    ref left = segment[value.left_input]
                    words[base + 3] |= UInt64(left.nullable)
                    words[base + 4] = UInt64(left.bit_offset)
                if value.right_input >= 0:
                    ref right = segment[value.right_input]
                    words[base + 3] |= UInt64(right.nullable) << 1
                    words[base + 5] = UInt64(right.bit_offset)
                words[base + 6] = UInt64(value.literal_side)
                words[base + 7] = UInt64(
                    bitcast[DType.uint32](value.floating)
                ) if tag == 2 else bitcast[DType.uint64](value.integer)
                if mode.trees:
                    if value.tree:
                        if (
                            value.dtype != DataType.FLOAT32
                            and value.tree[0].op == TYPED_HEADER
                            and value.tree[0].literal & UInt64(TYPED_CHAIN)
                        ):
                            words[at + 14] |= UInt64(1) << UInt64(
                                SCALAR_FIELD_SHIFT + field
                            )
                        words[base + 6] = UInt64(tree_at)
                        words[base + 7] = UInt64(len(value.tree))
                        var packed = pack_value_program(
                            value.tree, value.conditions, segment
                        )
                        for word in packed:
                            words[tree_at] = word
                            tree_at += 1
            if mode.mixed:
                # One packed tail avoids extra Metal buffer arguments.
                words[at + 3] = UInt64(size)
                for output in bundle.outputs:
                    if output.op == MIN or output.op == MAX:
                        words[at + 14] |= UInt64(1) << UInt64(
                            output.field + (4 if output.op == MIN else 8)
                        )
            if mode.compound:
                ref compiled = program.value()
                var program_at = base_words + index * tail_words
                words[at + 3] = UInt64(size if mode.mixed else 0) | (
                    UInt64(program_at) << 32
                )
                write_predicate(words, program_at, compiled, segment)
            output_offset += partials
        var metadata = ctx.enqueue_create_buffer[DType.uint64](len(words))
        try:
            scope.enqueue_upload(ctx, metadata, words.unsafe_ptr())
            ctx.enqueue_memset(counts, UInt32.max)
            ctx.enqueue_memset(faults, UInt32.max)
            if mode.precise:
                ctx.enqueue_memset(bins, Int64(0))
                ctx.enqueue_memset(specials, UInt32(0))
            var submit = submit_batched if batched else submit_separate
            for index in range(1 if batched else len(segments)):
                ref segment = segments[index]
                var values = List[NumericView]()
                for i in range(8):
                    if i < len(bundle.inputs):
                        values.append(segment[i].copy())
                    else:
                        values.append(
                            NumericView(
                                empty.copy(), empty.copy(), 0, 0, 0, False
                            )
                        )
                var predicate = segment[predicate_input].copy()
                var partials = total_parts if batched else _chunk_partials(
                    segment[0].rows, rows
                )
                submit(
                    ctx,
                    values,
                    predicate,
                    metadata,
                    UInt32.max if batched else UInt32(index * META_WORDS),
                    high,
                    low,
                    sums,
                    compensation,
                    counts,
                    bins,
                    specials,
                    faults,
                    partials,
                    nf,
                )
                scope.record_launches(1)
            scope.enqueue_download(ctx, faults, fp.unsafe_ptr())
            scope.enqueue_download(ctx, high, hp.unsafe_ptr())
            scope.enqueue_download(ctx, low, lp.unsafe_ptr())
            scope.enqueue_download(ctx, sums, sp.unsafe_ptr())
            scope.enqueue_download(ctx, compensation, cp.unsafe_ptr())
            scope.enqueue_download(ctx, counts, np.unsafe_ptr())
            if mode.precise:
                scope.enqueue_download(ctx, bins, bp.unsafe_ptr())
                scope.enqueue_download(ctx, specials, xp.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (hp^, lp^, sp^, cp^, np^, bp^, xp^, fp^)
            _ = (high^, low^, sums^, compensation^, counts^, bins^, specials^)
            _ = (segments^, empty^, words^, metadata^, faults^)
            _ = owners^
            _ = (scratch^, dummy^)
            raise error^
        # Explicit last use keeps typed reservations alive through the drain.
        _ = (high^, low^, sums^, compensation^, counts^, bins^, specials^)
        _ = (segments^, empty^, words^, metadata^, faults^)
        _ = owners^
        _ = (scratch^, dummy^)
        _check_ran(np)
        _check_ran(fp)
        for fault in fp:
            if fault & 1:
                raise data_fault("integer arithmetic expression overflow")
            if fault & 2:
                raise data_fault(
                    "float32 arithmetic needs CPU gradual underflow"
                )
        timings.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for field in range(nf):
            var exact = List[Int128](length=9, fill=0)
            var nan = False
            var positive = False
            var negative = False
            var least = 512
            var greatest = 0
            if field in pending:
                ref prior = pending[field]
                swap(exact, prior.bins)
                nan = prior.nan
                positive = prior.positive
                negative = prior.negative
                least = prior.least
                greatest = prior.greatest
            for part in range(total_parts):
                var i = part * nf + field
                counts_out[field] += Int(np[i])
                if bundle.fields[field].dtype == DataType.FLOAT32:
                    if mode.precise:
                        if not mode.fast or field < mode.float_fields:
                            if xp[i * 6 + 5]:
                                raise Error("Metal exact bins need wide scan")
                            for bin in range(bin_count):
                                exact[bin + first_bin] += Int128(
                                    bp[i * bin_count + bin]
                                )
                            nan = nan or xp[i * 6] != 0
                            positive = positive or xp[i * 6 + 1] != 0
                            negative = negative or xp[i * 6 + 2] != 0
                            least = min(least, Int(xp[i * 6 + 3]))
                            greatest = max(greatest, Int(xp[i * 6 + 4]))
                        else:
                            floating[field] += _partial_float(sp[i], cp[i])
                    else:
                        floating[field] += _partial_float(sp[i], cp[i])
                elif bundle.fields[field].dtype == DataType.INT64:
                    integers[field] += (Int128(hp[i]) << 32) + Int128(lp[i])
                else:
                    integers[field] += Int128(hp[i])
            if mode.precise:
                if bundle.fields[field].dtype == DataType.FLOAT32 and (
                    not mode.fast or field < mode.float_fields
                ):
                    if not last_window:
                        pending[field] = _FloatCarry(
                            exact.copy(),
                            nan,
                            positive,
                            negative,
                            least,
                            greatest,
                        )
                    else:
                        floating[field] = finish_float_bins(
                            exact, nan, positive, negative
                        )
                        # Exact bins can expose small residuals that the CPU's
                        # Float64 accumulation loses after extreme cancellation.
                        # Prove the CPU additions exact when possible; otherwise
                        # let it adjudicate ill-conditioned data in its own order.
                        var growth = 0
                        var n = max(1, counts_out[field]) - 1
                        while n:
                            growth += 1
                            n >>= 1
                        if (
                            not nan
                            and not positive
                            and not negative
                            and least < 512
                            and greatest - least + 1 + growth > 53
                            and (
                                not mode.moments
                                or Bool(
                                    mean_proof_mask
                                    & (UInt32(1) << UInt32(field))
                                )
                            )
                        ):
                            raise data_fault(
                                "float32 mean needs CPU accumulation order"
                            )
            if mode.moments:
                if moment_mask & (UInt32(1) << UInt32(field)):
                    ref data = moment_data[field]
                    var is_float = (
                        bundle.fields[field].dtype == DataType.FLOAT32
                    )
                    if is_float:
                        for bin in range(9):
                            data[bin] = exact[bin]
                        data[27] = Int128(nan or positive or negative)
                    for part in range(total_parts):
                        var i = part * nf + field
                        var at = 5 * size + i * MOMENT_PARTIAL_WORDS
                        if is_float:
                            for bin in range(18):
                                data[9 + bin] += Int128(hp[at + bin])
                            moment_largest[field] = max(
                                moment_largest[field], UInt64(hp[at + 18])
                            )
                        else:
                            data[0] += Int128(hp[at])
                            data[1] += Int128(hp[at + 1])
                            for bin in range(4):
                                data[9 + bin] += Int128(hp[at + 2 + bin])
                            if hp[at + 6] != Int64(np[i]):
                                raise Error(
                                    "Metal integer moment count differs from its shared value count"
                                )
                            moment_largest[field] = max(
                                moment_largest[field],
                                bitcast[DType.uint64](hp[at + 7]),
                            )
        if mode.mixed:
            for field in range(nf):
                if not (extrema_fields & (UInt32(1) << UInt32(field))):
                    continue
                for part in range(total_parts):
                    var at = size + (part * nf + field) * 4
                    if hp[at + 2]:
                        extrema_out[field * 4] = min(
                            extrema_out[field * 4], hp[at]
                        )
                        extrema_out[field * 4 + 1] = max(
                            extrema_out[field * 4 + 1], hp[at + 1]
                        )
                    extrema_out[field * 4 + 2] += hp[at + 2]
                    extrema_out[field * 4 + 3] |= hp[at + 3]
        timings.finish_ns = Int(perf_counter_ns()) - started
        var result = ComposedScan(
            integers^,
            floating^,
            counts_out^,
            extrema_out^,
            moment_data^,
            moment_largest^,
        )
        if not last_window:
            result.pending = pending^
        return result^


def resident_scan_bytes(
    bundle: Composition, program: PredicateProgram, moments: Bool, rows: Int
) raises -> Int:
    """Device reservation for a resident field grid and its placeholder."""
    var metadata = META_WORDS + predicate_program_words(program)
    var has_float = False
    for field in bundle.fields:
        metadata += value_program_words(field.tree, field.conditions)
        has_float |= field.dtype == DataType.FLOAT32
    # Five high words, a field fault and low/sum/compensation/count
    # buffers. Float grids add nine exact bins and six special flags per
    # partial. Integer grids bind just two one-word placeholders instead.
    var high = 5 + (MOMENT_PARTIAL_WORDS if moments else 0)
    var partial = high * 8 + 4 + 20
    var size = len(bundle.fields) * _chunk_partials(rows, rows)
    var bins = (9 * 8 + 6 * 4) * size if has_float else 8 + 4
    return 1 + 8 * metadata + partial * size + bins


def _run[
    precise: Bool,
    wide: Bool,
    arity: Int,
    float_fields: Int,
    fast: Bool,
    int32_fields: Int = 0,
    native_predicate: Int = -1,
](
    bundle: Composition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    physical_floats: Int = float_fields,
    physical_int32s: Int = int32_fields,
) raises -> Tuple[List[Int128], List[Float64], List[Int]]:
    var result = _scan[
        precise,
        wide,
        arity,
        float_fields,
        fast,
        int32_fields,
        native_predicate,
        False,
    ](
        bundle,
        frame,
        scope,
        zero_copy,
        timings,
        physical_floats=physical_floats,
        physical_int32s=physical_int32s,
    )
    return (
        result.integers.copy(),
        result.floating.copy(),
        result.counts.copy(),
    )


def _partial_float(s: Float32, c: Float32) raises -> Float64:
    if not isfinite(s) or not isfinite(c):
        raise data_fault("float32 sum needs CPU non-finite accumulation")
    return Float64(s) - Float64(c)


def _pack_fragmented_inputs(
    frame: DataFrame, bundle: Composition
) raises -> Optional[DataFrame]:
    # A small chunk cannot fill one grid. With enough separate allocations,
    # even the minimum useful launches together exceed a full grid of blocks.
    var names = bundle.inputs.copy()
    if bundle.predicate.filter_column not in names:
        names.append(bundle.predicate.filter_column.copy())
    var min_chunks = max(
        MAX_PARTIALS // MIN_CHUNK_PARTIALS + 1,
        (frame.height() + MAX_PARTIALS * BLOCK_SIZE - 1)
        // (MAX_PARTIALS * BLOCK_SIZE),
    )
    var fragmented = False
    for name in names:
        if frame.column(name).n_chunks() >= min_chunks:
            fragmented = True
            break
    if not fragmented:
        return None
    var inputs = List[Series]()
    fragmented = False
    for name in names:
        var joined = frame.column(name)._joined_windows()
        fragmented = fragmented or joined.n_chunks() >= min_chunks
        inputs.append(joined^)
    if not fragmented:
        return None
    return DataFrame(inputs^).rechunk()


def _float_arity[
    wide: Bool, arity: Int
](
    bundle: Composition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Tuple[List[Int128], List[Float64], List[Int]]:
    var exact_fields = 1 if bundle.precise_float else 0
    if bundle.precise_float:
        for i in range(1, len(bundle.fields)):
            exact_fields += Int(bundle.fields[i].needs_mean)
    comptime for n in range(arity + 1):
        if exact_fields == n:
            comptime if n == 0:
                if bundle.predicate.filter_dtype == DataType.INT32:
                    return _run[False, wide, arity, 0, True, 0, 0](
                        bundle, frame, scope, zero_copy, timings
                    )
                elif bundle.predicate.filter_dtype == DataType.INT64:
                    return _run[False, wide, arity, 0, True, 0, 1](
                        bundle, frame, scope, zero_copy, timings
                    )
                return _run[False, wide, arity, 0, True, 0, 2](
                    bundle, frame, scope, zero_copy, timings
                )
            else:
                # Exact bins can combine the original chunks in any order.
                comptime if n == arity:
                    if zero_copy and bundle.predicate.filtered:
                        var started = Int(perf_counter_ns())
                        var packed = _pack_fragmented_inputs(frame, bundle)
                        if packed:
                            var prepare_ns = Int(perf_counter_ns()) - started
                            var result = _run[True, wide, arity, n, True](
                                bundle,
                                packed.value(),
                                scope,
                                zero_copy,
                                timings,
                            )
                            timings.upload_ns += prepare_ns
                            return result^
                return _run[True, wide, arity, n, True](
                    bundle, frame, scope, zero_copy, timings
                )
    raise Error("Metal compact float prefix exceeds its field count")


def _by_arity[
    precise: Bool, wide: Bool, arity: Int
](
    bundle: Composition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Tuple[List[Int128], List[Float64], List[Int]]:
    var floats = 0
    var int32s = 0
    for field in bundle.fields:
        floats += Int(field.dtype == DataType.FLOAT32)
        int32s += Int(field.dtype == DataType.INT32)
    comptime for n in range(arity + 1):
        comptime if not precise or n > 0:
            comptime for narrow in range(arity - n + 1):
                if floats == n and int32s == narrow:
                    return _run[precise, wide, arity, n, False, narrow](
                        bundle, frame, scope, zero_copy, timings
                    )
    raise Error("Metal composed field types exceed their arity")


def _dispatch[
    precise: Bool, wide: Bool
](
    bundle: Composition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Tuple[List[Int128], List[Float64], List[Int]]:
    if single_float_composition(bundle):
        if len(bundle.fields) == 1:
            return _float_arity[wide, 1](
                bundle, frame, scope, zero_copy, timings
            )
        if len(bundle.fields) == 2:
            return _float_arity[wide, 2](
                bundle, frame, scope, zero_copy, timings
            )
        if len(bundle.fields) == 3:
            return _float_arity[wide, 3](
                bundle, frame, scope, zero_copy, timings
            )
        return _float_arity[wide, 4](bundle, frame, scope, zero_copy, timings)
    if len(bundle.fields) == 1:
        return _by_arity[precise, wide, 1](
            bundle, frame, scope, zero_copy, timings
        )
    if len(bundle.fields) == 2:
        return _by_arity[precise, wide, 2](
            bundle, frame, scope, zero_copy, timings
        )
    if len(bundle.fields) == 3:
        return _by_arity[precise, wide, 3](
            bundle, frame, scope, zero_copy, timings
        )
    return _by_arity[precise, wide, 4](bundle, frame, scope, zero_copy, timings)


def _mixed_dispatch[
    precise: Bool,
    wide: Bool,
    mixed: Bool = True,
    compound: Bool = False,
    trees: Bool = False,
    moments: Bool = False,
](
    bundle: Composition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    program: Optional[PredicateProgram] = None,
    moment_mask: UInt32 = 0,
    mean_proof_mask: UInt32 = UInt32.max,
    *,
    resident: Dict[String, NativeColumnAny] = Dict[String, NativeColumnAny](),
    selection: Optional[DeviceBuffer[DType.uint32]] = None,
    var carry: Optional[ComposedScan] = None,
    last_window: Bool = True,
) raises -> ComposedScan:
    comptime if not trees:
        if resident or selection or carry or not last_window:
            raise Error("Resident summaries require the interpreted field grid")
    comptime if mixed and not compound and not trees and not moments:
        if (
            len(bundle.fields) == 1
            and bundle.fields[0].dtype == DataType.FLOAT32
            and bundle.fields[0].op == COL
            and len(bundle.inputs) == 1
            and bundle.fields[0].left_input == 0
        ):
            return _scan[
                precise, wide, 1, 1, False, mixed=True, native_mixed=True
            ](bundle, frame, scope, zero_copy, timings)
    var floats = 0
    var int32s = 0
    for field in bundle.fields:
        floats += Int(field.dtype == DataType.FLOAT32)
        int32s += Int(field.dtype == DataType.INT32)
    comptime if not trees:
        comptime for arity in range(1, 5):
            comptime for n in range(1 if precise else 0, arity + 1):
                comptime for m in range(arity - n + 1):
                    if (
                        len(bundle.fields) == arity
                        and floats == n
                        and int32s == m
                    ):
                        return _scan[
                            precise,
                            wide,
                            arity,
                            n,
                            False,
                            m,
                            mixed=mixed,
                            compound=compound,
                            moments=moments,
                        ](
                            bundle,
                            frame,
                            scope,
                            zero_copy,
                            timings,
                            program,
                            moment_mask,
                            mean_proof_mask,
                        )
        raise Error("Metal mixed field types exceed their arity")
    else:
        # The field grid and metadata replace the arity/type Cartesian product
        # for interpreted programs. Exact/moment state is local to one field.
        if simple_conditional_trees(bundle):
            return _scan[
                precise,
                wide,
                1,
                0,
                False,
                mixed=mixed,
                compound=compound,
                trees=True,
                cases=True,
                simple_cases=True,
                moments=moments,
            ](
                bundle,
                frame,
                scope,
                zero_copy,
                timings,
                program,
                moment_mask,
                mean_proof_mask,
                floats,
                int32s,
                resident=resident,
                selection=selection,
                carry=carry^,
                last_window=last_window,
            )
        if needs_general_values(bundle):
            return _scan[
                precise,
                wide,
                1,
                0,
                False,
                mixed=mixed,
                compound=compound,
                trees=True,
                cases=True,
                moments=moments,
            ](
                bundle,
                frame,
                scope,
                zero_copy,
                timings,
                program,
                moment_mask,
                mean_proof_mask,
                floats,
                int32s,
                resident=resident,
                selection=selection,
                carry=carry^,
                last_window=last_window,
            )
        return _scan[
            precise,
            wide,
            1,
            0,
            False,
            mixed=mixed,
            compound=compound,
            trees=True,
            moments=moments,
        ](
            bundle,
            frame,
            scope,
            zero_copy,
            timings,
            program,
            moment_mask,
            mean_proof_mask,
            floats,
            int32s,
            resident=resident,
            selection=selection,
            carry=carry^,
            last_window=last_window,
        )


def execute_composition(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if METAL_OBJECTS:
        return linked[
            _ExecuteCompositionEntry, "dataframe_native_execute_composition"
        ]()(region, zero_copy)
    else:
        return _impl_execute_composition(region, zero_copy)


def _impl_execute_composition(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var matched = plan_composition(region)
    if not matched:
        raise Error(
            "Metal unsupported [handoff]: reduction bundle was not accepted"
        )
    var bundle = matched.take()
    var frame = region._plan._frames[
        region._plan._nodes[0].source_slot()
    ].copy()
    if frame.height() >= Int(Int32.max):
        raise Error("Metal unsupported [handoff]: 2**31 or more rows")
    var timings = HandoffTimings()
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var started = Int(perf_counter_ns())
    _ = scope.context()
    timings.context_ns = Int(perf_counter_ns()) - started
    var result: Tuple[List[Int128], List[Float64], List[Int]]
    var extrema = List[Int64]()
    if has_trees(bundle):
        var scan: ComposedScan
        if bundle.precise_float:
            try:
                scan = _mixed_dispatch[True, False, trees=True](
                    bundle, frame, scope, zero_copy, timings
                )
            except error:
                if String(error) != "Metal exact bins need wide scan":
                    raise error^
                scan = _mixed_dispatch[True, True, trees=True](
                    bundle, frame, scope, zero_copy, timings
                )
        else:
            scan = _mixed_dispatch[False, False, trees=True](
                bundle, frame, scope, zero_copy, timings
            )
        extrema = scan.extrema.copy()
        result = (
            scan.integers.copy(),
            scan.floating.copy(),
            scan.counts.copy(),
        )
    elif has_extrema(bundle):
        var scan: ComposedScan
        if bundle.precise_float:
            try:
                scan = _mixed_dispatch[True, False](
                    bundle, frame, scope, zero_copy, timings
                )
            except error:
                if String(error) != "Metal exact bins need wide scan":
                    raise error^
                scan = _mixed_dispatch[True, True](
                    bundle, frame, scope, zero_copy, timings
                )
        else:
            scan = _mixed_dispatch[False, False](
                bundle, frame, scope, zero_copy, timings
            )
        extrema = scan.extrema.copy()
        result = (
            scan.integers.copy(),
            scan.floating.copy(),
            scan.counts.copy(),
        )
    elif bundle.precise_float:
        try:
            result = _dispatch[True, False](
                bundle, frame, scope, zero_copy, timings
            )
        except error:
            if String(error) != "Metal exact bins need wide scan":
                raise error^
            result = _dispatch[True, True](
                bundle, frame, scope, zero_copy, timings
            )
    else:
        result = _dispatch[False, False](
            bundle, frame, scope, zero_copy, timings
        )
    var answer = finish_composition(bundle, result, extrema)
    scope.mark_success()
    return (answer^, timings^)


def finish_composition(
    bundle: Composition,
    result: Tuple[List[Int128], List[Float64], List[Int]],
    extrema: List[Int64],
) raises -> DataFrame:
    var columns = List[Series]()
    for output in bundle.outputs:
        var field = output.field
        var count = result[2][field]
        var dtype = bundle.fields[field].dtype
        if output.op == MIN or output.op == MAX:
            var valid = extrema[field * 4 + 2] != 0
            var value = extrema[field * 4 + (0 if output.op == MIN else 1)]
            columns.append(
                extrema_column(
                    output.name.copy(),
                    dtype,
                    value,
                    valid,
                    UInt32(extrema[field * 4 + 3]),
                )
            )
        elif output.op == COUNT:
            columns.append(Series(output.name, Column[Int64]([Int64(count)])))
        elif output.op == MEAN:
            var total = (
                result[1][field] if dtype
                == DataType.FLOAT32 else result[0][field].cast[DType.float64]()
            )
            columns.append(
                Series(
                    output.name,
                    Column[Float64](
                        [total / Float64(count) if count else Float64(0)],
                        [count > 0],
                    ),
                )
            )
        elif dtype == DataType.FLOAT32:
            columns.append(
                Series(
                    output.name,
                    Column[Float32](
                        [Float32(result[1][field])], [count >= output.min_count]
                    ),
                )
            )
        else:
            # An Int32 sum is Int64, as an Int64 sum is
            # (`DataType.sum_type`).
            var total = result[0][field]
            if total > Int128(Int64.max) or total < Int128(Int64.min):
                raise data_fault("int64 expression sum overflow")
            columns.append(
                Series(
                    output.name,
                    Column[Int64](
                        [total.cast[DType.int64]()],
                        [count >= output.min_count],
                    ),
                )
            )
    return DataFrame(columns^)


comptime _ExecuteCompositionEntry = def(LazyFrame, Bool) raises thin -> Tuple[
    DataFrame, HandoffTimings
]
