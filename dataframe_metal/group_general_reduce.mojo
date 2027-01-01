"""Mapped-input ownership and packed scratch for general grouped scans."""
from max.gpu.host import DeviceBuffer
from std.time import perf_counter_ns
from std.memory import ArcPointer
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from .dictionary_numeric_metadata import (
    dictionary_map_words,
    pack_dictionary_maps,
    resident_alias_words,
    pack_resident_aliases,
)
from dataframe import DataFrame, DataType
from dataframe.expr import MIN, MAX
from .composition_plan import (
    Composition,
    needs_general_values,
    simple_conditional_trees,
    has_extrema,
)
from .group_properties import sample_group_tuples
from .group_types import group_value_types
from .group_plan import GroupedComposition
from .group_partials import GroupedPartials
from .group_layout import (
    DROP_NULL_GROUP_KEYS,
    GroupLayout,
    GROUP_CAPACITY_RETRY,
    GROUP_MOMENT_WORDS,
)
from .group_metadata import general_group_metadata
from .accelerator.faults import data_fault
from .accelerator.gpu.erased_input import (
    NumericView,
    numeric_views,
    resident_group_view,
    single_native_span,
)
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .accelerator.gpu.numeric_view import intersect_numeric_views
from .accelerator.gpu.query_scope import Scope, checked_add, checked_mul
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.group_state import GROUP_STATE_WORDS
from .accelerator.gpu.group_cached import cached_grouped_partials
from .accelerator.gpu.group_tuple_hash import GROUP_CAPACITY_FAULT
from .accelerator.gpu.group_general import (
    initialize_general_groups,
    general_grouped_partials,
    resolve_general_int64,
)


@fieldwise_init
struct _ScanWindow(Movable):
    var inputs: List[NumericView]
    var keys: List[NumericView]
    var grid: Int
    var metadata_start: Int
    var metadata_words: Int


def _group_scan_segments(
    frame: DataFrame,
    names: List[String],
    scope: Scope,
    zero_copy: Bool,
    allow_windows: Bool,
    empty: DeviceBuffer[DType.uint8],
    mut owners: List[NativeColumnAny],
    resident: Dict[String, NativeColumnAny],
    selection: Optional[DeviceBuffer[DType.uint32]],
    filter_column: String,
) raises -> List[List[NumericView]]:
    var columns = List[List[NumericView]]()
    var first = List[NumericView]()
    var segmented = False
    for name in names:
        if resident:
            if selection and name == filter_column:
                # The resident predicate emits a zero/one Int32 word per row.
                if name in resident:
                    raise Error("Resident selection shadows a group input")
                ref flags = selection.value()
                var rows = len(flags)
                var payload = flags.create_sub_buffer[DType.uint8](0, 4 * rows)
                first.append(
                    NumericView(payload^, empty.copy(), 0, rows, 0, False)
                )
                continue
            if name not in resident:
                raise Error("Missing resident group input")
            first.append(resident_group_view(resident[name], empty))
            continue
        var mapped = numeric_views(
            frame,
            name,
            scope,
            zero_copy
            and (allow_windows or single_native_span(frame.column(name))),
            empty,
            owners,
            coalesce=True,
        )
        if not mapped or (len(mapped) != 1 and not allow_windows):
            raise Error("Metal grouped input has invalid native spans")
        first.append(mapped[0].copy())
        segmented |= len(mapped) > 1
        columns.append(mapped^)
    if segmented:
        return intersect_numeric_views(columns, frame.height())
    var single = List[List[NumericView]]()
    single.append(first^)
    return single^


def scan_general_groups[
    cases: Bool = False,
    simple_cases: Bool = False,
    global_state: Bool = True,
    value_types: Int = 7,
    moments: Bool = False,
    translated_keys: Bool = False,
](
    plan: GroupedComposition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    capacity: Int,
    moment_mask: UInt32 = 0,
    cached: Bool = False,
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
    *,
    resident: Dict[String, NativeColumnAny] = Dict[String, NativeColumnAny](),
    selection: Optional[DeviceBuffer[DType.uint32]] = None,
    drop_null_keys: Bool = False,
) raises -> GroupedPartials:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal grouped hand-off requires an Apple compilation target"
        )
    else:
        comptime if moments:
            if (
                moment_mask == 0
                or (moment_mask >> UInt32(len(plan.selected.bundle.fields)))
                != 0
            ):
                raise Error(
                    "Metal grouped moment mask does not match its schema"
                )
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var owners = List[NativeColumnAny]()
        ref bundle = plan.selected.bundle
        var names = bundle.inputs.copy()
        if bundle.predicate.filter_column not in names:
            names.append(bundle.predicate.filter_column.copy())
        var predicate_input = names.index(bundle.predicate.filter_column)
        var input_count = len(names)
        var key_inputs = List[Int]()
        for name in plan.keys.names:
            if name not in names:
                names.append(name.copy())
            key_inputs.append(names.index(name))
        # Int64 extrema reevaluate a winning expression by its row ticket.
        # That resolver still needs one logical input. Other aggregate states
        # contain values or exact limbs, independent of the input lifetime.
        var needs_resolver = False
        for output in bundle.outputs:
            if output.op == MIN or output.op == MAX:
                needs_resolver |= (
                    bundle.fields[output.field].dtype == DataType.INT64
                )
        if selection and (
            not resident
            or bundle.predicate.filter_dtype != DataType.INT32
            or len(selection.value()) != resident[plan.keys.names[0]].length
        ):
            raise Error("Invalid resident group selection")
        var segments = _group_scan_segments(
            frame,
            names,
            scope,
            zero_copy,
            not translated_keys and not needs_resolver,
            empty,
            owners,
            resident,
            selection,
            bundle.predicate.filter_column,
        )
        # A snapshot binds an empty schema and one retained device span.
        var height = segments[0][0].rows if resident else frame.height()
        var blocks = min(128, max(1, (height + 255) // 256))
        var layout = GroupLayout(
            capacity,
            len(bundle.fields),
            blocks,
            global_state,
            GROUP_MOMENT_WORDS if moments else GROUP_STATE_WORDS,
        )
        layout.check()
        var record_words = 0
        if len(segments) > 1:
            record_words = checked_mul(capacity, 2 + 2 * len(key_inputs))
        var scratch_words = checked_add(layout.words(), record_words)
        var words = List[UInt64]()
        var windows = List[_ScanWindow]()
        var completed_blocks = 0
        var base = 0
        var additional = 0
        for seg in segments:
            var inputs = List[NumericView]()
            var keys = List[NumericView]()
            for i in range(input_count):
                inputs.append(seg[i].copy())
            for i in key_inputs:
                keys.append(seg[i].copy())
            var meta = general_group_metadata(plan, inputs, keys, layout)
            if drop_null_keys:
                if not resident or cached:
                    raise Error("Expected a direct resident group scan")
                meta[9] |= DROP_NULL_GROUP_KEYS
            var rows = seg[0].rows
            var grid = min(blocks, (rows + 255) // 256)
            if len(segments) > 1:
                # A nonzero tag distinguishes the first window (base zero)
                # from a contiguous scan that can dereference every ticket.
                meta[0] |= UInt64(base + 1) << 32
                meta[1] = UInt64(grid * 256)
                if not base:
                    _ = scope.check(
                        checked_mul(checked_mul(len(meta), 8), len(segments))
                    )
            comptime if moments:
                meta[9] |= UInt64(moment_mask) << 24
            comptime if translated_keys:
                additional = dictionary_map_words(mappings)
                if additional < 0:
                    raise Error(
                        "Dictionary tuple metadata exceeds its allocation limit"
                    )
            var at = len(words)
            var width = len(meta)
            words.extend(meta^)
            var dummy = NumericView(empty.copy(), empty.copy(), 0, 0, 0, False)
            while len(keys) < 4:
                keys.append(dummy.copy())
            while len(inputs) < 8:
                inputs.append(dummy.copy())
            windows.append(_ScanWindow(inputs^, keys^, grid, at, width))
            completed_blocks += grid
            base += rows
        if base != height:
            raise Error("Metal grouped windows do not cover the input")
        var entries = layout.entries()
        var state_words = entries * layout.value_words
        var count_words = capacity * layout.state_blocks()
        var resolved_values = entries * 2 if needs_resolver else 0
        var aliases = resident_alias_words(
            frame, plan.keys.names, len(words)
        ) if resident else 0
        var metadata_bytes = checked_mul(checked_add(len(words), aliases), 8)
        var device = (
            checked_mul(scratch_words, 4)
            + max(1, resolved_values) * 8
            + metadata_bytes
            + additional * 16
        )
        var readback = (
            4 * (capacity + count_words + state_words + 4) + 8 * resolved_values
        )
        var staging = readback + metadata_bytes if resident else 0
        var reservation = _NativeReservation(
            scope,
            checked_add(device, staging),
            owned=device if resident else 0,
            staging=staging,
        )
        comptime if translated_keys:
            pack_dictionary_maps(words, mappings)
            windows[0].metadata_words = len(words)
        if aliases:
            pack_resident_aliases(words, frame, plan.keys.names, aliases)
            windows[0].metadata_words = len(words)
        var scratch = ctx.enqueue_create_buffer[DType.uint32](scratch_words)
        var extrema = ctx.enqueue_create_buffer[DType.int64](
            max(1, resolved_values)
        )
        var metadata = ctx.enqueue_create_buffer[DType.uint64](len(words))
        var hp = List[UInt32](length=capacity, fill=UInt32.max)
        var rp = List[UInt32](length=count_words, fill=0)
        var sp = List[UInt32](length=state_words, fill=0)
        var xp = List[Int64](length=resolved_values, fill=0)
        var cp = List[UInt32](length=4, fill=0)
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_copy(metadata, words.unsafe_ptr())
            if resident:
                scope.record_upload(len(words) * 8)
            if record_words:
                ctx.enqueue_memset(
                    scratch.create_sub_buffer[DType.uint32](
                        layout.words(), record_words
                    ),
                    UInt32(0),
                )
            if needs_resolver:
                ctx.enqueue_memset(extrema, Int64(0))
            ctx.enqueue_function[
                initialize_general_groups[global_state, moments]
            ](
                metadata,
                scratch,
                grid_dim=(layout.words() + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            # Int64 extrema reevaluate winning expressions under a ticket lock.
            # Compile those paths only when a moment query requests MIN/MAX.
            # Ordinary grouped kernels retain their existing specialization.
            # Only multi-window scans need a hash table that can compare
            # earlier owners. Select the addressing mode before submission.
            comptime for variant in range(1 if translated_keys else 4):
                comptime WINDOWED = variant >= 2
                comptime WITH_EXTREMA = (variant % 2) == 0
                if (len(windows) > 1) == WINDOWED and (
                    (
                        moments
                        and has_extrema(plan.selected.bundle) == WITH_EXTREMA
                    )
                    or (not moments and cached != WITH_EXTREMA)
                ):
                    comptime kernel = cached_grouped_partials[
                        cases,
                        simple_cases,
                        global_state,
                        value_types,
                        windowed=WINDOWED,
                    ] if not moments and not WITH_EXTREMA and not translated_keys else general_grouped_partials[
                        cases,
                        simple_cases,
                        global_state,
                        value_types,
                        moments,
                        WITH_EXTREMA,
                        translated_keys=translated_keys,
                        windowed=WINDOWED,
                    ]
                    for i in range(len(windows)):
                        ref window = windows[i]
                        ref inputs = window.inputs
                        ref keys = window.keys
                        ref predicate = inputs[predicate_input]
                        ctx.enqueue_function[kernel](
                            inputs[0].values,
                            inputs[1].values,
                            inputs[2].values,
                            inputs[3].values,
                            inputs[4].values,
                            inputs[5].values,
                            inputs[6].values,
                            inputs[7].values,
                            inputs[0].bits,
                            inputs[1].bits,
                            inputs[2].bits,
                            inputs[3].bits,
                            inputs[4].bits,
                            inputs[5].bits,
                            inputs[6].bits,
                            inputs[7].bits,
                            predicate.values,
                            predicate.bits,
                            keys[0].values,
                            keys[1].values,
                            keys[2].values,
                            keys[3].values,
                            keys[0].bits,
                            keys[1].bits,
                            keys[2].bits,
                            keys[3].bits,
                            metadata.create_sub_buffer[DType.uint64](
                                window.metadata_start, window.metadata_words
                            ),
                            scratch,
                            grid_dim=window.grid,
                            block_dim=256,
                        )
                        scope.record_launches(1)
            if needs_resolver:
                ref inputs = windows[0].inputs
                ref predicate = inputs[predicate_input]
                ctx.enqueue_function[
                    resolve_general_int64[
                        cases, simple_cases, global_state, moments
                    ]
                ](
                    inputs[0].values,
                    inputs[1].values,
                    inputs[2].values,
                    inputs[3].values,
                    inputs[4].values,
                    inputs[5].values,
                    inputs[6].values,
                    inputs[7].values,
                    inputs[0].bits,
                    inputs[1].bits,
                    inputs[2].bits,
                    inputs[3].bits,
                    inputs[4].bits,
                    inputs[5].bits,
                    inputs[6].bits,
                    inputs[7].bits,
                    predicate.values,
                    predicate.bits,
                    metadata,
                    scratch,
                    extrema,
                    scratch,
                    grid_dim=(entries + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
            ctx.enqueue_copy(
                hp.unsafe_ptr(),
                scratch.create_sub_buffer[DType.uint32](
                    layout.first_offset(), capacity
                ),
            )
            ctx.enqueue_copy(
                rp.unsafe_ptr(),
                scratch.create_sub_buffer[DType.uint32](
                    layout.rows_offset(), count_words
                ),
            )
            ctx.enqueue_copy(
                sp.unsafe_ptr(),
                scratch.create_sub_buffer[DType.uint32](
                    layout.states_offset(), state_words
                ),
            )
            if needs_resolver:
                ctx.enqueue_copy(xp.unsafe_ptr(), extrema)
            ctx.enqueue_copy(
                cp.unsafe_ptr(), scratch.create_sub_buffer[DType.uint32](0, 4)
            )
            if resident:
                scope.record_download(readback)
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                words^,
                hp^,
                rp^,
                sp^,
                xp^,
                cp^,
                windows^,
                owners^,
                reservation^,
            )
            _ = (
                scratch^,
                extrema^,
                metadata^,
                empty^,
            )
            raise error^
        _ = (
            scratch^,
            extrema^,
            metadata^,
            empty^,
        )
        _ = (
            words^,
            windows^,
            owners^,
            reservation^,
        )
        timings.kernel_ns += Int(perf_counter_ns()) - started
        if cp[1] & ~GROUP_CAPACITY_FAULT:
            raise data_fault(
                "general grouped reduction exceeded checked-value limits"
            )
        if cp[1] & GROUP_CAPACITY_FAULT:
            raise Error(GROUP_CAPACITY_RETRY)
        if cp[0] > UInt32(capacity // 2) or cp[2] != UInt32(completed_blocks):
            raise Error("Metal general grouped kernel did not complete")
        if needs_resolver and cp[3] != UInt32((entries + 255) // 256):
            raise Error(
                "Metal general grouped extrema resolver did not complete"
            )
        return GroupedPartials(hp^, rp^, sp^, xp^, layout.state_blocks())


def general_case_mode(bundle: Composition) -> Int:
    """0 ordinary,1 general CASE,2 host-proven register-only CASE."""
    if simple_conditional_trees(bundle):
        return 2
    return Int(needs_general_values(bundle))


def dispatch_general[
    global_state: Bool, moments: Bool = False
](
    plan: GroupedComposition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    capacity: Int,
    moment_mask: UInt32 = 0,
    cached: Bool = False,
    *,
    resident: Dict[String, NativeColumnAny] = Dict[String, NativeColumnAny](),
    selection: Optional[DeviceBuffer[DType.uint32]] = None,
    drop_null_keys: Bool = False,
) raises -> GroupedPartials:
    var dtypes = List[DataType]()
    for field in plan.selected.bundle.fields:
        dtypes.append(field.dtype)
    var selected = group_value_types(dtypes)
    var case_mode = general_case_mode(plan.selected.bundle)
    comptime for mask in range(1, 8):
        if selected == mask:
            if case_mode == 2:
                return scan_general_groups[
                    True, True, global_state, mask, moments
                ](
                    plan,
                    frame,
                    scope,
                    zero_copy,
                    timings,
                    capacity,
                    moment_mask,
                    cached,
                    resident=resident,
                    selection=selection,
                    drop_null_keys=drop_null_keys,
                )
            if case_mode == 1:
                return scan_general_groups[
                    True, False, global_state, mask, moments
                ](
                    plan,
                    frame,
                    scope,
                    zero_copy,
                    timings,
                    capacity,
                    moment_mask,
                    cached,
                    resident=resident,
                    selection=selection,
                    drop_null_keys=drop_null_keys,
                )
            return scan_general_groups[
                False, False, global_state, mask, moments
            ](
                plan,
                frame,
                scope,
                zero_copy,
                timings,
                capacity,
                moment_mask,
                cached,
                resident=resident,
                selection=selection,
                drop_null_keys=drop_null_keys,
            )
    raise Error("Metal grouped value dtype mask was not dispatched")


def general_partials[
    moments: Bool = False
](
    plan: GroupedComposition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    force_global: Bool = False,
    moment_mask: UInt32 = 0,
    cached: Bool = False,
) raises -> GroupedPartials:
    var sample = sample_group_tuples(frame, plan.keys.names)
    var capacity = sample.capacity()
    try:
        if force_global or sample.global_state():
            return dispatch_general[True, moments](
                plan,
                frame,
                scope,
                zero_copy,
                timings,
                max(1024, capacity),
                moment_mask,
                cached,
            )
        return dispatch_general[False, moments](
            plan, frame, scope, zero_copy, timings, 512, moment_mask, cached
        )
    except error:
        if String(error) != GROUP_CAPACITY_RETRY:
            raise error^
        if (force_global or sample.global_state()) and max(
            1024, capacity
        ) == 131072:
            raise data_fault("grouped reduction exceeded 65536 groups")
    # Sampling describes cost, not coverage. Capacity overflow always retries
    # the complete query on GPU with the full supported table.
    try:
        return dispatch_general[True, moments](
            plan, frame, scope, zero_copy, timings, 131072, moment_mask, cached
        )
    except error:
        if String(error) != GROUP_CAPACITY_RETRY:
            raise error^
        raise data_fault("grouped reduction exceeded 65536 groups")
