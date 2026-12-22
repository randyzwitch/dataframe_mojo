"""Native ordered GPU scans, bounded retries and result-sized finishing."""
from max.gpu.host import DeviceBuffer
from std.ffi import external_call
from std.memory import ArcPointer, Pointer
from std.time import perf_counter_ns
from dataframe import DataFrame, LazyFrame
from dataframe.execution_observation import DeviceObservation
from .selection_segments import execute_selection_segments
from .selection_labels import has_fragmented_selection_inputs
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from .dictionary_numeric_metadata import pack_dictionary_maps
from .ordered_plan import OrderedPlan, plan_ordered
from .mixed_ordered_plan import MixedNumeric, plan_mixed_ordered
from .mixed_ordered_metadata import pack_mixed_numeric
from .mixed_ordered_finish import finish_mixed_ordered
from .ordered_segments import (
    _segmented_ordered_shape,
    _segmented_ordered_input,
    execute_segmented_ordered,
)
from .ordered_metadata import ordered_metadata, ordered_scratch_words
from .group_layout import GroupLayout, GROUP_CAPACITY_FAULT
from .group_properties import sample_group_tuples
from .accelerator.faults import data_fault
from .accelerator.gpu.erased_input import (
    NumericView,
    numeric_views,
    single_native_span,
)
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.shared_pages import SharedPages
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.ordered_reduce import (
    initialize_ordered,
    finish_dense_ordered,
    ordered_partials,
    merge_ordered,
    ordered_ranks,
)


def execute_ordered(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal ordered reductions require an Apple compilation target"
        )
    else:
        var matched = plan_ordered(region)
        var numeric = MixedNumeric()
        if not matched:
            var mixed = plan_mixed_ordered(region)
            if not mixed:
                raise Error(
                    "Metal unsupported [handoff]: ordered reductions were not accepted"
                )
            var combined = mixed.take()
            matched = combined.ordered.copy()
            numeric = combined.numeric.copy()
        var plan = matched.take()
        var frame = region._plan._frames[
            region._plan._nodes[0].source_slot()
        ].copy()
        return execute_planned_ordered(
            region, plan, frame, frame, zero_copy, numeric=numeric
        )


def execute_planned_ordered[
    translated_keys: Bool = False
](
    region: LazyFrame,
    plan: OrderedPlan,
    frame: DataFrame,
    output_frame: DataFrame,
    zero_copy: Bool,
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
    numeric: MixedNumeric = MixedNumeric(),
) raises -> Tuple[DataFrame, HandoffTimings]:
    return _execute_bound_ordered[translated_keys](
        plan,
        frame,
        output_frame,
        zero_copy,
        region._plan.device_memory_limit(),
        region._plan._device_observation,
        len(region._plan._nodes) == 2,
        mappings,
        numeric,
    )


def _execute_bound_ordered[
    translated_keys: Bool = False
](
    plan: OrderedPlan,
    frame: DataFrame,
    output_frame: DataFrame,
    zero_copy: Bool,
    budget: Int,
    observation: Optional[ArcPointer[DeviceObservation]],
    two_node_region: Bool,
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
    numeric: MixedNumeric = MixedNumeric(),
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal ordered reductions require an Apple compilation target"
        )
    else:
        var timings = HandoffTimings()
        if frame.height() == 0:
            var started = Int(perf_counter_ns())
            var empty_first = List[UInt32]()
            var empty_final = List[UInt32]()
            var empty_numeric = List[UInt32]()
            var empty_slots = List[UInt32]()
            var result = finish_mixed_ordered(
                numeric,
                plan,
                output_frame,
                Span(empty_first),
                Span(empty_final),
                Span(empty_numeric),
                Span(empty_slots),
            )
            timings.finish_ns = Int(perf_counter_ns()) - started
            return (result^, timings^)
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=budget,
            service=shared_service(),
            observation=observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        if (
            not translated_keys
            and not numeric.fields
            and _segmented_ordered_shape(plan, two_node_region)
            and _segmented_ordered_input(plan, frame)
        ):
            var segmented = execute_segmented_ordered(
                plan, frame, scope, zero_copy, timings
            )
            return (segmented^, timings^)
        if zero_copy and has_fragmented_selection_inputs(
            frame, plan.inputs, plan.keys
        ):
            if numeric.fields:
                return (
                    execute_selection_segments[
                        translated_keys=translated_keys, mixed_numeric=True
                    ](
                        plan,
                        frame,
                        scope,
                        zero_copy,
                        timings,
                        output_frame,
                        mappings,
                        numeric,
                    ),
                    timings^,
                )
            return (
                execute_selection_segments[translated_keys](
                    plan,
                    frame,
                    scope,
                    zero_copy,
                    timings,
                    output_frame,
                    mappings,
                ),
                timings^,
            )
        started = Int(perf_counter_ns())
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var owners = List[NativeColumnAny]()
        var inputs = List[NumericView]()
        var keys = List[NumericView]()
        for name in plan.inputs:
            var mapped = numeric_views(
                frame,
                name,
                scope,
                zero_copy and single_native_span(frame.column(name)),
                empty,
                owners,
                coalesce=True,
            )
            if len(mapped) != 1:
                raise Error("Metal ordered input did not form one native span")
            inputs.append(mapped[0].copy())
        var capacity = 512
        var global_state = not Bool(plan.keys)
        if plan.keys:
            for name in plan.keys.value().names:
                var existing = -1
                for i in range(len(plan.inputs)):
                    if plan.inputs[i] == name:
                        existing = i
                if existing >= 0:
                    keys.append(inputs[existing].copy())
                else:
                    var mapped = numeric_views(
                        frame,
                        name,
                        scope,
                        zero_copy and single_native_span(frame.column(name)),
                        empty,
                        owners,
                        coalesce=True,
                    )
                    if len(mapped) != 1:
                        raise Error(
                            "Metal ordered tuple key did not form one native"
                            " span"
                        )
                    keys.append(mapped[0].copy())
            var properties = sample_group_tuples(
                frame, plan.keys.value().names, mappings=mappings
            )
            global_state = properties.global_state()
            capacity = max(1024, properties.capacity()) if global_state else 512
        timings.upload_ns += Int(perf_counter_ns()) - started
        var blocks = min(128, max(1, (frame.height() + 255) // 256))
        var need_rank = False
        for field in plan.fields:
            need_rank = need_rank or Bool(field.operations & 12)
        for attempt in range(2):
            if attempt:
                capacity = 131072
                global_state = True
            var layout = GroupLayout(
                capacity, len(plan.fields), blocks, global_state
            )
            var words = ordered_metadata(
                plan, inputs, keys, layout, frame.height()
            )
            var numeric_start = ordered_scratch_words(layout)
            var numeric_size = pack_mixed_numeric(
                words,
                numeric,
                inputs,
                capacity if plan.keys else 1,
                numeric_start,
            )
            var scratch_words = numeric_start + numeric_size
            comptime if translated_keys:
                pack_dictionary_maps(words, mappings)
            # Small tables and global outputs stay on the fixed readback path.
            var compact = zero_copy and Bool(plan.keys) and capacity >= 8192
            if compact:
                # rows[0] stores rank completion. With a single global partial,
                # the remaining capacity - 1 words fit all capacity / 2 slots.
                words[8] = UInt64(layout.rows_offset() + 1)
            var merge_blocks = (
                (capacity // 2 if compact else capacity) * layout.fields + 255
            ) // 256
            var page = Int(
                external_call["getpagesize", Int32]()
            ) if compact else 4
            var allocated = ((scratch_words * 4 + page - 1) // page) * page
            var reservation = _NativeReservation(
                scope,
                allocated + len(words) * 8,
                owned=len(words) * 8 + (0 if compact else allocated),
                staging=allocated if compact else 0,
            )
            var metadata = ctx.enqueue_create_buffer[DType.uint64](len(words))
            var pages = SharedPages(allocated if compact else 0, page)
            var scratch: DeviceBuffer[DType.uint32]
            var first = List[UInt32]()
            var final = List[UInt32]()
            var numeric_state = List[UInt32]()
            var width = len(plan.fields) * 8
            if compact:
                scratch = ctx.wrap_host_memory[DType.uint32](
                    Pointer[UInt32, MutAnyOrigin](
                        unsafe_from_address=pages.address
                    ),
                    allocated // 4,
                )
            else:
                scratch = ctx.enqueue_create_buffer[DType.uint32](scratch_words)
                numeric_state = List[UInt32](length=numeric_size, fill=0)
                first = List[UInt32](length=capacity, fill=UInt32.max)
                final = List[UInt32](length=capacity * width, fill=0)
            var control = List[UInt32](length=4, fill=0)
            var rank_launches = List[UInt32](length=1, fill=0)
            # Pad only after descriptor packing, preserving its input checks.
            var unpadded_inputs = len(inputs)
            var unpadded_keys = len(keys)
            while len(inputs) < 9:
                inputs.append(
                    NumericView(empty.copy(), empty.copy(), 0, 0, 0, False)
                )
            while len(keys) < 4:
                keys.append(
                    NumericView(empty.copy(), empty.copy(), 0, 0, 0, False)
                )
            started = Int(perf_counter_ns())
            try:
                ctx.enqueue_copy(metadata, words.unsafe_ptr())
                ctx.enqueue_function[initialize_ordered](
                    metadata,
                    scratch,
                    grid_dim=(scratch_words + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
                ctx.enqueue_function[ordered_partials[translated_keys]](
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
                    inputs[8].values,
                    inputs[8].bits,
                    keys[0].values,
                    keys[1].values,
                    keys[2].values,
                    keys[3].values,
                    keys[0].bits,
                    keys[1].bits,
                    keys[2].bits,
                    keys[3].bits,
                    metadata,
                    scratch,
                    grid_dim=blocks,
                    block_dim=256,
                )
                scope.record_launches(1)
                # Global winners are immediately readable from partial state.
                # Partitioned winners must first be resolved across blocks.
                for phase in range(2 if need_rank and not compact else 1):
                    if need_rank and (compact or phase == 1):
                        ctx.enqueue_function[ordered_ranks[translated_keys]](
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
                            inputs[8].values,
                            inputs[8].bits,
                            keys[0].values,
                            keys[1].values,
                            keys[2].values,
                            keys[3].values,
                            keys[0].bits,
                            keys[1].bits,
                            keys[2].bits,
                            keys[3].bits,
                            metadata,
                            scratch,
                            grid_dim=blocks,
                            block_dim=256,
                        )
                        scope.record_launches(1)
                    if compact:
                        ctx.enqueue_function[finish_dense_ordered](
                            metadata,
                            scratch,
                            grid_dim=merge_blocks,
                            block_dim=256,
                        )
                    else:
                        ctx.enqueue_function[merge_ordered](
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
                            inputs[8].values,
                            inputs[8].bits,
                            keys[0].values,
                            keys[1].values,
                            keys[2].values,
                            keys[3].values,
                            keys[0].bits,
                            keys[1].bits,
                            keys[2].bits,
                            keys[3].bits,
                            metadata,
                            scratch,
                            grid_dim=merge_blocks,
                            block_dim=256,
                        )
                    scope.record_launches(1)
                if not compact:
                    ctx.enqueue_copy(
                        control.unsafe_ptr(),
                        scratch.create_sub_buffer[DType.uint32](0, 4),
                    )
                    ctx.enqueue_copy(
                        first.unsafe_ptr(),
                        scratch.create_sub_buffer[DType.uint32](
                            layout.first_offset(), capacity
                        ),
                    )
                    ctx.enqueue_copy(
                        final.unsafe_ptr(),
                        scratch.create_sub_buffer[DType.uint32](
                            layout.words(), len(final)
                        ),
                    )
                    ctx.enqueue_copy(
                        rank_launches.unsafe_ptr(),
                        scratch.create_sub_buffer[DType.uint32](
                            layout.rows_offset(), 1
                        ),
                    )
                    if numeric_size:
                        ctx.enqueue_copy(
                            numeric_state.unsafe_ptr(),
                            scratch.create_sub_buffer[DType.uint32](
                                numeric_start, numeric_size
                            ),
                        )
                    scope.record_download(
                        4 * (5 + len(first) + len(final) + numeric_size)
                    )
                scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (
                    scratch^,
                    pages^,
                    metadata^,
                    reservation^,
                    words^,
                    first^,
                    final^,
                    control^,
                    rank_launches^,
                    numeric_state^,
                    owners^,
                    keys^,
                    inputs^,
                )
                raise error^
            _ = (scratch^, metadata^, words^)
            # Without compact pages nothing is mapped and the view stays empty.
            var mapped = Span[UInt32, ImmAnyOrigin]()
            if compact:
                mapped = Span[UInt32, ImmAnyOrigin](
                    unsafe_ptr=Pointer[UInt32, ImmAnyOrigin](
                        unsafe_from_address=pages.address
                    ),
                    length=scratch_words,
                )
                for i in range(4):
                    control[i] = mapped[i]
                rank_launches[0] = mapped[layout.rows_offset()]
            timings.kernel_ns += Int(perf_counter_ns()) - started
            while len(inputs) > unpadded_inputs:
                _ = inputs.pop()
            while len(keys) > unpadded_keys:
                _ = keys.pop()
            if control[1] & GROUP_CAPACITY_FAULT:
                if capacity == 131072 or attempt:
                    raise data_fault("ordered reduction exceeded65536groups")
                _ = (pages^, reservation^)
                continue
            if (
                control[2] != UInt32(blocks)
                or control[3]
                != UInt32(
                    merge_blocks * (2 if need_rank and not compact else 1)
                )
                or rank_launches[0] != UInt32(blocks if need_rank else 0)
            ):
                raise Error("Metal ordered kernels did not complete")
            started = Int(perf_counter_ns())
            var result: DataFrame
            if compact:
                var count = Int(control[0])
                if count > capacity // 2:
                    raise Error(
                        "Metal ordered group count exceeds its capacity"
                    )
                var start = layout.table_offset()
                var values = layout.words()
                var slots = layout.rows_offset() + 1
                result = finish_mixed_ordered(
                    numeric,
                    plan,
                    output_frame,
                    mapped[start : start + count],
                    mapped[values : values + count * width],
                    mapped[numeric_start : numeric_start + numeric_size],
                    mapped[slots : slots + count],
                )
            else:
                var no_map = List[UInt32]()
                result = finish_mixed_ordered(
                    numeric,
                    plan,
                    output_frame,
                    Span(first),
                    Span(final),
                    Span(numeric_state),
                    Span(no_map),
                )
            _ = (pages^, reservation^)
            timings.finish_ns += Int(perf_counter_ns()) - started
            scope.mark_success()
            return (result^, timings^)
        raise Error("Metal ordered capacity retry was not completed")
