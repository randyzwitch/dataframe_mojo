"""Native segmented row selection across ordered fields, including binary64."""
from std.time import perf_counter_ns
from std.memory import ArcPointer
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from dataframe import DataFrame, DataType
from dataframe.expr import ARG_MIN, ARG_MAX
from .accelerator.faults import data_fault
from .accelerator.gpu.erased_input import numeric_views, single_native_span
from .accelerator.gpu.numeric_view import NumericView, intersect_numeric_views
from .accelerator.gpu.selection_segments import selection_segment
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .distinct_metadata import distinct_descriptor
from .group_layout import GENERAL_TABLE_LIMIT, GROUP_CAPACITY_FAULT
from .selection_labels import label_segments
from .group_properties import sample_group_tuples
from .mixed_ordered_plan import MixedNumeric
from .mixed_ordered_finish import finish_mixed_ordered
from .ordered_plan import OrderedPlan
from .ordered_segments import _finish_tickets


def segmented_selection[
    translated_keys: Bool = False, mixed_numeric: Bool = False
](plan: OrderedPlan, frame: DataFrame) raises -> Bool:
    if frame.height() == 0:
        return False
    var has_float64 = False
    for field in plan.fields:
        has_float64 = has_float64 or field.dtype == DataType.FLOAT64
    if not translated_keys and not mixed_numeric and not has_float64:
        return False
    var names = plan.inputs.copy()
    if plan.keys:
        names.extend(plan.keys.value().names.copy())
    for name in names:
        var source = frame.column(name)
        if source.is_chunked() and not single_native_span(source):
            return True
    return False


def execute_selection_segments[
    translated_keys: Bool = False, mixed_numeric: Bool = False
](
    plan: OrderedPlan,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
    output_frame: DataFrame,
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
    numeric: MixedNumeric = MixedNumeric(),
) raises -> DataFrame:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var owners = List[NativeColumnAny]()
    var columns = List[List[NumericView]]()
    var names = plan.inputs.copy()
    var key = 0
    var capacity = 1
    var labelled = mixed_numeric or Bool(plan.predicate.clauses)
    if plan.keys:
        ref keys = plan.keys.value()
        labelled = (
            translated_keys
            or labelled
            or len(keys.names) != 1
            or keys.dtypes[0] != DataType.INT32
        )
        for name in keys.names:
            if name not in names:
                names.append(name.copy())
        key = names.index(keys.names[0])
        capacity = sample_group_tuples(
            frame, plan.keys.value().names, mappings=mappings
        ).capacity()
    for name in names:
        columns.append(
            numeric_views(
                frame, name, scope, zero_copy, empty, owners, coalesce=True
            )
        )
    var segments = intersect_numeric_views(columns, frame.height(), mappings)
    var fields = len(plan.fields)
    var slots = List[Int]()
    for field in plan.fields:
        slots.append(names.index(field.column))
    var ranks = List[Bool](length=fields, fill=False)
    for output in plan.outputs:
        if output.op == ARG_MIN or output.op == ARG_MAX:
            ranks[output.field] = True
    timings.upload_ns += Int(perf_counter_ns()) - started
    for attempt in range(2):
        if attempt:
            capacity = GENERAL_TABLE_LIMIT
        started = Int(perf_counter_ns())
        var output_words = capacity * fields * 8
        var state_words = output_words + capacity * fields * 2
        var reservation = _NativeReservation(
            scope,
            4
            * (
                capacity * 2
                + state_words
                + 6
                + (frame.height() if labelled else 0)
            ),
        )
        var table = ctx.enqueue_create_buffer[DType.uint32](capacity)
        var labels = table.copy()
        var numeric_result = List[UInt32]()
        if labelled:
            labels = ctx.enqueue_create_buffer[DType.uint32](frame.height())
            if not label_segments[
                translated_keys=translated_keys, mixed_numeric=mixed_numeric
            ](
                ctx,
                scope,
                plan.predicate,
                plan.keys,
                names,
                segments,
                capacity,
                labels,
                empty,
                numeric_result,
                mappings,
                numeric,
            ):
                timings.kernel_ns += Int(perf_counter_ns()) - started
                if capacity == GENERAL_TABLE_LIMIT:
                    raise data_fault("ordered reduction exceeded65536groups")
                continue
        var first_gpu = ctx.enqueue_create_buffer[DType.uint32](capacity)
        var states = ctx.enqueue_create_buffer[DType.uint32](state_words)
        var control_gpu = ctx.enqueue_create_buffer[DType.uint32](6)
        var first = List[UInt32](length=capacity, fill=0)
        var state = List[UInt32](length=output_words, fill=0)
        var control = List[UInt32](length=6, fill=0)
        var expected = List[UInt32](length=4, fill=0)
        try:
            ctx.enqueue_memset(table, UInt32(0))
            ctx.enqueue_memset(first_gpu, UInt32(0))
            ctx.enqueue_memset(states, UInt32(0))
            ctx.enqueue_memset(control_gpu, UInt32(0))
            comptime for phase in range(4):
                for field in range(fields):
                    ref definition = plan.fields[field]
                    if (
                        phase == 0
                        or (phase < 3 and Bool(definition.operations & 12))
                        or (phase == 3 and ranks[field])
                    ):
                        var base = 0
                        for seg in segments:
                            ref k = seg[key]
                            ref v = seg[slots[field]]
                            var group_input = labels.create_sub_buffer[
                                DType.uint8
                            ](
                                base * 4, 4 * v.rows
                            ) if labelled else k.values.copy()
                            var key_mode = UInt32(3) if labelled else UInt32(
                                1 + Int(k.nullable)
                            ) if plan.keys else UInt32(0)
                            ctx.enqueue_function[selection_segment[phase]](
                                group_input,
                                k.bits,
                                v.values,
                                v.bits,
                                UInt32(k.bit_offset),
                                distinct_descriptor(v),
                                UInt32(base),
                                UInt32(v.rows),
                                key_mode,
                                UInt32(capacity),
                                UInt32(fields),
                                UInt32(field),
                                definition.operations
                                | UInt32(definition.drop_nulls) << 4,
                                table,
                                first_gpu,
                                states,
                                control_gpu,
                                grid_dim=(v.rows + 255) // 256,
                                block_dim=256,
                            )
                            expected[phase] += 1
                            scope.record_launches(1)
                            base += v.rows
            ctx.enqueue_copy(first.unsafe_ptr(), first_gpu)
            ctx.enqueue_copy(
                state.unsafe_ptr(),
                states.create_sub_buffer[DType.uint32](0, output_words),
            )
            ctx.enqueue_copy(control.unsafe_ptr(), control_gpu)
            scope.synchronize()
            scope.record_download(4 * (capacity + output_words + 6))
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (first^, state^, control^, owners^, segments^, reservation^)
            raise error^
        _ = reservation^
        timings.kernel_ns += Int(perf_counter_ns()) - started
        if control[1] & GROUP_CAPACITY_FAULT:
            if capacity == GENERAL_TABLE_LIMIT:
                raise data_fault("ordered reduction exceeded65536groups")
            continue
        for phase in range(4):
            if control[2 + phase] != expected[phase]:
                raise Error("Metal segmented selection did not complete")
        _ = (owners^, segments^)
        started = Int(perf_counter_ns())
        _finish_tickets(first, state, fields)
        var no_map = List[UInt32]()
        var result = finish_mixed_ordered(
            numeric,
            plan,
            output_frame,
            Span(first),
            Span(state),
            Span(numeric_result),
            Span(no_map),
        )
        timings.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return result^
    raise Error("Metal segmented selection retry was not completed")
