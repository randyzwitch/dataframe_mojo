"""Count independent value spans against shared, predicate-qualified tuple slots."""
from std.time import perf_counter_ns
from std.memory import ArcPointer
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from max.gpu.host import DeviceContext, DeviceBuffer
from dataframe import DataFrame, DataType
from .accelerator.faults import data_fault
from .accelerator.gpu.chunked_distinct import scan_distinct
from .accelerator.gpu.erased_input import single_native_span, numeric_views
from .accelerator.gpu.numeric_view import NumericView, intersect_numeric_views
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .distinct_layout import MAX_DISTINCT_CAPACITY, DISTINCT_CAPACITY_FAULT
from .distinct_finish import finish_distinct
from .distinct_metadata import distinct_descriptor
from .distinct_plan import DistinctPlan
from .group_layout import GENERAL_TABLE_LIMIT
from .group_properties import sample_group_tuples
from .selection_labels import label_segments


def segmented_classes[
    translated_keys: Bool = False
](plan: DistinctPlan, frame: DataFrame) raises -> Bool:
    var has_float64 = False
    for field in plan.fields:
        has_float64 = has_float64 or field.dtype == DataType.FLOAT64
    if (not translated_keys and not has_float64) or not frame.height():
        return False
    var names = plan.inputs.copy()
    if plan.keys:
        names.extend(plan.keys.value().names.copy())
    for name in names:
        var source = frame.column(name)
        if source.is_chunked() and not single_native_span(source):
            return True
    return False


def _scan_classes[
    mixed: Bool
](
    ctx: DeviceContext,
    key: DeviceBuffer[DType.uint8],
    v: NumericView,
    s: NumericView,
    keyed: Bool,
    base: Int,
    groups: Int,
    capacity: Int,
    state: DeviceBuffer[DType.uint32],
    stride: Int,
) raises:
    ctx.enqueue_function[scan_distinct[mixed]](
        key,
        v.bits,
        v.values,
        v.bits,
        UInt64(1) << 62 if keyed else UInt64(1) << 63,
        distinct_descriptor(v),
        UInt32(base),
        UInt32(v.rows),
        UInt32(groups),
        UInt32(capacity),
        state,
        s.values,
        s.bits,
        distinct_descriptor(s),
        UInt32(stride),
        grid_dim=(v.rows + 255) // 256,
        block_dim=256,
    )


def execute_distinct_segments[
    translated_keys: Bool = False
](
    plan: DistinctPlan,
    frame: DataFrame,
    scope: Scope,
    mut timings: HandoffTimings,
    output_frame: DataFrame,
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
) raises -> DataFrame:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var labelled = Bool(plan.keys) or Bool(plan.predicate.clauses)
    var owners = List[NativeColumnAny]()
    var names = plan.inputs.copy()
    var groups = 1
    if plan.keys:
        ref keys = plan.keys.value()
        for name in keys.names:
            if name not in names:
                names.append(name.copy())
        groups = sample_group_tuples(
            frame, keys.names, mappings=mappings
        ).capacity()
    var columns = List[List[NumericView]]()
    for name in names:
        columns.append(
            numeric_views(
                frame, name, scope, True, empty, owners, coalesce=True
            )
        )
    var segments = intersect_numeric_views(columns, frame.height(), mappings)
    var field_count = len(plan.fields)
    var aggregate_width = plan.aggregate_stride()
    timings.upload_ns += Int(perf_counter_ns()) - started
    for attempt in range(2):
        started = Int(perf_counter_ns())
        var capacity = 16384 if not attempt else MAX_DISTINCT_CAPACITY
        if attempt and plan.keys:
            groups = GENERAL_TABLE_LIMIT
        var label_count = frame.height() if labelled else 1
        var label_hold = _NativeReservation(scope, 4 * label_count)
        var labels = ctx.enqueue_create_buffer[DType.uint32](label_count)
        var no_numeric = List[UInt32]()
        if labelled and not label_segments[translated_keys](
            ctx,
            scope,
            plan.predicate,
            plan.keys,
            names,
            segments,
            groups,
            labels,
            empty,
            no_numeric,
            mappings,
        ):
            timings.kernel_ns += Int(perf_counter_ns()) - started
            if attempt:
                raise data_fault(
                    "exact distinct exceeded bounded group/value table capacity"
                )
            continue
        var counts = List[UInt32](length=groups * field_count, fill=0)
        var nulls = List[UInt32](length=groups * field_count, fill=0)
        var first = List[UInt32](length=groups, fill=UInt32.max)
        var aggregates = List[UInt32](length=groups * aggregate_width, fill=0)
        var retry = False
        for pass_index in range(max(field_count, len(plan.sums))):
            var field = min(pass_index, field_count - 1)
            var slot = names.index(plan.fields[field].column)
            var row_count = Int(pass_index == 0 and plan.needs_rows)
            var sum_slot = slot
            var has_sum = pass_index < len(plan.sums)
            if has_sum:
                sum_slot = names.index(plan.sums[pass_index].column)
            var stride = row_count + 4 * Int(has_sum)
            var dtype = plan.fields[field].dtype
            var wide = dtype == DataType.FLOAT64 or dtype == DataType.INT64
            var start = 4 + groups * 4 + (3 + Int(wide)) * capacity
            var words = start + stride * groups
            var reserved = _NativeReservation(scope, 4 * words)
            var scratch = ctx.enqueue_create_buffer[DType.uint32](words)
            var header = List[UInt32](length=4 + groups * 3, fill=0)
            var summed = List[UInt32](length=stride * groups, fill=0)
            try:
                ctx.enqueue_memset(scratch, UInt32(0))
                var base = 0
                for seg in segments:
                    ref v = seg[slot]
                    ref s = seg[sum_slot]
                    var key = labels.create_sub_buffer[DType.uint8](
                        4 * base, 4 * v.rows
                    ) if labelled else empty.copy()
                    if stride:
                        _scan_classes[True](
                            ctx,
                            key,
                            v,
                            s,
                            labelled,
                            base,
                            groups,
                            capacity,
                            scratch,
                            stride,
                        )
                    else:
                        _scan_classes[False](
                            ctx,
                            key,
                            v,
                            s,
                            labelled,
                            base,
                            groups,
                            capacity,
                            scratch,
                            stride,
                        )
                    scope.record_launches(1)
                    base += v.rows
                ctx.enqueue_copy(
                    header.unsafe_ptr(),
                    scratch.create_sub_buffer[DType.uint32](0, len(header)),
                )
                if summed:
                    ctx.enqueue_copy(
                        summed.unsafe_ptr(),
                        scratch.create_sub_buffer[DType.uint32](
                            start, len(summed)
                        ),
                    )
                scope.synchronize()
                scope.record_download(4 * (len(header) + len(summed)))
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (
                    header^,
                    summed^,
                    scratch^,
                    reserved^,
                    labels^,
                    label_hold^,
                    owners^,
                    segments^,
                )
                raise error^
            _ = (scratch^, reserved^)
            if header[2] != UInt32(len(segments)):
                raise Error("Metal segmented distinct count did not complete")
            if header[1] & DISTINCT_CAPACITY_FAULT:
                retry = True
                break
            for group in range(groups):
                if pass_index == 0:
                    first[group] = ~header[4 + group]
                if pass_index < field_count:
                    counts[group * field_count + field] = header[
                        4 + groups + group
                    ]
                    nulls[group * field_count + field] = header[
                        4 + 2 * groups + group
                    ]
                if row_count:
                    aggregates[group * aggregate_width] = summed[group * stride]
                if has_sum:
                    for limb in range(4):
                        aggregates[
                            group * aggregate_width
                            + Int(plan.needs_rows)
                            + 4 * pass_index
                            + limb
                        ] = summed[group * stride + row_count + limb]
        timings.kernel_ns += Int(perf_counter_ns()) - started
        if retry:
            if attempt:
                raise data_fault(
                    "exact distinct exceeded bounded group/value table capacity"
                )
            continue
        _ = (labels^, label_hold^, owners^, segments^)
        started = Int(perf_counter_ns())
        var out = finish_distinct(
            plan, output_frame, first, counts, nulls, aggregates
        )
        timings.finish_ns += Int(perf_counter_ns()) - started
        return out^
    raise Error("Metal segmented distinct retry was not completed")
