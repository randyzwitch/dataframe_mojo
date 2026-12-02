"""Submit exact grouped distinct scans while retaining each native chunk owner."""
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext, DeviceBuffer
from dataframe import DataFrame, DataType
from .accelerator.faults import data_fault
from .accelerator.gpu.chunked_distinct import (
    chunked_distinct_partials,
    scan_distinct_pair,
    scan_distinct,
    DISTINCT_BLOCK_ROWS,
    use_local_distinct_sums,
)
from .accelerator.gpu.erased_input import numeric_views
from .accelerator.gpu.numeric_view import NumericView, intersect_numeric_views
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .distinct_finish import finish_distinct
from .distinct_layout import DISTINCT_CAPACITY_FAULT
from .accelerator.gpu.fragment_descriptor import pair_words
from .distinct_metadata import distinct_descriptor
from .distinct_plan import DistinctPlan
from .group_layout import GROUP_CAPACITY_FAULT
from .distinct_sizing import (
    chunked_distinct_capacities,
    retry_chunked_distinct_capacities,
)


def execute_chunked_distinct(
    frame: DataFrame,
    plan: DistinctPlan,
    scope: Scope,
    mut timings: HandoffTimings,
) raises -> DataFrame:
    comptime if not METAL_TARGET:
        raise Error("Metal exact distinct requires an Apple compilation target")
    else:
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var owners = List[NativeColumnAny]()
        var columns = List[List[NumericView]]()
        ref key = plan.keys.value().names[0]
        ref field = plan.fields[0]
        columns.append(
            numeric_views(frame, key, scope, True, empty, owners, coalesce=True)
        )
        if field.column == key:
            columns.append(columns[0].copy())
        else:
            columns.append(
                numeric_views(
                    frame,
                    field.column,
                    scope,
                    True,
                    empty,
                    owners,
                    coalesce=True,
                )
            )
        var sum_slot = 0
        if plan.sums:
            ref name = plan.sums[0].column
            if name == field.column:
                sum_slot = 1
            elif name != key:
                sum_slot = len(columns)
                columns.append(
                    numeric_views(
                        frame, name, scope, True, empty, owners, coalesce=True
                    )
                )
        var spans = intersect_numeric_views(columns, frame.height())
        var aggregate_stride = plan.aggregate_stride()
        var memory = scope.info()
        var available = max(0, memory[2] - memory[0]) if memory[2] >= 0 else -1
        var sizes = chunked_distinct_capacities(
            frame,
            key,
            field.column,
            aggregate_stride=aggregate_stride,
            available=available,
        )
        var groups = sizes[0]
        var values = sizes[1]
        var record_words = 3 + Int(field.dtype == DataType.INT64)
        timings.upload_ns += Int(perf_counter_ns()) - started

        for attempt in range(3):
            started = Int(perf_counter_ns())
            var aggregate_offset = 4 + 4 * groups + record_words * values
            var aggregates = List[UInt32](
                length=groups * aggregate_stride, fill=0
            )
            var words = aggregate_offset + len(aggregates)
            var reservation = _NativeReservation(scope, words * 4)
            var scratch = ctx.enqueue_create_buffer[DType.uint32](words)
            var control = List[UInt32](length=4, fill=0)
            var first = List[UInt32](length=groups, fill=0)
            var counts = List[UInt32](length=groups, fill=0)
            var nulls = List[UInt32](length=groups, fill=0)
            timings.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            try:
                ctx.enqueue_memset(scratch, UInt32(0))
                var base = 0
                var index = 0
                while index < len(spans):
                    ref span = spans[index]
                    ref k = span[0]
                    ref v = span[1]
                    if index + 1 < len(spans):
                        ref next_span = spans[index + 1]
                        var local = use_local_distinct_sums(sizes[2], k.rows)
                        # Preserve each span's choice of global or workgroup
                        # sums. Different strategies cannot share a launch.
                        if (
                            not aggregate_stride
                            or local
                            == use_local_distinct_sums(
                                sizes[2], next_span[0].rows
                            )
                        ):
                            if not aggregate_stride:
                                _enqueue_pair[False, False](
                                    ctx,
                                    span,
                                    next_span,
                                    sum_slot,
                                    base,
                                    groups,
                                    values,
                                    scratch,
                                    aggregate_stride,
                                )
                            elif local:
                                _enqueue_pair[True, True](
                                    ctx,
                                    span,
                                    next_span,
                                    sum_slot,
                                    base,
                                    groups,
                                    values,
                                    scratch,
                                    aggregate_stride,
                                )
                            else:
                                _enqueue_pair[True, False](
                                    ctx,
                                    span,
                                    next_span,
                                    sum_slot,
                                    base,
                                    groups,
                                    values,
                                    scratch,
                                    aggregate_stride,
                                )
                            scope.record_launches(1)
                            base += k.rows + next_span[0].rows
                            index += 2
                            continue
                    index += 1
                    if aggregate_stride:
                        ref summed = span[sum_slot]
                        if use_local_distinct_sums(sizes[2], k.rows):
                            _enqueue_mixed[True](
                                ctx,
                                k,
                                v,
                                summed,
                                base,
                                groups,
                                values,
                                scratch,
                                aggregate_stride,
                            )
                        else:
                            _enqueue_mixed[False](
                                ctx,
                                k,
                                v,
                                summed,
                                base,
                                groups,
                                values,
                                scratch,
                                aggregate_stride,
                            )
                    else:
                        ctx.enqueue_function[chunked_distinct_partials](
                            k.values,
                            k.bits,
                            v.values,
                            v.bits,
                            distinct_descriptor(k),
                            distinct_descriptor(v),
                            UInt32(base),
                            UInt32(k.rows),
                            UInt32(groups),
                            UInt32(values),
                            scratch,
                            grid_dim=(k.rows + 255) // 256,
                            block_dim=256,
                        )
                    scope.record_launches(1)
                    base += k.rows
                ctx.enqueue_copy(
                    control.unsafe_ptr(),
                    scratch.create_sub_buffer[DType.uint32](0, 4),
                )
                ctx.enqueue_copy(
                    first.unsafe_ptr(),
                    scratch.create_sub_buffer[DType.uint32](4, groups),
                )
                ctx.enqueue_copy(
                    counts.unsafe_ptr(),
                    scratch.create_sub_buffer[DType.uint32](4 + groups, groups),
                )
                ctx.enqueue_copy(
                    nulls.unsafe_ptr(),
                    scratch.create_sub_buffer[DType.uint32](
                        4 + 2 * groups, groups
                    ),
                )
                if aggregates:
                    ctx.enqueue_copy(
                        aggregates.unsafe_ptr(),
                        scratch.create_sub_buffer[DType.uint32](
                            aggregate_offset, len(aggregates)
                        ),
                    )
                scope.synchronize()
                scope.record_download((4 + 3 * groups + len(aggregates)) * 4)
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (
                    control^,
                    aggregates^,
                    first^,
                    counts^,
                    nulls^,
                    scratch^,
                    reservation^,
                    owners^,
                    spans^,
                )
                raise error^
            _ = (scratch^, reservation^)
            timings.kernel_ns += Int(perf_counter_ns()) - started
            if control[1] & (GROUP_CAPACITY_FAULT | DISTINCT_CAPACITY_FAULT):
                var expansion = retry_chunked_distinct_capacities(
                    groups,
                    values,
                    control[1],
                    frame.height(),
                    final=attempt != 0,
                )
                if attempt == 2 or (
                    expansion[0] == groups and expansion[1] == values
                ):
                    raise data_fault(
                        "exact distinct exceeded bounded group/value table capacity"
                    )
                groups = expansion[0]
                values = expansion[1]
                continue
            if control[1] or control[2] != UInt32(len(spans)):
                raise Error(
                    "Metal segmented exact distinct scan did not complete"
                )
            started = Int(perf_counter_ns())
            for i in range(len(first)):
                first[i] = ~first[i]
            var result = finish_distinct(
                plan, frame, first, counts, nulls, aggregates
            )
            timings.finish_ns += Int(perf_counter_ns()) - started
            _ = (owners^, spans^)
            return result^
        raise Error("Metal segmented exact distinct retry was not completed")


def _enqueue_mixed[
    local_sums: Bool
](
    ctx: DeviceContext,
    key: NumericView,
    value: NumericView,
    summed: NumericView,
    base: Int,
    groups: Int,
    values: Int,
    scratch: DeviceBuffer[DType.uint32],
    stride: Int,
) raises:
    ctx.enqueue_function[scan_distinct[True, local_sums]](
        key.values,
        key.bits,
        value.values,
        value.bits,
        distinct_descriptor(key),
        distinct_descriptor(value),
        UInt32(base),
        UInt32(key.rows),
        UInt32(groups),
        UInt32(values),
        scratch,
        summed.values,
        summed.bits,
        distinct_descriptor(summed),
        UInt32(stride),
        grid_dim=(key.rows + DISTINCT_BLOCK_ROWS - 1) // DISTINCT_BLOCK_ROWS,
        block_dim=DISTINCT_BLOCK_ROWS,
    )


def _enqueue_pair[
    mixed: Bool, local_sums: Bool
](
    ctx: DeviceContext,
    left: List[NumericView],
    right: List[NumericView],
    sum_slot: Int,
    base: Int,
    groups: Int,
    values: Int,
    scratch: DeviceBuffer[DType.uint32],
    stride: Int,
) raises:
    ref lk = left[0]
    ref lv = left[1]
    ref ls = left[sum_slot]
    ref rk = right[0]
    ref rv = right[1]
    ref rs = right[sum_slot]
    var blocks = (lk.rows + DISTINCT_BLOCK_ROWS - 1) // DISTINCT_BLOCK_ROWS
    blocks += (rk.rows + DISTINCT_BLOCK_ROWS - 1) // DISTINCT_BLOCK_ROWS
    ctx.enqueue_function[scan_distinct_pair[mixed, local_sums]](
        lk.values,
        lk.bits,
        lv.values,
        lv.bits,
        ls.values,
        ls.bits,
        rk.values,
        rk.bits,
        rv.values,
        rv.bits,
        rs.values,
        rs.bits,
        distinct_descriptor(lk),
        distinct_descriptor(lv),
        distinct_descriptor(ls),
        distinct_descriptor(rk),
        distinct_descriptor(rv),
        distinct_descriptor(rs),
        UInt32(base),
        pair_words(UInt32(lk.rows), UInt32(rk.rows)),
        UInt32(groups),
        UInt32(values),
        scratch,
        UInt32(stride),
        grid_dim=blocks,
        block_dim=DISTINCT_BLOCK_ROWS,
    )
