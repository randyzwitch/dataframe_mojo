"""One-column direct date component projection on Metal."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from std.time import perf_counter_ns
from dataframe.expr import (
    COL,
    DT_DAY,
    DT_MONTH,
    DT_YEAR,
    DT_QUARTER,
    DT_WEEKDAY,
    DT_HOUR,
    DT_MINUTE,
    DT_SECOND,
)
from dataframe.storage.column import _copy_validity
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .row_filter_plan import _physical_predicate_buffers
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.date_parts import date_part
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DatePartPlan(Copyable, Movable):
    var source: String
    var output: String
    var part: Int


def plan_date_part(region: LazyFrame) raises -> Optional[DatePartPlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref select = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or select.kind != SELECT
        or select.left != 0
        or len(select.exprs) != 1
    ):
        return None
    ref expr = select.exprs[0]
    if len(expr._nodes) != 2:
        return None
    ref root = expr._nodes[1]
    ref input = expr._nodes[0]
    if root.left != 0 or root.right >= 0 or input.op != COL:
        return None
    var calendar = root.op in [
        DT_YEAR,
        DT_MONTH,
        DT_DAY,
        DT_QUARTER,
        DT_WEEKDAY,
    ]
    if not calendar and root.op not in [DT_HOUR, DT_MINUTE, DT_SECOND]:
        return None
    var frame = row_scan_frame(region, 0)
    if input.text not in frame.columns() or frame.height() > Int(Int32.max):
        return None
    var source = frame.column(input.text)
    var dtype = source.dtype()
    if dtype.is_date():
        if not calendar:
            return None
    elif not dtype.is_datetime() or dtype.time_zone().byte_length():
        return None
    if len(source) and (
        source.n_chunks() != 1 or not _physical_predicate_buffers(source)
    ):
        return None
    return DatePartPlan(input.text.copy(), expr._name.copy(), root.op)


def execute_date_part(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal date part requires an Apple compilation target")
    else:
        var matched = plan_date_part(region)
        if not matched:
            raise Error("Metal date part did not accept this region")
        var plan = matched.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        if not len(source):
            return (
                DataFrame([Series.full_null(plan.output, DataType.INT64, 0)]),
                HandoffTimings(),
            )
        var rate = (
            Int64(0) if source.dtype()
            .is_date() else source.dtype()
            .per_second()
        )
        var ticks = source.with_dtype(DataType.INT64)
        var rows = len(ticks)
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var bytes = checked_mul(rows, 8)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var input = _place[DType.int64](scope, ticks, zero_copy)
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var values = List[Int64](length=rows, fill=0)
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[date_part](
                input.values().create_sub_buffer[DType.int64](
                    input.value_offset, rows
                ),
                UInt32(rows),
                Int32(plan.part),
                rate,
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, values.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (input^, output^, reservation^, values^)
            raise error^
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        # The field transform is total for all Int64 ticks and preserves
        # the source bitmap, including the bit offset of a slice.
        ref c = ticks._data[Column[Int64]]
        var bits = _copy_validity(c._bits[], c._offset, rows)
        var result = DataFrame(
            [Series(plan.output, Column[Int64](values=values^, bits=bits^))]
        )
        _ = (input^, output^, reservation^)
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
