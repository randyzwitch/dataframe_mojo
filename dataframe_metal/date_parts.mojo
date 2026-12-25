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
    DT_ISO_YEAR,
    DT_WEEK,
    DT_CENTURY,
    DT_MILLENNIUM,
    DT_DAYS_IN_MONTH,
    DT_IS_LEAP_YEAR,
    DT_ORDINAL_DAY,
    DT_MILLISECOND,
    DT_MICROSECOND,
    DT_NANOSECOND,
    DT_DATE,
    DT_TIME,
    DT_TOTAL,
)
from dataframe.storage.column import _copy_validity
from dataframe.storage.boolean import BoolColumn
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .row_filter_plan import _physical_predicate_buffers
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.date_parts import date_part, duration_total
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DatePartPlan(Copyable, Movable):
    var source: String
    var output: String
    var part: Int
    var unit: String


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
        DT_ISO_YEAR,
        DT_WEEK,
        DT_CENTURY,
        DT_MILLENNIUM,
        DT_DAYS_IN_MONTH,
        DT_IS_LEAP_YEAR,
        DT_ORDINAL_DAY,
    ]
    if not calendar and root.op not in [
        DT_HOUR,
        DT_MINUTE,
        DT_SECOND,
        DT_MILLISECOND,
        DT_MICROSECOND,
        DT_NANOSECOND,
        DT_DATE,
        DT_TIME,
        DT_TOTAL,
    ]:
        return None
    var frame = row_scan_frame(region, 0)
    if input.text not in frame.columns() or frame.height() > Int(Int32.max):
        return None
    var source = frame.column(input.text)
    var dtype = source.dtype()
    var unit = root.text if root.op == DT_TOTAL else String()
    if dtype.is_duration():
        if root.op != DT_TOTAL:
            return None
    elif dtype.is_date():
        if not calendar:
            return None
    elif dtype.is_time():
        if calendar or root.op in [DT_DATE, DT_TIME]:
            return None
    elif not dtype.is_datetime() or dtype.time_zone().byte_length():
        return None
    if len(source) and (
        source.n_chunks() != 1 or not _physical_predicate_buffers(source)
    ):
        return None
    return DatePartPlan(input.text.copy(), expr._name.copy(), root.op, unit)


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
        var dtype = DataType.INT64
        if plan.part == DT_DATE:
            dtype = DataType.DATE
        elif plan.part == DT_TIME:
            dtype = DataType.TIME
        elif plan.part == DT_IS_LEAP_YEAR:
            dtype = DataType.BOOL
        if not len(source):
            return (
                DataFrame([Series.full_null(plan.output, dtype, 0)]),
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
            scope,
            checked_mul(bytes, 2) + rows,
            owned=bytes + rows,
            staging=bytes,
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var input = _place[DType.int64](scope, ticks, zero_copy)
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var status = ctx.enqueue_create_buffer[DType.uint8](rows)
        var values = List[Int64](length=rows, fill=0)
        var status_host = List[UInt8](length=rows, fill=0)
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            if plan.part == DT_TOTAL:
                var unit_code = UInt32(6)
                if plan.unit == "days":
                    unit_code = 0
                elif plan.unit == "hours":
                    unit_code = 1
                elif plan.unit == "minutes":
                    unit_code = 2
                elif plan.unit == "seconds":
                    unit_code = 3
                elif plan.unit == "milliseconds":
                    unit_code = 4
                elif plan.unit == "microseconds":
                    unit_code = 5
                var validity = input.validity()
                var empty_bits = ctx.enqueue_create_buffer[DType.uint8](1)
                var bits = validity.take() if validity else empty_bits.copy()
                ctx.enqueue_function[duration_total](
                    input.values().create_sub_buffer[DType.int64](
                        input.value_offset, rows
                    ),
                    bits,
                    UInt64(input.validity_bit_offset),
                    UInt32(input.has_validity()),
                    UInt32(rows),
                    rate,
                    unit_code,
                    output,
                    status,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches()
                scope.enqueue_download(ctx, status, status_host.unsafe_ptr())
                _ = (bits^, empty_bits^)
            else:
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
            if plan.part == DT_TOTAL:
                for row in range(rows):
                    if status_host[row] == 2:
                        raise Error("duration total overflow")
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (input^, output^, status^, reservation^, values^, status_host^)
            raise error^
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        # The field transform is total for all Int64 ticks and preserves
        # the source bitmap, including the bit offset of a slice.
        ref c = ticks._data[Column[Int64]]
        var bits = _copy_validity(c._bits[], c._offset, rows)
        var field: Series
        if plan.part == DT_IS_LEAP_YEAR:
            var packed = List[UInt8](length=(rows + 7) // 8, fill=0)
            for row in range(rows):
                if values[row] != 0:
                    packed[row // 8] |= UInt8(1) << UInt8(row % 8)
            field = Series(
                plan.output, BoolColumn(values=packed^, bits=bits^, length=rows)
            )
        else:
            field = Series(
                plan.output, Column[Int64](values=values^, bits=bits^)
            ).with_dtype(dtype)
        var result = DataFrame([field^])
        _ = (input^, output^, status^, reservation^, status_host^)
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
