"""Bounded Metal execution for direct business-day projections."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import _copy_validity
from dataframe.expr import DT_IS_BUSINESS_DAY, DT_ADD_BUSINESS_DAYS
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.faults import data_fault
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.business_days import (
    is_business_day_rows,
    business_day_count_rows,
)
from .business_days_plan import BusinessDayPlan, plan_business_day
from .row_selection_layout import row_scan_frame


def _holiday_lower_bound(holidays: List[Int64], day: Int64) -> Int:
    var low = 0
    var high = len(holidays)
    while low < high:
        var middle = low + (high - low) // 2
        if holidays[middle] < day:
            low = middle + 1
        else:
            high = middle
    return low


def _is_holiday(holidays: List[Int64], day: Int64) -> Bool:
    var at = _holiday_lower_bound(holidays, day)
    return at < len(holidays) and holidays[at] == day


def _window_rows(budget: Int, count_mode: Bool) raises -> Int:
    if budget < 0:
        return 65536
    var per_row = 64 if count_mode else 32
    return max(1, min(65536, budget // per_row))


def _is_business_window(
    scope: Scope,
    ticks: Series,
    plan: BusinessDayPlan,
    start: Int,
    rows: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var owned = rows
    var staging = rows
    var reservation = _NativeReservation(
        scope, checked_add(owned, staging), owned=owned, staging=staging
    )
    var source = ticks.slice(start, rows)
    var started = Int(perf_counter_ns())
    var input = _place[DType.int64](scope, source, zero_copy)
    var ctx = scope.context()
    var output = ctx.enqueue_create_buffer[DType.uint8](rows)
    var values = List[UInt8](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[is_business_day_rows](
            input.values(),
            UInt64(input.value_offset),
            UInt32(rows),
            plan.per_day,
            plan.week_mask,
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (source^, input^, output^, values^, reservation^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    ref column = ticks._data[Column[Int64]]
    var validity = _copy_validity(column._bits[], column._offset + start, rows)
    var packed = List[UInt8](length=(rows + 7) // 8, fill=0)
    for row in range(rows):
        var day = values[row] != 0
        if day and _is_holiday(
            plan.holidays,
            column._get(start + row)
            // (plan.per_day if plan.per_day else Int64(1)),
        ):
            day = False
        if day:
            packed[row // 8] |= UInt8(1) << UInt8(row % 8)
    var result = Series(
        plan.output.copy(),
        BoolColumn(values=packed^, bits=validity^, length=rows),
    )
    _ = (source^, input^, output^, values^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def _business_count_window(
    scope: Scope,
    left: Series,
    right: Series,
    plan: BusinessDayPlan,
    start: Int,
    rows: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var bytes = checked_mul(rows, 8)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
    )
    var left_window = left.slice(start, rows)
    var right_window = right.slice(start, rows)
    var started = Int(perf_counter_ns())
    var left_native = _place[DType.int64](scope, left_window, zero_copy)
    var right_native = _place[DType.int64](scope, right_window, zero_copy)
    var ctx = scope.context()
    var output = ctx.enqueue_create_buffer[DType.int64](rows)
    var values = List[Int64](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[business_day_count_rows](
            left_native.values(),
            right_native.values(),
            UInt64(left_native.value_offset),
            UInt64(right_native.value_offset),
            UInt32(rows),
            plan.week_mask,
            UInt32(plan.op == DT_ADD_BUSINESS_DAYS),
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            left_window^,
            right_window^,
            left_native^,
            right_native^,
            output^,
            values^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](capacity=rows)
    ref a = left._data[Column[Int64]]
    ref b = right._data[Column[Int64]]
    for row in range(rows):
        var row_valid = a._valid(start + row) and b._valid(start + row)
        valid.append(row_valid)
        if row_valid and values[row] == Int64.min:
            raise data_fault("temporal value overflows Int64")
        if not row_valid or not len(plan.holidays):
            continue
        var first = a._get(start + row)
        var last = b._get(start + row)
        if first <= last:
            values[row] -= Int64(
                _holiday_lower_bound(plan.holidays, last)
                - _holiday_lower_bound(plan.holidays, first)
            )
        else:
            values[row] += Int64(
                _holiday_lower_bound(plan.holidays, first)
                - _holiday_lower_bound(plan.holidays, last)
            )
            values[row] -= Int64(_is_holiday(plan.holidays, last))
            values[row] += Int64(_is_holiday(plan.holidays, first))
    var result = Series(plan.output.copy(), Column[Int64](values^, valid))
    _ = (
        left_window^,
        right_window^,
        left_native^,
        right_native^,
        output^,
        reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_business_day(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal business-day operations require an Apple target")
    else:
        var accepted = plan_business_day(region)
        if not accepted:
            raise Error("Metal unsupported business-day projection")
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.left).with_dtype(DataType.INT64)
        var rows = frame.height()
        var times = HandoffTimings()
        var is_day = plan.op == DT_IS_BUSINESS_DAY
        var dtype = DataType.BOOL if is_day else DataType.INT64
        if plan.op == DT_ADD_BUSINESS_DAYS:
            dtype = DataType.DATE
        if not rows:
            return (
                DataFrame([Series.full_null(plan.output, dtype, 0)]),
                times^,
            )
        var count_mode = not is_day
        var window = _window_rows(
            region._plan.device_memory_limit(), count_mode
        )
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var parts = List[Series]()
        var cursor = 0
        if is_day:
            while cursor < rows:
                var count = min(window, rows - cursor)
                parts.append(
                    _is_business_window(
                        scope,
                        source,
                        plan,
                        cursor,
                        count,
                        zero_copy and region._plan.device_memory_limit() < 0,
                        times,
                    )
                )
                cursor += count
        else:
            var other = frame.column(plan.right).with_dtype(DataType.INT64)
            while cursor < rows:
                var count = min(window, rows - cursor)
                parts.append(
                    _business_count_window(
                        scope,
                        source,
                        other,
                        plan,
                        cursor,
                        count,
                        zero_copy and region._plan.device_memory_limit() < 0,
                        times,
                    )
                )
                cursor += count
        if plan.op == DT_ADD_BUSINESS_DAYS:
            for index in range(len(parts)):
                parts[index] = parts[index].with_dtype(DataType.DATE)
        scope.mark_success()
        return (DataFrame([Series._from_chunks(parts)], height=rows), times^)
