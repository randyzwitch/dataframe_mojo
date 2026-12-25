"""Direct Metal construction of DATE values from three Int32 columns."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    CAST,
    LIT_INT,
    COL,
    DT_BUILD,
    STRUCT_PACK,
    struct_pack_children,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.time.calendar import days_in_month
from .accelerator.gpu.query_scope import (
    Scope,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.date_build import date_days_int32, time_ns_int32
from .row_filter_plan import _physical_predicate_buffers
from .accelerator.faults import data_fault
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DateBuildPlan(Copyable, Movable):
    var fields: List[String]
    var literals: List[Int64]
    var is_time: Bool
    var output: String


def plan_date_build(region: LazyFrame) raises -> Optional[DateBuildPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return None
    ref expression = nodes[1].exprs[0]
    ref tree = expression._nodes
    if not tree or tree[len(tree) - 1].op != DT_BUILD:
        return None
    ref build = tree[len(tree) - 1]
    var is_time = build.text == "time"
    if build.text != "date" and not is_time:
        return None
    var count = 4 if is_time else 3
    if build.left != len(tree) - 2 or tree[build.left].op != STRUCT_PACK:
        return None
    var children = struct_pack_children(tree[build.left])
    if len(children) != count:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    var fields = List[String](capacity=count)
    var literals = List[Int64](capacity=count)
    var has_column = False
    for child_index in children:
        if child_index < 0 or child_index >= len(tree):
            return None
        ref cast = tree[child_index]
        if cast.op != CAST or cast.left < 0 or cast.left >= len(tree):
            return None
        ref child = tree[cast.left]
        if child.op == COL:
            # Literal slots use an empty field name.
            if (
                is_time and not child.text.byte_length()
            ) or child.text not in frame.columns():
                return None
            var source = frame.column(child.text)
            if source.dtype() != DataType.INT32 or source.n_chunks() > 1:
                return None
            for chunk in source.chunks():
                if len(chunk) and not _physical_predicate_buffers(chunk):
                    return None
            fields.append(child.text.copy())
            literals.append(0)
            has_column = True
        elif is_time and child.op == LIT_INT:
            if child.integer < Int64(Int32.min) or child.integer > Int64(
                Int32.max
            ):
                return None
            fields.append(String())
            literals.append(child.integer)
        else:
            return None
    if not has_column:
        return None
    return DateBuildPlan(fields^, literals^, is_time, expression._name.copy())


def _execute_time_build(
    region: LazyFrame, plan: DateBuildPlan, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var frame = row_scan_frame(region, 0)
    var rows = frame.height()
    var base_index = -1
    for i in range(4):
        if plan.fields[i].byte_length() > 0:
            base_index = i
            break
    if base_index < 0:
        raise Error("Metal time construction needs an Int32 column")
    var base_series = frame.column(plan.fields[base_index])
    var hour_series = base_series.copy() if plan.fields[
        0
    ].byte_length() == 0 else frame.column(plan.fields[0])
    var minute_series = base_series.copy() if plan.fields[
        1
    ].byte_length() == 0 else frame.column(plan.fields[1])
    var second_series = base_series.copy() if plan.fields[
        2
    ].byte_length() == 0 else frame.column(plan.fields[2])
    var microsecond_series = base_series.copy() if plan.fields[
        3
    ].byte_length() == 0 else frame.column(plan.fields[3])
    ref hour_values = hour_series._data[Column[Int32]]
    ref minute_values = minute_series._data[Column[Int32]]
    ref second_values = second_series._data[Column[Int32]]
    ref microsecond_values = microsecond_series._data[Column[Int32]]
    var values = List[Int64](length=rows, fill=0)
    var valid = List[Bool](length=rows, fill=False)
    for row in range(rows):
        valid[row] = (
            (plan.fields[0].byte_length() == 0 or hour_values._valid(row))
            and (plan.fields[1].byte_length() == 0 or minute_values._valid(row))
            and (plan.fields[2].byte_length() == 0 or second_values._valid(row))
            and (
                plan.fields[3].byte_length() == 0
                or microsecond_values._valid(row)
            )
        )
        if not valid[row]:
            continue
        var hour = plan.literals[0] if plan.fields[
            0
        ].byte_length() == 0 else Int64(hour_values._get(row))
        var minute = plan.literals[1] if plan.fields[
            1
        ].byte_length() == 0 else Int64(minute_values._get(row))
        var second = plan.literals[2] if plan.fields[
            2
        ].byte_length() == 0 else Int64(second_values._get(row))
        var microsecond = plan.literals[3] if plan.fields[
            3
        ].byte_length() == 0 else Int64(microsecond_values._get(row))
        if microsecond < 0 or microsecond > 999999:
            raise data_fault("microsecond out of range")
        if (
            hour < 0
            or hour > 23
            or minute < 0
            or minute > 59
            or second < 0
            or second > 59
        ):
            raise data_fault("time of day out of range")
    var times = HandoffTimings()
    if not rows:
        return (
            DataFrame(
                [
                    Series(
                        plan.output, Column[Int64](values^, valid)
                    ).with_dtype(DataType.TIME)
                ]
            ),
            times^,
        )
    var started = Int(perf_counter_ns())
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var ctx = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var base = _place[DType.int32](scope, base_series, zero_copy)
    var hour = base.copy() if plan.fields[
        0
    ].byte_length() == 0 or base_index == 0 else _place[DType.int32](
        scope, hour_series, zero_copy
    )
    var minute = base.copy() if plan.fields[
        1
    ].byte_length() == 0 or base_index == 1 else _place[DType.int32](
        scope, minute_series, zero_copy
    )
    var second = base.copy() if plan.fields[
        2
    ].byte_length() == 0 or base_index == 2 else _place[DType.int32](
        scope, second_series, zero_copy
    )
    var microsecond = base.copy() if plan.fields[
        3
    ].byte_length() == 0 or base_index == 3 else _place[DType.int32](
        scope, microsecond_series, zero_copy
    )
    var bytes = checked_mul(rows, 8)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
    )
    var output = ctx.enqueue_create_buffer[DType.int64](rows)
    times.upload_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[time_ns_int32](
            hour.values(),
            minute.values(),
            second.values(),
            microsecond.values(),
            UInt64(hour.value_offset),
            UInt64(minute.value_offset),
            UInt64(second.value_offset),
            UInt64(microsecond.value_offset),
            UInt32(plan.fields[0].byte_length() > 0),
            UInt32(plan.fields[1].byte_length() > 0),
            UInt32(plan.fields[2].byte_length() > 0),
            UInt32(plan.fields[3].byte_length() > 0),
            plan.literals[0],
            plan.literals[1],
            plan.literals[2],
            plan.literals[3],
            UInt32(rows),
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
        _ = (
            base^,
            hour^,
            minute^,
            second^,
            microsecond^,
            output^,
            reservation^,
            values^,
            valid^,
        )
        raise error^
    times.kernel_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    for row in range(rows):
        if not valid[row]:
            values[row] = 0
    var result = DataFrame(
        [
            Series(plan.output, Column[Int64](values^, valid)).with_dtype(
                DataType.TIME
            )
        ]
    )
    _ = (base^, hour^, minute^, second^, microsecond^, output^, reservation^)
    times.finish_ns = Int(perf_counter_ns()) - started
    scope.mark_success()
    return (result^, times^)


def execute_date_build(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal date construction requires an Apple compilation target"
        )
    else:
        var matched = plan_date_build(region)
        if not matched:
            raise Error("Metal date construction did not accept this region")
        var plan = matched.take()
        if plan.is_time:
            return _execute_time_build(region, plan, zero_copy)
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        var values = List[Int64](length=rows, fill=0)
        var valid = List[Bool](length=rows, fill=False)
        var year_series = frame.column(plan.fields[0])
        var month_series = frame.column(plan.fields[1])
        var day_series = frame.column(plan.fields[2])
        ref years = year_series._data[Column[Int32]]
        ref months = month_series._data[Column[Int32]]
        ref days = day_series._data[Column[Int32]]
        for row in range(rows):
            valid[row] = (
                years._valid(row) and months._valid(row) and days._valid(row)
            )
            if not valid[row]:
                continue
            var month = Int64(months._get(row))
            if month < 1 or month > 12:
                raise data_fault("month out of range")
            var day = Int64(days._get(row))
            if day < 1 or day > days_in_month(Int64(years._get(row)), month):
                raise data_fault("day out of range")
        var times = HandoffTimings()
        if not rows:
            return (
                DataFrame(
                    [
                        Series(
                            plan.output, Column[Int64](values^, valid)
                        ).with_dtype(DataType.DATE)
                    ]
                ),
                times^,
            )
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var year = _place[DType.int32](
            scope, frame.column(plan.fields[0]), zero_copy
        )
        var month = _place[DType.int32](
            scope, frame.column(plan.fields[1]), zero_copy
        )
        var day = _place[DType.int32](
            scope, frame.column(plan.fields[2]), zero_copy
        )
        var bytes = checked_mul(rows, 8)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
        )
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[date_days_int32](
                year.values(),
                month.values(),
                day.values(),
                UInt64(year.value_offset),
                UInt64(month.value_offset),
                UInt64(day.value_offset),
                UInt32(rows),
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
            _ = (year^, month^, day^, output^, reservation^, values^, valid^)
            raise error^
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for row in range(rows):
            if not valid[row]:
                values[row] = 0
        var result = DataFrame(
            [
                Series(plan.output, Column[Int64](values^, valid)).with_dtype(
                    DataType.DATE
                )
            ]
        )
        _ = (year^, month^, day^, output^, reservation^)
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
