"""Direct Metal construction of DATE values from three Int32 columns."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    CAST,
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
from .accelerator.gpu.date_build import date_days_int32
from .row_filter_plan import _physical_predicate_buffers
from .accelerator.faults import data_fault
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DateBuildPlan(Copyable, Movable):
    var fields: List[String]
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
    if len(tree) != 8 or tree[len(tree) - 1].op != DT_BUILD:
        return None
    ref build = tree[len(tree) - 1]
    if (
        build.text != "date"
        or build.left != 6
        or tree[build.left].op != STRUCT_PACK
    ):
        return None
    var children = struct_pack_children(tree[build.left])
    if len(children) != 3:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    var fields = List[String](capacity=3)
    for child_index in children:
        if child_index < 0 or child_index >= len(tree):
            return None
        ref cast = tree[child_index]
        if cast.op != CAST or cast.left < 0 or cast.left >= len(tree):
            return None
        ref column = tree[cast.left]
        if column.op != COL or column.text not in frame.columns():
            return None
        var source = frame.column(column.text)
        if source.dtype() != DataType.INT32:
            return None
        if source.n_chunks() > 1:
            return None
        for chunk in source.chunks():
            if len(chunk) and not _physical_predicate_buffers(chunk):
                return None
        fields.append(column.text.copy())
    return DateBuildPlan(fields^, expression._name.copy())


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
