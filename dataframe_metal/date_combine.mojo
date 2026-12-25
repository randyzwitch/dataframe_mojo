"""Combine Date and Time columns into naive timestamps."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    DT_COMBINE,
    STRUCT_PACK,
    struct_pack_children,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import (
    _NativeReservation,
)
from .accelerator.gpu.date_combine import (
    combine_ticks,
)
from .row_filter_plan import _physical_predicate_buffers
from .accelerator.faults import data_fault
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DateCombinePlan(Copyable, Movable):
    var fields: List[String]
    var dtype: DataType
    var output: String


def plan_date_combine(region: LazyFrame) raises -> Optional[DateCombinePlan]:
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
    if len(tree) != 4 or tree[len(tree) - 1].op != DT_COMBINE:
        return None
    ref build = tree[len(tree) - 1]

    if build.text not in ["ms", "us", "ns"] or build.left != len(tree) - 2:
        return None
    if build.left < 0 or tree[build.left].op != STRUCT_PACK:
        return None
    var children = struct_pack_children(tree[build.left])
    if len(children) != 2 or children[0] != 0 or children[1] != 1:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() > 1048576:
        return None
    var fields = List[String]()
    for index in children:
        if index < 0 or index >= build.left or tree[index].op != COL:
            return None
        ref name = tree[index].text
        if name not in frame.columns():
            return None
        var source = frame.column(name)
        var expected = DataType.DATE if len(fields) == 0 else DataType.TIME
        if source.dtype() != expected or source.n_chunks() > 1:
            return None
        for chunk in source.chunks():
            if len(chunk) and not _physical_predicate_buffers(chunk):
                return None
        fields.append(name.copy())
    return DateCombinePlan(
        fields^, DataType.datetime(build.text), expression._name.copy()
    )


def execute_date_combine(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal combine requires an Apple target")
    else:
        var matched = plan_date_combine(region)
        if not matched:
            raise Error("Metal combine declined this region")
        var plan = matched.take()
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        var values = List[Int64](length=rows, fill=0)
        var valid = List[Bool](length=rows, fill=False)
        var dates = frame.column(plan.fields[0])
        var clocks = frame.column(plan.fields[1])
        ref days = dates._data[Column[Int64]]
        ref nanos = clocks._data[Column[Int64]]
        var ticks = Int64(86400) * plan.dtype.per_second()
        var divisor = Int64(1000000000) // plan.dtype.per_second()
        for row in range(rows):
            valid[row] = days._valid(row) and nanos._valid(row)
            if valid[row]:
                var within = nanos._get(row) % Int64(86400000000000)
                var total = Int128(days._get(row)) * Int128(ticks) + Int128(
                    within // divisor
                )
                if total < Int128(Int64.min) or total > Int128(Int64.max):
                    raise data_fault("temporal value overflows Int64")
        var times = HandoffTimings()
        if not rows:
            return (
                DataFrame(
                    [
                        Series(
                            plan.output, Column[Int64](values^, valid)
                        ).with_dtype(plan.dtype)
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
        var day = _place[DType.int64](scope, dates, zero_copy)
        var clock = _place[DType.int64](scope, clocks, zero_copy)
        var bytes = checked_mul(rows, 8)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
        )
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[combine_ticks](
                day.values(),
                clock.values(),
                UInt64(day.value_offset),
                UInt64(clock.value_offset),
                ticks,
                divisor,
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
            _ = (day^, clock^, output^, reservation^, values^, valid^)
            raise error^
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for row in range(rows):
            if not valid[row]:
                values[row] = 0
        var result = DataFrame(
            [
                Series(plan.output, Column[Int64](values^, valid)).with_dtype(
                    plan.dtype
                )
            ]
        )
        _ = (day^, clock^, output^, reservation^)
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
