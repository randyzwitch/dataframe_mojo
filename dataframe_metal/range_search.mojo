"""Direct inequality joins over ascending integer points and arbitrary probes."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.execution_settings import DEVICE_MEMORY_BUDGET_ERROR
from dataframe.planning.model import RANGE_JOIN, SCAN_FRAME
from dataframe.joins.range_join import pairing_is_cheaper
from dataframe.query_execution.range_join_sink import range_join_names
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.range_search import range_boundaries
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame, gather_supported
from .row_selection import gather_row_tickets
from .row_rolling_plan import _native_input


@fieldwise_init
struct RangeSearchPlan(Copyable, Movable):
    var left_key: String
    var right_key: String
    var right_names: List[String]
    var dtype: DataType
    var point_left: Bool
    var suffix: Bool
    var upper: Bool


def _ascending_points[D: DType](source: Series) raises -> Bool:
    var last = Scalar[D](0)
    var seen = False
    for chunk in source.chunks():
        if not len(chunk):
            continue
        ref c = chunk._data[Column[Scalar[D]]]
        for i in range(len(chunk)):
            if not c._valid(i):
                continue
            var value = c._get(i)
            if seen and value < last:
                return False
            last = value
            seen = True
    return True


def plan_range_search(region: LazyFrame) raises -> Optional[RangeSearchPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 3
        or nodes[0].kind != SCAN_FRAME
        or nodes[1].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].source_failure
    ):
        return None
    ref node = nodes[2]
    if (
        node.kind != RANGE_JOIN
        or node.left != 0
        or node.right != 1
        or node.text not in ["<", "<=", ">", ">="]
        or len(node.join_left_keys()) != 1
        or len(node.join_right_keys()) != 1
    ):
        return None
    var left = row_scan_frame(region, 0)
    var right = row_scan_frame(region, 1)
    var a = node.join_left_keys()[0].copy()
    var b = node.join_right_keys()[0].copy()
    if (
        max(left.height(), right.height()) >= Int(Int32.max)
        or a not in left.columns()
        or b not in right.columns()
        or not gather_supported(left, left.columns())
        or not gather_supported(right, right.columns())
    ):
        return None
    var lhs = left.column(a)
    var rhs = right.column(b)
    var dtype = lhs.dtype()
    if dtype != rhs.dtype() or dtype not in [DataType.INT32, DataType.INT64]:
        return None
    # Match RangeJoinSink's actual traversal. Small nested joins are
    # left-major too; larger joins probe the smaller sorted side.
    var point_left = left.height() < right.height() and not pairing_is_cheaper(
        left.height(), right.height()
    )
    comptime types: Array[DType, 2] = [DType.int32, DType.int64]
    comptime for i in range(len(types)):
        comptime D = types[i]
        if dtype == DataType.of(D):
            if not _native_input[D](lhs) or not _native_input[D](rhs):
                return None
            if not _ascending_points[D](lhs if point_left else rhs):
                return None
    var names = range_join_names(left, right, node.join_suffix())
    # probe < points and probe <= points produce suffixes. A strict suffix
    # and an inclusive prefix need upper_bound. Swapping inputs flips both.
    return RangeSearchPlan(
        a^,
        b^,
        names^,
        dtype^,
        point_left,
        (node.text in ["<", "<="]) != point_left,
        (node.text in ["<", ">="]) != point_left,
    )


def _point_order[D: DType](points: Series, count: Int) raises -> List[Int]:
    var order = List[Int](capacity=count)
    var base = 0
    for chunk in points.chunks():
        if not len(chunk):
            continue
        ref values = chunk._data[Column[Scalar[D]]]
        for row in range(len(chunk)):
            if values._valid(row):
                order.append(base + row)
        base += len(chunk)
    if len(order) != count:
        raise Error("Metal range join validity count mismatch")
    return order^


def _search[
    D: DType
](
    ctx: MetalContext,
    scope: Scope,
    probes: Series,
    points: Series,
    upper: Bool,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[UInt32]:
    var start = Int(perf_counter_ns())
    var lhs = _place[D](scope, probes, zero_copy)
    var rhs = _place[D](scope, points, zero_copy)
    var validity = lhs.validity()
    var bits = validity.take() if validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var n = len(probes)
    var bounds = ctx.enqueue_create_buffer[DType.uint32](n)
    var host = List[UInt32](length=n, fill=UInt32.max)
    times.upload_ns += Int(perf_counter_ns()) - start
    start = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[range_boundaries[D]](
            lhs.values(),
            bits,
            rhs.values(),
            UInt32(n),
            UInt32(len(points)),
            Int64(lhs.value_offset),
            UInt32(lhs.validity_bit_offset),
            Int64(rhs.value_offset),
            UInt32(lhs.has_validity()),
            UInt32(upper),
            bounds,
            grid_dim=(n + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, bounds, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (lhs^, rhs^, bits^, bounds^, host^)
        raise error^
    _ = (lhs^, rhs^, bits^, bounds^)
    times.kernel_ns += Int(perf_counter_ns()) - start
    return host^


def _gather(
    left: DataFrame,
    right: DataFrame,
    names: List[String],
    left_ids: List[UInt32],
    right_ids: List[UInt32],
) raises -> DataFrame:
    var a = gather_row_tickets(left, left_ids, False)
    var b = gather_row_tickets(right, right_ids, False)
    var columns = a._columns.copy()
    for i in range(len(names)):
        columns.append(b._columns[i].rename(names[i]))
    return DataFrame(columns^, height=len(left_ids))


def execute_range_search(
    region: LazyFrame, plan: RangeSearchPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal range search requires an Apple target")
    else:
        var left = row_scan_frame(region, 0)
        var right = row_scan_frame(region, 1)
        var a = left.column(plan.left_key)
        var b = right.column(plan.right_key)
        var probes = b.copy() if plan.point_left else a.copy()
        var points = a.copy() if plan.point_left else b.copy()
        var times = HandoffTimings()
        var count = len(points) - points.null_count()
        if count == 0 or len(probes) == 0:
            var empty = List[UInt32]()
            return (
                _gather(left, right, plan.right_names, empty, empty),
                times^,
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        times.context_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var rows = len(probes)
        var device = checked_add(checked_mul(rows, 4), 1)
        var staging = checked_mul(rows, 4)
        var order = List[Int]()
        if count != len(points):
            # Original row IDs and compacted key storage (Int64 at most).
            staging = checked_add(staging, checked_mul(count, 16))
        var scratch = _NativeReservation(
            scope, checked_add(device, staging), owned=device, staging=staging
        )
        # Only the sorted key loses nulls. Retain original payload positions.
        if count != len(points):
            if plan.dtype == DataType.INT32:
                order = _point_order[DType.int32](points, count)
            else:
                order = _point_order[DType.int64](points, count)
            var dense_points = points.take(order)
            points = dense_points^
        times.upload_ns += Int(perf_counter_ns()) - started
        var bounds: List[UInt32]
        if plan.dtype == DataType.INT32:
            bounds = _search[DType.int32](
                ctx, scope, probes, points, plan.upper, zero_copy, times
            )
        else:
            bounds = _search[DType.int64](
                ctx, scope, probes, points, plan.upper, zero_copy, times
            )
        started = Int(perf_counter_ns())
        # Count all valid runs before allocating either result-sized index.
        # Bound both UInt32 ticket lists together at 64 MiB, even if the
        # configured budget is unlimited. Auto placement retries on CPU.
        var total = 0
        for boundary in bounds:
            if boundary == UInt32.max:
                continue
            var at = Int(boundary)
            if at > count:
                raise Error("Invalid Metal inequality boundary")
            total = checked_add(total, count - at if plan.suffix else at)
            if total > (1 << 23):
                raise Error(DEVICE_MEMORY_BUDGET_ERROR)
        var bytes = checked_mul(total, 8)
        var results = _NativeReservation(scope, bytes, staging=bytes)
        var interval = List[UInt32](capacity=total)
        var point = List[UInt32](capacity=total)
        for i in range(rows):
            if bounds[i] == UInt32.max:
                continue
            var at = Int(bounds[i])
            var start = at if plan.suffix else 0
            var stop = count if plan.suffix else at
            for j in range(start, stop):
                interval.append(UInt32(i))
                point.append(UInt32(order[j] if order else j))
        var joined = _gather(
            left,
            right,
            plan.right_names,
            point if plan.point_left else interval,
            interval if plan.point_left else point,
        )
        _ = (interval^, point^, bounds^, order^, scratch^, results^)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (joined^, times^)
