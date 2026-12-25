"""Direct length or element projection over list and array offsets."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import ARR_TO_LIST, COL, LIST_GET, LIST_LEN
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.storage.column import _copy_validity
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.list_positions import list_positions
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ListPositionPlan(Copyable, Movable):
    var source: String
    var output: String
    var lengths: Bool
    var index: Int64


def plan_list_position(region: LazyFrame) raises -> Optional[ListPositionPlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.kind != SELECT
        or root.left != 0
        or len(root.exprs) != 1
    ):
        return None
    ref expression = root.exprs[0]
    ref nodes = expression._nodes
    if len(nodes) not in [2, 3] or nodes[0].op != COL:
        return None
    ref op = nodes[len(nodes) - 1]
    if (
        op.op not in [LIST_GET, LIST_LEN]
        or op.left != len(nodes) - 2
        or op.right >= 0
        or op.extra >= 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref name = nodes[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    if len(nodes) == 3:
        ref view = nodes[1]
        if (
            not dtype.is_array()
            or view.op != ARR_TO_LIST
            or view.left != 0
            or view.min_count not in [0, 1]
        ):
            return None
        # The binder rejects an out-of-range strict array index. Never
        # replace its diagnostic with the nullable semantics of list.get.
        if view.min_count == 1 and (
            view.integer != op.integer
            or Int(view.integer) < -dtype.width()
            or Int(view.integer) >= dtype.width()
        ):
            return None
    elif not dtype.is_list():
        return None
    for part in source.chunks():
        if not len(part):
            continue
        if not part._data.isa[ListColumn]():
            return None
        ref lists = part._data[ListColumn]
        if lists._offsets.repeats() or lists._bits.repeats():
            return None
    return ListPositionPlan(
        name.copy(), expression._name.copy(), op.op == LIST_LEN, op.integer
    )


def _position_window(
    scope: Scope,
    lists: ListColumn,
    plan: ListPositionPlan,
    start: Int,
    rows: Int,
    mut times: HandoffTimings,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("List offsets require Metal")
    else:
        var started = Int(perf_counter_ns())
        var owned = 8 * (2 * rows + 1)
        var staging = 8 * rows
        var reservation = _NativeReservation(
            scope, owned + staging, owned=owned, staging=staging
        )
        var ctx = scope.context()
        var offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var host = List[Int64](unsafe_uninit_length=rows)
        var base = lists._offset + start
        try:
            scope.enqueue_upload(
                ctx,
                offsets,
                lists._offsets[].span().unsafe_ptr().unsafe_offset(base),
            )
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[list_positions](
                offsets,
                output,
                UInt32(rows),
                plan.index,
                UInt32(plan.lengths),
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (offsets^, output^, host^, reservation^)
            raise error^
        _ = (offsets^, output^, reservation^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var result: Series
        if plan.lengths:
            var bits = _copy_validity(lists._bits[], base, rows)
            result = Series(
                plan.output.copy(), Column[Int64](values=host^, bits=bits^)
            )
        else:
            var picks = List[Int](capacity=rows)
            var child = lists.child()
            for i in range(rows):
                var at = Int(host[i])
                if at < -1 or at >= len(child):
                    raise Error("Metal list index outside child storage")
                picks.append(at if lists._valid(start + i) else -1)
            result = child.take_or_null(picks).rename(plan.output)
        times.finish_ns += Int(perf_counter_ns()) - started
        return result^


def execute_list_position(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    var matched = plan_list_position(region)
    if not matched:
        raise Error("Metal unsupported list projection")
    var plan = matched.take()
    var source = row_scan_frame(region, 0).column(plan.source)
    var times = HandoffTimings()
    if not len(source):
        var dtype = DataType.INT64 if plan.lengths else source.dtype().inner()
        return (DataFrame([Series.full_null(plan.output, dtype, 0)]), times^)
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    # One extra Int64 boundary plus an input, output and staging word per
    # row. Cap the temporary buffers even with an unlimited device budget.
    var rows = 65536
    var budget = region._plan.device_memory_limit()
    if budget >= 0:
        _ = scope.check(32)
        rows = min(rows, (budget - 8) // 24)
    var started = Int(perf_counter_ns())
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    var parts = List[Series]()
    for part in source.chunks():
        for start in range(0, len(part), rows):
            parts.append(
                _position_window(
                    scope,
                    part._data[ListColumn],
                    plan,
                    start,
                    min(rows, len(part) - start),
                    times,
                )
            )
    var result = DataFrame([Series._from_chunks(parts)])
    scope.mark_success()
    return (result^, times^)
