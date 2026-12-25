"""Direct LazyFrame.with_row_index on Metal."""
from std.time import perf_counter_ns
from dataframe import DataFrame, LazyFrame, Series, Column
from dataframe.lazy import SCAN_FRAME, ROW_INDEX
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.row_index import row_index
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct RowIndexPlan(Copyable, Movable):
    var name: String
    var offset: Int64
    var rows: Int


def plan_row_index(region: LazyFrame) raises -> Optional[RowIndexPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != ROW_INDEX
        or nodes[1].left != 0
        or nodes[1].right >= 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref node = nodes[1]
    var name = node.row_index_name()
    if name in frame.columns():
        return None
    var rows = frame.height()
    var offset = Int64(node.row_index_offset())
    if rows > 0 and offset > Int64.max - Int64(rows - 1):
        return None
    return RowIndexPlan(name.copy(), offset, rows)


def execute_row_index(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal row index requires an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_row_index(region)
        if not offered:
            raise Error("Metal row index did not accept this region")
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var indexes = List[Int64](unsafe_uninit_length=plan.rows)
        var times = HandoffTimings()
        if plan.rows > 0:
            var started = Int(perf_counter_ns())
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var ctx = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            var info = scope.info()
            var window = 65536
            if info[2] >= 0:
                window = min(window, max(1, info[2] // 16))
            for start in range(0, plan.rows, window):
                var rows = min(window, plan.rows - start)
                var bytes = checked_mul(rows, 8)
                var reservation = _NativeReservation(
                    scope,
                    checked_mul(bytes, 2),
                    owned=bytes,
                    staging=bytes,
                )
                started = Int(perf_counter_ns())
                var output = ctx.enqueue_create_buffer[DType.int64](rows)
                times.upload_ns += Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                try:
                    ctx.enqueue_function[row_index](
                        output,
                        UInt32(rows),
                        plan.offset + Int64(start),
                        grid_dim=(rows + 255) // 256,
                        block_dim=256,
                    )
                    scope.record_launches(1)
                    scope.enqueue_download(
                        ctx, output, indexes.unsafe_ptr().unsafe_offset(start)
                    )
                    scope.synchronize()
                except error:
                    try:
                        scope.synchronize()
                    except:
                        pass
                    _ = (output^, indexes^, reservation^)
                    raise error^
                times.kernel_ns += Int(perf_counter_ns()) - started
                _ = (output^, reservation^)
            scope.mark_success()
        var assembled = Int(perf_counter_ns())
        var columns = List[Series](capacity=frame.width() + 1)
        columns.append(Series(plan.name, Column[Int64](indexes^)))
        for column in frame._columns:
            columns.append(column.copy())
        var answer = DataFrame(columns^, height=plan.rows)
        times.finish_ns = Int(perf_counter_ns()) - assembled
        return (answer^, times^)
