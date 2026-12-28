"""Daily Date upsampling on Metal."""
from std.time import perf_counter_ns
from dataframe import DataFrame, LazyFrame, Series, Column
from dataframe.lazy import SCAN_FRAME
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.time_grid import match_days
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame


from dataframe.planning.model import UPSAMPLE
from dataframe import DataType
from dataframe.time.upsample import upsampled_time, _group_order


def accepts_time_grid(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return False
    ref node = nodes[1]
    if (
        node.kind != UPSAMPLE
        or node.left != 0
        or node.text != "1d"
        or len(node.names) not in [1, 2]
        or (len(node.names) == 2 and not node.maintain_order)
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if frame.width() != len(node.names) + 1 or frame.height() > 65536:
        return False
    var name = node.upsample_time()
    if name not in frame.columns():
        return False
    for column in frame._columns:
        if column.name() != name and column.dtype() != DataType.INT32:
            return False
    var axis = frame.column(name)
    if axis.dtype() != DataType.DATE or axis.null_count():
        return False
    var groups = node.upsample_groups()
    for key in groups:
        if (
            key == name
            or key not in frame.columns()
            or frame.column(key).null_count()
        ):
            return False
    var layout = _group_order(frame, groups)
    var dates = axis.rechunk()
    ref days = dates._data[Column[Int64]]
    var previous = List[Int64](length=len(layout[1]), fill=-2147483648)
    var total = 0
    for i in range(frame.height()):
        var g = layout[0][i]
        var day = days._get(i)
        if day <= previous[g] or day >= 2147483647:
            return False
        total += 1 if i == layout[1][g] else Int(day - previous[g])
        if total > 65536:
            return False
        previous[g] = day
    return True


def execute_time_grid(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal time grid requires Apple")
    else:
        if not accepts_time_grid(region):
            raise Error("Unsupported Metal time grid")
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var frame = row_scan_frame(region, 0)
        var axis = frame.column(
            region._plan._nodes[1].upsample_time()
        ).rechunk()
        var n = frame.height()
        var times = HandoffTimings()
        var grid = List[Int64]()
        var order = List[Int]()
        var groups = region._plan._nodes[1].upsample_groups()
        var layout = _group_order(frame, groups)
        var members = List[List[Int]]()
        for _ in layout[1]:
            members.append(List[Int]())
        for i in range(n):
            members[layout[0][i]].append(i)
        var representatives = List[Int]()
        var offsets = List[Int32](capacity=n)
        var indices = List[Int](capacity=n)
        for group in members:
            ref days = axis._data[Column[Int64]]
            var first = days._get(group[0])
            var span = Int(days._get(group[len(group) - 1]) - first) + 1
            var base = len(grid)
            for index in group:
                offsets.append(Int32(base + Int(days._get(index) - first)))
                indices.append(index)
            for j in range(span):
                grid.append(first + Int64(j))
                representatives.append(group[0])
        var rows = len(grid)
        if n:
            var picks = List[Int32](length=rows, fill=-1)
            var started = Int(perf_counter_ns())
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var ctx = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            var size = checked_mul(n + rows, 4)
            var reservation = _NativeReservation(
                scope, size * 2, owned=size, staging=size
            )
            started = Int(perf_counter_ns())
            var source = ctx.enqueue_create_buffer[DType.int32](n)
            var output = ctx.enqueue_create_buffer[DType.int32](rows)
            try:
                scope.enqueue_upload(ctx, source, offsets.unsafe_ptr())
                times.upload_ns = Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                ctx.enqueue_function[match_days](
                    source,
                    output,
                    Int32(n),
                    Int32(rows),
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
                scope.enqueue_download(ctx, output, picks.unsafe_ptr())
                scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (source^, output^, offsets^, picks^, reservation^)
                raise error^
            times.kernel_ns = Int(perf_counter_ns()) - started
            _ = (source^, output^, offsets^, reservation^)
            scope.mark_success()
            for i in range(rows):
                var pick = Int(picks[i])
                order.append(indices[pick] if pick >= 0 else -1)
        var assembled = Int(perf_counter_ns())
        var columns = List[Series]()
        if not len(groups):
            columns.append(upsampled_time(axis, grid.copy()))
        for column in frame._columns:
            if column.name() in groups:
                columns.append(column.take_or_null(representatives))
            elif column.name() == axis.name():
                if len(groups):
                    columns.append(upsampled_time(axis, grid.copy()))
            else:
                columns.append(column.take_or_null(order))
        var answer = DataFrame(columns^)
        times.finish_ns = Int(perf_counter_ns()) - assembled
        return (answer^, times^)
