"""Direct Int32 histogram projection and bounded Metal execution."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series
from dataframe.text.parse import parse_float64
from dataframe.expr import COL, EXPR_HIST, SEP
from dataframe.kernels.histogram import _uniform_edges
from dataframe.storage.column import Column
from dataframe.storage.nested import StructColumn
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.histogram import histogram_int32
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct HistogramPlan(Copyable, Movable):
    var source: String
    var output: String
    var bins: Int
    var edges: List[Float64]
    var include_breakpoint: Bool
    var rows: Int


def _floor_int(value: Float64) -> Int64:
    if value <= Float64(Int32.min) - 1.0:
        return Int64(Int32.min) - 1
    if value >= Float64(Int32.max) + 1.0:
        return Int64(Int32.max) + 1
    var result = Int64(value)
    if Float64(result) > value:
        result -= 1
    return result


def _ceil_int(value: Float64) -> Int64:
    if value <= Float64(Int32.min) - 1.0:
        return Int64(Int32.min) - 1
    if value >= Float64(Int32.max) + 1.0:
        return Int64(Int32.max) + 1
    var result = Int64(value)
    if Float64(result) < value:
        result += 1
    return result


def plan_histogram(region: LazyFrame) raises -> Optional[HistogramPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref select = nodes[1]
    if select.kind != SELECT or select.left != 0 or len(select.exprs) != 1:
        return None
    ref expression = select.exprs[0]
    if len(expression._nodes) != 2:
        return None
    ref input = expression._nodes[0]
    ref operation = expression._nodes[1]
    if (
        input.op != COL
        or operation.op != EXPR_HIST
        or operation.left != 0
        or operation.right >= 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if input.text not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var source = frame.column(input.text)
    if source.dtype() != DataType.INT32:
        return None
    for part in source.chunks():
        if len(part) and (
            not part._data.isa[Column[Int32]]()
            or not _physical_predicate_buffers(part)
        ):
            return None
    var edges = List[Float64]()
    var explicit = (operation.min_count & 2) != 0
    var bins: Int
    if explicit:
        if (
            operation.text.byte_length() == 0
            or operation.text.byte_length() > 16384
        ):
            return None
        for part in operation.text.split(SEP):
            edges.append(parse_float64(String(part)))
        if len(edges) < 2 or len(edges) > 257:
            return None
        for i in range(1, len(edges)):
            if not edges[i] > edges[i - 1]:
                return None
        bins = len(edges) - 1
    else:
        bins = Int(operation.integer)
        if bins <= 0 or bins > 256:
            return None
    return HistogramPlan(
        input.text.copy(),
        expression._name.copy(),
        bins,
        edges^,
        (operation.min_count & 1) != 0,
        len(source),
    )


def execute_histogram(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal histograms require an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_histogram(region)
        if not offered:
            raise Error("Metal histogram did not accept this region")
        var plan = offered.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var edges = plan.edges.copy()
        if not edges:
            # Only execution needs the data-dependent range. Placement and
            # key construction must not scan the values.
            var low = Float64.max
            var high = Float64.min
            for part in source.chunks():
                if not len(part):
                    continue
                ref values = part._data[Column[Int32]]
                for row in range(len(values)):
                    if values._valid(row):
                        var value = Float64(values._get(row))
                        low = min(low, value)
                        high = max(high, value)
            edges = _uniform_edges(low, high, plan.bins)
        var first = _ceil_int(edges[0])
        var upper = List[Int64](capacity=plan.bins)
        var points = List[Float64](capacity=plan.bins)
        for i in range(plan.bins):
            upper.append(_floor_int(edges[i + 1]))
            if plan.include_breakpoint:
                points.append(edges[i + 1])
        times.finish_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var totals = List[UInt32](length=plan.bins, fill=0)
        if plan.rows > 0:
            # One counter buffer persists across chunks. The row limit in
            # the plan guarantees even a single hot bin fits UInt32.
            var shared_bytes = checked_mul(plan.bins, 12)
            var reserved = _NativeReservation(
                scope,
                shared_bytes * 2 + 1,
                owned=shared_bytes + 1,
                staging=shared_bytes,
            )
            var info = scope.info()
            var window = 65536
            if info[2] >= 0:
                window = min(window, max(1, info[2] // 12))
            started = Int(perf_counter_ns())
            var upper_device = ctx.enqueue_create_buffer[DType.int64](plan.bins)
            var counts = ctx.enqueue_create_buffer[DType.uint32](plan.bins)
            var placeholder = ctx.enqueue_create_buffer[DType.uint8](1)
            try:
                scope.enqueue_upload(ctx, upper_device, upper.unsafe_ptr())
                ctx.enqueue_memset(counts, UInt32(0))
                times.upload_ns += Int(perf_counter_ns()) - started
                for part in source.chunks():
                    for start in range(0, len(part), window):
                        started = Int(perf_counter_ns())
                        var chunk = part.slice(
                            start, min(window, len(part) - start)
                        )
                        var input = _place[DType.int32](scope, chunk, zero_copy)
                        var maybe_validity = input.validity()
                        var validity = (
                            maybe_validity.take() if maybe_validity else placeholder.copy()
                        )
                        times.upload_ns += Int(perf_counter_ns()) - started
                        started = Int(perf_counter_ns())
                        try:
                            ctx.enqueue_function[histogram_int32](
                                input.values(),
                                Int64(input.value_offset),
                                validity,
                                Int64(input.validity_bit_offset),
                                UInt32(input.has_validity()),
                                UInt32(len(chunk)),
                                first,
                                upper_device,
                                UInt32(plan.bins),
                                counts,
                                grid_dim=(len(chunk) + 255) // 256,
                                block_dim=256,
                            )
                            scope.record_launches()
                            scope.synchronize()
                        except error:
                            try:
                                scope.synchronize()
                            except:
                                pass
                            _ = (input^, validity^)
                            raise error^
                        _ = (input^, validity^)
                        times.kernel_ns += Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                scope.enqueue_download(ctx, counts, totals.unsafe_ptr())
                scope.synchronize()
                times.kernel_ns += Int(perf_counter_ns()) - started
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (
                    upper_device^,
                    counts^,
                    placeholder^,
                    upper^,
                    totals^,
                    reserved^,
                )
                raise error^
            _ = (upper_device^, counts^, placeholder^, upper^, reserved^)
        started = Int(perf_counter_ns())
        var count = Series("count", Column[UInt32](totals^))
        var result = count.rename(plan.output)
        if plan.include_breakpoint:
            var breakpoint = Series("breakpoint", Column[Float64](points^))
            result = Series(
                plan.output.copy(), StructColumn([breakpoint^, count^])
            )
        var output = DataFrame([result^])
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (output^, times^)
