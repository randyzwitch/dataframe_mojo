"""Project explicit Int32 cuts, with device bin search and CPU label formatting."""
from std.math import floor, ceil, isfinite
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.aggregation.reducer import quantile_of, validity_of
from dataframe.binding import bind
from dataframe.expr import (
    CAST,
    COL,
    CUT,
    QCUT,
    BINS_INDEX,
    BINS_ENUM,
    SEP,
    split_names,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.storage.nested import StructColumn
from dataframe.text.parse import parse_float64
from dataframe.window import _bin_label
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.int_bins import int_bin_codes
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame
from .row_filter_plan import _physical_predicate_buffers


@fieldwise_init
struct IntBinsPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var thresholds: List[Int64]
    var labels: List[String]
    var breaks: List[Float64]


def _threshold(edge: Float64, left_closed: Bool) -> Int64:
    """First Int32 value past the break, including one unreachable sentinel.

    Int32 inputs are exactly representable as Float64. Round in Float64
    before converting, never narrowing an edge to Metal Float32.
    """
    if edge < Float64(Int32.min):
        return Int64(Int32.min)
    if edge > Float64(Int32.max):
        return Int64(Int32.max) + 1
    return Int64(ceil(edge)) if left_closed else Int64(floor(edge)) + 1


def plan_int_bins(region: LazyFrame) raises -> Optional[IntBinsPlan]:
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
    if len(tree) not in [2, 3] or tree[0].op != COL:
        return None
    ref node = tree[1]
    if (
        node.op not in [CUT, QCUT]
        or node.left != 0
        or node.right >= 0
        or node.text.byte_length() + node.text2.byte_length() > 131072
    ):
        return None
    var indexed = Bool(node.integer & BINS_INDEX)
    var enumerated = Bool(node.integer & BINS_ENUM)
    # bin_intervals(labels=...) is CUT followed by a cast to its ordered Enum.
    if enumerated:
        if (
            not indexed
            or len(tree) != 3
            or tree[2].op != CAST
            or tree[2].left != 1
        ):
            return None
    elif len(tree) != 2:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max) or tree[0].text not in frame.columns():
        return None
    var source = frame.column(tree[0].text)
    if source.dtype() != DataType.INT32:
        return None
    for chunk in source.chunks():
        if len(chunk) and not _physical_predicate_buffers(chunk):
            return None
    try:
        var bound = bind(expression, frame._columns, fuse=False)
        var dtype = bound.dtypes[len(tree) - 1]
        if node.op == QCUT:
            if indexed or frame.height() > 65536:
                return None
            var probabilities = List[Float64]()
            if node.text.byte_length():
                for token in node.text.split(SEP):
                    var q = parse_float64(String(token))
                    if (
                        not isfinite(q)
                        or q < 0
                        or q > 1
                        or len(probabilities) >= 64
                        or (
                            probabilities
                            and q < probabilities[len(probabilities) - 1]
                        )
                    ):
                        return None
                    probabilities.append(q)
            var custom = split_names(
                node.text2
            ) if node.text2.byte_length() else List[String]()
            if custom and len(custom) != len(probabilities) + 1:
                return None
            return IntBinsPlan(
                tree[0].text.copy(),
                expression._name.copy(),
                dtype^,
                List[Int64](),
                custom^,
                probabilities^,
            )
        var left_closed = Bool(node.integer & 1)
        var edges = List[Float64]()
        var thresholds = List[Int64]()
        if node.text.byte_length():
            for part in node.text.split(SEP):
                # Parse the same serialized Float64s as dataframe.window.
                var edge = parse_float64(String(part))
                if (
                    not isfinite(edge)
                    or len(edges) >= 4096
                    or (len(edges) > 0 and edge <= edges[len(edges) - 1])
                ):
                    return None
                edges.append(edge)
                thresholds.append(_threshold(edge, left_closed))
        var labels = List[String]()
        if node.text2.byte_length():
            labels = split_names(node.text2)
        if enumerated:
            if not dtype.is_enum() or dtype != DataType.enum(labels):
                return None
        if (
            (not indexed or enumerated)
            and labels
            and len(labels) != len(edges) + 1
        ):
            return None
        if not indexed and not labels:
            for bin in range(len(edges) + 1):
                labels.append(_bin_label(edges, bin, left_closed))
        if not indexed and (node.integer & 2) != 0:
            edges.append(Float64(1) / Float64(0))
        else:
            edges = List[Float64]()
        return IntBinsPlan(
            tree[0].text.copy(),
            expression._name.copy(),
            dtype^,
            thresholds^,
            labels^,
            edges^,
        )
    except:
        # Invalid labels/breaks retain the CPU's binding and execution errors.
        return None


def _finish_bins(plan: IntBinsPlan, var codes: List[UInt32]) raises -> Series:
    var n = len(codes)
    var valid = List[Bool](length=n, fill=True)
    for i in range(n):
        if codes[i] == UInt32.max:
            valid[i] = False
            codes[i] = 0
    if plan.dtype == DataType.UINT32:
        return Series(plan.output, Column[UInt32](codes^, valid))
    var names = List[String](capacity=n)
    for i in range(n):
        names.append(plan.labels[Int(codes[i])] if valid[i] else String())
    var category = Series("category", StringColumn(names, valid))
    if plan.breaks:
        var upper = List[Float64](length=n, fill=0)
        for i in range(n):
            if valid[i]:
                upper[i] = plan.breaks[Int(codes[i])]
        var breakpoint = Series("breakpoint", Column[Float64](upper^, valid))
        return Series(plan.output, StructColumn([breakpoint^, category^]))
    if plan.dtype.is_enum():
        category = category.cast(plan.dtype)
    return category.rename(plan.output)


def _assign(
    ctx: MetalContext,
    scope: Scope,
    source: Series,
    thresholds: List[Int64],
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> List[UInt32]:
    var started = Int(perf_counter_ns())
    var input = _place[DType.int32](scope, source, zero_copy)
    var rows = len(source)
    var bytes = checked_mul(rows, 4)
    var owned = checked_add(1 + 8 * max(1, len(thresholds)), bytes)
    var reservation = _NativeReservation(
        scope,
        checked_add(owned, bytes + 8 * len(thresholds)),
        owned=owned,
        staging=bytes + 8 * len(thresholds),
    )
    var table = ctx.enqueue_create_buffer[DType.int64](max(1, len(thresholds)))
    var output = ctx.enqueue_create_buffer[DType.uint32](rows)
    var bitmap = input.validity()
    var bits = bitmap.take() if bitmap else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var codes = List[UInt32](length=rows, fill=0)
    try:
        if thresholds:
            scope.enqueue_upload(ctx, table, thresholds.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[int_bin_codes](
            input.values(),
            bits,
            table,
            output,
            UInt32(rows),
            UInt32(len(thresholds)),
            Int64(input.value_offset),
            UInt32(input.validity_bit_offset),
            UInt32(input.has_validity()),
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, codes.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (input^, bits^, table^, output^, reservation^, codes^)
        raise error^
    _ = (input^, bits^, table^, output^, reservation^)
    timings.kernel_ns += Int(perf_counter_ns()) - started
    return codes^


def _quantile_bins(source: Series, mut plan: IntBinsPlan, flags: Int64) raises:
    # Match CPU linear interpolation exactly before device interval search.
    var samples = List[Float64](capacity=len(source))
    for chunk in source.chunks():
        var valid = validity_of(chunk)
        ref values = chunk._data[Column[Int32]]
        for row in range(len(chunk)):
            if valid[row]:
                samples.append(Float64(values._get(row)))
    var edges = List[Float64]()
    var indices: List[Int] = [0]
    var left_closed = Bool(flags & 1)
    for i in range(len(plan.breaks)):
        var edge = quantile_of(samples.copy(), plan.breaks[i], "linear")
        if not edge:
            continue
        var value = edge.value()
        if edges and value == edges[len(edges) - 1]:
            if (flags & 4) == 0:
                raise Error("breaks must be unique and strictly increasing")
            indices[len(indices) - 1] = i + 1
        else:
            edges.append(value)
            indices.append(i + 1)
            plan.thresholds.append(_threshold(value, left_closed))
    var custom = plan.labels.copy()
    plan.labels = List[String]()
    for idx in range(len(indices)):
        if custom:
            plan.labels.append(custom[indices[idx]])
        else:
            plan.labels.append(_bin_label(edges, idx, left_closed))
    plan.breaks = List[Float64]()
    if (flags & 2) != 0:
        edges.append(Float64(1) / Float64(0))
        plan.breaks = edges^


def execute_int_bins(
    region: LazyFrame, offered: IntBinsPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal bin assignment requires an Apple target")
    else:
        var frame = row_scan_frame(region, 0)
        var plan = offered.copy()
        var column = frame.column(plan.source)
        var timings = HandoffTimings()
        ref node = region._plan._nodes[1].exprs[0]._nodes[1]
        if node.op == QCUT:
            _quantile_bins(column, plan, node.integer)
        if not len(column):
            return (DataFrame([_finish_bins(plan, List[UInt32]())]), timings^)
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        # Process bounded windows, including the transfer of the threshold
        # table and the separate input validity bitmap in the byte limit.
        var room = scope.info()[2]
        var window = 65536
        if room >= 0:
            room -= 16 * max(1, len(plan.thresholds)) + 1
            window = min(window, max(1, room // 20))
        var codes = List[UInt32](capacity=len(column))
        for part in column.chunks():
            for start in range(0, len(part), window):
                var chunk = part.slice(start, min(window, len(part) - start))
                var result = _assign(
                    ctx, scope, chunk, plan.thresholds, zero_copy, timings
                )
                codes.extend(result^)
        started = Int(perf_counter_ns())
        var answer = DataFrame([_finish_bins(plan, codes^)])
        timings.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (answer^, timings^)
