"""Discover observed categorical labels in first-appearance order."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn, col
from dataframe.expr import COL, CAST
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.planning.properties import _same_expr
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.seen_categories import first_codes
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.faults import data_fault
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct SeenPlan(Copyable, Movable):
    var name: String
    var output: String
    var count: Int
    var dtype: DataType


def plan_seen_categories(region: LazyFrame) raises -> Optional[SeenPlan]:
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
    ref expr = nodes[1].exprs[0]
    ref tree = expr._nodes
    if len(tree) < 4 or tree[0].op != COL or tree[len(tree) - 1].op != CAST:
        return None
    ref name = tree[0].text
    if not _same_expr(expr, col(name).cat().get_categories().alias(expr._name)):
        return None
    var frame = row_scan_frame(region, 0)
    if name not in frame.columns() or frame.height() >= Int(UInt32.max):
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    if not dtype.is_categorical() or not dtype.has_dictionary():
        return None
    var owner = dtype.dictionary()
    ref dictionary = owner[]
    if dictionary.grows or dictionary.canonical or len(dictionary) > 65536:
        return None
    for part in source.chunks():
        if part.dtype() != dtype:
            return None
    comptime TYPES: Array[DType, 3] = [DType.uint8, DType.uint16, DType.uint32]
    comptime for i in range(len(TYPES)):
        comptime D = TYPES[i]
        if dtype.code_type() == DataType.of(D) and _native_input[D](source):
            return SeenPlan(
                name.copy(), expr._name.copy(), len(dictionary), DataType.of(D)
            )
    return None


def execute_seen_categories(
    region: LazyFrame, plan: SeenPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal category discovery requires an Apple compilation target"
        )
    else:
        var source = row_scan_frame(region, 0).column(plan.name)
        var times = HandoffTimings()
        if not len(source):
            return (
                DataFrame([Series(plan.output, StringColumn(List[String]()))]),
                times^,
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var start = Int(perf_counter_ns())
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - start
        start = Int(perf_counter_ns())
        var slots = plan.count + 1
        var bytes = slots * 4
        var reserve = _NativeReservation(
            scope, bytes * 2 + 1, owned=bytes + 1, staging=bytes
        )
        var first = List[UInt32](length=slots, fill=UInt32.max)
        var table = ctx.enqueue_create_buffer[DType.uint32](slots)
        var dummy = ctx.enqueue_create_buffer[DType.uint8](1)
        var info = scope.info()
        var tile = 65536
        if info[2] >= 0:
            tile = min(tile, max(1, (info[2] - info[0] - 1) // 5))
        scope.enqueue_upload(ctx, table, first.unsafe_ptr())
        scope.synchronize()
        times.upload_ns += Int(perf_counter_ns()) - start
        var base = 0
        comptime TYPES: Array[DType, 3] = [
            DType.uint8,
            DType.uint16,
            DType.uint32,
        ]
        comptime for i in range(len(TYPES)):
            comptime D = TYPES[i]
            if plan.dtype == DataType.of(D):
                for part in source.chunks():
                    var raw = part.with_dtype(plan.dtype)
                    for offset in range(0, len(raw), tile):
                        start = Int(perf_counter_ns())
                        var size = min(tile, len(raw) - offset)
                        var span = raw.slice(offset, size)
                        var input = _place[D](
                            scope, span, zero_copy and info[2] < 0
                        )
                        var maybe = input.validity()
                        var bits = maybe.take() if maybe else dummy.copy()
                        times.upload_ns += Int(perf_counter_ns()) - start
                        start = Int(perf_counter_ns())
                        try:
                            ctx.enqueue_function[first_codes[D]](
                                input.values(),
                                bits,
                                UInt64(input.value_offset),
                                UInt64(input.validity_bit_offset),
                                UInt32(input.has_validity()),
                                UInt32(size),
                                UInt32(base + offset),
                                UInt32(plan.count),
                                table,
                                grid_dim=(size + 255) // 256,
                                block_dim=256,
                            )
                            scope.record_launches()
                            scope.synchronize()
                        except error:
                            try:
                                scope.synchronize()
                            except:
                                pass
                            _ = (input^, bits^, span^)
                            raise error^
                        _ = (input^, bits^, span^)
                        times.kernel_ns += Int(perf_counter_ns()) - start
                    base += len(raw)
        start = Int(perf_counter_ns())
        scope.enqueue_download(ctx, table, first.unsafe_ptr())
        scope.synchronize()
        times.kernel_ns += Int(perf_counter_ns()) - start
        start = Int(perf_counter_ns())
        if first[plan.count] != UInt32.max:
            raise data_fault("Categorical code outside its dictionary")
        # Only observed codes are ordered. Host memory for this sort is
        # bounded by the dictionary size independently of the row count.
        var sorted = List[UInt64]()
        for code in range(plan.count):
            if first[code] != UInt32.max:
                sorted.append((UInt64(first[code]) << 32) | UInt64(code))
        sort(sorted)
        var labels = List[String](capacity=len(sorted))
        var dictionary = source.dtype().dictionary()
        for ticket in sorted:
            labels.append(String(dictionary[].get(Int(UInt32(ticket)))))
        var result = DataFrame([Series(plan.output, StringColumn(labels))])
        _ = (table^, dummy^, reserve^, first^)
        times.finish_ns += Int(perf_counter_ns()) - start
        scope.mark_success()
        return (result^, times^)
