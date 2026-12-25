"""Ordered checked products over signed integer columns."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, PRODUCT
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.faults import data_fault
from .accelerator.gpu.product import PRODUCT_RUN, product_runs
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


def accepts_product(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return False
    ref root = nodes[1]
    if root.kind != SELECT or root.left != 0 or not root.exprs:
        return False
    ref first = root.exprs[0]._nodes
    if len(first) != 2 or first[1].op != PRODUCT:
        return False
    var frame = row_scan_frame(region, 0)
    var outputs = List[String]()
    for expr in root.exprs:
        ref tree = expr._nodes
        if (
            len(tree) != 2
            or tree[0].op != COL
            or tree[1].op != PRODUCT
            or tree[1].left != 0
            or tree[1].right >= 0
            or expr._name in outputs
        ):
            return False
        if tree[0].text not in frame.columns():
            return False
        var values = frame.column(tree[0].text)
        if values.dtype() not in [DataType.INT32, DataType.INT64]:
            return False
        for part in values.chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return False
        outputs.append(expr._name.copy())
    return True


def _multiply_tile[
    D: DType
](
    scope: Scope,
    part: Series,
    total: Int64,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Int64:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var runs = (len(part) + PRODUCT_RUN - 1) // PRODUCT_RUN
    var reservation = _NativeReservation(
        scope, 32 * runs + 1, owned=16 * runs + 1, staging=16 * runs
    )
    var input = _place[D](scope, part, zero_copy)
    var existing = input.validity()
    var bits = existing.take() if existing else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var output = ctx.enqueue_create_buffer[DType.int64](2 * runs)
    var host = List[Int64](length=2 * runs, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[product_runs[D]](
            input.values(),
            bits,
            UInt64(input.value_offset),
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(len(part)),
            output,
            grid_dim=(runs + 127) // 128,
            block_dim=128,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (input^, bits^, output^, host^, reservation^)
        raise error^
    _ = (input^, bits^, output^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var carry = total
    for i in range(runs):
        var peak = host[2 * i + 1]
        # Replay ambiguous signed boundaries and any prefix overflow.
        # An exact -2^63 result is valid and must not be rejected here.
        if peak < 0 or abs(Int128(carry)) * Int128(peak) > Int128(Int64.max):
            raise data_fault("Int64 product requires checked CPU evaluation")
        carry *= host[2 * i]
    _ = (host^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return carry


def execute_product(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal products require an Apple target")
    else:
        if not accepts_product(region):
            raise Error("Unsupported Metal product")
        var frame = row_scan_frame(region, 0)
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        if frame.height():
            _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var width = 65536
        var budget = scope.info()[2]
        if budget >= 0:
            width = min(width, max(1, (budget - 34) // 10))
        var outputs = List[Series]()
        for expr in region._plan._nodes[1].exprs:
            var values = frame.column(expr._nodes[0].text)
            var total = Int64(1)
            for start in range(0, len(values), width):
                var part = values.slice(start, min(width, len(values) - start))
                if values.dtype() == DataType.INT32:
                    total = _multiply_tile[DType.int32](
                        scope, part, total, zero_copy, times
                    )
                else:
                    total = _multiply_tile[DType.int64](
                        scope, part, total, zero_copy, times
                    )
            outputs.append(Series(expr._name, Column[Int64]([total])))
        scope.mark_success()
        return (DataFrame(outputs^), times^)
