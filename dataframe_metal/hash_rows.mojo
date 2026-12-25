from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.expr import COL, HASH
from std.sys import size_of
from .accelerator.gpu.hash_rows import hash_rows
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct HashRowsPlan(Copyable, Movable):
    var source: String
    var output: String
    var seed: UInt64


@no_inline
def plan_hash_rows(region: LazyFrame) raises -> Optional[HashRowsPlan]:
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
    ref args = expr._nodes
    if (
        len(args) != 2
        or args[0].op != COL
        or args[1].op != HASH
        or args[1].left != 0
    ):
        return None
    ref name = args[0].text
    var frame = row_scan_frame(region, 0)
    if name not in frame.columns() or frame.height() > 1048576:
        return None
    var source = frame.column(name)
    if source.dtype() != DataType.INT32:
        return None
    for chunk in source.chunks():
        if not len(chunk):
            continue
        if not chunk._data.isa[Column[Int32]]():
            return None
        ref c = chunk._data[Column[Int32]]
        if c._data.repeats() or c._bits.repeats():
            return None
    return HashRowsPlan(name.copy(), expr._name.copy(), UInt64(args[1].integer))


def _hash_part(
    scope: Scope,
    part: Series,
    plan: HashRowsPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var rows = len(part)
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    comptime D = DType.int32
    comptime O = DType.uint64
    var bytes = checked_mul(rows, size_of[Scalar[O]]())
    var reservation = _NativeReservation(
        scope, 2 * bytes + 1, owned=bytes + 1, staging=bytes
    )
    var input = _place[D](scope, part, zero_copy)
    var output = ctx.enqueue_create_buffer[O](rows)
    var counts = List[Scalar[O]](length=rows, fill=0)
    var validity = input.validity()
    var bits = validity.take() if validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[hash_rows](
            input.values().create_sub_buffer[D](input.value_offset, rows),
            bits,
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(rows),
            plan.seed,
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, counts.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (reservation^, input^, bits^, output^, counts^)
        raise error^
    _ = (reservation^, input^, bits^, output^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var result = Series(plan.output, Column[UInt64](counts^))
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_hash_rows(
    region: LazyFrame, plan: HashRowsPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Row hashes require Metal")
    else:
        var source = row_scan_frame(region, 0).column(plan.source)
        if not len(source):
            return (
                DataFrame(
                    [
                        Series.full_null(
                            plan.output,
                            DataType.UINT64,
                            0,
                        )
                    ]
                ),
                HandoffTimings(),
            )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var parts = List[Series]()
        for part in source.chunks():
            if len(part):
                parts.append(_hash_part(scope, part, plan, zero_copy, times))
        var result = DataFrame([Series._from_chunks(parts)])
        scope.mark_success()
        return (result^, times^)
