"""Bounded standalone numeric casts, also used by with_columns."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, Series, LazyFrame
from dataframe.binding import bind
from dataframe.expr import COL, CAST
from dataframe.lazy import SCAN_FRAME, SELECT, CONCAT
from .accelerator.faults import data_fault
from .accelerator.gpu.cast_column import cast_column
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame
from .typed_expression_plan import numeric_tag

comptime CAST_TYPES: Array[DType, 4] = [
    DType.int32,
    DType.int64,
    DType.float32,
    DType.float64,
]


@fieldwise_init
struct CastColumnPlan(Copyable, Movable):
    var source: String
    var name: String
    var src: Int
    var dst: Int
    var strict: Bool


def plan_cast_column(region: LazyFrame) raises -> Optional[CastColumnPlan]:
    ref plan = region._plan._nodes
    if len(plan) != 2 or plan[0].kind != SCAN_FRAME or plan[0].source_failure:
        return None
    ref root = plan[1]
    if root.kind != SELECT or root.left != 0 or len(root.exprs) != 1:
        return None
    ref expr = root.exprs[0]
    ref tree = expr._nodes
    if (
        len(tree) != 2
        or tree[0].op != COL
        or tree[1].op != CAST
        or tree[1].left != 0
        or tree[1].integer not in [Int64(0), Int64(1)]
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if tree[0].text not in frame.columns():
        return None
    var source = frame.column(tree[0].text)
    var src = 3 if source.dtype() == DataType.FLOAT64 else numeric_tag(
        source.dtype()
    )
    if src < 0:
        return None
    var bound = bind(expr, frame._columns, fuse=False)
    var dst = 3 if bound.dtypes[1] == DataType.FLOAT64 else numeric_tag(
        bound.dtypes[1]
    )
    if dst < 0 or src == dst:
        return None
    comptime for i in range(len(CAST_TYPES)):
        if src == i and not _native_input[CAST_TYPES[i]](source):
            return None
    return CastColumnPlan(
        tree[0].text.copy(), expr._name.copy(), src, dst, Bool(tree[1].integer)
    )


def _convert[
    D: DType, T: DType
](
    scope: Scope,
    source: Series,
    plan: CastColumnPlan,
    mapped: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var values = List[Scalar[T]](capacity=len(source))
    var valid = List[Bool](capacity=len(source))
    var window = 65536
    var room = scope.info()[2]
    if room >= 0:
        window = min(window, max(1, room // 40))
    var ctx = scope.context()
    for part in source.chunks():
        for start in range(0, len(part), window):
            var rows = min(window, len(part) - start)
            var then = Int(perf_counter_ns())
            var slice = part.slice(start, rows)
            # The window accounts for the exact slice. A page-aligned
            # mapping can exceed a hard budget even for one element.
            var input = _place[D](scope, slice, mapped and room < 0)
            var bytes = checked_mul(rows, size_of[Scalar[T]]() + 1)
            var charge = _NativeReservation(
                scope, 2 * bytes + 1, owned=bytes + 1, staging=bytes
            )
            var bitmap = input.validity()
            var bits = bitmap.take() if bitmap else ctx.enqueue_create_buffer[
                DType.uint8
            ](1)
            var output = ctx.enqueue_create_buffer[T](rows)
            var states = ctx.enqueue_create_buffer[DType.uint8](rows)
            var data = List[Scalar[T]](length=rows, fill=0)
            var codes = List[UInt8](length=rows, fill=0)
            times.upload_ns += Int(perf_counter_ns()) - then
            then = Int(perf_counter_ns())
            try:
                comptime src = DType.uint64 if D == DType.float64 else D
                comptime dst = DType.uint64 if T == DType.float64 else T
                ctx.enqueue_function[cast_column[src, dst]](
                    input.values().create_sub_buffer[src](
                        input.value_offset, rows
                    ),
                    bits,
                    output.create_sub_buffer[dst](0, rows),
                    states,
                    Int64(0),
                    UInt32(input.validity_bit_offset),
                    UInt32(input.has_validity()),
                    UInt32(rows),
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches()
                scope.enqueue_download(ctx, output, data.unsafe_ptr())
                scope.enqueue_download(ctx, states, codes.unsafe_ptr())
                scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (input^, bits^, output^, states^, charge^, data^, codes^)
                raise error^
            times.kernel_ns += Int(perf_counter_ns()) - then
            then = Int(perf_counter_ns())
            for code in codes:
                if code == 2 and plan.strict:
                    raise data_fault("strict numeric cast failed")
                valid.append(code == 1)
            values.extend(data^)
            _ = (input^, bits^, output^, states^, charge^)
            times.finish_ns += Int(perf_counter_ns()) - then
    return Series(plan.name, Column[Scalar[T]](values^, valid))


def execute_cast_column(
    region: LazyFrame,
    plan: CastColumnPlan,
    zero_copy: Bool = True,
    scan_index: Int = 0,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal numeric casts require an Apple target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var source = row_scan_frame(region, scan_index).column(plan.source)
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        times.context_ns = Int(perf_counter_ns()) - started
        comptime for i in range(len(CAST_TYPES)):
            comptime for j in range(len(CAST_TYPES)):
                comptime if i != j:
                    if plan.src == i and plan.dst == j:
                        var result = _convert[CAST_TYPES[i], CAST_TYPES[j]](
                            scope, source, plan, zero_copy, times
                        )
                        scope.mark_success()
                        return (DataFrame([result^]), times^)
        raise Error("Unsupported numeric cast")


def promotion_side(region: LazyFrame) raises -> Int:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 3
        or nodes[2].kind != CONCAT
        or nodes[2].left != 0
        or nodes[2].right != 1
    ):
        return -1
    for i in range(2):
        if nodes[i].kind != SCAN_FRAME or nodes[i].source_failure:
            return -1
    var left = row_scan_frame(region, 0)
    var right = row_scan_frame(region, 1)
    if (
        len(left.columns()) != 1
        or len(right.columns()) != 1
        or left.columns()[0] != right.columns()[0]
    ):
        return -1
    if left.height() + right.height() > 1048576:
        return -1
    var name = left.columns()[0].copy()
    var a = left.column(name)
    var b = right.column(name)
    if (
        a.dtype() == DataType.INT32
        and b.dtype() == DataType.INT64
        and _native_input[DType.int32](a)
    ):
        return 0
    if (
        b.dtype() == DataType.INT32
        and a.dtype() == DataType.INT64
        and _native_input[DType.int32](b)
    ):
        return 1
    return -1


def execute_promotion(
    region: LazyFrame, side: Int, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    from dataframe import concat

    var narrow = row_scan_frame(region, side)
    var name = narrow.columns()[0].copy()
    var cast = CastColumnPlan(name.copy(), name.copy(), 0, 1, True)
    var converted = execute_cast_column(region, cast, zero_copy, side)
    var other = row_scan_frame(region, 1 - side)
    if side == 0:
        return (concat([converted[0].copy(), other^]), converted[1].copy())
    return (concat([other^, converted[0].copy()]), converted[1].copy())
