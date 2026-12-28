"""Plan and execute direct comparisons against categorical/enum codes."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, LIT_INT, CAT_PHYSICAL, EQ, NE, LT, LE, GT, GE
from dataframe.storage.boolean import BoolColumn
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.category_codes import compare_codes
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct CategoryCodeCompare(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var operation: Int
    var literal: Int64
    var rows: Int


def plan_category_code_compare(
    region: LazyFrame,
) raises -> Optional[CategoryCodeCompare]:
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
    if len(expression._nodes) != 4:
        return None
    ref physical = expression._nodes[1]
    ref literal = expression._nodes[2]
    ref comparison = expression._nodes[3]
    if (
        expression._nodes[0].op != COL
        or physical.op != CAT_PHYSICAL
        or physical.left != 0
        or comparison.left != 1
        or comparison.right != 2
        or literal.op != LIT_INT
        or comparison.op not in [EQ, NE, LT, LE, GT, GE]
    ):
        return None
    if literal.text.byte_length():
        return None
    var frame = row_scan_frame(region, 0)
    ref source_node = expression._nodes[0]
    if source_node.text not in frame.columns() or frame.height() >= Int(
        Int32.max
    ):
        return None
    var source = frame.column(source_node.text)
    if not source.dtype().is_categorical():
        return None
    var dtype = source.dtype().code_type()
    if dtype not in [DataType.UINT8, DataType.UINT16, DataType.UINT32]:
        return None
    comptime types: Array[DType, 3] = [DType.uint8, DType.uint16, DType.uint32]
    comptime for i in range(len(types)):
        comptime D = types[i]
        if dtype == DataType.of(D) and not _native_input[D](source):
            return None
    var operation = 0
    if comparison.op == NE:
        operation = 1
    elif comparison.op == LT:
        operation = 2
    elif comparison.op == LE:
        operation = 3
    elif comparison.op == GT:
        operation = 4
    elif comparison.op == GE:
        operation = 5
    return CategoryCodeCompare(
        source_node.text.copy(),
        expression._name.copy(),
        dtype,
        operation,
        literal.integer,
        len(source),
    )


def _compare_window[
    D: DType
](
    scope: Scope,
    source: Series,
    plan: CategoryCodeCompare,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> List[UInt8]:
    var rows = len(source)
    var ctx = scope.context()
    # One state per row: false, true or null. Placement charges the
    # source separately, including the input bitmap when present.
    var reserve = _NativeReservation(
        scope, checked_mul(rows, 2) + 1, owned=rows + 1, staging=rows
    )
    var started = Int(perf_counter_ns())
    var input = _place[D](scope, source, zero_copy)
    var maybe_validity = input.validity()
    var validity = (
        maybe_validity.take() if maybe_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var output = ctx.enqueue_create_buffer[DType.uint8](rows)
    var values = List[UInt8](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[compare_codes[D]](
            input.values(),
            UInt32(input.value_offset),
            validity,
            UInt32(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(rows),
            plan.literal,
            UInt32(plan.operation),
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (input^, validity^, output^, values^, reserve^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    _ = (input^, validity^, output^, reserve^)
    return values^


def execute_category_code_compare(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal category code comparisons require an Apple target")
    else:
        var offered = plan_category_code_compare(region)
        if not offered:
            raise Error("Metal category code comparison did not accept region")
        var plan = offered.take()
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var source = row_scan_frame(region, 0).column(plan.source)
        if plan.rows == 0:
            return (
                DataFrame(
                    [Series(plan.output, BoolColumn(List[Bool]()))], height=0
                ),
                HandoffTimings(),
            )
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var values = List[Bool](capacity=plan.rows)
        var validity = List[Bool](capacity=plan.rows)
        var info = scope.info()
        var window = 65536
        if info[2] >= 0:
            window = min(window, max(1, info[2] // 12))
        for original in source.chunks():
            var chunk = original.with_dtype(plan.dtype)
            for start in range(0, len(chunk), window):
                var part = chunk.slice(start, min(window, len(chunk) - start))
                var result: List[UInt8]
                if plan.dtype == DataType.UINT8:
                    result = _compare_window[DType.uint8](
                        scope, part, plan, zero_copy, times
                    )
                elif plan.dtype == DataType.UINT16:
                    result = _compare_window[DType.uint16](
                        scope, part, plan, zero_copy, times
                    )
                else:
                    result = _compare_window[DType.uint32](
                        scope, part, plan, zero_copy, times
                    )
                for state in result:
                    values.append(state == 1)
                    validity.append(state != 2)
        started = Int(perf_counter_ns())
        var output = Series(
            plan.output,
            BoolColumn(values, validity),
        )
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (DataFrame([output^]), times^)
