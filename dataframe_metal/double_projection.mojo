"""Direct binary64 projections over aligned tiles of native Float64 columns."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    ADD,
    SUB,
    MUL,
    DIV,
    NEG,
    ABS,
    SIGN,
    ROUND,
    FLOOR,
    CEIL,
    TRUNCATE,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.double_projection import project_binary64
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .row_rolling_plan import _native_input
from .row_selection_layout import row_scan_frame


def plan_double_projection(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return False
    ref tree = nodes[1].exprs[0]._nodes
    if len(tree) not in [2, 3] or tree[0].op != COL:
        return False
    ref root = tree[len(tree) - 1]
    if root.left != 0:
        return False
    if len(tree) == 3:
        if (
            root.op not in [ADD, SUB, MUL, DIV]
            or root.right != 1
            or tree[1].op != COL
        ):
            return False
    elif root.op not in [NEG, ABS, SIGN, ROUND, FLOOR, CEIL, TRUNCATE] or (
        root.op == ROUND and root.integer != 0
    ):
        return False
    var frame = row_scan_frame(region, 0)
    for pos in range(len(tree) - 1):
        if tree[pos].text not in frame.columns():
            return False
        var field = frame.column(tree[pos].text)
        if field.dtype() != DataType.FLOAT64 or not _native_input[
            DType.float64
        ](field):
            return False
    return True


def double_projection_key(region: LazyFrame) -> String:
    ref tree = region._plan._nodes[1].exprs[0]._nodes
    return (
        String("binary64_projection:v1:op=")
        + String(tree[len(tree) - 1].op)
        + ":shared="
        + String(Int(len(tree) == 2 or tree[0].text == tree[1].text))
    )


def _tile(
    scope: Scope,
    a: Series,
    b: Series,
    shared: Bool,
    op: Int,
    zero_copy: Bool,
    name: String,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var rows = len(a)
    var hold = _NativeReservation(
        scope, 16 * rows, owned=8 * rows, staging=8 * rows
    )
    var x = _place[DType.float64](scope, a, zero_copy)
    var y = x.copy() if shared else _place[DType.float64](scope, b, zero_copy)
    var left = x.values().create_sub_buffer[DType.uint64](x.value_offset, rows)
    var right = y.values().create_sub_buffer[DType.uint64](y.value_offset, rows)
    var out = ctx.enqueue_create_buffer[DType.uint64](rows)
    var values = List[Float64](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[project_binary64](
            left,
            right,
            UInt32(rows),
            Int32(op),
            out,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(
            ctx,
            out.create_sub_buffer[DType.float64](0, rows),
            values.unsafe_ptr(),
        )
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (left^, right^, out^, x^, y^, values^, hold^)
        raise error^
    _ = (left^, right^, out^, x^, y^, hold^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    ref ac = a._data[Column[Float64]]
    ref bc = b._data[Column[Float64]]
    var valid = List[Bool](length=rows, fill=True)
    if len(ac._bits[]) or len(bc._bits[]):
        for i in range(rows):
            if not ac._valid(i) or not bc._valid(i):
                valid[i] = False
                values[i] = 0
    var result = Series(name, Column[Float64](values^, valid))
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_double_projection(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal binary64 projection requires Apple silicon")
    else:
        if not plan_double_projection(region):
            raise Error("Unsupported Metal binary64 projection")
        ref expr = region._plan._nodes[1].exprs[0]
        ref tree = expr._nodes
        var source = row_scan_frame(region, 0)
        var times = HandoffTimings()
        if not source.height():
            return (
                DataFrame([Series(expr._name, Column[Float64]([]))]),
                times^,
            )
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var shared = len(tree) == 2 or tree[0].text == tree[1].text
        var a = source.column(tree[0].text).chunks()
        var b = a.copy() if shared else source.column(tree[1].text).chunks()
        var op = tree[len(tree) - 1].op
        var i = 0
        var j = 0
        var left = 0
        var right = 0
        var done = 0
        # A copied tile needs the output and readback (16 bytes per
        # row), plus one or two 8-byte inputs and sliced validity.
        # Under a hard limit, avoid reserving whole mapping pages for
        # the first input at the expense of its partner.
        var limit = region._plan.device_memory_limit()
        var width = 65536
        if limit >= 0:
            width = min(width, max(1, limit // (25 if shared else 34)))
        var parts = List[Series]()
        while done < source.height():
            while i < len(a) and left == len(a[i]):
                i += 1
                left = 0
            while j < len(b) and right == len(b[j]):
                j += 1
                right = 0
            if i == len(a) or j == len(b):
                raise Error("Incomplete binary64 projection inputs")
            var n = min(width, min(len(a[i]) - left, len(b[j]) - right))
            parts.append(
                _tile(
                    scope,
                    a[i].slice(left, n),
                    b[j].slice(right, n),
                    shared,
                    op,
                    zero_copy and (shared or limit < 0),
                    expr._name,
                    times,
                )
            )
            done += n
            left += n
            right += n
        var result = DataFrame([Series._from_chunks(parts)])
        scope.mark_success()
        return (result^, times^)
