"""Standalone integer and Boolean horizontal projections."""
from std.sys import size_of
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    Expr,
    col,
    any_horizontal,
    all_horizontal,
)
from dataframe.planning.properties import _same_expr
from dataframe.expr import (
    COL,
    HORIZONTAL,
    HORIZONTAL_ARGS,
    H_SUM,
    H_MEAN,
    H_MIN,
    H_MAX,
    H_ANY,
    H_ALL,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.horizontal_fields import (
    horizontal_fields,
    horizontal_bool_fields,
)
from .accelerator.gpu.packed_bool_input import place_packed_bool
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.faults import data_fault
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


def supports_horizontal(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or not nodes[1].exprs
    ):
        return False
    var names = List[String]()
    for expr in nodes[1].exprs:
        ref args = expr._nodes
        if len(args) == 10 and args[9].op == HORIZONTAL:
            # ignore_nulls=True lowers each argument to a Boolean cast
            # and a fill with the operator's identity. Check the full tree.
            if args[0].op != COL or args[4].op != COL or expr._name in names:
                return False
            var pair: List[Expr] = [col(args[0].text), col(args[4].text)]
            var expected = any_horizontal(pair, ignore_nulls=True) if Int(
                args[9].integer
            ) == H_ANY else all_horizontal(pair, ignore_nulls=True)
            if not _same_expr(expr, expected.alias(expr._name)):
                return False
            names.append(expr._name.copy())
            continue
        if (
            len(args) != 4
            or args[3].op != HORIZONTAL
            or args[3].left != 2
            or args[2].op != HORIZONTAL_ARGS
            or args[2].left != 0
            or args[2].right != 1
            or args[0].op != COL
            or args[1].op != COL
            or Int(args[3].integer)
            not in [H_MIN, H_MAX, H_SUM, H_MEAN, H_ANY, H_ALL]
            or expr._name in names
        ):
            return False
        names.append(expr._name.copy())
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return False
    for expr in nodes[1].exprs:
        var last = len(expr._nodes) - 1
        for i in range(2):
            ref name = expr._nodes[4 * i if last == 9 else i].text
            if name not in frame.columns():
                return False
            var s = frame.column(name)
            var kind = Int(expr._nodes[last].integer)
            var boolean_kind = kind == H_ANY or kind == H_ALL
            var mean_kind = kind == H_MEAN
            if (
                s.dtype() != frame.column(expr._nodes[0].text).dtype()
                or (boolean_kind and s.dtype() != DataType.BOOL)
                or (mean_kind and s.dtype() != DataType.INT32)
                or (
                    not boolean_kind
                    and not mean_kind
                    and s.dtype() not in [DataType.INT32, DataType.INT64]
                )
            ):
                return False
            for part in s.chunks():
                if len(part) and not _physical_predicate_buffers(part):
                    return False
    return True


def _output[
    D: DType
](
    scope: Scope,
    a: Series,
    b: Series,
    name: String,
    kind: Int32,
    ignore_nulls: Bool,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var rows = len(a)
    var ctx = scope.context()
    var bytes = checked_mul(rows, size_of[Scalar[D]]() + 1)
    var reservation = _NativeReservation(
        scope, 2 * bytes + 2, owned=bytes + 2, staging=bytes
    )
    var left = _place[D](scope, a, zero_copy)
    var right = _place[D](scope, b, zero_copy)
    var lv = left.validity()
    var rv = right.validity()
    var options = (
        UInt32(Bool(lv)) | (UInt32(Bool(rv)) << 1) | (UInt32(ignore_nulls) << 2)
    )
    var lb = lv.take() if lv else ctx.enqueue_create_buffer[DType.uint8](1)
    var rb = rv.take() if rv else ctx.enqueue_create_buffer[DType.uint8](1)
    var out = ctx.enqueue_create_buffer[D](rows)
    var status = ctx.enqueue_create_buffer[DType.uint8](rows)
    var values = List[Scalar[D]](length=rows, fill=0)
    var flags = List[UInt8](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[horizontal_fields[D]](
            left.values().create_sub_buffer[D](left.value_offset, rows),
            right.values().create_sub_buffer[D](right.value_offset, rows),
            lb,
            rb,
            UInt32(left.validity_bit_offset),
            UInt32(right.validity_bit_offset),
            options,
            kind,
            UInt32(rows),
            out,
            status,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, out, values.unsafe_ptr())
        scope.enqueue_download(ctx, status, flags.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            reservation^,
            left^,
            right^,
            lb^,
            rb^,
            out^,
            status^,
            values^,
            flags^,
        )
        raise error^
    _ = (reservation^, left^, right^, lb^, rb^, out^, status^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    if kind == Int32(H_MEAN):
        var means = List[Float64](capacity=rows)
        var valid = List[Bool](capacity=rows)
        for row in range(rows):
            var flag = flags[row]
            var present = flag == 1 or flag == 3
            var mean = Float64(values[row])
            if flag == 3:
                mean += Float64(0.5)
            means.append(mean)
            valid.append(present)
        var result = Series(name, Column[Float64](means^, valid))
        times.finish_ns += Int(perf_counter_ns()) - started
        return result^
    var valid = List[Bool](capacity=rows)
    for flag in flags:
        if flag == 2:
            raise data_fault("horizontal sum overflow")
        valid.append(flag != 0)
    var column = Series(name, Column[Scalar[D]](values^, valid))
    times.finish_ns += Int(perf_counter_ns()) - started
    return column^


def _boolean_output(
    scope: Scope,
    a: Series,
    b: Series,
    name: String,
    kind: Int32,
    ignore_nulls: Bool,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var owners = List[NativeColumnAny]()
    var left_views = place_packed_bool(
        a, scope, zero_copy and not a.is_chunked(), owners, True
    )
    var right_views = place_packed_bool(
        b, scope, zero_copy and not b.is_chunked(), owners, True
    )
    if len(left_views) != 1 or len(right_views) != 1:
        raise Error("Metal horizontal Boolean upload did not coalesce")
    ref left = left_views[0]
    ref right = right_views[0]
    var rows = len(a)
    var bytes = checked_mul(rows, 2)
    var reservation = _NativeReservation(
        scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
    )
    var ctx = scope.context()
    var output = ctx.enqueue_create_buffer[DType.uint8](rows)
    var status = ctx.enqueue_create_buffer[DType.uint8](rows)
    var values = List[UInt8](length=rows, fill=0)
    var flags = List[UInt8](length=rows, fill=0)
    var options = (
        UInt32(left.nullable)
        | (UInt32(right.nullable) << 1)
        | (UInt32(ignore_nulls) << 2)
    )
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[horizontal_bool_fields](
            left.values,
            right.values,
            left.bits,
            right.bits,
            UInt32(left.value_bit_offset),
            UInt32(right.value_bit_offset),
            UInt32(left.bit_offset),
            UInt32(right.bit_offset),
            options,
            kind,
            UInt32(rows),
            output,
            status,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, values.unsafe_ptr())
        scope.enqueue_download(ctx, status, flags.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            owners^,
            reservation^,
            output^,
            status^,
            values^,
            flags^,
        )
        raise error^
    _ = (owners^, reservation^, output^, status^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var result_values = List[Bool](capacity=rows)
    var valid = List[Bool](capacity=rows)
    for row in range(rows):
        result_values.append(values[row] != 0)
        valid.append(flags[row] != 0)
    var result = Series(name, Column[Bool](result_values^, valid))
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_horizontal_fields(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Horizontal fields require Metal")
    else:
        if not supports_horizontal(region):
            raise Error("Expected direct same-width horizontal fields")
        var frame = row_scan_frame(region, 0)
        if not frame.height():
            var empty = List[Series]()
            for expr in region._plan._nodes[1].exprs:
                var last = len(expr._nodes) - 1
                if Int(expr._nodes[last].integer) == H_MEAN:
                    empty.append(
                        Series(expr._name, Column[Float64](List[Float64]()))
                    )
                else:
                    empty.append(
                        frame.column(expr._nodes[0].text).rename(expr._name)
                    )
            return (DataFrame(empty^), HandoffTimings())
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var columns = List[Series]()
        for expr in region._plan._nodes[1].exprs:
            var left = frame.column(expr._nodes[0].text)
            var last = len(expr._nodes) - 1
            var right = frame.column(expr._nodes[4 if last == 9 else 1].text)
            ref root = expr._nodes[last]
            if Int(root.integer) == H_MEAN:
                columns.append(
                    _output[DType.int32](
                        scope,
                        left,
                        right,
                        expr._name,
                        Int32(root.integer),
                        Bool(root.min_count),
                        zero_copy,
                        times,
                    )
                )
            elif left.dtype() == DataType.BOOL:
                columns.append(
                    _boolean_output(
                        scope,
                        left,
                        right,
                        expr._name,
                        Int32(root.integer),
                        last == 9,
                        zero_copy,
                        times,
                    )
                )
            else:
                comptime widths: Array[DType, 2] = [DType.int32, DType.int64]
                comptime for k in range(2):
                    comptime D = widths[k]
                    if left.dtype() == DataType.of(D):
                        columns.append(
                            _output[D](
                                scope,
                                left,
                                right,
                                expr._name,
                                Int32(root.integer),
                                Bool(root.min_count),
                                zero_copy,
                                times,
                            )
                        )
        var result = DataFrame(columns^)
        scope.mark_success()
        return (result^, times^)
