"""Standalone horizontal features with checked signed addition."""
from std.sys import size_of
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, HORIZONTAL, HORIZONTAL_ARGS, H_SUM, H_MIN, H_MAX
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.horizontal_fields import horizontal_fields
from .accelerator.gpu.typed_storage import _NativeReservation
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
        if (
            len(args) != 4
            or args[3].op != HORIZONTAL
            or args[3].left != 2
            or args[2].op != HORIZONTAL_ARGS
            or args[2].left != 0
            or args[2].right != 1
            or args[0].op != COL
            or args[1].op != COL
            or Int(args[3].integer) not in [H_MIN, H_MAX, H_SUM]
            or expr._name in names
        ):
            return False
        names.append(expr._name.copy())
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return False
    for expr in nodes[1].exprs:
        for i in range(2):
            ref name = expr._nodes[i].text
            if name not in frame.columns():
                return False
            var s = frame.column(name)
            if (
                s.dtype() not in [DataType.INT32, DataType.INT64]
                or s.dtype() != frame.column(expr._nodes[0].text).dtype()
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
    var valid = List[Bool](capacity=rows)
    for flag in flags:
        if flag == 2:
            raise data_fault("horizontal sum overflow")
        valid.append(flag != 0)
    var column = Series(name, Column[Scalar[D]](values^, valid))
    times.finish_ns += Int(perf_counter_ns()) - started
    return column^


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
            var right = frame.column(expr._nodes[1].text)
            ref root = expr._nodes[3]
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
