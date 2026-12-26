"""Bounded native execution for direct fixed-width Array.dot projections."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.array_dot import array_dot
from .array_dot_plan import ArrayDotPlan, plan_array_dot
from .accelerator.faults import data_fault
from .row_selection_layout import row_scan_frame


def _dot_rows(width: Int, budget: Int) raises -> Int:
    # Both inputs and bitmaps, plus the widest result, status and
    # staging space. Narrow further when the caller supplies a budget.
    var per_row = checked_add(checked_mul(width, 20), 20)
    var cap = min(65536, 1048576 // width)
    if budget < 0:
        return cap
    return max(1, min(cap, budget // per_row))


def _dot_window[
    D: DType, R: DType
](
    scope: Scope,
    lists: ListColumn,
    other: ListColumn,
    plan: ArrayDotPlan,
    start: Int,
    rows: Int,
    zero_copy: Bool,
) raises -> Series:
    var elements = checked_mul(rows, plan.width)
    var payload = checked_mul(rows, 9 if R == DType.int64 else 5)
    var owned = checked_add(payload, 1)
    var reservation = _NativeReservation(
        scope, checked_add(owned, payload), owned=owned, staging=payload
    )
    var left_values = lists.child().slice(lists._start(start), elements)
    var right_values = other.child().slice(other._start(start), elements)
    var left_native = _place[D](scope, left_values, zero_copy)
    var right_native = _place[D](scope, right_values, zero_copy)
    var ctx = scope.context()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var output = ctx.enqueue_create_buffer[R](rows)
    var status = ctx.enqueue_create_buffer[DType.uint8](rows)
    var host = List[Scalar[R]](length=rows, fill=0)
    var flags = List[UInt8](length=rows, fill=0)
    var left_bits = left_native.validity()
    var right_bits = right_native.validity()
    var left_bitmap = left_bits.take() if left_bits else empty.copy()
    var right_bitmap = right_bits.take() if right_bits else empty.copy()
    try:
        ctx.enqueue_function[array_dot[D, R]](
            left_native.values(),
            right_native.values(),
            left_bitmap,
            right_bitmap,
            UInt64(left_native.value_offset),
            UInt64(right_native.value_offset),
            UInt64(left_native.validity_bit_offset),
            UInt64(right_native.validity_bit_offset),
            UInt32(left_native.has_validity()),
            UInt32(right_native.has_validity()),
            UInt32(rows),
            UInt32(plan.width),
            output,
            status,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.enqueue_download(ctx, status, flags.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            left_values^,
            right_values^,
            left_native^,
            right_native^,
            empty^,
            output^,
            status^,
            host^,
            flags^,
            left_bits^,
            right_bits^,
            left_bitmap^,
            right_bitmap^,
            reservation^,
        )
        raise error^
    var valid = List[Bool](capacity=rows)
    for row in range(rows):
        if (
            flags[row] != 1
            and lists._valid(start + row)
            and other._valid(start + row)
        ):
            raise data_fault("Array.dot needs checked CPU evaluation")
        valid.append(lists._valid(start + row) and other._valid(start + row))
    var result = Series(plan.output.copy(), Column[Scalar[R]](host^, valid))
    _ = (
        left_values^,
        right_values^,
        left_native^,
        right_native^,
        empty^,
        output^,
        status^,
        flags^,
        left_bits^,
        right_bits^,
        left_bitmap^,
        right_bitmap^,
        reservation^,
    )
    return result^


def execute_array_dot(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal Array.dot requires an Apple target")
    else:
        var accepted = plan_array_dot(region)
        if not accepted:
            raise Error("Metal unsupported Array.dot projection")
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var left = frame.column(plan.left).list_column()
        var right = frame.column(plan.right).list_column()
        var rows = frame.height()
        var times = HandoffTimings()
        var dtype = (
            DataType.INT64 if plan.dtype == DataType.INT32 else DataType.FLOAT32
        )
        if not rows:
            return (
                DataFrame([Series.full_null(plan.output, dtype, 0)]),
                times^,
            )
        var budget = region._plan.device_memory_limit()
        var window_rows = _dot_rows(plan.width, budget)
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=budget,
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var parts = List[Series]()
        started = Int(perf_counter_ns())
        var cursor = 0
        while cursor < rows:
            var count = min(window_rows, rows - cursor)
            if plan.dtype == DataType.INT32:
                parts.append(
                    _dot_window[DType.int32, DType.int64](
                        scope,
                        left,
                        right,
                        plan,
                        cursor,
                        count,
                        zero_copy and budget < 0,
                    )
                )
            else:
                parts.append(
                    _dot_window[DType.float32, DType.float32](
                        scope,
                        left,
                        right,
                        plan,
                        cursor,
                        count,
                        zero_copy and budget < 0,
                    )
                )
            cursor += count
        times.kernel_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (DataFrame([Series._from_chunks(parts)], height=rows), times^)
