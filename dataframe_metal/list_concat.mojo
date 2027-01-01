"""Gather two Int32 operands into lists on Metal."""
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    ListColumn,
    Series,
)
from dataframe.storage.column import _pack_bits
from .accelerator.gpu.target import MetalContext, METAL_TARGET
from .accelerator.gpu.list_concat import list_concat_int32
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from dataframe.expr import COL, LIST_CONCAT
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.list_transforms import _as_lists
from .row_selection_layout import row_scan_frame


def plan_list_concat(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return False
    ref root = nodes[1]
    if root.kind != SELECT or root.left != 0 or len(root.exprs) != 1:
        return False
    ref tree = root.exprs[0]._nodes
    # list(a, b) first wraps a as a single element. A subsequent
    # LIST_CONCAT appends b whole. Two lists need an extra offset and
    # validity level. Mixed nesting or coercion stays on the CPU.
    var whole = len(tree) == 4
    if not whole and len(tree) != 3:
        return False
    var second = 2 if whole else 1
    if whole and (
        tree[1].op != LIST_CONCAT
        or tree[1].left != 0
        or tree[1].right >= 0
        or tree[1].integer != 1
    ):
        return False
    ref pair = tree[second + 1]
    if (
        pair.op != LIST_CONCAT
        or pair.left != second - 1
        or pair.right != second
        or pair.integer != Int64(whole)
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if frame.height() > 1_048_576:
        return False
    var total = 0
    var lists_seen = 0
    for i in [0, second]:
        if tree[i].op != COL or tree[i].text not in frame.columns():
            return False
        var child = frame.column(tree[i].text)
        if child.is_chunked():
            return False
        if child.dtype().is_list():
            lists_seen += 1
            if (
                child.dtype().inner() != DataType.INT32
                or not child._data.isa[ListColumn]()
            ):
                return False
            ref lists = child._data[ListColumn]
            if lists._offsets.repeats():
                return False
            var elements = lists.child()
            child = elements^
        if (
            child.dtype() != DataType.INT32
            or child.is_chunked()
            or not child._data.isa[Column[Int32]]()
        ):
            return False
        ref physical = child._data[Column[Int32]]
        total += len(child)
        if (
            physical._data.repeats()
            or physical._bits.repeats()
            or total > 4_194_304
        ):
            return False
    return not whole or lists_seen != 1


def _concat_child(
    ctx: MetalContext,
    scope: Scope,
    left: Series,
    right: Series,
    indices: List[Int64],
    child_rows: Int,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    # Either list column can be entirely empty. No child ticket will
    # reference that side, but every Metal binding needs a nonempty buffer.
    var a = left.copy() if len(left) else Series("item", Column[Int32]([0]))
    var b = right.copy() if len(right) else Series("item", Column[Int32]([0]))
    var input = _place[DType.int32](scope, a, zero_copy and len(left) > 0)
    var other = _place[DType.int32](scope, b, zero_copy and len(right) > 0)
    var offset_bytes = checked_mul(len(indices), size_of[Int64]())
    var child_bytes = checked_mul(child_rows, size_of[Int32]())
    var validity_bytes = checked_mul(child_rows, size_of[UInt8]())
    var result_bytes = checked_add(child_bytes, validity_bytes)
    var dummy_validity_bytes = size_of[
        UInt8
    ]() if not input.has_validity() else 0
    var device_bytes = checked_add(
        checked_add(offset_bytes, result_bytes),
        dummy_validity_bytes,
    )
    if not other.has_validity():
        device_bytes = checked_add(device_bytes, 1)
    var staging_bytes = checked_add(offset_bytes, result_bytes)
    var total_bytes = checked_add(device_bytes, staging_bytes)
    var reservation = _NativeReservation(
        scope,
        total_bytes,
        owned=device_bytes,
        staging=staging_bytes,
    )
    var output_offsets = ctx.enqueue_create_buffer[DType.int64](len(indices))
    var output_values = ctx.enqueue_create_buffer[DType.int32](child_rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](child_rows)
    var child_validity = input.validity()
    var child_bits = (
        child_validity.take() if child_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var validity = other.validity()
    var other_bits = validity.take() if validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var host_values = List[Int32](length=child_rows, fill=0)
    var host_validity = List[UInt8](length=child_rows, fill=0)
    try:
        scope.enqueue_upload(ctx, output_offsets, indices.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[list_concat_int32](
            output_offsets,
            input.values(),
            child_bits,
            UInt64(input.value_offset),
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            other.values(),
            other_bits,
            UInt64(other.value_offset),
            UInt64(other.validity_bit_offset),
            UInt32(other.has_validity()),
            UInt32(child_rows),
            output_values,
            output_validity,
            grid_dim=(child_rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(host_values.unsafe_ptr(), output_values)
        ctx.enqueue_copy(host_validity.unsafe_ptr(), output_validity)
        scope.synchronize()
        scope.record_download(result_bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            other^,
            other_bits^,
            output_offsets^,
            output_values^,
            output_validity^,
            child_bits^,
            host_values^,
            host_validity^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](capacity=child_rows)
    for bit in host_validity:
        if bit > 1:
            raise Error("Invalid Metal list concat validity")
        valid.append(bit != 0)
    _ = (
        input^,
        other^,
        other_bits^,
        output_offsets^,
        output_values^,
        output_validity^,
        child_bits^,
        host_validity^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return Series("item", Column[Int32](host_values^, valid^))


def execute_list_concat(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal list concat requires an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        if not plan_list_concat(region):
            raise Error("Metal unsupported [handoff]: list concat")
        ref expr = region._plan._nodes[1].exprs[0]
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        var nested = (
            len(expr._nodes) == 4
            and frame.column(expr._nodes[0].text).dtype().is_list()
        )
        var left = _as_lists(
            frame.column(expr._nodes[0].text), DataType.INT32, rows
        )
        var right = _as_lists(
            frame.column(expr._nodes[len(expr._nodes) - 2].text),
            DataType.INT32,
            rows,
        )
        var offsets = List[Int64]()
        var indices = List[Int64]()
        var parent_valid = List[Bool]()
        offsets.append(0)
        for row in range(rows):
            # In a nested pair, each operand owns one middle slot even
            # when null. Ordinary concat instead nulls the complete row.
            var valid = left._valid(row) and right._valid(row)
            if valid or (nested and left._valid(row)):
                for i in range(left._start(row), left._end(row)):
                    indices.append(Int64(i))
            if nested:
                parent_valid.append(left._valid(row))
                offsets.append(Int64(len(indices)))
            if valid or (nested and right._valid(row)):
                # Negative indices encode the right child, including index zero.
                for i in range(right._start(row), right._end(row)):
                    indices.append(Int64(-1 - i))
            parent_valid.append(right._valid(row) if nested else valid)
            offsets.append(Int64(len(indices)))
        var child_rows = len(indices)
        var timings = HandoffTimings()
        var out_child: Series
        if child_rows == 0:
            out_child = Series("item", Column[Int32]([]))
        else:
            var started = Int(perf_counter_ns())
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var ctx = scope.context()
            timings.context_ns = Int(perf_counter_ns()) - started
            out_child = _concat_child(
                ctx,
                scope,
                left.child(),
                right.child(),
                indices,
                child_rows,
                zero_copy,
                timings,
            )
            scope.mark_success()
        var parent_bits = _pack_bits(parent_valid)
        var lists = ListColumn(offsets^, out_child^, parent_bits^)
        if nested:
            # Each outer row is a present pair, even [null, null].
            var outer = List[Int64](capacity=rows + 1)
            for row in range(rows + 1):
                outer.append(Int64(2 * row))
            return (
                DataFrame(
                    [
                        Series(
                            expr._name,
                            ListColumn(outer^, Series("item", lists^)),
                        )
                    ],
                    height=rows,
                ),
                timings^,
            )
        var output = Series(expr._name, lists^)
        return (DataFrame([output^], height=rows), timings^)
