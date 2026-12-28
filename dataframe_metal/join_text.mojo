"""Reduce a single bounded UTF-8 column to a delimited string."""
from dataframe import LazyFrame, DataFrame, DataType, Series, StringColumn
from dataframe.expr import COL, IMPLODE, LIST_JOIN
from dataframe.lazy import SELECT, SCAN_FRAME
from .row_selection_layout import row_scan_frame
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.join_text import join_rows
from std.time import perf_counter_ns


def plan_join_text(region: LazyFrame) raises -> Bool:
    if len(region._plan._nodes) != 2:
        return False
    ref scan = region._plan._nodes[0]
    ref select = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or select.kind != SELECT
        or select.left != 0
        or len(select.exprs) != 1
    ):
        return False
    ref nodes = select.exprs[0]._nodes
    if (
        len(nodes) != 3
        or nodes[0].op != COL
        or nodes[1].op != IMPLODE
        or nodes[1].left != 0
        or nodes[2].op != LIST_JOIN
        or nodes[2].left != 1
        or nodes[2].integer != 0
        or nodes[2].text.byte_length() > 65536
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if nodes[0].text not in frame.columns() or frame.height() > 65536:
        return False
    var source = frame.column(nodes[0].text)
    if source.dtype() != DataType.STRING:
        return False
    if not len(source):
        return True
    if source.n_chunks() != 1 or not source._data.isa[StringColumn]():
        return False
    ref column = source._data[StringColumn]
    if (
        column._is_view_storage()
        or column._codes
        or column._offsets.repeats()
        or column._bytes.repeats()
        or column._bits.repeats()
    ):
        return False
    var offsets = column.unsafe_offsets().unsafe_offset(
        column.validity_offset()
    )
    var first = Int(offsets[])
    var end = Int(offsets[unsafe_offset=len(source)])
    if first < 0 or end < first or end > len(column._bytes):
        return False
    var size = end - first
    return (
        size + max(0, len(source) - 1) * nodes[2].text.byte_length() <= 8388608
    )


def execute_join_text(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    if not plan_join_text(region):
        raise Error("Unsupported Metal string join")
    ref expr = region._plan._nodes[1].exprs[0]
    var source = row_scan_frame(region, 0).column(expr._nodes[0].text)
    if not len(source):
        return (
            DataFrame([Series(expr._name, StringColumn([""]))]),
            HandoffTimings(),
        )
    ref column = source._data[StringColumn]
    var offsets = column.unsafe_offsets().unsafe_offset(
        column.validity_offset()
    )
    var base = Int(offsets[])
    var size = Int(offsets[unsafe_offset=len(source)]) - base
    var literal = List[UInt8]()
    literal.extend(expr._nodes[2].text.as_bytes())
    var spans = List[UInt32]()
    var total = 0
    for row in range(len(source)):
        if column._valid(row):
            var left = Int(offsets[unsafe_offset=row])
            var length = Int(offsets[unsafe_offset=row + 1]) - left
            if left < base or length < 0 or left + length > base + size:
                raise Error("Invalid string join offsets")
            spans.append(UInt32(left - base))
            spans.append(UInt32(length))
            spans.append(UInt32(total))
            total += length
            if len(spans) > 3:
                total += len(literal)
    var times = HandoffTimings()
    if not total:
        return (DataFrame([Series(expr._name, StringColumn([""]))]), times^)
    comptime if not METAL_TARGET:
        raise Error("String join requires Metal")
    else:
        var started = Int(perf_counter_ns())
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var owned = 4 * len(spans) + max(1, size) + max(1, len(literal)) + total
        var reservation = _NativeReservation(
            scope, owned + total, owned=owned, staging=total
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var rows = ctx.enqueue_create_buffer[DType.uint32](len(spans))
        var data = ctx.enqueue_create_buffer[DType.uint8](max(1, size))
        var sep = ctx.enqueue_create_buffer[DType.uint8](max(1, len(literal)))
        var output = ctx.enqueue_create_buffer[DType.uint8](total)
        var host = List[UInt8](length=total, fill=0)
        var count = len(spans) // 3
        try:
            scope.enqueue_upload(ctx, rows, spans.unsafe_ptr())
            if size:
                scope.enqueue_upload(
                    ctx, data, column.unsafe_bytes().unsafe_offset(base)
                )
            if literal:
                scope.enqueue_upload(ctx, sep, literal.unsafe_ptr())
            times.upload_ns = Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[join_rows](
                rows,
                data,
                sep,
                UInt32(len(literal)),
                UInt32(count),
                output,
                grid_dim=(count + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                source^,
                spans^,
                literal^,
                host^,
                reservation^,
                rows^,
                data^,
                sep^,
                output^,
            )
            raise error^
        _ = (source^, spans^, literal^, rows^, data^, sep^, output^)
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var ends = List[Int64]()
        ends.append(0)
        ends.append(Int64(total))
        var result = StringColumn(
            bytes=host^, offsets=ends^, bits=List[UInt8](), length=1
        )
        _ = reservation^
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (DataFrame([Series(expr._name, result^)]), times^)
