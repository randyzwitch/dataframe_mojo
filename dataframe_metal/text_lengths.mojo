"""Direct one-expression Metal string length, binary size and byte projection."""
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import COL, STR_LEN_CHARS, STR_LEN_BYTES, BIN_SIZE, BIN_GET
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.faults import data_fault
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.text_lengths import text_lengths
from .accelerator.gpu.reduction_inputs import HandoffTimings
from std.time import perf_counter_ns
from dataframe.storage.column import _copy_validity
from .row_selection_layout import row_scan_frame
from .text_windows import (
    TEXT_BYTE_LENGTH_WINDOW,
    TEXT_CHAR_LENGTH_WINDOW,
    TextWindow,
    text_windows,
)


@fieldwise_init
struct TextLengthPlan(Copyable, Movable):
    var source: String
    var output: String
    var op: Int
    var index: Int64
    var null_on_oob: Bool


def plan_text_length(region: LazyFrame) raises -> Optional[TextLengthPlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref select = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or select.kind != SELECT
        or select.left != 0
        or len(select.exprs) != 1
    ):
        return None
    ref expr = select.exprs[0]
    if len(expr._nodes) != 2:
        return None
    ref source = expr._nodes[0]
    ref root = expr._nodes[1]
    if source.op != COL or root.left != 0 or root.right >= 0:
        return None
    var binary = root.op == BIN_GET or (
        root.op == BIN_SIZE and root.text == "b"
    )
    if not binary and root.op not in [STR_LEN_CHARS, STR_LEN_BYTES]:
        return None
    var frame = row_scan_frame(region, 0)
    if (
        source.text not in frame.columns()
        or not frame.height()
        or frame.height() >= Int(Int32.max)
    ):
        return None
    var dtype = frame.column(source.text).dtype()
    if dtype != (DataType.BINARY if binary else DataType.STRING):
        return None
    for part in frame.column(source.text).chunks():
        if not part._data.isa[StringColumn]():
            return None
        ref text = part._data[StringColumn]
        if (
            text._is_view_storage()
            or text._codes
            or text._offsets.repeats()
            or text._bytes.repeats()
            or text._bits.repeats()
        ):
            return None
    return TextLengthPlan(
        source.text.copy(),
        expr._name.copy(),
        root.op,
        root.integer,
        root.min_count == 1,
    )


def _lengths(
    scope: Scope,
    column: StringColumn,
    plan: TextLengthPlan,
    mut times: HandoffTimings,
    row_start: Int,
    row_count: Int,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("Text length requires Metal")
    else:
        var started = Int(perf_counter_ns())
        var rows = row_count
        var offset = column.validity_offset() + row_start
        var offsets = column.unsafe_offsets().unsafe_offset(offset)
        var first = Int(offsets[])
        var last = Int(offsets[unsafe_offset=rows])
        if first < 0 or last < first or last > len(column._bytes):
            raise Error("Invalid string offsets")
        var characters = plan.op == STR_LEN_CHARS
        # Byte-length queries never upload the payload.
        var count = last - first if characters or plan.op == BIN_GET else 0
        var device = checked_add(checked_mul(2 * rows + 1, 8), max(1, count))
        var staging = checked_mul(rows, 8)
        var reservation = _NativeReservation(
            scope, checked_add(device, staging), owned=device, staging=staging
        )
        var ctx = scope.context()
        var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var data = ctx.enqueue_create_buffer[DType.uint8](max(1, count))
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var result = List[Int64](length=rows, fill=0)
        try:
            ctx.enqueue_copy(starts, offsets)
            if count:
                ctx.enqueue_copy(
                    data, column.unsafe_bytes().unsafe_offset(first)
                )
            scope.record_upload((rows + 1) * 8 + count)
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[text_lengths](
                starts,
                data,
                UInt32(rows),
                UInt32(characters),
                UInt32(plan.op == BIN_GET),
                plan.index,
                Int64(last - first),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, result.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (starts^, data^, output^, result^, reservation^)
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        _ = (starts^, data^, output^, reservation^)
        if Int64(-1) in result:
            raise Error("Invalid string row offsets")
        if plan.op == BIN_GET:
            # The device uses -2 for out-of-bounds, distinct from a malformed
            # offset (-1) and all 256 bytes. Null inputs never raise.
            var values = List[UInt8](length=rows, fill=0)
            var valid = List[Bool](length=rows, fill=False)
            for i in range(rows):
                if not column._valid(row_start + i):
                    continue
                if result[i] == -2:
                    if plan.null_on_oob:
                        continue
                    raise data_fault(
                        "bin.get index is out of bounds; use null_on_oob=True to get"
                        " null instead"
                    )
                values[i] = UInt8(result[i])
                valid[i] = True
            var bytes = Series(plan.output, Column[UInt8](values^, valid))
            times.finish_ns += Int(perf_counter_ns()) - started
            return bytes^
        var bits = _copy_validity(column._bits[], offset, rows)
        var answer: Series
        if plan.op == BIN_SIZE:
            var sizes = List[UInt32](capacity=rows)
            for n in result:
                sizes.append(UInt32(n))
            answer = Series(
                plan.output, Column[UInt32](values=sizes^, bits=bits^)
            )
        else:
            answer = Series(
                plan.output, Column[Int64](values=result^, bits=bits^)
            )
        times.finish_ns += Int(perf_counter_ns()) - started
        return answer^


def execute_text_length(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    var matched = plan_text_length(region)
    if not matched:
        raise Error("Metal text length did not accept this region")
    var plan = matched.take()
    var source = row_scan_frame(region, 0).column(plan.source)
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
    var windows = List[List[TextWindow]]()
    var memory = scope.info()
    var available = max(0, memory[2] - memory[0]) if memory[2] >= 0 else -1
    var mode = (
        TEXT_CHAR_LENGTH_WINDOW if plan.op
        in [STR_LEN_CHARS, BIN_GET] else TEXT_BYTE_LENGTH_WINDOW
    )
    for part in source.chunks():
        windows.append(text_windows(part._data[StringColumn], available, mode))
    var chunk = 0
    for part in source.chunks():
        for window in windows[chunk]:
            parts.append(
                _lengths(
                    scope,
                    part._data[StringColumn],
                    plan,
                    times,
                    window.start,
                    window.rows,
                )
            )
        chunk += 1
    var result = DataFrame([Series._from_chunks(parts)])
    scope.mark_success()
    return (result^, times^)
