"""Bounded direct StringColumn SQL LIKE on Metal for UTF-8 patterns and rows."""
from std.time import perf_counter_ns
from dataframe import (
    BoolColumn,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import COL, STR_LIKE
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.text_like import utf8_like
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame
from .text_windows import TextWindow, UTF8_FILTER_WINDOW, text_windows


@fieldwise_init
struct TextLikePlan(Copyable, Movable):
    var source: String
    var output: String
    var pattern: List[UInt8]
    var rows: Int


def plan_text_like(region: LazyFrame) raises -> Optional[TextLikePlan]:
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
    ref expr = select.exprs[0]
    if len(expr._nodes) != 2 or expr._nodes[0].op != COL:
        return None
    ref input = expr._nodes[0]
    ref operation = expr._nodes[1]
    if operation.op != STR_LIKE or operation.left != 0 or operation.right >= 0:
        return None
    var needle = operation.text.as_bytes()
    if len(needle) > 128:
        return None
    var frame = row_scan_frame(region, 0)
    if input.text not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var source = frame.column(input.text)
    if source.dtype() != DataType.STRING:
        return None
    for part in source.chunks():
        if not len(part):
            continue
        if not part._data.isa[StringColumn]():
            return None
        ref strings = part._data[StringColumn]
        if (
            strings._is_view_storage()
            or strings._codes
            or strings._offsets.repeats()
            or strings._bytes.repeats()
            or strings._bits.repeats()
        ):
            return None
    var pattern = List[UInt8]()
    pattern.extend(needle)
    return TextLikePlan(
        input.text.copy(), expr._name.copy(), pattern^, len(source)
    )


def _match_window(
    scope: Scope,
    column: StringColumn,
    plan: TextLikePlan,
    row_start: Int,
    rows: Int,
    mut times: HandoffTimings,
) raises -> Tuple[List[Bool], List[Bool]]:
    if not rows:
        return (List[Bool](), List[Bool]())
    var offset = column.validity_offset() + row_start
    var offsets = column.unsafe_offsets().unsafe_offset(offset)
    var first = Int(offsets[])
    var last = Int(offsets[unsafe_offset=rows])
    if first < 0 or last < first or last > len(column._bytes):
        raise Error("Invalid string offsets")
    var byte_count = last - first
    var bit_offset = offset % 8
    var bitmap = (rows + bit_offset + 7) // 8 if len(column._bits) else 0
    var device = checked_mul(rows + 1, 8)
    device = checked_add(device, max(1, byte_count))
    device = checked_add(device, max(1, bitmap))
    device = checked_add(device, max(1, len(plan.pattern)))
    device = checked_add(device, rows)
    var staging = checked_mul(rows, 3)
    var reservation = _NativeReservation(
        scope, checked_add(device, staging), owned=device, staging=staging
    )
    var ctx = scope.context()
    var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var data = ctx.enqueue_create_buffer[DType.uint8](max(1, byte_count))
    var valid = ctx.enqueue_create_buffer[DType.uint8](max(1, bitmap))
    var pattern = ctx.enqueue_create_buffer[DType.uint8](
        max(1, len(plan.pattern))
    )
    var flags = ctx.enqueue_create_buffer[DType.uint8](rows)
    var values = List[Bool](length=rows, fill=False)
    var validity = List[Bool](length=rows, fill=False)
    var device_values = List[UInt8](length=rows, fill=0)
    var started = Int(perf_counter_ns())
    try:
        ctx.enqueue_copy(starts, offsets)
        if byte_count:
            ctx.enqueue_copy(data, column.unsafe_bytes().unsafe_offset(first))
        if bitmap:
            ctx.enqueue_copy(
                valid, column.unsafe_validity().unsafe_offset(offset // 8)
            )
        if len(plan.pattern):
            ctx.enqueue_copy(pattern, plan.pattern.unsafe_ptr())
        scope.record_upload(
            (rows + 1) * 8 + byte_count + bitmap + len(plan.pattern)
        )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[utf8_like](
            starts,
            data,
            valid,
            UInt32(bit_offset),
            UInt32(Bool(bitmap)),
            pattern,
            UInt32(len(plan.pattern)),
            UInt32(rows),
            Int64(byte_count),
            flags,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, flags, device_values.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            starts^,
            data^,
            valid^,
            pattern^,
            flags^,
            device_values^,
            values^,
            validity^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    for row in range(rows):
        values[row] = device_values[row] != 0
        validity[row] = column._valid(row_start + row)
    _ = (
        starts^,
        data^,
        valid^,
        pattern^,
        flags^,
        device_values^,
        reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return (values^, validity^)


def execute_text_like(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal LIKE requires an Apple compilation target")
    else:
        var offered = plan_text_like(region)
        if not offered:
            raise Error("Metal LIKE did not accept this region")
        var plan = offered.take()
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var source = row_scan_frame(region, 0).column(plan.source)
        var info = scope.info()
        var available = max(0, info[2] - info[0]) if info[2] >= 0 else -1
        var windows = List[List[TextWindow]]()
        for part in source.chunks():
            windows.append(
                text_windows(
                    part._data[StringColumn],
                    available,
                    UTF8_FILTER_WINDOW,
                    len(plan.pattern),
                )
            )
        var values = List[Bool]()
        var validity = List[Bool]()
        var chunk = 0
        for part in source.chunks():
            ref text = part._data[StringColumn]
            for window in windows[chunk]:
                var matched, valid_rows = _match_window(
                    scope, text, plan, window.start, window.rows, times
                )
                values.extend(matched^)
                validity.extend(valid_rows^)
            chunk += 1
        started = Int(perf_counter_ns())
        var result = DataFrame(
            [Series(plan.output, BoolColumn(values^, validity))]
        )
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (result^, times^)
