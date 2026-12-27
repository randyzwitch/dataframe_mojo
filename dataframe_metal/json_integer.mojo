"""Bounded JSON integer decoding on Metal."""
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import (
    COL,
    STR_JSON_DECODE,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.json_integer import parse_json_integer
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame
from .text_windows import TextWindow, TEXT_CHAR_LENGTH_WINDOW, text_windows


@fieldwise_init
struct JsonIntegerPlan(Copyable, Movable):
    var source: String
    var output: String


def _supported(raw: Span[UInt8, ImmAnyOrigin]) -> Bool:
    var start = Int(raw[0] == 45) if len(raw) else 0
    # Eighteen digits always fit in signed Int64.
    if len(raw) <= start or len(raw) - start > 18:
        return False
    if raw[start] == 48 and len(raw) > start + 1:
        return False
    for i in range(start, len(raw)):
        if raw[i] < 48 or raw[i] > 57:
            return False
    return True


def plan_json_integer(region: LazyFrame) raises -> Optional[JsonIntegerPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return None
    ref expression = nodes[1].exprs[0]
    ref tree = expression._nodes
    if len(tree) != 2 or tree[0].op != COL:
        return None
    ref root = tree[1]
    if (
        root.op != STR_JSON_DECODE
        or root.left != 0
        or len(root.dtypes) != 1
        or not root.dtypes[0]
        or root.dtypes[0].value() != DataType.INT64
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref source_name = tree[0].text
    if source_name not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var source = frame.column(source_name)
    if source.dtype() != DataType.STRING:
        return None
    for part in source.chunks():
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
        for row in range(len(text)):
            if text.is_valid(row) and not _supported(text._row_bytes(row)):
                return None
    return JsonIntegerPlan(source_name.copy(), expression._name.copy())


def _map_window(
    scope: Scope,
    column: StringColumn,
    plan: JsonIntegerPlan,
    window: TextWindow,
    mut times: HandoffTimings,
) raises -> Series:
    var rows = window.rows
    var offset = column.validity_offset() + window.start
    var offsets = column.unsafe_offsets().unsafe_offset(offset)
    var first = Int(offsets[])
    var last = Int(offsets[unsafe_offset=rows])
    if first < 0 or last < first or last > len(column._bytes):
        raise Error("Invalid string offsets")
    var byte_count = last - first
    var bitmap = (offset % 8 + rows + 7) // 8 if len(column._bits) else 0
    var device_bytes = checked_mul(rows + 1, 8)
    device_bytes = checked_add(device_bytes, max(1, byte_count))
    device_bytes = checked_add(device_bytes, max(1, bitmap))
    device_bytes = checked_add(device_bytes, checked_mul(rows, 8))
    var staging = checked_mul(rows, 17)
    var reservation = _NativeReservation(
        scope,
        checked_add(device_bytes, staging),
        owned=device_bytes,
        staging=staging,
    )
    var ctx = scope.context()
    var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var source = ctx.enqueue_create_buffer[DType.uint8](max(1, byte_count))
    var validity = ctx.enqueue_create_buffer[DType.uint8](max(1, bitmap))
    var matched = ctx.enqueue_create_buffer[DType.int64](rows)
    var ids = List[Int64](length=rows, fill=0)
    var started = Int(perf_counter_ns())
    try:
        ctx.enqueue_copy(starts, offsets)
        if byte_count:
            ctx.enqueue_copy(source, column.unsafe_bytes().unsafe_offset(first))
        if bitmap:
            ctx.enqueue_copy(
                validity, column.unsafe_validity().unsafe_offset(offset // 8)
            )
        scope.record_upload((rows + 1) * 8 + byte_count + bitmap)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[parse_json_integer](
            starts,
            source,
            validity,
            UInt32(offset % 8),
            UInt32(Bool(bitmap)),
            UInt32(rows),
            Int64(byte_count),
            matched,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, matched, ids.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            starts^,
            source^,
            validity^,
            matched^,
            ids^,
            reservation^,
        )
        raise error^
    _ = (starts^, source^, validity^, matched^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](capacity=rows)
    for row in range(rows):
        valid.append(column.is_valid(window.start + row))
    var result = Series(plan.output, Column[Int64](ids^, valid))
    times.finish_ns += Int(perf_counter_ns()) - started
    _ = reservation^
    return result^


def execute_json_integer(
    region: LazyFrame, plan: JsonIntegerPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("JSON decoding requires Metal")
    else:
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        if not len(source):
            return (
                DataFrame(
                    [
                        Series.full_null(
                            plan.output,
                            DataType.INT64,
                            0,
                        )
                    ]
                ),
                HandoffTimings(),
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var info = scope.info()
        var available = max(0, info[2] - info[0]) if info[2] >= 0 else -1
        var windows = List[List[TextWindow]]()
        for part in source.chunks():
            windows.append(
                text_windows(
                    part._data[StringColumn],
                    available,
                    TEXT_CHAR_LENGTH_WINDOW,
                    17,
                )
            )
        var parts = List[Series]()
        var chunk = 0
        for part in source.chunks():
            ref text = part._data[StringColumn]
            for window in windows[chunk]:
                parts.append(_map_window(scope, text, plan, window, times))
            chunk += 1
        started = Int(perf_counter_ns())
        var result = Series._from_chunks(parts)
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (DataFrame([result^]), times^)
