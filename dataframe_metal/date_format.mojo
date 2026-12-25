"""Bounded direct Date strftime/to_string formatting on Metal."""
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import COL, DT_STRFTIME
from dataframe.time.calendar import days_from_civil
from dataframe.storage.string import StringBuilder
from dataframe.text.functions import _end_row
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.date_format_fixed import date_format_fixed
from .accelerator.gpu.reduction_inputs import _place
from .row_selection_layout import row_scan_frame


comptime _YEAR = 256
comptime _YEAR2 = 260
comptime _MONTH = 262
comptime _DAY = 264
comptime _ORDINAL = 266
comptime _WEEKDAY = 269
comptime _DAY_SPACE = 270


@fieldwise_init
struct DateFormatPlan(Copyable, Movable):
    var source: String
    var output: String
    var tokens: List[Int32]
    var width: Int
    var rows: Int


def _append_digits(mut tokens: List[Int32], start: Int, width: Int):
    for i in range(width):
        tokens.append(Int32(start + i))


def _format_tokens(format: String) raises -> List[Int32]:
    var pattern = format if format.byte_length() else String("%Y-%m-%d")
    if pattern.byte_length() > 128:
        raise Error("Date format exceeds direct Metal limit")
    var bytes = pattern.as_bytes()
    var tokens = List[Int32]()
    var pos = 0
    while pos < len(bytes):
        if bytes[pos] != 37:
            tokens.append(Int32(bytes[pos]))
            pos += 1
            continue
        pos += 1
        if pos >= len(bytes):
            raise Error("Incomplete date format directive")
        var directive = bytes[pos]
        pos += 1
        if directive == 37:
            tokens.append(Int32(37))
        elif directive == 89:
            _append_digits(tokens, _YEAR, 4)
        elif directive == 121:
            _append_digits(tokens, _YEAR2, 2)
        elif directive == 109:
            _append_digits(tokens, _MONTH, 2)
        elif directive == 100:
            _append_digits(tokens, _DAY, 2)
        elif directive == 101:
            tokens.append(Int32(_DAY_SPACE))
            tokens.append(Int32(_DAY_SPACE + 1))
        elif directive == 106:
            _append_digits(tokens, _ORDINAL, 3)
        elif directive == 117:
            tokens.append(Int32(_WEEKDAY))
        else:
            raise Error("Unsupported direct date format directive")
        if len(tokens) > 256:
            raise Error("Date format output exceeds direct Metal limit")
    return tokens^


def plan_date_format(region: LazyFrame) raises -> Optional[DateFormatPlan]:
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
    if len(expression._nodes) != 2 or expression._nodes[0].op != COL:
        return None
    ref input = expression._nodes[0]
    ref op = expression._nodes[1]
    if op.op != DT_STRFTIME or op.left != 0 or op.right >= 0:
        return None
    var tokens: List[Int32]
    try:
        tokens = _format_tokens(op.text)
    except:
        return None
    var frame = row_scan_frame(region, 0)
    if input.text not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var source = frame.column(input.text)
    if source.dtype() != DataType.DATE:
        return None
    var earliest = days_from_civil(0, 1, 1)
    var latest = days_from_civil(9999, 12, 31)
    for part in source.chunks():
        if not part._data.isa[Column[Int64]]():
            return None
        ref dates = part._data[Column[Int64]]
        if dates._data.repeats() or dates._bits.repeats():
            return None
        for row in range(len(part)):
            if dates._valid(row):
                var day = dates._get(row)
                if day < earliest or day > latest:
                    return None
    var minimum = checked_add(9, checked_mul(len(tokens), 2))
    minimum = checked_add(minimum, checked_mul(len(tokens), 4))
    var budget = region._plan.device_memory_limit()
    if budget > 0 and budget < minimum:
        return None
    var width = len(tokens)
    return DateFormatPlan(
        input.text.copy(),
        expression._name.copy(),
        tokens^,
        width,
        len(source),
    )


def _format_window(
    scope: Scope,
    chunk: Series,
    plan: DateFormatPlan,
    start_row: Int,
    rows: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var width = plan.width
    var output_bytes = checked_mul(rows, width)
    var token_bytes = checked_mul(width, 4)
    var staging = output_bytes
    var owned = checked_add(output_bytes, token_bytes)
    var reservation = _NativeReservation(
        scope, checked_add(owned, staging), owned=owned, staging=staging
    )
    var input_series = chunk.slice(start_row, rows).with_dtype(DataType.INT64)
    var input = _place[DType.int64](scope, input_series, zero_copy)
    var ctx = scope.context()
    var token_buffer = ctx.enqueue_create_buffer[DType.int32](width)
    var output = ctx.enqueue_create_buffer[DType.uint8](output_bytes)
    var bytes = List[UInt8](length=output_bytes, fill=0)
    var started = Int(perf_counter_ns())
    try:
        scope.enqueue_upload(ctx, token_buffer, plan.tokens.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[date_format_fixed](
            input.values().create_sub_buffer[DType.int64](
                input.value_offset, rows
            ),
            UInt32(rows),
            token_buffer,
            UInt32(width),
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, bytes.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (input^, token_buffer^, output^, bytes^, reservation^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var builder = StringBuilder(rows, output_bytes)
    ref data = input_series._data[Column[Int64]]
    for row in range(rows):
        if not data._valid(row):
            builder.append_null()
        else:
            var first = row * width
            for pos in range(width):
                builder._bytes.append(bytes[first + pos])
            _end_row(builder)
    var result = Series(plan.output, builder^.finish())
    times.finish_ns += Int(perf_counter_ns()) - started
    _ = (input^, token_buffer^, output^, bytes^, reservation^)
    return result^


def execute_date_format(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal Date formatting requires an Apple compilation target"
        )
    else:
        var offered = plan_date_format(region)
        if not offered:
            raise Error("Metal Date formatter did not accept this region")
        var plan = offered.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        var parts = List[Series]()
        if not plan.rows:
            parts.append(Series(plan.output, StringColumn(List[String]())))
            return (DataFrame([Series._from_chunks(parts)]), HandoffTimings())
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
        var bytes_per_row = 9 + plan.width * 2
        var fixed = plan.width * 4
        var window_rows = (
            max(1, (available - fixed) // bytes_per_row) if available
            >= 0 else 65536
        )
        window_rows = min(65536, window_rows)
        if region._plan.device_memory_limit() > 0:
            window_rows = min(
                window_rows,
                max(
                    1,
                    (region._plan.device_memory_limit() - fixed)
                    // bytes_per_row,
                ),
            )
        for chunk in source.chunks():
            var start = 0
            while start < len(chunk):
                var count = min(window_rows, len(chunk) - start)
                parts.append(
                    _format_window(
                        scope, chunk, plan, start, count, zero_copy, times
                    )
                )
                start += count
        started = Int(perf_counter_ns())
        var result = Series._from_chunks(parts)
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (DataFrame([result^]), times^)
