"""Direct literal replacement using device match starts and host byte assembly."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn
from dataframe.storage.string import StringBuilder
from dataframe.text.functions import _end_row
from dataframe.text.regex_adapter import is_literal_pattern
from dataframe.expr import COL, STR_REPLACE, STR_REPLACE_ROWS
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
from .accelerator.gpu.text_replace import literal_replace_starts
from .row_selection_layout import row_scan_frame
from .row_text import _bounded_strings
from .text_windows import TextWindow, TEXT_CASE_WINDOW, text_windows


@fieldwise_init
struct TextReplacePlan(Copyable, Movable):
    var source: String
    var output: String
    var pattern: List[UInt8]
    var replacement: String
    var limit: Int64
    var value_column: Optional[String]
    var value_width: Int


def plan_text_replace(region: LazyFrame) raises -> Optional[TextReplacePlan]:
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
    if len(tree) not in [2, 3] or tree[0].op != COL:
        return None
    ref root = tree[len(tree) - 1]
    var per_row = len(tree) == 3
    if per_row:
        if root.op != STR_REPLACE_ROWS or root.right != 1 or tree[1].op != COL:
            return None
    elif root.op != STR_REPLACE or root.right >= 0:
        return None
    if (
        root.left != 0
        or not root.text.byte_length()
        or root.text.byte_length() > 256
        or root.text2.byte_length() > 256
        or (root.min_count != 1 and not is_literal_pattern(root.text))
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref name = tree[0].text
    if name not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var value_column = Optional[String]()
    var value_width = root.text2.byte_length()
    if per_row:
        if tree[1].text not in frame.columns():
            return None
        var values = frame.column(tree[1].text)
        if not _bounded_strings(values, 256):
            return None
        value_column = tree[1].text.copy()
        # Use the largest actual value to bound expansion.
        for part in values.chunks():
            if not len(part):
                continue
            ref column = part._data[StringColumn]
            var offsets = column.unsafe_offsets().unsafe_offset(
                column.validity_offset()
            )
            for i in range(len(part)):
                value_width = max(
                    value_width,
                    Int(
                        offsets[unsafe_offset=i + 1] - offsets[unsafe_offset=i]
                    ),
                )
    var source = frame.column(name)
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
            or text._bits.repeats()
            or text._bytes.repeats()
        ):
            return None
    var pattern = List[UInt8]()
    pattern.extend(root.text.as_bytes())
    return TextReplacePlan(
        name.copy(),
        expression._name.copy(),
        pattern^,
        root.text2.copy(),
        root.integer,
        value_column^,
        value_width,
    )


def _replace_window(
    scope: Scope,
    column: StringColumn,
    plan: TextReplacePlan,
    mut times: HandoffTimings,
    values: Optional[StringColumn] = None,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("Literal replacement requires Metal")
    else:
        var started = Int(perf_counter_ns())
        var rows = len(column)
        var offsets = column.unsafe_offsets().unsafe_offset(
            column.validity_offset()
        )
        var first = Int(offsets[])
        var last = Int(offsets[unsafe_offset=rows])
        if first < 0 or last < first or last > len(column._bytes):
            raise Error("Invalid replacement byte span")
        var count = last - first
        var width = len(plan.pattern)
        var owned = checked_add(
            checked_add(
                checked_mul(rows + 1, 8), checked_mul(max(1, count), 2)
            ),
            width,
        )
        var reservation = _NativeReservation(
            scope, checked_add(owned, count), owned=owned, staging=count
        )
        var ctx = scope.context()
        var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var data = ctx.enqueue_create_buffer[DType.uint8](max(1, count))
        var needle = ctx.enqueue_create_buffer[DType.uint8](width)
        var flags = ctx.enqueue_create_buffer[DType.uint8](max(1, count))
        var host = List[UInt8](length=count, fill=0)
        try:
            ctx.enqueue_copy(starts, offsets)
            if count:
                ctx.enqueue_copy(
                    data, column.unsafe_bytes().unsafe_offset(first)
                )
            ctx.enqueue_copy(needle, plan.pattern.unsafe_ptr())
            scope.record_upload((rows + 1) * 8 + count + width)
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[literal_replace_starts](
                starts,
                data,
                needle,
                UInt32(rows),
                UInt32(width),
                plan.limit,
                Int64(count),
                flags,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            if count:
                scope.enqueue_download(ctx, flags, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (starts^, data^, needle^, flags^, host^, reservation^)
            raise error^
        _ = (starts^, data^, needle^, flags^, reservation^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var result = StringBuilder(rows, count)
        var replacement = plan.replacement.as_bytes()
        for i in range(rows):
            if not column.is_valid(i) or (
                values and not values.value().is_valid(i)
            ):
                result.append_null()
                continue
            var row = column._row_bytes(i)
            var base = Int(offsets[unsafe_offset=i]) - first
            var copied = 0
            for at in range(len(row)):
                if host[base + at]:
                    result._bytes.extend(row[copied:at])
                    if values:
                        result._bytes.extend(values.value()._row_bytes(i))
                    else:
                        result._bytes.extend(replacement)
                    copied = at + width
            result._bytes.extend(row[copied : len(row)])
            _end_row(result)
        var answer = Series(plan.output, result^.finish())
        times.finish_ns += Int(perf_counter_ns()) - started
        return answer^


def execute_text_replace(
    region: LazyFrame, plan: TextReplacePlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    var frame = row_scan_frame(region, 0)
    var source = frame.column(plan.source)
    if not len(source):
        return (
            DataFrame([Series(plan.output, StringColumn(List[String]()))]),
            HandoffTimings(),
        )
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var times = HandoffTimings()
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var memory = scope.info()
    var available = max(0, memory[2] - memory[0]) if memory[2] >= 0 else -1
    var width = len(plan.pattern)
    # TEXT_CASE_WINDOW accounts for offsets, input, one byte flag per
    # source byte and its staging copy. Reserve the pattern separately.
    if available >= 0:
        available = max(0, available - width)
    # Bound even a dense expansion to at most 1 MiB of output payload
    # per window. The final Series can contain many such chunks.
    var growth = max(1, (plan.value_width + width - 1) // width)
    var cap = 3 * (1048576 // growth)
    available = min(available, cap) if available >= 0 else cap
    # Skip every launch if any later chunk has an indivisible oversized row.
    var windows = List[List[TextWindow]]()
    for part in source.chunks():
        windows.append(
            text_windows(part._data[StringColumn], available, TEXT_CASE_WINDOW)
        )
    var values = List[Series]()
    if plan.value_column:
        values = frame.column(plan.value_column.value()).chunks()
    var index = 0
    var offset = 0
    var parts = List[Series]()
    var chunk = 0
    for part in source.chunks():
        for window in windows[chunk]:
            # A replacement chunk may end in the middle of a source
            # window. Split there without copying or rechunking either side.
            var consumed = 0
            while consumed < window.rows:
                var rows = window.rows - consumed
                var replacement = Optional[StringColumn]()
                if plan.value_column:
                    while offset == len(values[index]):
                        index += 1
                        offset = 0
                    rows = min(rows, len(values[index]) - offset)
                    replacement = (
                        values[index]._data[StringColumn].slice(offset, rows)
                    )
                    offset += rows
                var portion = part._data[StringColumn].slice(
                    window.start + consumed, rows
                )
                parts.append(
                    _replace_window(scope, portion, plan, times, replacement)
                )
                consumed += rows
        chunk += 1
    var result = DataFrame([Series._from_chunks(parts)])
    scope.mark_success()
    return (result^, times^)
