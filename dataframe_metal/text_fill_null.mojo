"""Literal UTF-8 fill_null with bounded Metal byte-copy windows."""
from std.time import perf_counter_ns
from dataframe import (
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import COL, FILL_NULL, LIT_STRING
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.planning.model import WITH_COLUMNS
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.text_fill_null import fill_null_utf8
from .row_selection_layout import row_scan_frame
from .text_windows import TextWindow, TEXT_FILL_NULL_WINDOW, text_windows


comptime _MAX_FILL_LITERAL_BYTES = 1_048_576
comptime _MAX_FILL_OUTPUT_BYTES = 67_108_864
comptime _MAX_FILL_ROWS = 1_000_000
comptime _TEXT_FILL_WINDOW_OUTPUT_CAP = 1_048_576


@fieldwise_init
struct TextFillNullPlan(Copyable, Movable):
    var sources: List[String]
    var outputs: List[String]
    var column_names: List[String]
    var literal: String
    var select_only: Bool
    var rows: Int
    var output_bytes: Int


def _fill_expr(
    expression: Expr,
) raises -> Optional[Tuple[String, String, String]]:
    ref tree = expression._nodes
    if (
        len(tree) != 3
        or tree[0].op != COL
        or tree[1].op != LIT_STRING
        or tree[2].op != FILL_NULL
        or tree[2].left != 0
        or tree[2].right != 1
    ):
        return None
    return (tree[0].text.copy(), expression._name.copy(), tree[1].text.copy())


def plan_text_fill_null(region: LazyFrame) raises -> Optional[TextFillNullPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].left != 0
    ):
        return None
    var select_only = nodes[1].kind == SELECT
    if select_only:
        if len(nodes[1].exprs) != 1:
            return None
    elif nodes[1].kind != WITH_COLUMNS or len(nodes[1].exprs) == 0:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max) or (
        not select_only and frame.height() > _MAX_FILL_ROWS
    ):
        return None
    var sources = List[String](capacity=len(nodes[1].exprs))
    var outputs = List[String](capacity=len(nodes[1].exprs))
    var literal = String()
    for expression in nodes[1].exprs:
        var matched = _fill_expr(expression)
        if not matched:
            return None
        var source_name = matched.value()[0]
        var output_name = matched.value()[1]
        var next_literal = matched.value()[2]
        if source_name not in frame.columns():
            return None
        if not select_only and output_name != source_name:
            return None
        if source_name in sources or output_name in outputs:
            return None
        if len(sources) and next_literal != literal:
            return None
        literal = next_literal.copy()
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
                or text._bits.repeats()
                or text._bytes.repeats()
            ):
                return None
        sources.append(source_name^)
        outputs.append(output_name^)
    var width = literal.byte_length()
    if width > _MAX_FILL_LITERAL_BYTES:
        return None
    if checked_mul(frame.height(), width) > _MAX_FILL_OUTPUT_BYTES:
        return None
    # Preserve direct projection limits. For multi-column fills bound the
    # aggregate from chunk offsets without scanning values during planning.
    var output_bytes = 0
    if not select_only:
        for source_name in sources:
            var source = frame.column(source_name)
            for part in source.chunks():
                ref text = part._data[StringColumn]
                if not len(part):
                    continue
                var offsets = text.unsafe_offsets().unsafe_offset(
                    text.validity_offset()
                )
                var size = Int(offsets[unsafe_offset=len(part)] - offsets[])
                if size < 0:
                    return None
                var bound = checked_add(size, checked_mul(len(part), width))
                if output_bytes > _MAX_FILL_OUTPUT_BYTES - bound:
                    return None
                output_bytes += bound
    return TextFillNullPlan(
        sources^,
        outputs^,
        frame.columns(),
        literal^,
        select_only,
        frame.height(),
        output_bytes,
    )


def _fill_window(
    scope: Scope,
    column: StringColumn,
    output_name: String,
    literal: String,
    mut times: HandoffTimings,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("String fill_null requires Metal")
    else:
        var started = Int(perf_counter_ns())
        var rows = len(column)
        var row_offset = column.validity_offset()
        var source_offsets = column.unsafe_offsets().unsafe_offset(row_offset)
        var first = Int(source_offsets[])
        var last = Int(source_offsets[unsafe_offset=rows])
        if first < 0 or last < first or last > len(column._bytes):
            raise Error("Invalid string fill offsets")
        var input_bytes = last - first
        var has_validity = len(column._bits) != 0
        var bit_offset = row_offset % 8
        var bitmap_bytes = (bit_offset + rows + 7) // 8 if has_validity else 0
        var fill_bytes = literal.as_bytes()
        var offsets = List[Int64](capacity=rows + 1)
        offsets.append(0)
        var output_bytes = 0
        for row in range(rows):
            var size = Int(source_offsets[unsafe_offset=row + 1]) - Int(
                source_offsets[unsafe_offset=row]
            ) if column._valid(row) else len(fill_bytes)
            if size < 0 or output_bytes > Int.max - size:
                raise Error("Invalid string fill output size")
            output_bytes += size
            offsets.append(Int64(output_bytes))
        var offsets_bytes = checked_mul(rows + 1, 8)
        var bitmap_size = max(1, bitmap_bytes)
        var output_size = max(1, output_bytes)
        var owned = checked_add(
            checked_mul(offsets_bytes, 2),
            checked_add(
                max(1, input_bytes),
                checked_add(
                    bitmap_size,
                    checked_add(max(1, len(fill_bytes)), output_size),
                ),
            ),
        )
        var staging = checked_add(output_size, offsets_bytes)
        var reservation = _NativeReservation(
            scope, checked_add(owned, staging), owned=owned, staging=staging
        )
        var ctx = scope.context()
        var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var output_starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var data = ctx.enqueue_create_buffer[DType.uint8](max(1, input_bytes))
        var validity = ctx.enqueue_create_buffer[DType.uint8](bitmap_size)
        var fill = ctx.enqueue_create_buffer[DType.uint8](
            max(1, len(fill_bytes))
        )
        var result_bytes = ctx.enqueue_create_buffer[DType.uint8](output_size)
        var host_bytes = List[UInt8](length=output_bytes, fill=0)
        try:
            ctx.enqueue_copy(starts, source_offsets)
            ctx.enqueue_copy(output_starts, offsets.unsafe_ptr())
            if input_bytes:
                ctx.enqueue_copy(
                    data, column.unsafe_bytes().unsafe_offset(first)
                )
            if bitmap_bytes:
                ctx.enqueue_copy(
                    validity,
                    column.unsafe_validity().unsafe_offset(row_offset // 8),
                )
            if len(fill_bytes):
                ctx.enqueue_copy(fill, fill_bytes.unsafe_ptr())
            scope.record_upload(
                checked_add(
                    checked_mul(offsets_bytes, 2),
                    checked_add(
                        input_bytes, checked_add(bitmap_bytes, len(fill_bytes))
                    ),
                )
            )
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[fill_null_utf8](
                starts,
                data,
                validity,
                fill,
                output_starts,
                UInt32(rows),
                UInt32(bit_offset),
                UInt32(has_validity),
                UInt32(len(fill_bytes)),
                Int64(input_bytes),
                Int64(output_bytes),
                result_bytes,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            if output_bytes:
                scope.enqueue_download(
                    ctx, result_bytes, host_bytes.unsafe_ptr()
                )
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                starts^,
                output_starts^,
                data^,
                validity^,
                fill^,
                result_bytes^,
                host_bytes^,
                offsets^,
                reservation^,
            )
            raise error^
        _ = (
            starts^,
            output_starts^,
            data^,
            validity^,
            fill^,
            result_bytes^,
            reservation^,
        )
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var result = Series(
            output_name,
            StringColumn(
                bytes=host_bytes^,
                offsets=offsets^,
                bits=List[UInt8](),
                length=rows,
            ),
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        return result^


def _fill_source(
    scope: Scope,
    source: Series,
    output_name: String,
    literal: String,
    available: Int,
    mut times: HandoffTimings,
) raises -> Series:
    if not len(source):
        return Series(output_name, StringColumn(List[String]()))
    var windows = List[List[TextWindow]]()
    for part in source.chunks():
        windows.append(
            text_windows(
                part._data[StringColumn],
                available,
                TEXT_FILL_NULL_WINDOW,
                literal.byte_length(),
            )
        )
    var parts = List[Series]()
    var chunk = 0
    for part in source.chunks():
        for window in windows[chunk]:
            var portion = part._data[StringColumn].slice(
                window.start, window.rows
            )
            parts.append(
                _fill_window(scope, portion, output_name, literal, times)
            )
        chunk += 1
    return Series._from_chunks(parts).rename(output_name)


def execute_text_fill_null(
    region: LazyFrame, plan: TextFillNullPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    var frame = row_scan_frame(region, 0)
    if not plan.rows:
        if plan.select_only:
            var empty = List[Series](capacity=len(plan.outputs))
            for output in plan.outputs:
                empty.append(Series(output, StringColumn(List[String]())))
            return (DataFrame(empty^), HandoffTimings())
        return (frame.copy(), HandoffTimings())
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
    var output_cap = (
        3 * _TEXT_FILL_WINDOW_OUTPUT_CAP + plan.literal.byte_length()
    )
    available = min(available, output_cap) if available >= 0 else output_cap
    var columns = List[Series](
        capacity=len(plan.outputs) if plan.select_only else frame.width()
    )
    if plan.select_only:
        for i in range(len(plan.sources)):
            columns.append(
                _fill_source(
                    scope,
                    frame.column(plan.sources[i]),
                    plan.outputs[i],
                    plan.literal,
                    available,
                    times,
                )
            )
    else:
        ref names = plan.column_names
        for name in names:
            var found = -1
            for i in range(len(plan.sources)):
                if plan.sources[i] == name:
                    found = i
                    break
            if found < 0:
                columns.append(frame.column(name))
            else:
                columns.append(
                    _fill_source(
                        scope,
                        frame.column(plan.sources[found]),
                        plan.outputs[found],
                        plan.literal,
                        available,
                        times,
                    )
                )
    var result = DataFrame(columns^, height=plan.rows)
    scope.mark_success()
    return (result^, times^)
