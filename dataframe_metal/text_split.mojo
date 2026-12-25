"""Literal ASCII split over bounded native UTF-8 chunks."""
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn
from dataframe.expr import COL, STR_SPLIT, STR_SPLIT_FIELDS
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.storage.nested import ListColumn, StructColumn
from dataframe.storage.column import _copy_validity
from dataframe.storage.string import StringBuilder
from dataframe.text.bytes import _Bytes
from dataframe.text.functions import _end_row
from .row_selection_layout import row_scan_frame
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.text_split import split_marks
from std.time import perf_counter_ns


@fieldwise_init
struct TextSplitPlan(Copyable, Movable):
    var source: String
    var output: String
    var delimiter: UInt32
    var width: Int
    var mode: Int


def plan_text_split(region: LazyFrame) raises -> Optional[TextSplitPlan]:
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
    var width = 0
    if root.text.byte_length() != 1:
        return None
    if root.op == STR_SPLIT_FIELDS:
        width = root.min_count
        if width < 1 or width > 16 or root.integer < 0 or root.integer > 2:
            return None
    elif root.op != STR_SPLIT or root.min_count > 0 or root.integer != 0:
        return None
    var frame = row_scan_frame(region, 0)
    if source.text not in frame.columns() or frame.height() > 1048576:
        return None
    if frame.column(source.text).dtype() != DataType.STRING:
        return None
    var payload = 0
    for part in frame.column(source.text).chunks():
        if not len(part):
            continue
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
        payload += len(text._bytes)
        if payload > 4194304:
            return None
    return TextSplitPlan(
        source.text.copy(),
        expr._name.copy(),
        UInt32(root.text.as_bytes()[0]),
        width,
        Int(root.integer),
    )


def _split_chunk(
    scope: Scope,
    column: StringColumn,
    plan: TextSplitPlan,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var rows = len(column)
    var offset = column.validity_offset()
    var offsets = column.unsafe_offsets().unsafe_offset(offset)
    var first = Int(offsets[])
    var count = Int(offsets[unsafe_offset=rows]) - first
    if first < 0 or count < 0 or first + count > len(column._bytes):
        raise Error("Invalid split offsets")
    var staging = max(1, count)
    var budget = 16 * (rows + count + 2)
    var reservation = _NativeReservation(
        scope,
        3 * staging + budget,
        owned=2 * staging,
        staging=staging,
        output=budget,
    )
    var ctx = scope.context()
    var data = ctx.enqueue_create_buffer[DType.uint8](staging)
    var output = ctx.enqueue_create_buffer[DType.uint8](staging)
    var host_bytes = List[UInt8](length=staging, fill=0)
    try:
        if count:
            ctx.enqueue_copy(data, column.unsafe_bytes().unsafe_offset(first))
        scope.record_upload(count)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[split_marks](
            data,
            UInt32(count),
            plan.delimiter,
            output,
            grid_dim=(staging + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        if count:
            scope.enqueue_download(ctx, output, host_bytes.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            data^,
            output^,
            host_bytes^,
            reservation^,
        )
        raise error^
    _ = (data^, output^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    if plan.width:
        var fields = List[StringBuilder]()
        for k in range(plan.width):
            fields.append(StringBuilder(rows, count // plan.width))
        var input_bytes = _Bytes(column)
        for i in range(rows):
            var base = Int(offsets[unsafe_offset=i]) - first
            var end = Int(offsets[unsafe_offset=i + 1]) - first
            if base < 0 or end < base or end > count:
                raise Error("Invalid split row")
            var left = 0
            var size = end - base
            for k in range(plan.width):
                if (
                    not column._valid(i)
                    or left > size
                    or (plan.mode == 1 and left == size)
                ):
                    fields[k].append_null()
                    continue
                var row = input_bytes.get(i)
                var right = left
                if plan.mode == 2 and k == plan.width - 1:
                    right = size
                else:
                    while right < size and not host_bytes[base + right]:
                        right += 1
                var stop = right
                if plan.mode == 1 and right < size:
                    stop += 1
                fields[k]._bytes.extend(row[left:stop])
                _end_row(fields[k])
                left = right + 1
        var children = List[Series]()
        for k in range(plan.width):
            var builder = fields.pop(0)
            children.append(Series("field_" + String(k), builder^.finish()))
        var fixed = Series(plan.output, StructColumn(children^))
        _ = (host_bytes^, reservation^)
        times.finish_ns += Int(perf_counter_ns()) - started
        return fixed^
    var ends = List[Int64](capacity=rows + 1)
    ends.append(0)
    var parts = StringBuilder(rows, count)
    var source = _Bytes(column)
    var total = 0
    for i in range(rows):
        var base = Int(offsets[unsafe_offset=i]) - first
        var end = Int(offsets[unsafe_offset=i + 1]) - first
        if base < 0 or end < base or end > count:
            raise Error("Invalid split row")
        if column._valid(i):
            var row = source.get(i)
            var left = 0
            for j in range(end - base):
                if host_bytes[base + j]:
                    parts._bytes.extend(row[left:j])
                    _end_row(parts)
                    total += 1
                    left = j + 1
            parts._bytes.extend(row[left : len(row)])
            _end_row(parts)
            total += 1
        ends.append(Int64(total))
    var bits = _copy_validity(column._bits[], offset, rows)
    var child = Series("item", parts^.finish())
    var result = Series(plan.output, ListColumn(ends^, child^, bits^))
    _ = (host_bytes^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_text_split(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("UTF-8 splitting requires Metal")
    else:
        return _execute_split(region)


def _execute_split(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var matched = plan_text_split(region)
    if not matched:
        raise Error("Metal text split did not accept this region")
    var plan = matched.take()
    var source = row_scan_frame(region, 0).column(plan.source)
    if not len(source):
        if plan.width:
            var fields = List[Series]()
            for k in range(plan.width):
                fields.append(
                    Series("field_" + String(k), StringColumn(List[String]()))
                )
            return (
                DataFrame([Series(plan.output, StructColumn(fields^))]),
                HandoffTimings(),
            )
        var child = Series("item", StringColumn(List[String]()))
        var empty = ListColumn([Int64(0)], child^, List[UInt8]())
        return (DataFrame([Series(plan.output, empty^)]), HandoffTimings())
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
    for part in source.chunks():
        if len(part):
            parts.append(
                _split_chunk(scope, part._data[StringColumn], plan, times)
            )
    var result = DataFrame([Series._from_chunks(parts)])
    scope.mark_success()
    return (result^, times^)
