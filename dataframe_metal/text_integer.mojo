"""Bounded direct integer, date, time, and datetime parsing on Metal."""
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import COL, STR_TO_INTEGER, DT_STRPTIME
from dataframe.time.temporal import parse
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.iso_date_text import iso_date_text
from .accelerator.gpu.iso_time_text import iso_time_text
from .accelerator.gpu.iso_datetime_text import iso_datetime_text
from .accelerator.gpu.parse_integer_text import parse_integer_text
from .accelerator.faults import data_fault
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame
from .text_windows import TEXT_INTEGER_WINDOW, text_windows


@fieldwise_init
struct TextIntegerPlan(Copyable, Movable):
    var source: String
    var output: String
    var base: Int
    var date: Bool
    var time: Bool
    var datetime: Bool
    var strict: Bool
    var rows: Int


def plan_text_integer(region: LazyFrame) raises -> Optional[TextIntegerPlan]:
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
    ref source_node = expr._nodes[0]
    ref operation = expr._nodes[1]
    var date = (
        operation.op == DT_STRPTIME
        and operation.text2 == "date"
        and not operation.text
    )
    var time = (
        operation.op == DT_STRPTIME
        and operation.text2 == "time"
        and not operation.text
    )
    var datetime = False
    if (
        operation.op == DT_STRPTIME
        and not operation.text
        and len(operation.dtypes) == 1
        and operation.dtypes[0]
    ):
        var target = operation.dtypes[0].value()
        datetime = (
            target.is_datetime()
            and target.unit() == "us"
            and target.time_zone().byte_length() == 0
        )
    if operation.left != 0 or operation.right >= 0:
        return None
    if (
        not date
        and not time
        and not datetime
        and (
            operation.op != STR_TO_INTEGER
            or operation.min_count < 2
            or operation.min_count > 36
        )
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if source_node.text not in frame.columns() or frame.height() >= Int(
        Int32.max
    ):
        return None
    var source = frame.column(source_node.text)
    if source.dtype() != DataType.STRING:
        return None
    for part in source.chunks():
        if not len(part):
            continue
        if not part._data.isa[StringColumn]():
            return None
        ref column = part._data[StringColumn]
        if (
            column._is_view_storage()
            or column._codes
            or column._offsets.repeats()
            or column._bytes.repeats()
            or column._bits.repeats()
        ):
            return None
    return TextIntegerPlan(
        source_node.text.copy(),
        expr._name.copy(),
        operation.min_count if not date and not time and not datetime else 0,
        date,
        time,
        datetime,
        operation.integer == 1,
        len(source),
    )


def _parse_window(
    scope: Scope,
    column: StringColumn,
    start: Int,
    rows: Int,
    base: Int,
    date: Bool,
    time: Bool,
    datetime: Bool,
    mut times: HandoffTimings,
) raises -> Tuple[List[Int64], List[Bool], Int, Int]:
    var row_offset = column.validity_offset() + start
    var source_offsets = column.unsafe_offsets().unsafe_offset(row_offset)
    var first = Int(source_offsets[])
    var last = Int(source_offsets[unsafe_offset=rows])
    if first < 0 or last < first or last > len(column._bytes):
        raise Error("Invalid string offsets")
    var byte_count = last - first
    var offset_bytes = checked_mul(rows + 1, 8)
    var has_null = len(column._bits) > 0
    var valid_count = (row_offset % 8 + rows + 7) // 8 if has_null else 0
    var output_bytes = checked_mul(rows, 8)
    var device_bytes = (
        offset_bytes
        + max(1, byte_count)
        + max(1, valid_count)
        + output_bytes
        + rows * 2
    )
    var staging_bytes = output_bytes + rows * 3
    var reservation = _NativeReservation(
        scope,
        device_bytes + staging_bytes,
        owned=device_bytes,
        staging=staging_bytes,
    )
    var ctx = scope.context()
    var started = Int(perf_counter_ns())
    var device_offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var device_data = ctx.enqueue_create_buffer[DType.uint8](max(1, byte_count))
    var device_validity = ctx.enqueue_create_buffer[DType.uint8](
        max(1, valid_count)
    )
    var output = ctx.enqueue_create_buffer[DType.int64](rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](rows)
    var failure_buffer = ctx.enqueue_create_buffer[DType.uint8](rows)
    var values = List[Int64](length=rows, fill=0)
    var valid = List[UInt8](length=rows, fill=0)
    var failures = List[UInt8](length=rows, fill=0)
    try:
        ctx.enqueue_copy(device_offsets, source_offsets)
        if has_null:
            ctx.enqueue_copy(
                device_validity,
                column.unsafe_validity().unsafe_offset(row_offset // 8),
            )
        if byte_count:
            ctx.enqueue_copy(
                device_data, column.unsafe_bytes().unsafe_offset(first)
            )
        scope.record_upload(offset_bytes + valid_count + byte_count)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if date:
            ctx.enqueue_function[iso_date_text](
                device_offsets,
                device_data,
                device_validity,
                UInt32(row_offset % 8),
                UInt32(has_null),
                UInt32(rows),
                Int64(byte_count),
                output,
                output_validity,
                failure_buffer,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        elif datetime:
            ctx.enqueue_function[iso_datetime_text](
                device_offsets,
                device_data,
                device_validity,
                UInt32(row_offset % 8),
                UInt32(has_null),
                UInt32(rows),
                Int64(byte_count),
                output,
                output_validity,
                failure_buffer,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        elif time:
            ctx.enqueue_function[iso_time_text](
                device_offsets,
                device_data,
                device_validity,
                UInt32(row_offset % 8),
                UInt32(has_null),
                UInt32(rows),
                Int64(byte_count),
                output,
                output_validity,
                failure_buffer,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            var endpoint = UInt64(9223372036854775808)
            ctx.enqueue_function[parse_integer_text](
                device_offsets,
                device_data,
                device_validity,
                UInt32(row_offset % 8),
                UInt32(has_null),
                UInt32(rows),
                Int64(byte_count),
                UInt32(base),
                endpoint // UInt64(base),
                endpoint % UInt64(base),
                output,
                output_validity,
                failure_buffer,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches(1)
        ctx.enqueue_copy(values.unsafe_ptr(), output)
        ctx.enqueue_copy(valid.unsafe_ptr(), output_validity)
        ctx.enqueue_copy(failures.unsafe_ptr(), failure_buffer)
        scope.synchronize()
        scope.record_download(output_bytes + rows * 2)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            device_offsets^,
            device_data^,
            device_validity^,
            output^,
            output_validity^,
            failure_buffer^,
            values^,
            valid^,
            failures^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    var error_count = 0
    var first_error = -1
    var masks = List[Bool](length=rows, fill=False)
    for row in range(rows):
        masks[row] = valid[row] != 0
        if failures[row] != 0:
            error_count += 1
            if error_count == 1:
                first_error = start + row
    _ = (
        device_offsets^,
        device_data^,
        device_validity^,
        output^,
        output_validity^,
        failure_buffer^,
        valid^,
        failures^,
        reservation^,
    )
    return (values^, masks^, error_count, first_error)


def execute_text_integer(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal integer text parsing requires an Apple compilation target"
        )
    else:
        var offered = plan_text_integer(region)
        if not offered:
            raise Error("Metal integer text parser did not accept this region")
        var plan = offered.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var parts = List[Series]()
        if not plan.rows:
            parts.append(Series(plan.output, Column[Int64](List[Int64]())))
        var failures = 0
        var first_failure = String()
        var info = scope.info()
        var available = min(info[2], 1048576) if info[2] >= 0 else 1048576
        for part in source.chunks():
            if not part._data.isa[StringColumn]():
                raise Error("Invalid string storage for Metal integer parsing")
            ref text = part._data[StringColumn]
            var windows = text_windows(text, available, TEXT_INTEGER_WINDOW)
            for window in windows:
                var values, valid, bad_count, bad_row = _parse_window(
                    scope,
                    text,
                    window.start,
                    window.rows,
                    plan.base,
                    plan.date,
                    plan.time,
                    plan.datetime,
                    times,
                )
                started = Int(perf_counter_ns())
                if plan.strict and bad_count > 0 and failures == 0:
                    first_failure = String(text._get(bad_row))
                failures += bad_count
                parts.append(Series(plan.output, Column[Int64](values^, valid)))
                times.finish_ns += Int(perf_counter_ns()) - started
        if plan.strict and failures > 0:
            if plan.date or plan.time or plan.datetime:
                # Preserve the CPU parser diagnostic for the first invalid row.
                try:
                    _ = parse(
                        first_failure,
                        (
                            DataType.DATE if plan.date else DataType.TIME if plan.time else DataType.datetime(
                                "us"
                            )
                        ),
                    )
                except error:
                    raise data_fault(String(error))
                raise data_fault("ISO temporal value requires CPU evaluation")
            raise data_fault(
                "strict integer parsing failed for "
                + String(failures)
                + " value(s), the first: '"
                + first_failure
                + "' (consider strict=False)"
            )
        started = Int(perf_counter_ns())
        var result = Series._from_chunks(parts)
        if plan.date:
            result = result.with_dtype(DataType.DATE)
        elif plan.time:
            result = result.with_dtype(DataType.TIME)
        elif plan.datetime:
            result = result.with_dtype(DataType.datetime("us"))
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (DataFrame([result^]), times^)
