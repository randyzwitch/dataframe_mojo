"""Check the decimal grammar on the host and parse scaled digits on Metal."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn
from dataframe import Column
from dataframe.expr import COL, STR_TO_DECIMAL
from .string_concat import _raw_column
from .accelerator.gpu.parse_decimal import _parse_currency
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ParseDecimalPlan(Copyable, Movable):
    var source: String
    var output: String
    var scale: Int
    var rows: Int


def plan_parse_decimal(region: LazyFrame) raises -> Optional[ParseDecimalPlan]:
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
    if (
        len(tree) != 2
        or tree[0].op != COL
        or tree[1].op != STR_TO_DECIMAL
        or tree[1].left != 0
    ):
        return None
    var scale = tree[1].min_count
    var frame = row_scan_frame(region, 0)
    var name = tree[0].text.copy()
    var n = frame.height()
    if scale < 0 or scale > 18 or n > 1_000_000 or name not in frame.columns():
        return None
    var series = frame.column(name)
    if series.dtype() != DataType.STRING or len(series) != n:
        return None
    if n:
        if series.is_chunked() or not _raw_column(series):
            return None
        ref column = series._data[StringColumn]
        var offsets = column.unsafe_offsets().unsafe_offset(
            column.validity_offset()
        )
        var data = column.unsafe_bytes()
        # At most 18 scaled digits guarantee signed Int64 accumulation fits.
        for row in range(n):
            var start = Int(offsets[unsafe_offset=row])
            var end = Int(offsets[unsafe_offset=row + 1])
            if (
                start < 0
                or end < start
                or end > len(column._bytes)
                or end - start > 20
            ):
                return None
            if not column._valid(row):
                continue
            if start < end and (
                data[unsafe_offset=start] == 43
                or data[unsafe_offset=start] == 45
            ):
                start += 1
            var whole = 0
            var fraction = 0
            var point = False
            for i in range(start, end):
                var byte = data[unsafe_offset=i]
                if byte == 46 and not point and whole > 0:
                    point = True
                elif byte < 48 or byte > 57:
                    return None
                elif point:
                    fraction += 1
                else:
                    whole += 1
            if (
                not whole
                or whole + scale > 18
                or fraction > scale
                or (point and not fraction)
            ):
                return None
    return ParseDecimalPlan(name^, expression._name.copy(), scale, n)


def execute_parse_decimal(
    region: LazyFrame, plan: ParseDecimalPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Decimal parsing requires Metal")
    else:
        var n = plan.rows
        var dtype = DataType.decimal(38, plan.scale)
        var times = HandoffTimings()
        if not n:
            var empty = Series(
                plan.output,
                Column[Int128](values=List[Int128](), bits=List[UInt8]()),
            ).with_dtype(dtype)
            return (DataFrame([empty^]), times^)
        var frame = row_scan_frame(region, 0)
        var series = frame.column(plan.source)
        ref column = series._data[StringColumn]
        var offsets = column.unsafe_offsets().unsafe_offset(
            column.validity_offset()
        )
        var first = Int(offsets[])
        var size = Int(offsets[unsafe_offset=n]) - first
        var started = Int(perf_counter_ns())
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var owned = 8 * (2 * n + 1) + max(size, 1)
        var staging = 8 * (2 * n + 1) + 16 * n + (n + 7) // 8
        var reservation = _NativeReservation(
            scope, owned + staging, owned=owned, staging=staging
        )
        var starts = List[Int64](capacity=n + 1)
        var bits = List[UInt8]()
        if column.null_count():
            bits = List[UInt8](length=(n + 7) // 8, fill=0)
        for row in range(n):
            var start = offsets[unsafe_offset=row] - Int64(first)
            starts.append(start if column._valid(row) else ~start)
            if len(bits) and column._valid(row):
                bits[row // 8] |= UInt8(1) << UInt8(row % 8)
        starts.append(Int64(size))
        var host = List[Int64](length=n, fill=0)
        var indices = ctx.enqueue_create_buffer[DType.int64](n + 1)
        var data = ctx.enqueue_create_buffer[DType.uint8](max(size, 1))
        var output = ctx.enqueue_create_buffer[DType.int64](n)
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_copy(indices, starts.unsafe_ptr())
            if size:
                ctx.enqueue_copy(
                    data, column.unsafe_bytes().unsafe_offset(first)
                )
            scope.record_upload(8 * (n + 1) + size)
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[_parse_currency](
                indices,
                data,
                UInt32(n),
                UInt32(plan.scale),
                output,
                grid_dim=(n + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            scope.enqueue_download(ctx, output, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (indices^, data^, output^, starts^, host^, reservation^)
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var values = List[Int128](capacity=n)
        for row in range(n):
            values.append(Int128(host[row]))
        var result = Series(
            plan.output, Column[Int128](values=values^, bits=bits^)
        ).with_dtype(dtype)
        _ = (indices^, data^, output^, starts^, host^, reservation^)
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (DataFrame([result^]), times^)
