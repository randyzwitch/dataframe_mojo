"""Fixed-period and monthly temporal truncate and round on Metal."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, DT_ROUND, DT_TRUNCATE
from dataframe.kernels.temporal import Truncation
from dataframe.storage.column import _copy_validity
from dataframe.lazy import SCAN_FRAME, SELECT
from std.time import perf_counter_ns
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame
from .accelerator.faults import data_fault
from .accelerator.gpu.time_buckets import temporal_bucket, zoned_temporal_bucket
from .wall_clock import ZoneRanges, zone_ranges
from max.gpu.host import DeviceBuffer


@fieldwise_init
struct TimeBucketPlan(Copyable, Movable):
    var source: String
    var output: String
    var op: Int
    var step: Int64
    var origin: Int64
    var dtype: DataType
    var zone: Optional[ZoneRanges]
    var margin: Int64


def plan_time_bucket(region: LazyFrame) raises -> Optional[TimeBucketPlan]:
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
    ref expression = select.exprs[0]
    if len(expression._nodes) != 2:
        return None
    ref source_node = expression._nodes[0]
    ref operation = expression._nodes[1]
    if (
        source_node.op != COL
        or operation.left != 0
        or operation.right >= 0
        or operation.extra >= 0
        or operation.op not in [DT_TRUNCATE, DT_ROUND]
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if source_node.text not in frame.columns():
        return None
    var source = frame.column(source_node.text)
    var dtype = source.dtype()
    if not dtype.is_date() and not dtype.is_datetime():
        return None
    var truncation: Truncation
    try:
        truncation = Truncation(dtype, operation.text)
    except:
        return None
    # Negative steps encode calendar months. The origin stores
    # ticks per day so the device can discard the entire time of day.
    if truncation.months > 0 and (
        operation.op == DT_TRUNCATE or Bool(dtype.time_zone())
    ):
        truncation.step = -truncation.months
        truncation.origin = (
            Int64(1) if dtype.is_date() else dtype.per_second() * 86400
        )
    elif truncation.months != 0 or truncation.step <= 0:
        return None
    for part in source.chunks():
        if len(part) and (
            not part._data.isa[Column[Int64]]()
            or not _physical_predicate_buffers(part)
        ):
            return None
    var zone = Optional[ZoneRanges]()
    var margin = Int64(0)
    if dtype.time_zone():
        var day = dtype.per_second() * 86400
        var shift = Int64(0)
        if truncation.months > 0:
            if truncation.months > 12:
                return None
            shift = 31 * truncation.months
        else:
            if truncation.step > 366 * day:
                return None
            shift = (truncation.step + day - 1) // day
        zone = zone_ranges(source, "", "", source_only=True, shift_days=shift)
        if not zone:
            return None
        margin = (shift + 4) * day
    return TimeBucketPlan(
        source_node.text.copy(),
        expression._name.copy(),
        operation.op,
        truncation.step,
        truncation.origin,
        dtype,
        zone^,
        margin,
    )


def time_bucket_key(plan: TimeBucketPlan) -> String:
    return (
        String("time_bucket:v1:")
        + plan.dtype.name()
        + ":"
        + String(plan.op)
        + ":"
        + String(plan.step)
        + ":"
        + String(plan.origin)
    )


def execute_time_bucket(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal temporal buckets require an Apple compilation target"
        )
    else:
        var accepted = plan_time_bucket(region)
        if not accepted:
            raise Error("Metal temporal bucket did not accept this region")
        var plan = accepted.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        if not len(source):
            return (
                DataFrame([Series.full_null(plan.output, plan.dtype, 0)]),
                HandoffTimings(),
            )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var pieces = List[Series]()
        # Upload the bounded transition and saving table only once.
        var table = Optional[DeviceBuffer[DType.int64]]()
        var entries = len(plan.zone.value().table) if plan.zone else 0
        var size = checked_mul(entries, 8)
        var hold = _NativeReservation(
            scope, checked_mul(size, 2), owned=size, staging=size
        )
        var info = scope.info()
        var window = 65536
        if info[2] >= 0:
            window = min(window, max(1, (info[2] - info[0]) // 33))
        for part in source.chunks():
            for start in range(0, len(part), window):
                var rows = min(window, len(part) - start)
                var ticks = part.slice(start, rows).with_dtype(DataType.INT64)
                pieces.append(
                    _bucket_window(
                        scope,
                        ticks,
                        plan,
                        times,
                        zero_copy and info[2] < 0,
                        table,
                    )
                )
        var result = DataFrame([Series._from_chunks(pieces)])
        _ = (table^, hold^)
        scope.mark_success()
        return (result^, times^)


def _bucket_window(
    scope: Scope,
    ticks: Series,
    plan: TimeBucketPlan,
    mut times: HandoffTimings,
    zero_copy: Bool,
    mut table: Optional[DeviceBuffer[DType.int64]],
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("Metal temporal buckets require Metal")
    else:
        var rows = len(ticks)
        var ctx = scope.context()
        var bytes = checked_mul(rows, 12)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
        )
        var started = Int(perf_counter_ns())
        var input = _place[DType.int64](scope, ticks, zero_copy)
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var faults = ctx.enqueue_create_buffer[DType.uint32](rows)
        var values = List[Int64](length=rows, fill=0)
        var errors = List[UInt32](length=rows, fill=0)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            if plan.zone:
                ref zone = plan.zone.value()
                var entries = len(zone.table)
                if not table:
                    table = ctx.enqueue_create_buffer[DType.int64](entries)
                    scope.enqueue_upload(
                        ctx, table.value(), zone.table.unsafe_ptr()
                    )
                ctx.enqueue_function[zoned_temporal_bucket](
                    input.values().create_sub_buffer[DType.int64](
                        input.value_offset, rows
                    ),
                    table.value(),
                    UInt32(rows),
                    plan.step,
                    plan.origin,
                    UInt32(plan.op == DT_ROUND),
                    plan.dtype.per_second(),
                    plan.margin,
                    UInt32(zone.candidates),
                    UInt32((entries - zone.candidates) // 4),
                    output,
                    faults,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            else:
                ctx.enqueue_function[temporal_bucket](
                    input.values().create_sub_buffer[DType.int64](
                        input.value_offset, rows
                    ),
                    UInt32(rows),
                    plan.step,
                    plan.origin,
                    UInt32(plan.op == DT_ROUND),
                    output,
                    faults,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            scope.record_launches()
            scope.enqueue_download(ctx, output, values.unsafe_ptr())
            scope.enqueue_download(ctx, faults, errors.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (input^, output^, faults^, reservation^, values^, errors^)
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ref c = ticks._data[Column[Int64]]
        for i in range(rows):
            if c._valid(i) and errors[i] != 0:
                if plan.zone:
                    raise data_fault("could not localize a bucket boundary")
                if plan.op == DT_ROUND:
                    raise data_fault("temporal value overflows Int64")
                raise Error("Replay out-of-range truncation on CPU")
        var bits = _copy_validity(c._bits[], c._offset, rows)
        var result = Series(
            plan.output,
            Column[Int64](values=values^, bits=bits^),
        ).with_dtype(plan.dtype)
        _ = (input^, output^, faults^, reservation^, errors^)
        times.finish_ns += Int(perf_counter_ns()) - started
        return result^
