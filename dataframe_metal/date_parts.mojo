"""One-column direct date component projection on Metal."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from dataframe.expr import (
    COL,
    CAST,
    LIT_INT,
    STRUCT_PACK,
    DT_REPLACE,
    struct_pack_children,
    struct_pack_names,
    DT_EPOCH,
    DT_DAY,
    DT_MONTH,
    DT_MONTH_START,
    DT_MONTH_END,
    DT_YEAR,
    DT_QUARTER,
    DT_WEEKDAY,
    DT_HOUR,
    DT_MINUTE,
    DT_SECOND,
    DT_ISO_YEAR,
    DT_WEEK,
    DT_CENTURY,
    DT_MILLENNIUM,
    DT_DAYS_IN_MONTH,
    DT_IS_LEAP_YEAR,
    DT_ORDINAL_DAY,
    DT_MILLISECOND,
    DT_MICROSECOND,
    DT_NANOSECOND,
    DT_DATE,
    DT_TIME,
    DT_REPLACE_TZ,
    DT_TOTAL,
)
from dataframe.time.timezone import _fixed_offset
from .wall_clock import ZoneRanges, zone_ranges, localized
from dataframe.storage.column import _copy_validity
from dataframe.kernels.temporal import TotalUnits
from dataframe.storage.boolean import BoolColumn
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .row_filter_plan import _physical_predicate_buffers
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.faults import data_fault
from .accelerator.gpu.date_parts import (
    date_part,
    duration_total,
    epoch_ticks,
    zoned_date_part,
)
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DatePartPlan(Copyable, Movable):
    var source: String
    var output: String
    var part: Int
    var unit: String
    var replacement: Int64
    var zone: Optional[ZoneRanges]


def plan_date_part(region: LazyFrame) raises -> Optional[DatePartPlan]:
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
    ref tree = expr._nodes
    if len(tree) == 5 and tree[4].op == DT_REPLACE:
        if (
            tree[4].left != 3
            or tree[4].text != "raise"
            or tree[3].op != STRUCT_PACK
        ):
            return None
        var children = struct_pack_children(tree[3])
        var names = struct_pack_names(tree[3])
        if len(children) != 2 or children[0] != 0 or children[1] != 2:
            return None
        if (
            len(names) != 2
            or names[0] != "base"
            or names[1] not in ["year", "month", "day"]
        ):
            return None
        if (
            tree[0].op != COL
            or tree[1].op != LIT_INT
            or tree[2].op != CAST
            or tree[2].left != 1
        ):
            return None
        var literal = tree[1].integer
        var limit = 9999 if names[1] == "year" else (
            12 if names[1] == "month" else 31
        )
        if literal < 1 or literal > Int64(limit):
            return None
        var base = row_scan_frame(region, 0)
        if tree[0].text not in base.columns() or base.height() > Int(Int32.max):
            return None
        var dates = base.column(tree[0].text)
        if not dates.dtype().is_date():
            return None
        if len(dates) and (
            dates.n_chunks() != 1 or not _physical_predicate_buffers(dates)
        ):
            return None
        return DatePartPlan(
            tree[0].text.copy(),
            expr._name.copy(),
            DT_REPLACE,
            names[1].copy(),
            literal,
            None,
        )
    if len(expr._nodes) != 2:
        return None
    ref root = expr._nodes[1]
    ref input = expr._nodes[0]
    if root.left != 0 or root.right >= 0 or input.op != COL:
        return None
    var calendar = root.op in [
        DT_YEAR,
        DT_MONTH,
        DT_MONTH_START,
        DT_MONTH_END,
        DT_DAY,
        DT_QUARTER,
        DT_WEEKDAY,
        DT_ISO_YEAR,
        DT_WEEK,
        DT_CENTURY,
        DT_MILLENNIUM,
        DT_DAYS_IN_MONTH,
        DT_IS_LEAP_YEAR,
        DT_ORDINAL_DAY,
    ]
    if not calendar and root.op not in [
        DT_HOUR,
        DT_MINUTE,
        DT_SECOND,
        DT_MILLISECOND,
        DT_MICROSECOND,
        DT_NANOSECOND,
        DT_DATE,
        DT_TIME,
        DT_TOTAL,
        DT_REPLACE_TZ,
        DT_EPOCH,
    ]:
        return None
    var frame = row_scan_frame(region, 0)
    if input.text not in frame.columns() or frame.height() > Int(Int32.max):
        return None
    var source = frame.column(input.text)
    if len(source) and (
        source.n_chunks() != 1 or not _physical_predicate_buffers(source)
    ):
        return None
    var dtype = source.dtype()
    var unit = (
        root.text.copy() if root.op
        in [DT_TOTAL, DT_EPOCH, DT_REPLACE_TZ] else String()
    )
    if root.op == DT_REPLACE_TZ:
        if not dtype.is_datetime():
            return None
        var original = dtype.time_zone()
        var offset = _fixed_offset(unit)
        # Leave metadata-only changes to the host. A named zone can
        # still need fold adjudication even when both names match.
        if not original and (
            not unit or unit == "UTC" or (offset and offset.value() == 0)
        ):
            return None
        if original == unit and (offset or unit == "UTC"):
            return None
        if original == "UTC" and not unit:
            return None
        if root.text2 not in [
            "raise,raise",
            "raise,null",
            "null,raise",
            "null,null",
            "earliest,raise",
            "earliest,null",
            "latest,raise",
            "latest,null",
        ]:
            return None
        if original or not offset:
            var rules = zone_ranges(source, unit, root.text2)
            if not rules:
                return None
            return DatePartPlan(
                input.text.copy(), expr._name.copy(), root.op, unit, 0, rules^
            )
        ref column = source._data[Column[Int64]]
        var shift = offset.value() * dtype.per_second()
        for row in range(len(source)):
            if column._valid(row):
                var wall = column._get(row)
                # CPU localization also splits wall ticks into whole seconds.
                if (
                    wall < Int64.min + dtype.per_second()
                    or (shift > 0 and wall < Int64.min + shift)
                    or (shift < 0 and wall > Int64.max + shift)
                ):
                    return None
    elif root.op == DT_EPOCH:
        if not (dtype.is_date() or dtype.is_datetime()):
            return None
        if root.text2 == "timestamp":
            if unit not in ["ms", "us", "ns"]:
                return None
        elif unit not in ["d", "s", "ms", "us", "ns"]:
            return None
    elif dtype.is_duration():
        if root.op != DT_TOTAL or unit not in [
            "days",
            "hours",
            "minutes",
            "seconds",
            "milliseconds",
            "microseconds",
            "nanoseconds",
        ]:
            return None
    elif root.op == DT_TOTAL:
        return None
    elif dtype.is_date():
        if not calendar:
            return None
    elif dtype.is_time():
        if calendar or root.op in [DT_DATE, DT_TIME]:
            return None
    elif not dtype.is_datetime():
        return None
    elif dtype.time_zone():
        var rules = zone_ranges(
            source,
            "",
            "",
            source_only=True,
            shift_days=Int64(
                30 if root.op in [DT_MONTH_START, DT_MONTH_END] else 0
            ),
        )
        if not rules:
            return None
        return DatePartPlan(
            input.text.copy(), expr._name.copy(), root.op, unit, 0, rules^
        )
    return DatePartPlan(
        input.text.copy(), expr._name.copy(), root.op, unit, 0, None
    )


def execute_date_part(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal date part requires an Apple compilation target")
    else:
        var matched = plan_date_part(region)
        if not matched:
            raise Error("Metal date part did not accept this region")
        var plan = matched.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        var dtype = DataType.INT64
        if plan.part == DT_REPLACE_TZ:
            dtype = source.dtype().with_time_zone(plan.unit)
        elif plan.part in [DT_MONTH_START, DT_MONTH_END]:
            dtype = source.dtype()
        elif plan.part in [DT_DATE, DT_REPLACE]:
            dtype = DataType.DATE
        elif plan.part == DT_TIME:
            dtype = DataType.TIME
        elif plan.part == DT_IS_LEAP_YEAR:
            dtype = DataType.BOOL
        if not len(source):
            return (
                DataFrame([Series.full_null(plan.output, dtype, 0)]),
                HandoffTimings(),
            )
        if plan.zone and plan.part == DT_REPLACE_TZ:
            return localized(
                region, source, plan.output, dtype, plan.zone.value(), zero_copy
            )
        var rate = (
            Int64(0) if source.dtype()
            .is_date() else source.dtype()
            .per_second()
        )
        if plan.part == DT_REPLACE_TZ:
            rate *= _fixed_offset(plan.unit).value()
        var ticks = source.with_dtype(DataType.INT64)
        var rows = len(ticks)
        var divisor = Int64(1)
        var overflow_factor = Int64(0)
        if plan.part == DT_EPOCH:
            var target_per = Int64(1)
            if plan.unit == "ms":
                target_per = 1000
            elif plan.unit == "us":
                target_per = 1000000
            elif plan.unit == "ns":
                target_per = 1000000000
            if source.dtype().is_date():
                if plan.unit != "d":
                    overflow_factor = target_per * 86400
            elif plan.unit == "d":
                divisor = rate * 86400
            elif target_per > rate:
                overflow_factor = target_per // rate
            else:
                divisor = rate // target_per
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var entries = len(plan.zone.value().table) if plan.zone else 0
        var bytes = checked_mul(rows + entries, 8)
        var reservation = _NativeReservation(
            scope, checked_mul(bytes, 2), owned=bytes, staging=bytes
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var input = _place[DType.int64](scope, ticks, zero_copy)
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var values = List[Int64](length=rows, fill=0)
        var table = Optional[DeviceBuffer[DType.int64]]()
        if entries:
            table = ctx.enqueue_create_buffer[DType.int64](entries)
        times.upload_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            if plan.zone:
                ref zone = plan.zone.value()
                scope.enqueue_upload(
                    ctx, table.value(), zone.table.unsafe_ptr()
                )
                var fields = (
                    4 if plan.part in [DT_MONTH_START, DT_MONTH_END] else 2
                )
                ctx.enqueue_function[zoned_date_part](
                    input.values().create_sub_buffer[DType.int64](
                        input.value_offset, rows
                    ),
                    table.value(),
                    UInt32(rows),
                    Int32(plan.part),
                    rate,
                    UInt32(zone.candidates),
                    UInt32((entries - zone.candidates) // fields),
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            elif plan.part == DT_EPOCH:
                ctx.enqueue_function[epoch_ticks](
                    input.values().create_sub_buffer[DType.int64](
                        input.value_offset, rows
                    ),
                    UInt32(rows),
                    divisor,
                    overflow_factor,
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            elif plan.part == DT_TOTAL:
                var total = TotalUnits(source.dtype(), plan.unit)
                ctx.enqueue_function[duration_total](
                    input.values().create_sub_buffer[DType.int64](
                        input.value_offset, rows
                    ),
                    UInt32(rows),
                    total.divide,
                    total.multiply,
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            else:
                if plan.part == DT_REPLACE:
                    rate = plan.replacement
                    if plan.unit == "month":
                        rate += 10000
                    elif plan.unit == "day":
                        rate += 20000
                ctx.enqueue_function[date_part](
                    input.values().create_sub_buffer[DType.int64](
                        input.value_offset, rows
                    ),
                    UInt32(rows),
                    Int32(plan.part),
                    rate,
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            scope.record_launches()
            scope.enqueue_download(ctx, output, values.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (input^, output^, table^, reservation^, values^, plan^)
            raise error^
        times.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ref c = ticks._data[Column[Int64]]
        if plan.part == DT_EPOCH and overflow_factor > 0:
            for i in range(rows):
                if c._valid(i):
                    var exact = Int128(c._get(i)) * Int128(overflow_factor)
                    if exact < Int128(Int64.min) or exact > Int128(Int64.max):
                        raise data_fault("temporal value overflows Int64")
        elif plan.part in [DT_MONTH_START, DT_MONTH_END]:
            for i in range(rows):
                if not c._valid(i):
                    continue
                if plan.zone:
                    if values[i] == Int64.max:
                        raise data_fault(
                            "could not localize a shifted datetime"
                        )
                    continue
                var before = c._get(i)
                if (plan.part == DT_MONTH_START and values[i] > before) or (
                    plan.part == DT_MONTH_END and values[i] < before
                ):
                    raise data_fault("temporal value overflows Int64")
        if plan.part == DT_REPLACE:
            for i in range(rows):
                if c._valid(i) and values[i] == Int64.min:
                    raise data_fault("day out of range")
        var bits = _copy_validity(c._bits[], c._offset, rows)
        var field: Series
        if plan.part == DT_IS_LEAP_YEAR:
            var packed = List[UInt8](length=(rows + 7) // 8, fill=0)
            for row in range(rows):
                if values[row] != 0:
                    packed[row // 8] |= UInt8(1) << UInt8(row % 8)
            field = Series(
                plan.output, BoolColumn(values=packed^, bits=bits^, length=rows)
            )
        else:
            field = Series(
                plan.output, Column[Int64](values=values^, bits=bits^)
            ).with_dtype(dtype)
        var result = DataFrame([field^])
        _ = (input^, output^, table^, reservation^)
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
