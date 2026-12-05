"""Fixed-row rolling results from one shared integer prefix per input."""
from max.gpu.host import DeviceBuffer
from std.memory import bitcast
from std.time import perf_counter_ns
from std.sys import size_of
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from .accelerator.faults import data_fault
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place_chunks
from .accelerator.gpu.row_rolling import (
    COUNT_MASK,
    HIGH_INPUT,
    ROW_BLOCK,
    carry_row_tiles,
    load_row_integer,
    rolling_ranges,
    scan_row_tiles,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_rolling_plan import (
    ROW_INTEGER_TYPES,
    RowRolling,
    RowWindow,
    plan_row_rolling,
    row_rolling_frame,
)


def _finish_integer_window[
    D: DType, mean: Bool
](o: RowWindow, words: List[UInt32]) raises -> Series:
    comptime R = DType.float64 if mean else D
    var rows = len(words) // 4
    var values = List[Scalar[R]](capacity=rows)
    var valid = List[Bool](capacity=rows)
    var nulls = False
    for row in range(rows):
        var i = row * 4
        var flags = words[i + 3]
        comptime if mean:
            if flags & HIGH_INPUT:
                raise data_fault("uint64 window sum overflow")
        var count = flags & COUNT_MASK
        valid.append(count != 0)
        if count == 0:
            values.append(0)
            nulls = True
            continue
        var high = bitcast[DType.int32](words[i + 2]).cast[DType.int128]()
        var low = UInt64(words[i]) | (UInt64(words[i + 1]) << 32)
        var total = (high << 64) | low.cast[DType.int128]()
        comptime if mean:
            # Identical order to CPU _sliding_int_frames: round the Int128
            # total to binary64 once, then divide by the binary64 count.
            values.append(
                (total.cast[DType.float64]() / Float64(count)).cast[R]()
            )
        else:
            if (
                total < Scalar[D].min.cast[DType.int128]()
                or total > Scalar[D].max.cast[DType.int128]()
            ):
                comptime if D == DType.int64:
                    raise data_fault("Int64 expression sum overflow")
                elif D == DType.uint64:
                    raise data_fault("uint64 expression sum overflow")
                else:
                    raise data_fault(
                        DataType.of(D).name() + " window sum overflow"
                    )
            values.append(total.cast[R]())
    if nulls:
        return Series(o.name.copy(), Column[Scalar[R]](values^, valid))
    return Series(o.name.copy(), Column[Scalar[R]](values^))


def _scan_field[
    D: DType
](
    frame: DataFrame,
    plan: RowRolling,
    field: Int,
    scope: Scope,
    zero_copy: Bool,
    mut results: List[Optional[Series]],
    mut times: HandoffTimings,
) raises:
    var rows = frame.height()
    var sizes: List[Int] = [rows]
    # One array per scan level, including the otherwise unused root total.
    while True:
        var count = (sizes[len(sizes) - 1] + ROW_BLOCK - 1) // ROW_BLOCK
        sizes.append(count)
        if count == 1:
            break
    var words = checked_mul(rows, 4)  # one reusable range-result buffer
    for count in sizes:
        words = checked_add(words, checked_mul(count, 4))
    var reservation = _NativeReservation(
        scope, checked_add(checked_mul(words, 4), 1)
    )
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    var src = frame.column(plan.fields[field])
    var chunks = _place_chunks[D](scope, src, zero_copy, coalesce=True)
    var levels = List[DeviceBuffer[DType.uint32]]()
    for count in sizes:
        levels.append(ctx.enqueue_create_buffer[DType.uint32](count * 4))
    var output = ctx.enqueue_create_buffer[DType.uint32](rows * 4)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var host = List[UInt32](unsafe_uninit_length=rows * 4)
    times.upload_ns += Int(perf_counter_ns()) - started
    try:
        started = Int(perf_counter_ns())
        var base = 0
        for chunk in chunks:
            if not chunk.length:
                continue
            var bits = chunk.validity()
            var bitmap = bits.value().copy() if bits else empty.copy()
            ctx.enqueue_function[load_row_integer[D]](
                chunk.values(),
                bitmap,
                levels[0],
                UInt32(chunk.length),
                UInt32(base),
                UInt64(chunk.value_offset),
                UInt64(chunk.validity_bit_offset),
                UInt32(chunk.has_validity()),
                grid_dim=(chunk.length + ROW_BLOCK - 1) // ROW_BLOCK,
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
            base += chunk.length
        if base != rows:
            raise Error("Metal rolling input spans do not cover the frame")
        for level in range(len(levels) - 1):
            ctx.enqueue_function[scan_row_tiles](
                levels[level],
                levels[level + 1],
                UInt32(sizes[level]),
                grid_dim=sizes[level + 1],
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
        # The top scanned level already holds global prefixes. Propagate its
        # carries back down to obtain exact full-column prefixes at level zero.
        for step in range(len(levels) - 2):
            var level = len(levels) - 3 - step
            ctx.enqueue_function[carry_row_tiles](
                levels[level],
                levels[level + 1],
                UInt32(sizes[level]),
                grid_dim=sizes[level + 1],
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
        for i in range(len(plan.outputs)):
            ref o = plan.outputs[i]
            if o.field != field:
                continue
            var after = (o.size + 1) // 2 if o.center else 1
            ctx.enqueue_function[rolling_ranges](
                levels[0],
                output,
                UInt32(rows),
                UInt32(o.size - after),
                UInt32(after),
                UInt32(o.needed),
                grid_dim=sizes[1],
                block_dim=ROW_BLOCK,
            )
            scope.record_launches(1)
            ctx.enqueue_copy(host.unsafe_ptr(), output)
            scope.record_download(rows * 16)
            scope.synchronize()
            times.kernel_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            if o.mean:
                results[i] = _finish_integer_window[DType.int64, True](o, host)
            else:
                comptime R = DType.int64 if size_of[Scalar[D]]() <= 2 else D
                results[i] = _finish_integer_window[R, False](o, host)
            times.finish_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (host^, levels^, chunks^, output^, empty^, src^, reservation^)
        raise error^
    _ = (host^, levels^, chunks^, output^, empty^, src^, reservation^)


def execute_row_rolling(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal rolling windows require an Apple compilation target")
    else:
        var matched = plan_row_rolling(region)
        if not matched:
            raise Error(
                "Metal unsupported [handoff]: expected native integer row rolling"
            )
        var plan = matched.take()
        var src = row_rolling_frame(region)
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        if src.height():
            _ = scope.context()
        var times = HandoffTimings()
        times.context_ns = Int(perf_counter_ns()) - started
        var results = List[Optional[Series]]()
        for o in plan.outputs:
            results.append(None)
        if not src.height():
            for i in range(len(plan.outputs)):
                ref output = plan.outputs[i]
                if output.field >= 0:
                    var dtype = DataType.FLOAT64 if output.mean else plan.types[
                        output.field
                    ].sum_type()
                    results[i] = Series.full_null(output.name.copy(), dtype, 0)
        for field in range(len(plan.fields) if src.height() else 0):
            comptime for k in range(len(ROW_INTEGER_TYPES)):
                comptime D = ROW_INTEGER_TYPES[k]
                if plan.types[field] == DataType.of(D):
                    _scan_field[D](
                        src, plan, field, scope, zero_copy, results, times
                    )
        started = Int(perf_counter_ns())
        var cols = src._columns.copy() if plan.with_columns else List[Series]()
        var names = src.columns()
        for i in range(len(plan.outputs)):
            ref o = plan.outputs[i]
            var column = (
                src.column(o.source).renamed(o.name.copy()) if o.field
                < 0 else results[i].take()
            )
            if plan.with_columns and o.name in names:
                cols[names.index(o.name)] = column^
            else:
                cols.append(column^)
        var out = DataFrame(cols^)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (out^, times^)
