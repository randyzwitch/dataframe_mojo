"""Direct bounded duration construction from native Int32 components."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    CAST,
    COL,
    DT_BUILD,
    LIT_INT,
    STRUCT_PACK,
    struct_pack_children,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.faults import data_fault
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.duration_build import duration_ticks_int32
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct DurationBuildPlan(Copyable, Movable):
    var fields: List[String]
    var literals: List[Int64]
    var dtype: DataType
    var output: String


def _duration_field(
    plan: DurationBuildPlan,
    columns: List[Column[Int32]],
    index: Int,
    row: Int,
) -> Int64:
    return plan.literals[index] if plan.fields[
        index
    ].byte_length() == 0 else Int64(columns[index]._get(row))


def plan_duration_build(
    region: LazyFrame,
) raises -> Optional[DurationBuildPlan]:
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
    if not tree or tree[len(tree) - 1].op != DT_BUILD:
        return None
    ref build = tree[len(tree) - 1]
    var dtype: DataType
    if build.text == DataType.duration("ms").name():
        dtype = DataType.duration("ms")
    elif build.text == DataType.duration("us").name():
        dtype = DataType.duration("us")
    elif build.text == DataType.duration("ns").name():
        dtype = DataType.duration("ns")
    else:
        return None
    if build.left != len(tree) - 2 or tree[build.left].op != STRUCT_PACK:
        return None
    var children = struct_pack_children(tree[build.left])
    if len(children) != 8:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    var fields = List[String](capacity=8)
    var literals = List[Int64](capacity=8)
    var has_column = False
    for child_index in children:
        if child_index < 0 or child_index >= len(tree):
            return None
        ref cast = tree[child_index]
        if cast.op != CAST or cast.left < 0 or cast.left >= len(tree):
            return None
        ref child = tree[cast.left]
        if child.op == COL:
            if (
                not child.text.byte_length()
                or child.text not in frame.columns()
            ):
                return None
            var source = frame.column(child.text)
            if source.dtype() != DataType.INT32 or source.n_chunks() > 1:
                return None
            for chunk in source.chunks():
                if len(chunk) and not _physical_predicate_buffers(chunk):
                    return None
            fields.append(child.text.copy())
            literals.append(0)
            has_column = True
        elif child.op == LIT_INT:
            if child.integer < Int64(Int32.min) or child.integer > Int64(
                Int32.max
            ):
                return None
            fields.append(String())
            literals.append(child.integer)
        else:
            return None
    if not has_column:
        return None
    var plan = DurationBuildPlan(
        fields^, literals^, dtype, expression._name.copy()
    )
    return plan^


def execute_duration_build(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal duration construction requires an Apple compilation target"
        )
    else:
        var matched = plan_duration_build(region)
        if not matched:
            raise Error(
                "Metal duration construction did not accept this region"
            )
        var plan = matched.take()
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        var base_index = -1
        for i in range(8):
            if plan.fields[i].byte_length() > 0:
                base_index = i
                break
        var columns = List[Column[Int32]](capacity=8)
        for i in range(8):
            var source = frame.column(plan.fields[i]) if plan.fields[
                i
            ].byte_length() > 0 else frame.column(plan.fields[base_index])
            columns.append(source._data[Column[Int32]].copy())
        var values = List[Int64](length=rows, fill=0)
        var valid = List[Bool](length=rows, fill=False)
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var per_tick = Int64(1000000000) // plan.dtype.per_second()
        # Device and host each need eight Int32 fields, one Int64
        # result and one status byte per row of the current window.
        var info = scope.info()
        var window = 65536 if info[2] < 0 else max(
            1, min(65536, (info[2] - info[0]) // 82)
        )
        for start in range(0, rows, window):
            var count = min(window, rows - start)
            var bytes = checked_mul(count, 41)
            var reservation = _NativeReservation(
                scope, 2 * bytes, owned=bytes, staging=bytes
            )
            started = Int(perf_counter_ns())
            var packed = List[Int32](length=count * 8, fill=0)
            for j in range(count):
                var row = start + j
                var observed = True
                for i in range(8):
                    if plan.fields[i].byte_length() > 0:
                        observed = observed and columns[i]._valid(row)
                valid[row] = observed
                if not observed:
                    continue
                for i in range(8):
                    packed[j * 8 + i] = Int32(
                        _duration_field(plan, columns, i, row)
                    )
            var flags = List[UInt8](length=count, fill=0)
            var input = ctx.enqueue_create_buffer[DType.int32](count * 8)
            var output = ctx.enqueue_create_buffer[DType.int64](count)
            var errors = ctx.enqueue_create_buffer[DType.uint8](count)
            try:
                scope.enqueue_upload(ctx, input, packed.unsafe_ptr())
                times.upload_ns += Int(perf_counter_ns()) - started
                started = Int(perf_counter_ns())
                ctx.enqueue_function[duration_ticks_int32](
                    input,
                    UInt32(count),
                    per_tick,
                    output,
                    errors,
                    grid_dim=(count + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches()
                scope.enqueue_download(
                    ctx, output, values.unsafe_ptr().unsafe_offset(start)
                )
                scope.enqueue_download(ctx, errors, flags.unsafe_ptr())
                scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (
                    input^,
                    output^,
                    errors^,
                    reservation^,
                    values^,
                    packed^,
                    flags^,
                )
                raise error^
            times.kernel_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            for flag in flags:
                if flag:
                    raise data_fault("temporal value overflows Int64")
            times.finish_ns += Int(perf_counter_ns()) - started
            _ = (input^, output^, errors^, reservation^, packed^, flags^)
        started = Int(perf_counter_ns())
        var result = DataFrame(
            [
                Series(plan.output, Column[Int64](values^, valid)).with_dtype(
                    plan.dtype
                )
            ]
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
