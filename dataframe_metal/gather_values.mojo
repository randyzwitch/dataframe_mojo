"""Direct integer Expr.gather and Expr.get using bounded Metal output windows."""
from std.time import perf_counter_ns
from std.sys import bit_width_of
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    EXPR_GATHER,
    EXPR_GET,
    EXPR_SAMPLE,
    SAMPLE_SEEDED,
    split_names,
)
from dataframe.sequence import _sample_count, _sample_rows
from .accelerator.faults import data_fault
from dataframe.lazy import SCAN_FRAME, SELECT, GATHER
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.gather_values import gather_values
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumn
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct GatherValuesPlan(Copyable, Movable):
    var values: String
    var indices: String
    var output: String
    var value_dtype: DataType
    var index_dtype: DataType
    var rows: Int
    var literal: Bool
    var sampled: Bool


def plan_gather_values(region: LazyFrame) raises -> Optional[GatherValuesPlan]:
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
    if len(expr._nodes) not in [2, 3]:
        return None
    ref value = expr._nodes[0]
    ref gather = expr._nodes[len(expr._nodes) - 1]
    if value.op != COL or gather.left != 0:
        return None
    var frame = row_scan_frame(region, 0)
    if value.text not in frame.columns():
        return None
    var values = frame.column(value.text)
    var sampled = gather.op == EXPR_SAMPLE
    if values.dtype() not in [DataType.INT32, DataType.INT64] and not (
        sampled and values.dtype() == DataType.FLOAT32
    ):
        return None
    if len(values) >= Int(Int32.max):
        return None
    for part in values.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
    if sampled:
        # Limit host sampling state independently of device windows. The
        # shared CPU sampler needs at most twice the requested row count
        # in its dense Fisher-Yates branch, even for much larger inputs.
        if (
            len(expr._nodes) != 2
            or gather.right >= 0
            or (gather.min_count & SAMPLE_SEEDED) == 0
        ):
            return None
        var count = 0
        if len(values):
            try:
                count = _sample_count(gather, len(values))
            except:
                return None
            if count < 0 or count > 65536:
                return None
        return GatherValuesPlan(
            value.text.copy(),
            String(),
            expr._name.copy(),
            values.dtype(),
            DataType.INT64,
            count,
            False,
            True,
        )
    if len(expr._nodes) == 2:
        if gather.right >= 0 or gather.op not in [EXPR_GET, EXPR_GATHER]:
            return None
        var rows = 1 if gather.op == EXPR_GET else gather.min_count
        # Literal lists are encoded in the plan. Bound host decoding separately
        # from the device budget. Placement first offers an empty schema,
        # so source bounds can only be checked after materialization.
        if rows < 0 or rows > 4096:
            return None
        return GatherValuesPlan(
            value.text.copy(),
            String(),
            expr._name.copy(),
            values.dtype(),
            DataType.INT64,
            rows,
            True,
            False,
        )
    ref indices = expr._nodes[1]
    if (
        indices.op != COL
        or gather.op != EXPR_GATHER
        or gather.right != 1
        or indices.text not in frame.columns()
    ):
        return None
    var picks = frame.column(indices.text)
    if picks.dtype() not in [DataType.INT32, DataType.INT64, DataType.UINT32]:
        return None
    if len(values) != len(picks):
        return None
    for part in picks.chunks():
        if part._data.isa[Column[UInt32]]():
            ref c = part._data[Column[UInt32]]
            if c._data.repeats() or c._bits.repeats():
                return None
        elif len(part) and not _physical_predicate_buffers(part):
            return None
    return GatherValuesPlan(
        value.text.copy(),
        indices.text.copy(),
        expr._name.copy(),
        values.dtype(),
        picks.dtype(),
        len(values),
        False,
        False,
    )


def _gather_window[
    V: DType, I: DType
](
    scope: Scope,
    input_values: NativeColumn[V],
    indices: Series,
    name: String,
    mut times: HandoffTimings,
    zero_copy: Bool,
    frame_gather: Bool,
    null_on_oob: Bool,
) raises -> Series:
    var rows = len(indices)
    var ctx = scope.context()
    var output_bytes = checked_mul(rows, bit_width_of[V]() // 8)
    var owned = output_bytes + rows + 2
    var staging = output_bytes + 2 * rows + (rows + 7) // 8
    var reservation = _NativeReservation(
        scope,
        owned + staging,
        owned=owned,
        staging=staging,
    )
    var started = Int(perf_counter_ns())
    var input_indices = _place[I](scope, indices, zero_copy)
    var values_validity = input_values.validity()
    var indices_validity = input_indices.validity()
    var values_bits = values_validity.take() if values_validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](
        1
    )
    var indices_bits = indices_validity.take() if indices_validity else ctx.enqueue_create_buffer[
        DType.uint8
    ](
        1
    )
    var output = ctx.enqueue_create_buffer[V](rows)
    var output_bits = ctx.enqueue_create_buffer[DType.uint8](rows)
    var host_values = List[Scalar[V]](length=rows, fill=Scalar[V](0))
    var host_validity = List[UInt8](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[gather_values[V, I]](
            input_values.values(),
            UInt32(input_values.value_offset),
            values_bits,
            UInt32(input_values.validity_bit_offset),
            UInt32(input_values.has_validity()),
            UInt32(input_values.length),
            input_indices.values(),
            UInt32(input_indices.value_offset),
            indices_bits,
            UInt32(input_indices.validity_bit_offset),
            UInt32(input_indices.has_validity()),
            UInt32(rows),
            output,
            output_bits,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(host_values.unsafe_ptr(), output)
        ctx.enqueue_copy(host_validity.unsafe_ptr(), output_bits)
        scope.synchronize()
        scope.record_download(output_bytes + rows)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input_indices^,
            values_bits^,
            indices_bits^,
            output^,
            output_bits^,
            host_values^,
            host_validity^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](length=rows, fill=False)
    var any_null = False
    for i in range(rows):
        if host_validity[i] == 2:
            if null_on_oob:
                any_null = True
                continue
            if frame_gather:
                var value = (
                    indices.slice(i, 1).cast(DataType.INT64).get(0).int64()
                )
                raise data_fault(
                    "gather index "
                    + String(value)
                    + " is out of bounds for height "
                    + String(input_values.length)
                )
            raise data_fault("Expression index out of bounds")
        valid[i] = host_validity[i] != 0
        any_null = any_null or not valid[i]
    var result = Series(
        name,
        Column[Scalar[V]](host_values^, valid) if any_null else Column[
            Scalar[V]
        ](host_values^),
    )
    _ = (
        input_indices^,
        values_bits^,
        indices_bits^,
        output^,
        output_bits^,
        host_validity^,
        reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_gather_values(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal integer gathers require an Apple compilation target")
    else:
        var offered = plan_gather_values(region)
        if not offered:
            raise Error("Metal integer gather did not accept this region")
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var values = frame.column(plan.values)
        if plan.sampled and not len(values):
            # The planner also receives an empty schema. Only an actual
            # empty source should report invalid sample sizes.
            _ = _sample_count(region._plan._nodes[1].exprs[0]._nodes[1], 0)
        if plan.literal and plan.rows and not len(values):
            raise data_fault("Expression index out of bounds")
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        if plan.rows == 0:
            var empty = values.slice(0, 0).rename(plan.output)
            scope.mark_success()
            return (DataFrame([empty^], height=0), times^)
        var indices: Series
        if plan.sampled:
            started = Int(perf_counter_ns())
            ref sample_node = region._plan._nodes[1].exprs[0]._nodes[1]
            var rows = _sample_rows(sample_node, len(values), plan.rows)
            var tickets = List[Int64](capacity=plan.rows)
            for row in rows:
                tickets.append(Int64(row))
            indices = Series("index", Column[Int64](tickets^))
            times.finish_ns += Int(perf_counter_ns()) - started
        elif plan.literal:
            ref node = region._plan._nodes[1].exprs[0]._nodes[1]
            var picks = List[Int64](capacity=plan.rows)
            if node.op == EXPR_GET:
                picks.append(node.integer)
            else:
                for index in split_names(node.text):
                    picks.append(Int64(Int(index)))
            if len(picks) != plan.rows:
                raise Error("Invalid literal gather indices")
            indices = Series("index", Column[Int64](picks^))
        else:
            indices = frame.column(plan.indices)
        var result = _gather_series(
            scope, values, indices, plan.output, times, zero_copy, False, False
        )
        scope.mark_success()
        return (DataFrame([result^]), times^)


def _gather_series(
    scope: Scope,
    values: Series,
    indices: Series,
    name: String,
    mut times: HandoffTimings,
    zero_copy: Bool,
    frame_gather: Bool,
    null_on_oob: Bool,
) raises -> Series:
    var started: Int
    var parts = List[Series]()
    comptime value_types: Array[DType, 3] = [
        DType.int32,
        DType.int64,
        DType.float32,
    ]
    comptime index_types: Array[DType, 3] = [
        DType.int32,
        DType.int64,
        DType.uint32,
    ]
    comptime for v in range(len(value_types)):
        comptime V = value_types[v]
        if values.dtype() == DataType.of(V):
            started = Int(perf_counter_ns())
            var source = _place[V](scope, values, zero_copy)
            times.upload_ns += Int(perf_counter_ns()) - started
            var info = scope.info()
            var window = 65536
            if info[2] >= 0:
                window = min(window, max(1, (info[2] - info[0] - 4) // 32))
            for start in range(0, len(indices), window):
                var part = indices.slice(
                    start, min(window, len(indices) - start)
                )
                comptime for i in range(3):
                    comptime I = index_types[i]
                    if indices.dtype() == DataType.of(I):
                        parts.append(
                            _gather_window[V, I](
                                scope,
                                source,
                                part,
                                name,
                                times,
                                zero_copy,
                                frame_gather,
                                null_on_oob,
                            )
                        )
    started = Int(perf_counter_ns())
    var result = Series._from_chunks(parts)
    result._field_metadata = values._field_metadata.copy()
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def accepts_frame_gather(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 3
        or nodes[2].kind != GATHER
        or nodes[2].left != 0
        or nodes[2].right != 1
    ):
        return False
    for i in range(2):
        if nodes[i].kind != SCAN_FRAME or nodes[i].source_failure:
            return False
    var frame = row_scan_frame(region, 0)
    var indices = row_scan_frame(region, 1)
    if (
        indices.width() != 1
        or not frame.width()
        or frame.height() >= Int(Int32.max)
        or indices.height() >= Int(Int32.max)
    ):
        return False
    if not frame.height() and indices.height():
        return False
    ref picks = indices._columns[0]
    if picks.dtype() not in [DataType.INT32, DataType.INT64]:
        return False
    for part in picks.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return False
    for field in frame._columns:
        if field.dtype() not in [
            DataType.INT32,
            DataType.INT64,
            DataType.FLOAT32,
        ]:
            return False
        for part in field.chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return False
    return True


def execute_frame_gather(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Frame gathers require an Apple compilation target")
    else:
        if not accepts_frame_gather(region):
            raise Error("Unsupported Metal frame gather")
        var frame = row_scan_frame(region, 0)
        var indices = row_scan_frame(region, 1)
        var times = HandoffTimings()
        if not indices.height():
            return (frame.slice(0, 0), times^)
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var fields = List[Series]()
        # Release the previous source before placing the next column.
        for field in frame._columns:
            fields.append(
                _gather_series(
                    scope,
                    field,
                    indices._columns[0],
                    field.name(),
                    times,
                    zero_copy,
                    True,
                    region._plan._nodes[2].gather_null_on_oob(),
                )
            )
        scope.mark_success()
        return (DataFrame(fields^), times^)
