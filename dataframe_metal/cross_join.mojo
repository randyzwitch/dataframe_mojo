"""Bounded direct cross joins over resident Int32 payload columns."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.join_type import JOIN_CROSS
from dataframe.planning.model import JOIN, SCAN_FRAME
from .accelerator.gpu.cross_gather import cross_gather_i32
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .row_selection_layout import gather_supported, row_scan_frame

comptime MAX_CROSS_ROWS = 1_000_000
comptime MAX_CROSS_OUTPUT_BYTES = 64 * 1024 * 1024


@fieldwise_init
struct CrossJoinPlan(Copyable, Movable):
    var left_scan: Int
    var right_scan: Int
    var left_names: List[String]
    var right_names: List[String]
    var right_output_names: List[String]
    var left_rows: Int
    var right_rows: Int
    var output_rows: Int


def _i32_storage_supported(source: Series) -> Bool:
    for part in source.chunks():
        if len(part) == 0:
            continue
        if not part._data.isa[Column[Int32]]():
            return False
        ref column = part._data[Column[Int32]]
        if column._data.repeats() or column._bits.repeats():
            return False
    return True


def plan_cross_join(region: LazyFrame) raises -> Optional[CrossJoinPlan]:
    ref nodes = region._plan._nodes
    if len(nodes) != 3 or nodes[2].kind != JOIN:
        return None
    ref node = nodes[2]
    if (
        node.how != JOIN_CROSS
        or node.left not in [0, 1]
        or node.right != 1 - node.left
        or nodes[0].kind != SCAN_FRAME
        or nodes[1].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].source_failure
        or len(node.join_left_keys()) != 0
        or len(node.join_right_keys()) != 0
    ):
        return None
    var left = row_scan_frame(region, node.left)
    var right = row_scan_frame(region, node.right)
    if left.height() >= Int(UInt32.max) or right.height() >= Int(UInt32.max):
        return None
    if right.height() and left.height() > MAX_CROSS_ROWS // right.height():
        return None
    var output_rows = left.height() * right.height()
    if output_rows > MAX_CROSS_ROWS:
        return None
    var left_names = left.columns()
    var right_names = right.columns()
    if not left_names or not right_names:
        return None
    var right_output_names: List[String]
    try:
        right_output_names = left._cross_names(
            right, node.text, node.join_suffix()
        )
    except:
        return None
    for name in left_names:
        if left.column(name).dtype() != DataType.INT32:
            return None
        if left.column(name).n_chunks() > 1 or not _i32_storage_supported(
            left.column(name)
        ):
            return None
    for name in right_names:
        if right.column(name).dtype() != DataType.INT32:
            return None
        if right.column(name).n_chunks() > 1 or not _i32_storage_supported(
            right.column(name)
        ):
            return None
    if not gather_supported(left, left_names) or not gather_supported(
        right, right_names
    ):
        return None
    if (
        output_rows * (len(left_names) + len(right_names)) * 5
        > MAX_CROSS_OUTPUT_BYTES
    ):
        return None
    return CrossJoinPlan(
        node.left,
        node.right,
        left_names^,
        right_names^,
        right_output_names^,
        left.height(),
        right.height(),
        output_rows,
    )


def _gather_i32(
    scope: Scope,
    source: Series,
    left_rows: Int,
    right_rows: Int,
    left_side: Bool,
    name: String,
    mut times: HandoffTimings,
    zero_copy: Bool,
) raises -> Series:
    var rows = left_rows * right_rows
    if rows == 0:
        return Series(name, Column[Int32](List[Int32]()))
    var ctx = scope.context()
    var output_bytes = rows * 4
    # _place accounts for the input values and bitmap separately.
    var owned = output_bytes + rows + 1
    var staging = output_bytes + 2 * rows + (rows + 7) // 8
    var reservation = _NativeReservation(
        scope, owned + staging, owned=owned, staging=staging
    )
    var started = Int(perf_counter_ns())
    var input = _place[DType.int32](scope, source, zero_copy)
    var input_validity = input.validity()
    var input_bits = (
        input_validity.take() if input_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var output = ctx.enqueue_create_buffer[DType.int32](rows)
    var output_bits = ctx.enqueue_create_buffer[DType.uint8](rows)
    var host_values = List[Int32](length=rows, fill=0)
    var host_bits = List[UInt8](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[cross_gather_i32](
            input.values(),
            UInt64(input.value_offset),
            input_bits,
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(left_rows),
            UInt32(right_rows),
            UInt32(rows),
            UInt32(1 if left_side else 0),
            output,
            output_bits,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(host_values.unsafe_ptr(), output)
        ctx.enqueue_copy(host_bits.unsafe_ptr(), output_bits)
        scope.synchronize()
        scope.record_download(rows * 5)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            input_bits^,
            output^,
            output_bits^,
            host_values^,
            host_bits^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](length=rows, fill=False)
    for i in range(rows):
        valid[i] = host_bits[i] != 0
    var result = Series(name, Column[Int32](host_values^, valid))
    _ = (input^, input_bits^, output^, output_bits^, host_bits^, reservation^)
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_cross_join(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal cross joins require an Apple compilation target")
    else:
        var offered = plan_cross_join(region)
        if not offered:
            raise Error("Unsupported Metal bounded Int32 cross join")
        var plan = offered.take()
        var left = row_scan_frame(region, plan.left_scan)
        var right = row_scan_frame(region, plan.right_scan)
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var columns = List[Series](
            capacity=len(plan.left_names) + len(plan.right_names)
        )
        for name in plan.left_names:
            columns.append(
                _gather_i32(
                    scope,
                    left.column(name),
                    plan.left_rows,
                    plan.right_rows,
                    True,
                    name,
                    times,
                    zero_copy,
                )
            )
        for i in range(len(plan.right_names)):
            columns.append(
                _gather_i32(
                    scope,
                    right.column(plan.right_names[i]),
                    plan.left_rows,
                    plan.right_rows,
                    False,
                    plan.right_output_names[i],
                    times,
                    zero_copy,
                )
            )
        scope.mark_success()
        return (DataFrame(columns^, height=plan.output_rows), times^)
