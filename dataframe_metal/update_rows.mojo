"""Bounded direct updates over resident Int32 payload columns."""
from std.time import perf_counter_ns
from std.collections import Dict
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.planning.model import SCAN_FRAME, ROW_INDEX, DROP
from .cross_join import _i32_storage_supported
from .accelerator.gpu.update_rows import update_i32
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct UpdateRowsPlan(Copyable, Movable):
    var include_nulls: Bool
    var output_rows: Int
    var keys: List[String]
    var indices: List[Int32]


def plan_update_rows(region: LazyFrame) raises -> Optional[UpdateRowsPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 9
        or nodes[8].kind != DROP
        or nodes[0].kind != SCAN_FRAME
        or nodes[2].kind != SCAN_FRAME
        or nodes[1].kind != ROW_INDEX
        or nodes[3].kind != ROW_INDEX
        or nodes[0].source_failure
        or nodes[2].source_failure
    ):
        return None
    var left = row_scan_frame(region, 0)
    var right = row_scan_frame(region, 2)
    if left.width() != right.width() or not left.columns() or left.width() > 64:
        return None
    if max(left.height(), right.height()) > 1_000_000:
        return None
    if max(left.height(), right.height()) * len(left.columns()) > 8_000_000:
        return None
    for frame in [left.copy(), right.copy()]:
        for name in frame.columns():
            var source = frame.column(name)
            if source.dtype() != DataType.INT32 or source.n_chunks() > 1:
                return None
            if not _i32_storage_supported(source):
                return None
    var left_keys = List[String]()
    var right_keys = List[String]()
    var indices = List[Int32]()
    ref joined = nodes[5]
    if len(nodes[1].names) != 1 or len(nodes[3].names) != 1:
        return None
    if nodes[1].row_index_name() == nodes[3].row_index_name():
        if left.columns() != right.columns():
            return None
    else:
        if (
            left.width() != 2
            or len(joined.join_left_keys()) != 1
            or len(joined.join_right_keys()) != 1
        ):
            return None
        left_keys = joined.join_left_keys().copy()
        right_keys = joined.join_right_keys().copy()
        if (
            left_keys[0] not in left.columns()
            or right_keys[0] not in right.columns()
        ):
            return None
        for name in left.columns():
            if name != left_keys[0] and (
                name not in right.columns() or name == right_keys[0]
            ):
                return None
        var lhs = left.column(left_keys[0])
        var rhs = right.column(right_keys[0])
        if lhs.null_count() or rhs.null_count():
            return None
        var lookup = Dict[Int32, Int]()
        for i in range(right.height()):
            var key = rhs.int32().value(i)
            if key in lookup:
                return None
            lookup[key] = i
        for i in range(left.height()):
            indices.append(Int32(lookup.get(lhs.int32().value(i), -1)))
    # Compare every operator against the public lowering, including aliases,
    # join validation, null policy, ordering and hidden column removal.
    for overwrite in [False, True]:
        var a = LazyFrame(_context=region._plan.with_input(left))
        var b = LazyFrame(_context=region._plan.with_input(right))
        var expected = a._update_with_names(
            b,
            left_keys,
            right_keys,
            "left",
            overwrite,
            "left",
            left.columns(),
            right.columns(),
        )
        if len(expected._plan._nodes) != len(nodes):
            continue
        var combined = region.copy()
        var classes = List[Int]()
        for i in range(len(nodes)):
            classes.append(i)
        for i in range(len(nodes)):
            combined._plan._nodes.append(
                expected._plan._nodes[i].copy(), logical=True
            )
        var matches = True
        for i in range(len(nodes)):
            if i != 0 and i != 2:
                if not combined._same_node(
                    i, i + len(nodes), classes, List[Int]()
                ):
                    matches = False
                    break
        if matches:
            return UpdateRowsPlan(
                overwrite, left.height(), left_keys^, indices^
            )
    return None


def _update_i32(
    scope: Scope,
    indices: List[Int32],
    source: Series,
    other: Series,
    left_rows: Int,
    right_rows: Int,
    overwrite: Bool,
    name: String,
    mut times: HandoffTimings,
    zero_copy: Bool,
) raises -> Series:
    var rows = left_rows
    if rows == 0:
        return Series(name, Column[Int32](List[Int32]()))
    var ctx = scope.context()
    var output_bytes = rows * 4
    # _place accounts for the input values and bitmap separately.
    var owned = output_bytes + rows + 2
    var staging = output_bytes + 2 * rows + (rows + 7) // 8
    owned += 4 * max(1, len(indices))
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
    var patch = _place[DType.int32](scope, other, zero_copy)
    var bitmap = patch.validity()
    var patch_bits = bitmap.take() if bitmap else ctx.enqueue_create_buffer[
        DType.uint8
    ](1)
    var mapping = ctx.enqueue_create_buffer[DType.int32](max(1, len(indices)))
    if len(indices):
        ctx.enqueue_copy(mapping, indices.unsafe_ptr())
        scope.record_upload(len(indices) * 4)
    var output = ctx.enqueue_create_buffer[DType.int32](rows)
    var output_bits = ctx.enqueue_create_buffer[DType.uint8](rows)
    var host_values = List[Int32](length=rows, fill=0)
    var host_bits = List[UInt8](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        ctx.enqueue_function[update_i32](
            input.values(),
            UInt64(input.value_offset),
            input_bits,
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            patch.values(),
            UInt64(patch.value_offset),
            patch_bits,
            UInt64(patch.validity_bit_offset),
            UInt32(patch.has_validity()),
            mapping,
            UInt32(len(indices)),
            UInt32(right_rows),
            UInt32(rows),
            UInt32(1 if overwrite else 0),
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
            mapping^,
            patch^,
            patch_bits^,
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
    _ = (
        mapping^,
        patch^,
        patch_bits^,
        input^,
        input_bits^,
        output^,
        output_bits^,
        host_bits^,
        reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_update_rows(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal updates require an Apple compilation target")
    else:
        var offered = plan_update_rows(region)
        if not offered:
            raise Error("Unsupported Metal bounded Int32 update")
        var plan = offered.take()
        var left = row_scan_frame(region, 0)
        var right = row_scan_frame(region, 2)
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
        var columns = List[Series]()
        for name in left.columns():
            if right.height() == 0 or name in plan.keys:
                columns.append(left.column(name))
                continue
            columns.append(
                _update_i32(
                    scope,
                    plan.indices,
                    left.column(name),
                    right.column(name),
                    left.height(),
                    right.height(),
                    plan.include_nulls,
                    name,
                    times,
                    zero_copy,
                )
            )
        scope.mark_success()
        return (DataFrame(columns^, height=plan.output_rows), times^)
