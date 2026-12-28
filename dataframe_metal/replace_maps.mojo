"""Bounded direct Metal mapping for Int32 replace expressions."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    LIT_INT,
    LIT_NULL,
    REPLACE,
    REPLACE_STRICT,
    Node,
    literal_int128,
    replace_literals,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from std.time import perf_counter_ns
from .accelerator.gpu.query_scope import (
    Scope,
    shared_service,
    checked_add,
    checked_mul,
)
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame
from .accelerator.gpu.replace_map import replace_map

comptime MAX_MAP_ITEMS = 32


@fieldwise_init
struct ReplaceMapPlan(Copyable, Movable):
    var source: String
    var output: String
    var strict: Bool
    var old: List[Int32]
    var old_valid: List[Bool]
    var new: List[Int32]
    var new_valid: List[Bool]
    var single_new: Bool
    var default: Int32
    var default_valid: Bool


def _map_item(node: Node, mut value: Int32, mut valid: Bool) -> Bool:
    if node.dtypes:
        if not node.dtypes[0]:
            return False
        var dtype = node.dtypes[0].value()
        if dtype not in [DataType.INT32, DataType.INT64, DataType.NULL]:
            return False
    if node.op == LIT_NULL:
        value = 0
        valid = False
        return True
    if node.op != LIT_INT:
        return False
    var number = literal_int128(node)
    if number < Int128(Int32.min) or number > Int128(Int32.max):
        return False
    value = number.cast[DType.int32]()
    valid = True
    return True


def plan_replace_map(region: LazyFrame) raises -> Optional[ReplaceMapPlan]:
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
    if len(expression._nodes) < 2:
        return None
    ref source_node = expression._nodes[0]
    ref node = expression._nodes[len(expression._nodes) - 1]
    if (
        source_node.op != COL
        or node.left != 0
        or node.op not in [REPLACE, REPLACE_STRICT]
        or len(expression._nodes) != (3 if node.op == REPLACE_STRICT else 2)
        or node.right >= len(expression._nodes) - 1
        or node.text.byte_length() > 4096
        or node.text2.byte_length() > 4096
        or (node.op == REPLACE and node.right != -1)
        or (node.op == REPLACE_STRICT and node.right < 0)
        or (
            node.op == REPLACE_STRICT
            and (
                len(node.dtypes) != 1
                or not node.dtypes[0]
                or node.dtypes[0].value() != DataType.INT32
            )
        )
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if source_node.text not in frame.columns():
        return None
    var source = frame.column(source_node.text)
    if source.dtype() != DataType.INT32:
        return None
    for part in source.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
    var old_nodes = replace_literals(node.text)
    var new_nodes = replace_literals(node.text2)
    if (
        len(old_nodes) == 0
        or len(old_nodes) > MAX_MAP_ITEMS
        or (len(new_nodes) != len(old_nodes) and len(new_nodes) != 1)
    ):
        return None
    var old = List[Int32](capacity=len(old_nodes))
    var old_valid = List[Bool](capacity=len(old_nodes))
    for entry in old_nodes:
        var value = Int32(0)
        var valid = False
        if not _map_item(entry, value, valid):
            return None
        for j in range(len(old)):
            if old_valid[j] == valid and (not valid or old[j] == value):
                # Leave duplicate errors to CPU replace validation.
                return None
        old.append(value)
        old_valid.append(valid)
    var new = List[Int32](capacity=len(new_nodes))
    var new_valid = List[Bool](capacity=len(new_nodes))
    for entry in new_nodes:
        var value = Int32(0)
        var valid = False
        if not _map_item(entry, value, valid):
            return None
        new.append(value)
        new_valid.append(valid)
    var default = Int32(0)
    var default_valid = False
    if node.op == REPLACE_STRICT:
        ref fallback = expression._nodes[node.right]
        if not _map_item(fallback, default, default_valid):
            return None
    return ReplaceMapPlan(
        source_node.text.copy(),
        expression._name.copy(),
        node.op == REPLACE_STRICT,
        old^,
        old_valid^,
        new^,
        new_valid^,
        len(new_nodes) == 1,
        default,
        default_valid,
    )


def replace_map_key(plan: ReplaceMapPlan) -> String:
    return (
        String("replace_map:v1:")
        + String(Int(plan.strict))
        + ":n="
        + String(len(plan.old))
        + ":new="
        + String(Int(plan.single_new))
        + ":default="
        + String(Int(plan.default_valid))
    )


def execute_replace_map(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal replace maps require an Apple compilation target")
    else:
        var accepted = plan_replace_map(region)
        if not accepted:
            raise Error("Metal replace map did not accept this region")
        var plan = accepted.take()
        var source = row_scan_frame(region, 0).column(plan.source)
        var rows = len(source)
        if rows == 0:
            return (
                DataFrame([Series.full_null(plan.output, DataType.INT32, 0)]),
                HandoffTimings(),
            )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var map_bytes = checked_mul(
            checked_add(len(plan.old), len(plan.new)), 8
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var originals = List[UInt32]()
        var replacements = List[UInt32]()
        for bit in plan.old_valid:
            originals.append(UInt32(bit))
        for bit in plan.new_valid:
            replacements.append(UInt32(bit))
        var info = scope.info()
        var window = 65536
        if info[2] >= 0:
            window = min(
                window, max(1, (info[2] - info[0] - 2 * map_bytes - 1) // 22)
            )
        var pieces = List[Series]()
        for part in source.chunks():
            for start in range(0, len(part), window):
                var slice = part.slice(start, min(window, len(part) - start))
                pieces.append(
                    _run_window(
                        scope,
                        plan,
                        slice,
                        originals,
                        replacements,
                        map_bytes,
                        zero_copy and info[2] < 0,
                        times,
                    )
                )
        var result = DataFrame([Series._from_chunks(pieces)])
        scope.mark_success()
        return (result^, times^)


def _run_window(
    scope: Scope,
    plan: ReplaceMapPlan,
    source: Series,
    old_bits: List[UInt32],
    new_bits: List[UInt32],
    map_bytes: Int,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("Metal replace maps require Metal")
    else:
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        var rows = len(source)
        var data_bytes = checked_mul(rows, 8)
        var owned = checked_add(1, checked_add(data_bytes, map_bytes))
        var staging = checked_add(data_bytes, map_bytes)
        var reservation = _NativeReservation(
            scope, checked_add(owned, staging), owned=owned, staging=staging
        )
        var input = _place[DType.int32](scope, source, zero_copy)
        var old_values = ctx.enqueue_create_buffer[DType.int32](len(plan.old))
        var old_valid = ctx.enqueue_create_buffer[DType.uint32](len(plan.old))
        var new_values = ctx.enqueue_create_buffer[DType.int32](len(plan.new))
        var new_valid = ctx.enqueue_create_buffer[DType.uint32](len(plan.new))
        var values = ctx.enqueue_create_buffer[DType.int32](rows)
        var validity = ctx.enqueue_create_buffer[DType.uint32](rows)
        var output = List[Int32](length=rows, fill=0)
        var output_valid = List[UInt32](length=rows, fill=0)
        var input_bits = input.validity()
        var nullable = Bool(input_bits)
        var safe_bits = (
            input_bits.take() if nullable else ctx.enqueue_create_buffer[
                DType.uint8
            ](1)
        )
        try:
            scope.enqueue_upload(ctx, old_values, plan.old.unsafe_ptr())
            scope.enqueue_upload(ctx, old_valid, old_bits.unsafe_ptr())
            scope.enqueue_upload(ctx, new_values, plan.new.unsafe_ptr())
            scope.enqueue_upload(ctx, new_valid, new_bits.unsafe_ptr())
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[replace_map](
                input.values().create_sub_buffer[DType.int32](
                    input.value_offset, rows
                ),
                safe_bits,
                UInt32(input.validity_bit_offset),
                UInt32(nullable),
                old_values,
                old_valid,
                new_values,
                new_valid,
                UInt32(len(plan.old)),
                UInt32(plan.single_new),
                UInt32(plan.strict),
                plan.default,
                UInt32(plan.default_valid),
                UInt32(rows),
                values,
                validity,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, values, output.unsafe_ptr())
            scope.enqueue_download(ctx, validity, output_valid.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                input^,
                safe_bits^,
                old_values^,
                old_valid^,
                new_values^,
                new_valid^,
                values^,
                validity^,
                reservation^,
                output^,
                output_valid^,
            )
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var valid = List[Bool](capacity=rows)
        for bit in output_valid:
            valid.append(bit != 0)
        var result = Series(plan.output, Column[Int32](output^, valid))
        _ = (
            input^,
            old_values^,
            old_valid^,
            new_values^,
            new_valid^,
            values^,
            validity^,
            reservation^,
            safe_bits^,
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        return result^
