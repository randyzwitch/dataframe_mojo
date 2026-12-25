from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    ListColumn,
    Series,
    StructColumn,
)
from dataframe.expr import COL, ARR_TO_LIST, LIST_TO_STRUCT, split_names
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.list_transforms import _row_bits
from .accelerator.gpu.nested_fields import gather_field
from .accelerator.gpu.target import MetalContext, METAL_TARGET
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame
from std.time import perf_counter_ns
from std.sys import size_of


@fieldwise_init
struct NestedFields(Copyable, Movable):
    var source: String
    var output: String
    var names: List[String]


def plan_nested_fields(region: LazyFrame) raises -> Optional[NestedFields]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.kind != SELECT
        or root.left != 0
        or len(root.exprs) != 1
    ):
        return None
    ref expression = root.exprs[0]
    ref nodes = expression._nodes
    if len(nodes) < 2 or len(nodes) > 4 or nodes[0].op != COL:
        return None
    var frame = row_scan_frame(region, 0)
    ref name = nodes[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    var list_index = 0
    if dtype.is_array():
        if len(nodes) < 3:
            return None
        ref view = nodes[1]
        if (
            view.op != ARR_TO_LIST
            or view.left != 0
            or view.min_count not in [0, 1]
        ):
            return None
        list_index = 1
    elif not dtype.is_list():
        return None
    ref op = nodes[len(nodes) - 1]
    if (
        len(nodes) != list_index + 2
        or op.op != LIST_TO_STRUCT
        or op.left != list_index
        or op.text.byte_length() == 0
        or (list_index and nodes[1].min_count != 0)
        or dtype.inner() != DataType.INT32
    ):
        return None
    var names = split_names(op.text)
    if len(names) > 32 or not names:
        return None
    var seen = List[String]()
    for field in names:
        if field in seen:
            return None
        seen.append(field.copy())
    if source.is_chunked() or not source._data.isa[ListColumn]():
        return None
    ref lists = source._data[ListColumn]
    if lists._offsets.repeats() or lists._bits.repeats():
        return None
    var child = lists.child()
    if (
        child.dtype() != DataType.INT32
        or child.is_chunked()
        or not child._data.isa[Column[Int32]]()
        or len(child) > 4194304
        or len(source) > 1048576
        or len(source) * len(names) > 4194304
    ):
        return None
    ref physical = child._data[Column[Int32]]
    if physical._data.repeats() or physical._bits.repeats():
        return None
    return NestedFields(name.copy(), expression._name.copy(), names^)


def _gather_field(
    ctx: MetalContext,
    scope: Scope,
    source: ListColumn,
    child: Series,
    child_rows: Int,
    field: Int,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var input = _place[DType.int32](scope, child, zero_copy)
    var offset_bytes = checked_mul(child_rows + 1, size_of[Int64]())
    var child_bytes = checked_mul(child_rows, size_of[Int32]())
    var validity_bytes = checked_mul(child_rows, size_of[UInt8]())
    var result_bytes = checked_add(child_bytes, validity_bytes)
    var dummy_validity_bytes = size_of[
        UInt8
    ]() if not input.has_validity() else 0
    var device_bytes = checked_add(
        checked_add(offset_bytes, result_bytes),
        dummy_validity_bytes,
    )
    var staging_bytes = checked_add(offset_bytes, result_bytes)
    var total_bytes = checked_add(device_bytes, staging_bytes)
    var reservation = _NativeReservation(
        scope,
        total_bytes,
        owned=device_bytes,
        staging=staging_bytes,
    )
    var source_offsets = ctx.enqueue_create_buffer[DType.int64](child_rows + 1)
    var output_values = ctx.enqueue_create_buffer[DType.int32](child_rows)
    var output_validity = ctx.enqueue_create_buffer[DType.uint8](child_rows)
    var child_validity = input.validity()
    var child_bits = (
        child_validity.take() if child_validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
    )
    var source_base = source._offset
    var host_values = List[Int32](length=child_rows, fill=0)
    var host_validity = List[UInt8](length=child_rows, fill=0)
    try:
        scope.enqueue_upload(
            ctx,
            source_offsets,
            source._offsets[].span().unsafe_ptr().unsafe_offset(source_base),
        )
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[gather_field](
            source_offsets,
            input.values(),
            child_bits,
            UInt64(input.value_offset),
            UInt64(input.validity_bit_offset),
            UInt32(input.has_validity()),
            UInt32(child_rows),
            Int64(field),
            output_values,
            output_validity,
            grid_dim=(child_rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(host_values.unsafe_ptr(), output_values)
        ctx.enqueue_copy(host_validity.unsafe_ptr(), output_validity)
        scope.synchronize()
        scope.record_download(result_bytes)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            input^,
            source_offsets^,
            output_values^,
            output_validity^,
            child_bits^,
            host_values^,
            host_validity^,
            reservation^,
        )
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var valid = List[Bool](capacity=child_rows)
    for bit in host_validity:
        if bit > 1:
            raise Error("Invalid Metal list gather validity")
        valid.append(bit != 0)
    _ = (
        input^,
        source_offsets^,
        output_values^,
        output_validity^,
        child_bits^,
        host_validity^,
        reservation^,
    )
    timings.finish_ns += Int(perf_counter_ns()) - started
    return Series("item", Column[Int32](host_values^, valid))


def execute_nested_fields(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal nested fields requires an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_nested_fields(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: nested fields was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var source_series = frame.column(plan.source)
        ref lists = source_series._data[ListColumn]
        var child = lists.child()
        var rows = len(lists)
        var fields = List[Series](capacity=len(plan.names))
        var timings = HandoffTimings()
        if rows == 0 or len(child) == 0:
            for name in plan.names:
                fields.append(Series.full_null(name, DataType.INT32, rows))
        else:
            var started = Int(perf_counter_ns())
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var ctx = scope.context()
            timings.context_ns = Int(perf_counter_ns()) - started
            for field in range(len(plan.names)):
                var values = _gather_field(
                    ctx, scope, lists, child, rows, field, zero_copy, timings
                )
                fields.append(values.rename(plan.names[field]))
            scope.mark_success()
        var output = Series(
            plan.output, StructColumn(fields^, _row_bits(lists), rows)
        )
        return (DataFrame([output^], height=rows), timings^)
