"""Stage the two list spans and compact membership marks in input order."""
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    ListColumn,
    Series,
)
from dataframe.storage.column import _pack_bits
from .accelerator.gpu.target import MetalContext, METAL_TARGET
from .accelerator.gpu.list_sets import mark_sets
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation
from .list_sets_plan import plan_list_sets
from .row_selection_layout import row_scan_frame


def _mark(
    ctx: MetalContext,
    scope: Scope,
    values: List[Int64],
    bounds: List[Int32],
    mode: Int,
    mut timings: HandoffTimings,
) raises -> List[UInt8]:
    var started = Int(perf_counter_ns())
    var rows = len(bounds) // 2
    var size = checked_add(
        checked_mul(len(values), 9), checked_mul(len(bounds), 4)
    )
    var reservation = _NativeReservation(
        scope, checked_mul(size, 2), owned=size, staging=size
    )
    var keys = ctx.enqueue_create_buffer[DType.int64](len(values))
    var offsets = ctx.enqueue_create_buffer[DType.int32](len(bounds))
    var marks = ctx.enqueue_create_buffer[DType.uint8](len(values))
    var keep = List[UInt8](length=len(values), fill=0)
    try:
        scope.enqueue_upload(ctx, keys, values.unsafe_ptr())
        scope.enqueue_upload(ctx, offsets, bounds.unsafe_ptr())
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[mark_sets](
            keys,
            offsets,
            UInt32(mode),
            UInt32(rows),
            marks,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        ctx.enqueue_copy(keep.unsafe_ptr(), marks)
        scope.synchronize()
        scope.record_download(len(values))
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (keys^, offsets^, marks^, keep^, reservation^)
        raise error^
    timings.kernel_ns += Int(perf_counter_ns()) - started
    _ = (keys^, offsets^, marks^, reservation^)
    return keep^


def execute_list_sets(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal list sets requires an Apple compilation target")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var offered = plan_list_sets(region)
        if not offered:
            raise Error(
                "Metal unsupported [handoff]: list sets was not accepted"
            )
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)

        var lhs = frame.column(plan.source)
        var rhs = frame.column(plan.other)
        ref a = lhs._data[ListColumn]
        ref b = rhs._data[ListColumn]
        var left_child = a.child()
        var right_child = b.child()
        ref left = left_child._data[Column[Int32]]
        ref right = right_child._data[Column[Int32]]
        var parent_valid = List[Bool]()
        var bounds = List[Int32]()
        bounds.append(0)
        var keys = List[Int64]()
        # A sentinel outside Int32 gives every null the same identity.
        for row in range(plan.rows):
            var present = a._valid(row) and b._valid(row)
            parent_valid.append(present)
            if present:
                for i in range(a._start(row), a._end(row)):
                    keys.append(
                        Int64(left.value(i)) if left.is_valid(i) else Int64.max
                    )
            bounds.append(Int32(len(keys)))
            if present:
                for j in range(b._start(row), b._end(row)):
                    keys.append(
                        Int64(right.value(j)) if right.is_valid(
                            j
                        ) else Int64.max
                    )
            bounds.append(Int32(len(keys)))
        var timings = HandoffTimings()
        var keep = List[UInt8]()
        if len(keys):
            var started = Int(perf_counter_ns())
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var ctx = scope.context()
            timings.context_ns = Int(perf_counter_ns()) - started

            keep = _mark(ctx, scope, keys, bounds, plan.mode, timings)
            scope.mark_success()
        var offsets = List[Int64]()
        offsets.append(0)
        var values = List[Int32]()
        var valid = List[Bool]()
        for row in range(plan.rows):
            for i in range(Int(bounds[2 * row]), Int(bounds[2 * row + 2])):
                if keep[i] > 1:
                    raise Error("Invalid Metal set membership")
                if keep[i]:
                    valid.append(keys[i] != Int64.max)
                    values.append(
                        Int32(keys[i]) if keys[i] != Int64.max else Int32(0)
                    )
            offsets.append(Int64(len(values)))
        var out_child = Series("item", Column[Int32](values^, valid))
        var parent_bits = _pack_bits(parent_valid)
        var output = Series(
            plan.output,
            ListColumn(offsets^, out_child^, parent_bits^),
        )
        return (DataFrame([output^], height=plan.rows), timings^)
