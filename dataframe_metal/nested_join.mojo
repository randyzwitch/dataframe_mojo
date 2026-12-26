"""Metal segmented join sizing with checked host UTF-8 assembly."""
from std.time import perf_counter_ns
from dataframe import DataFrame, LazyFrame, ListColumn, Series, StringColumn
from dataframe.storage.string import StringBuilder
from dataframe.text.bytes import _Bytes
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.nested_join import joined_sizes
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation
from .nested_join_plan import plan_nested_join
from .row_selection_layout import row_scan_frame


def execute_nested_join(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal nested join requires an Apple compilation target")
    else:
        var offered = plan_nested_join(region)
        if not offered:
            raise Error("Metal unsupported [handoff]: nested join")
        var plan = offered.take()
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var timings = HandoffTimings()
        var n = plan.rows
        if n == 0:
            return (
                DataFrame([Series(plan.output, StringColumn(List[String]()))]),
                timings^,
            )
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        ref lists = source._data[ListColumn]
        var child = lists.child()
        ref text = child._data[StringColumn]
        var base = lists._start(0)
        var count = lists._end(n - 1) - base
        var delimiter = plan.separator.as_bytes()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        timings.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var owned = 8 * (2 * n + count + 2) + max(count, 1)
        var staging = 8 * n + max(count, 1)
        var reservation = _NativeReservation(
            scope, owned + staging, owned=owned, staging=staging
        )
        var parents = ctx.enqueue_create_buffer[DType.int64](n + 1)
        var offsets = ctx.enqueue_create_buffer[DType.int64](count + 1)
        var valid = ctx.enqueue_create_buffer[DType.uint8](max(count, 1))
        var sizes = ctx.enqueue_create_buffer[DType.int64](n)
        var flags = List[UInt8](length=max(count, 1), fill=0)
        for j in range(count):
            flags[j] = UInt8(text._valid(base + j))
        var lengths = List[Int64](length=n, fill=0)
        try:
            scope.enqueue_upload(
                ctx,
                parents,
                lists._offsets[]
                .span()
                .unsafe_ptr()
                .unsafe_offset(lists._offset),
            )
            scope.enqueue_upload(
                ctx,
                offsets,
                text.unsafe_offsets().unsafe_offset(text._offset + base),
            )
            scope.enqueue_upload(ctx, valid, flags.unsafe_ptr())
            timings.upload_ns = Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[joined_sizes](
                parents,
                offsets,
                valid,
                Int64(base),
                UInt32(n),
                Int64(len(delimiter)),
                UInt32(plan.strict),
                sizes,
                grid_dim=(n + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            ctx.enqueue_copy(lengths.unsafe_ptr(), sizes)
            scope.synchronize()
            scope.record_download(n * 8)
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                parents^,
                offsets^,
                valid^,
                sizes^,
                flags^,
                lengths^,
                reservation^,
            )
            raise error^
        _ = (parents^, offsets^, valid^, sizes^, flags^, reservation^)
        timings.kernel_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var total = 0
        for i in range(n):
            if lengths[i] < -1 or lengths[i] > 67108864:
                raise Error("Invalid Metal join size")
            if lists._valid(i) and lengths[i] >= 0:
                total += Int(lengths[i])
        if total > 67108864:
            raise Error("Metal join exceeds output bound")
        var rows = _Bytes(text)
        var out = StringBuilder(n, total)
        for i in range(n):
            if not lists._valid(i) or lengths[i] == -1:
                out.append_null()
                continue
            var before = len(out._bytes)
            var first = True
            for j in range(lists._start(i), lists._end(i)):
                if text._valid(j):
                    if not first:
                        out._bytes.extend(delimiter)
                    out._bytes.extend(rows.get(j))
                    first = False
            if len(out._bytes) - before != Int(lengths[i]):
                raise Error("Metal join size mismatch")
            out._offsets.append(Int64(len(out._bytes)))
            out._push_bit(True)
        var result = Series(plan.output, out^.finish())
        timings.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (DataFrame([result^], height=n), timings^)
