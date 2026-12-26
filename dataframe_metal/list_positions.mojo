"""Length, element, Boolean and Int32 extrema projections over list and array offsets."""
from std.time import perf_counter_ns
from std.math import sqrt
from std.memory import bitcast
from std.sys import size_of
from dataframe import (
    StringColumn,
    BoolColumn,
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    ListColumn,
    Series,
)
from dataframe.expr import (
    ARR_TO_LIST,
    COL,
    LIST_GET,
    LIST_ITEM,
    LIST_LEN,
    LIST_ANY,
    LIST_ALL,
    LIST_MIN,
    LIST_MAX,
    LIST_ARG_MIN,
    LIST_ARG_MAX,
    LIST_SUM,
    LIST_N_UNIQUE,
    LIST_UNIQUE,
    LIST_MEAN,
    LIST_MEDIAN,
    LIST_STD,
    LIST_VAR,
    LIST_HAS,
    LIST_CONTAINS,
    LIST_COUNT_MATCHES,
    LIT_BOOL,
    LIT_STRING,
    LIT_INT,
    LIT_NULL,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.storage.column import _copy_validity
from .accelerator.gpu.list_float_contains import list_float_contains
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .accelerator.gpu.list_positions import (
    list_positions,
    list_bool_reduce,
    UNIQUE_WIDTH,
    list_bool_membership,
    UNIQUE_NULL,
    list_int32_unique,
    list_int32_reduction,
    list_int32_median,
    list_int32_membership,
)
from .accelerator.gpu.packed_bool_input import place_packed_bool
from .accelerator.gpu.typed_storage import NativeColumnAny
from .list_reverse_plan import LIST_SORT_LIMIT
from .list_text import text_rows, text_window
from .row_selection_layout import row_scan_frame
from .accelerator.faults import data_fault


@fieldwise_init
struct ListPositionPlan(Copyable, Movable):
    var source: String
    var output: String
    var lengths: Bool
    var item: Bool
    var index: Int64
    var truth: Bool
    var all: Bool
    var reduction: Int
    var membership: Int
    var bool_membership: Bool
    var target: Int64
    var target_null: Bool
    var probe: Optional[String]
    var ddof: Int


def plan_list_position(region: LazyFrame) raises -> Optional[ListPositionPlan]:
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
    if list_index and nodes[1].min_count == 1:
        # Strict array indices fail at binding, even if every row is null.
        if (
            op.op != LIST_GET
            or nodes[1].integer != op.integer
            or Int(op.integer) < -dtype.width()
            or Int(op.integer) >= dtype.width()
        ):
            return None
    if op.op == LIST_ITEM and (
        list_index or source.is_chunked() or Int(op.integer) not in [0, 1]
    ):
        return None
    var membership = op.op == LIST_HAS or op.op == LIST_COUNT_MATCHES
    var bool_membership = membership and dtype.inner() == DataType.BOOL
    var floating = op.op == LIST_CONTAINS
    if floating:
        if (
            len(nodes) != list_index + 2
            or op.left != list_index
            or op.right >= 0
            or op.extra >= 0
            or op.min_count != 2
            or dtype.inner() != DataType.FLOAT64
        ):
            return None
        membership = True
    elif membership:
        if (
            len(nodes) != list_index + 3
            or op.left != list_index
            or op.right != len(nodes) - 2
            or op.right <= list_index
            or op.extra >= 0
            or (
                not bool_membership
                and dtype.inner() not in [DataType.INT32, DataType.STRING]
            )
        ):
            return None
    elif (
        op.op
        not in [
            LIST_GET,
            LIST_ITEM,
            LIST_LEN,
            LIST_ANY,
            LIST_ALL,
            LIST_MIN,
            LIST_MAX,
            LIST_ARG_MIN,
            LIST_ARG_MAX,
            LIST_SUM,
            LIST_N_UNIQUE,
            LIST_UNIQUE,
            LIST_MEAN,
            LIST_MEDIAN,
            LIST_STD,
            LIST_VAR,
        ]
        or op.left != len(nodes) - 2
        or op.right >= 0
        or op.extra >= 0
    ):
        return None
    elif len(nodes) != list_index + 2:
        return None
    var target = Int64(0)
    var target_null = False
    var probe = Optional[String]()
    if floating:
        target = bitcast[DType.int64](op.floating)
    elif membership:
        ref item = nodes[op.right]
        if dtype.inner() == DataType.STRING:
            if item.op != LIT_STRING or item.text.byte_length() > 256:
                return None
            probe = item.text.copy()
        elif item.op == LIT_NULL:
            target_null = True
            if len(item.dtypes) == 0 or not item.dtypes[0]:
                return None
            var target_dtype = item.dtypes[0].value()
            if (
                target_dtype != DataType.NULL
                and target_dtype != dtype.inner()
                and (bool_membership or target_dtype != DataType.INT64)
            ):
                return None
        elif bool_membership:
            if item.op != LIT_BOOL:
                return None
            target = item.integer
        elif item.op == LIT_INT:
            if (
                item.text
                and item.text != DataType.INT32.name()
                and item.text != DataType.INT64.name()
            ):
                return None
            target = item.integer
        else:
            return None
    if op.op in [LIST_STD, LIST_VAR] and op.min_count < 0:
        return None
    var truth = op.op == LIST_ANY or op.op == LIST_ALL
    var reduction = (
        op.op == LIST_MIN
        or op.op == LIST_MAX
        or op.op == LIST_ARG_MIN
        or op.op == LIST_ARG_MAX
        or op.op == LIST_SUM
        or op.op == LIST_N_UNIQUE
        or op.op == LIST_UNIQUE
        or op.op == LIST_MEAN
        or op.op == LIST_MEDIAN
        or op.op == LIST_STD
        or op.op == LIST_VAR
    )
    var distinct = op.op in [LIST_N_UNIQUE, LIST_UNIQUE]
    var width_limit = (
        UNIQUE_WIDTH if distinct else LIST_SORT_LIMIT if op.op
        == LIST_MEDIAN else 65536
    )
    if distinct and dtype.is_array() and dtype.width() > width_limit:
        return None
    if reduction and dtype.inner() != DataType.INT32:
        return None
    if truth and dtype.inner() != DataType.BOOL:
        return None
    if (
        op.op == LIST_MEDIAN
        and dtype.is_array()
        and dtype.width() > width_limit
    ):
        return None
    for part in source.chunks():
        if not len(part):
            continue
        if not part._data.isa[ListColumn]():
            return None
        ref lists = part._data[ListColumn]
        if lists._offsets.repeats() or lists._bits.repeats():
            return None
        if truth or reduction or membership:
            var child = lists.child()
            if len(child) >= Int(UInt32.max):
                return None
            if probe:
                if len(child.chunks()) != 1 or child.dtype() != DataType.STRING:
                    return None
                for chunk in child.chunks():
                    if not chunk._data.isa[StringColumn]():
                        return None
                    ref text = chunk._data[StringColumn]
                    if (
                        text._is_view_storage()
                        or text._codes
                        or text._offsets.repeats()
                        or text._bits.repeats()
                        or text._bytes.repeats()
                    ):
                        return None
                    var starts = text.unsafe_offsets().unsafe_offset(
                        text.validity_offset()
                    )
                    for row in range(len(lists)):
                        var first = lists._start(row)
                        var end = lists._end(row)
                        if (
                            end - first > 65536
                            or (
                                starts[unsafe_offset=end]
                                - starts[unsafe_offset=first]
                            )
                            > 8388608
                        ):
                            return None
            elif reduction or membership:
                for row in range(len(lists)):
                    if lists._end(row) - lists._start(row) > width_limit:
                        return None
            if reduction or (membership and not bool_membership and not probe):
                if child.dtype() != dtype.inner():
                    return None
                for child_part in child.chunks():
                    if floating:
                        if not child_part._data.isa[Column[Float64]]():
                            return None
                        ref floats = child_part._data[Column[Float64]]
                        if floats._data.repeats() or floats._bits.repeats():
                            return None
                        continue
                    if not child_part._data.isa[Column[Int32]]():
                        return None
                    ref values = child_part._data[Column[Int32]]
                    if values._data.repeats() or values._bits.repeats():
                        return None
            elif not probe:
                if child.dtype() != DataType.BOOL:
                    return None
                for child_part in child.chunks():
                    if not child_part._data.isa[BoolColumn]():
                        return None
                    ref booleans = child_part._data[BoolColumn]
                    if booleans._data.repeats() or booleans._bits.repeats():
                        return None
    return ListPositionPlan(
        name.copy(),
        expression._name.copy(),
        op.op == LIST_LEN,
        op.op == LIST_ITEM,
        op.integer,
        truth,
        op.op == LIST_ALL,
        op.op if reduction else 0,
        op.op if membership else 0,
        bool_membership,
        target,
        target_null,
        probe^,
        op.min_count if op.op == LIST_STD or op.op == LIST_VAR else 0,
    )


def _position_window(
    scope: Scope,
    lists: ListColumn,
    plan: ListPositionPlan,
    start: Int,
    rows: Int,
    mut times: HandoffTimings,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("List offsets require Metal")
    else:
        var started = Int(perf_counter_ns())
        var owned = 8 * (2 * rows + 1)
        var staging = 8 * rows
        var reservation = _NativeReservation(
            scope, owned + staging, owned=owned, staging=staging
        )
        var ctx = scope.context()
        var offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var host = List[Int64](unsafe_uninit_length=rows)
        var base = lists._offset + start
        try:
            scope.enqueue_upload(
                ctx,
                offsets,
                lists._offsets[].span().unsafe_ptr().unsafe_offset(base),
            )
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[list_positions](
                offsets,
                output,
                UInt32(rows),
                plan.index,
                UInt32(plan.lengths),
                UInt32(plan.item),
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (offsets^, output^, host^, reservation^)
            raise error^
        _ = (offsets^, output^, reservation^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var result: Series
        if plan.lengths:
            var bits = _copy_validity(lists._bits[], base, rows)
            result = Series(
                plan.output.copy(), Column[Int64](values=host^, bits=bits^)
            )
        else:
            var picks = List[Int](capacity=rows)
            var child = lists.child()
            for i in range(rows):
                var at = Int(host[i])
                if not lists._valid(start + i):
                    picks.append(-1)
                    continue
                if plan.item and at == -2:
                    var count = lists.element_count(start + i)
                    raise data_fault(
                        "list.item expects one element per list, found "
                        + String(count)
                        + " at row "
                        + String(start + i)
                        + (
                            " (allow_empty=True makes an empty list null)" if count
                            == 0 else ""
                        )
                    )
                if at < -1 or at >= len(child):
                    raise Error("Metal list index outside child storage")
                picks.append(at)
            result = child.take_or_null(picks).rename(plan.output)
        times.finish_ns += Int(perf_counter_ns()) - started
        return result^


comptime _EXTREMA_CHILD_LIMIT = 65_536
comptime _EXTREMA_PARENT_LIMIT = 4096


def _int32_reduction_rows(
    lists: ListColumn,
    start: Int,
    budget: Int,
    moments: Bool,
    compact: Bool = False,
    floating: Bool = False,
) raises -> Int:
    var first = lists._start(start)
    var hi = min(len(lists), start + _EXTREMA_PARENT_LIMIT)
    var rows = 0
    for row in range(start, hi):
        var count = lists._end(row) - first
        if count > _EXTREMA_CHILD_LIMIT:
            break
        var candidate = rows + 1
        # Allow a staging bitmap for a fragmented child, or a nonzero
        # first bit for a single source bitmap. Inputs under a budget use
        # compact copies so that page-aligned mappings cannot exceed it.
        var child_bytes = (8 if floating else 4) * count + 2 * (
            (count + 7) // 8
        )
        var peak = (64 if moments else 32) * candidate + 9 + child_bytes
        if compact:
            # One Int64 per potential child on the device and in staging.
            peak += 16 * count
        if budget >= 0 and peak > budget:
            break
        rows = candidate
    if rows == 0:
        raise Error(
            "Metal device memory budget cannot fit a list reduction row"
        )
    return rows


def _unique_lists(
    lists: ListColumn,
    name: String,
    start: Int,
    rows: Int,
    packed: List[Int64],
    status: List[UInt32],
) raises -> Series:
    """Join device-compacted spans, discarding hidden null-parent payloads."""
    var offsets = List[Int64](capacity=rows + 1)
    var values = List[Int32]()
    var valid = List[Bool]()
    var first = lists._start(start)
    offsets.append(0)
    for row in range(rows):
        var parent = start + row
        if lists._valid(parent) and len(packed):
            var count = Int(packed[row])
            var width = lists._end(parent) - lists._start(parent)
            if status[row] != 1 or count < 0 or count > width:
                raise Error("Invalid Metal list unique count")
            var base = rows + lists._start(parent) - first
            for index in range(base, base + count):
                var value = packed[index]
                valid.append(value != UNIQUE_NULL)
                values.append(
                    Int32(value) if value != UNIQUE_NULL else Int32(0)
                )
        offsets.append(Int64(len(values)))
    var bits = _copy_validity(lists._bits[], lists._offset + start, rows)
    var child = Series("item", Column[Int32](values^, valid^))
    return Series(name, ListColumn(offsets^, child^, bits^))


def _int32_reduction_window(
    scope: Scope,
    lists: ListColumn,
    plan: ListPositionPlan,
    start: Int,
    rows: Int,
    mut times: HandoffTimings,
) raises -> Series:
    var first = lists._start(start)
    var child_count = lists._end(start + rows - 1) - first
    var values_i32 = List[Int32](length=rows, fill=0)
    var values_u32 = List[UInt32](length=rows, fill=0)
    var values_i64 = List[Int64](length=rows, fill=0)
    var values_f64 = List[Float64](length=rows, fill=0)
    var valid = List[Bool](length=rows, fill=False)
    var compact = plan.reduction == LIST_UNIQUE
    if child_count == 0:
        if compact:
            return _unique_lists(
                lists, plan.output, start, rows, List[Int64](), List[UInt32]()
            )
        if plan.reduction in [LIST_SUM, LIST_N_UNIQUE]:
            for row in range(rows):
                valid[row] = lists._valid(start + row)
            return Series(plan.output.copy(), Column[Int64](values_i64^, valid))
        if plan.reduction in [LIST_MIN, LIST_MAX]:
            return Series(plan.output.copy(), Column[Int32](values_i32^, valid))
        if plan.reduction in [LIST_ARG_MIN, LIST_ARG_MAX]:
            return Series(
                plan.output.copy(), Column[UInt32](values_u32^, valid)
            )
        return Series(plan.output.copy(), Column[Float64](values_f64^, valid))
    var started = Int(perf_counter_ns())
    var offset_bytes = checked_mul(rows + 1, 8)
    var moments_mode = plan.reduction in [LIST_STD, LIST_VAR]
    var output_count = 3 * rows if moments_mode else rows
    if compact:
        output_count = checked_add(rows, child_count)
    var output_bytes = checked_add(
        checked_mul(output_count, 8), checked_mul(rows, 4)
    )
    var owned = checked_add(checked_add(offset_bytes, output_bytes), 1)
    var staging = output_bytes
    var reservation = _NativeReservation(
        scope,
        checked_add(owned, staging),
        owned=owned,
        staging=staging,
    )
    var child = lists.child().slice(first, child_count).rechunk()
    var input = _place[DType.int32](scope, child, False)
    var ctx = scope.context()
    var offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var output = ctx.enqueue_create_buffer[DType.int64](output_count)
    var result_valid = ctx.enqueue_create_buffer[DType.uint32](rows)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var host = List[Int64](unsafe_uninit_length=output_count)
    var host_valid = List[UInt32](unsafe_uninit_length=rows)
    var child_bits = input.validity()
    var bits = child_bits.take() if child_bits else empty.copy()
    var largest = plan.reduction == LIST_MAX or plan.reduction == LIST_ARG_MAX
    var argument = (
        plan.reduction == LIST_ARG_MIN or plan.reduction == LIST_ARG_MAX
    )
    var sum_mode = plan.reduction == LIST_SUM
    var mean_mode = plan.reduction == LIST_MEAN
    try:
        scope.enqueue_upload(
            ctx,
            offsets,
            lists._offsets[]
            .span()
            .unsafe_ptr()
            .unsafe_offset(lists._offset + start),
        )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if plan.reduction in [LIST_N_UNIQUE, LIST_UNIQUE]:
            if compact:
                # Unselected tail slots in each parent are downloaded too.
                ctx.enqueue_memset(output, Int64(0))
            ctx.enqueue_function[list_int32_unique](
                offsets,
                input.values(),
                bits,
                UInt32(rows),
                UInt32(child_count),
                Int64(first),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(compact),
                output,
                result_valid,
                grid_dim=rows,
                block_dim=UNIQUE_WIDTH,
            )
        elif plan.reduction == LIST_MEDIAN:
            ctx.enqueue_function[list_int32_median[LIST_SORT_LIMIT]](
                offsets,
                input.values(),
                bits,
                UInt32(rows),
                UInt32(child_count),
                Int64(first),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                output,
                result_valid,
                grid_dim=rows,
                block_dim=LIST_SORT_LIMIT,
            )
        else:
            ctx.enqueue_function[list_int32_reduction](
                offsets,
                input.values(),
                bits,
                UInt32(rows),
                UInt32(child_count),
                Int64(first),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(largest),
                UInt32(argument),
                UInt32(sum_mode),
                UInt32(mean_mode),
                UInt32(moments_mode),
                output,
                result_valid,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches()
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.enqueue_download(ctx, result_valid, host_valid.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            child^,
            input^,
            offsets^,
            output^,
            result_valid^,
            empty^,
            host^,
            host_valid^,
            bits^,
            child_bits^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    if compact:
        var nested = _unique_lists(
            lists, plan.output, start, rows, host, host_valid
        )
        _ = (
            child^,
            input^,
            offsets^,
            output^,
            result_valid^,
            empty^,
            host^,
            host_valid^,
            bits^,
            child_bits^,
            reservation^,
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        return nested^
    for row in range(rows):
        if host_valid[row] == UInt32.max:
            raise Error("Invalid Metal list reduction offsets")
        if plan.reduction in [LIST_MIN, LIST_MAX, LIST_ARG_MIN, LIST_ARG_MAX]:
            if host_valid[row] > 1:
                raise Error("Invalid Metal list reduction offsets")
            valid[row] = host_valid[row] == 1 and lists._valid(start + row)
            if valid[row]:
                if plan.reduction in [LIST_MIN, LIST_MAX]:
                    values_i32[row] = Int32(host[row])
                else:
                    values_u32[row] = UInt32(host[row])
        elif plan.reduction in [LIST_SUM, LIST_N_UNIQUE]:
            valid[row] = lists._valid(start + row)
            values_i64[row] = host[row]
        elif plan.reduction in [LIST_MEAN, LIST_MEDIAN]:
            # Metal returns the exact sum and count of the selected middle
            # values. Finish in Float64 on the host, as for list.mean.
            if plan.reduction == LIST_MEDIAN and host_valid[row] > 2:
                raise Error("Invalid Metal list median count")
            valid[row] = host_valid[row] > 0 and lists._valid(start + row)
            if valid[row]:
                values_f64[row] = Float64(host[row]) / Float64(host_valid[row])
        else:
            var count = Int128(host_valid[row])
            valid[row] = Int(host_valid[row]) > plan.ddof and lists._valid(
                start + row
            )
            if valid[row]:
                var squares = Int128(
                    (UInt128(host[2 * rows + row]) << 64)
                    | UInt128(bitcast[DType.uint64](host[rows + row]))
                )
                var centered = count * squares - Int128(host[row]) * Int128(
                    host[row]
                )
                var denominator = count * (count - Int128(plan.ddof))
                var variance = Float64(centered) / Float64(denominator)
                values_f64[row] = (
                    sqrt(variance) if plan.reduction == LIST_STD else variance
                )
    var result: Series
    if plan.reduction in [LIST_MIN, LIST_MAX]:
        result = Series(plan.output.copy(), Column[Int32](values_i32^, valid))
    elif plan.reduction in [LIST_ARG_MIN, LIST_ARG_MAX]:
        result = Series(plan.output.copy(), Column[UInt32](values_u32^, valid))
    elif plan.reduction in [LIST_SUM, LIST_N_UNIQUE]:
        result = Series(plan.output.copy(), Column[Int64](values_i64^, valid))
    else:
        result = Series(plan.output.copy(), Column[Float64](values_f64^, valid))
    _ = (
        child^,
        input^,
        offsets^,
        output^,
        result_valid^,
        empty^,
        host^,
        host_valid^,
        bits^,
        child_bits^,
        reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def _membership_window[
    D: DType
](
    scope: Scope,
    lists: ListColumn,
    plan: ListPositionPlan,
    start: Int,
    rows: Int,
    mut times: HandoffTimings,
) raises -> Series:
    var first = lists._start(start)
    var child_count = lists._end(start + rows - 1) - first
    var output_values = List[UInt32](length=rows, fill=0)
    var valid = List[Bool](length=rows, fill=False)
    if child_count == 0:
        for row in range(rows):
            valid[row] = lists._valid(start + row)
        if plan.membership in [LIST_HAS, LIST_CONTAINS]:
            var found = List[Bool](length=rows, fill=False)
            return Series(plan.output.copy(), Column[Bool](found^, valid))
        return Series(plan.output.copy(), Column[UInt32](output_values^, valid))
    var started = Int(perf_counter_ns())
    var offset_bytes = checked_mul(rows + 1, 8)
    var output_bytes = checked_mul(rows, 4)
    var owned = checked_add(checked_add(offset_bytes, output_bytes), 1)
    var staging = output_bytes
    var reservation = _NativeReservation(
        scope,
        checked_add(owned, staging),
        owned=owned,
        staging=staging,
    )
    var child = lists.child().slice(first, child_count).rechunk()
    comptime if D == DType.int64:
        ref floats = child._data[Column[Float64]]
        var words = List[Int64](capacity=child_count)
        var present = List[Bool](capacity=child_count)
        for i in range(child_count):
            present.append(floats._valid(i))
            words.append(
                bitcast[DType.int64](floats._get(i)) if present[i] else Int64(0)
            )
        child = Series("", Column[Int64](words^, present))
    var input = _place[D](scope, child, False)
    var ctx = scope.context()
    var offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var output = ctx.enqueue_create_buffer[DType.uint32](rows)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var host = List[UInt32](unsafe_uninit_length=rows)
    var child_bits = input.validity()
    var bits = child_bits.take() if child_bits else empty.copy()
    try:
        scope.enqueue_upload(
            ctx,
            offsets,
            lists._offsets[]
            .span()
            .unsafe_ptr()
            .unsafe_offset(lists._offset + start),
        )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        comptime if D == DType.int64:
            ctx.enqueue_function[list_float_contains](
                offsets,
                input.values(),
                bits,
                UInt32(rows),
                UInt32(child_count),
                Int64(first),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                plan.target,
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[list_int32_membership](
                offsets,
                input.values(),
                bits,
                UInt32(rows),
                UInt32(child_count),
                Int64(first),
                UInt64(input.value_offset),
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                plan.target,
                UInt32(plan.target_null),
                UInt32(plan.membership == LIST_COUNT_MATCHES),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches()
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            child^,
            input^,
            offsets^,
            output^,
            empty^,
            host^,
            bits^,
            child_bits^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var result: Series
    if plan.membership in [LIST_HAS, LIST_CONTAINS]:
        var found = List[Bool](length=rows, fill=False)
        for row in range(rows):
            if host[row] == UInt32.max:
                raise Error("Invalid Metal list membership offsets")
            valid[row] = lists._valid(start + row)
            found[row] = host[row] != 0
        result = Series(plan.output.copy(), Column[Bool](found^, valid))
    else:
        for row in range(rows):
            if host[row] == UInt32.max:
                raise Error("Invalid Metal list membership offsets")
            valid[row] = lists._valid(start + row)
            output_values[row] = host[row]
        result = Series(
            plan.output.copy(), Column[UInt32](output_values^, valid)
        )
    _ = (
        child^,
        input^,
        offsets^,
        output^,
        empty^,
        host^,
        bits^,
        child_bits^,
        reservation^,
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def _bool_rows(
    lists: ListColumn, start: Int, budget: Int, membership: Bool
) raises -> Int:
    var limit = min(65536, len(lists) - start)
    if budget < 0 and not membership:
        return limit
    # The packed upload temporarily holds two copies of each bitmap. Only
    # the device copies remain when offsets and output buffers are allocated.
    var row_bytes = 16 if membership else 10
    var lo = 0
    var hi = limit
    while lo < hi:
        var rows = (lo + hi + 1) // 2
        var count = lists._end(start + rows - 1) - lists._start(start)
        var packed = (count + 7) // 8
        var peak = max(4 * packed, 2 * packed + 8 + row_bytes * rows)
        # Keep membership scans bounded even without a device budget.
        if (not membership or count <= 65536) and (
            count == 0 or budget < 0 or peak <= budget
        ):
            lo = rows
        else:
            hi = rows - 1
    if not lo:
        raise Error("Metal device memory budget cannot fit a Boolean list row")
    return lo


def _bool_window[
    D: DType
](
    scope: Scope,
    lists: ListColumn,
    plan: ListPositionPlan,
    start: Int,
    rows: Int,
    mut times: HandoffTimings,
) raises -> Series:
    var first = lists._start(start)
    var count = lists._end(start + rows - 1) - first
    var valid = List[Bool](capacity=rows)
    for row in range(rows):
        valid.append(lists._valid(start + row))
    if not count:
        if plan.membership == LIST_COUNT_MATCHES:
            return Series(
                plan.output.copy(),
                Column[UInt32](List[UInt32](length=rows, fill=0), valid),
            )
        var initial = List[Bool](length=rows, fill=plan.all)
        return Series(plan.output.copy(), Column[Bool](initial^, valid))
    var started = Int(perf_counter_ns())
    var child = lists.child().slice(first, count)
    var owners = List[NativeColumnAny]()
    var child_views = place_packed_bool(child, scope, False, owners, True)
    if len(child_views) != 1:
        raise Error("Metal Boolean list child did not coalesce")
    ref child_view = child_views[0]
    var result_bytes = rows * size_of[Scalar[D]]()
    var owned = (rows + 1) * 8 + result_bytes
    var reservation = _NativeReservation(
        scope, owned + result_bytes, owned=owned, staging=result_bytes
    )
    var ctx = scope.context()
    var offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var output = ctx.enqueue_create_buffer[D](rows)
    var host = List[Scalar[D]](length=rows, fill=0)
    try:
        scope.enqueue_upload(
            ctx,
            offsets,
            lists._offsets[]
            .span()
            .unsafe_ptr()
            .unsafe_offset(lists._offset + start),
        )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        comptime if D == DType.uint32:
            ctx.enqueue_function[list_bool_membership](
                offsets,
                child_view.values,
                child_view.bits,
                UInt32(rows),
                UInt32(count),
                UInt32(plan.target),
                UInt32(plan.target_null),
                UInt32(plan.membership == LIST_COUNT_MATCHES),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[list_bool_reduce](
                offsets,
                child_view.values,
                child_view.bits,
                UInt32(rows),
                UInt32(count),
                UInt32(plan.all),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches()
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (owners^, offsets^, output^, host^, reservation^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    comptime if D == DType.uint32:
        for row in range(rows):
            if host[row] == Scalar[D].max:
                raise Error("Invalid Metal Boolean list offsets")
        if plan.membership == LIST_COUNT_MATCHES:
            var counts = Series(
                plan.output.copy(),
                Column[Scalar[D]](host^, valid),
            )
            _ = (owners^, offsets^, output^, reservation^)
            times.finish_ns += Int(perf_counter_ns()) - started
            return counts^
    var values = List[Bool](length=rows, fill=False)
    for row in range(rows):
        if host[row] > 1:
            raise Error("Invalid Metal Boolean list offsets")
        values[row] = host[row] != 0
    _ = (owners^, offsets^, output^, host^, reservation^)
    var result = Series(plan.output.copy(), Column[Bool](values^, valid))
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def execute_list_position(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    var matched = plan_list_position(region)
    if not matched:
        raise Error("Metal unsupported list projection")
    var plan = matched.take()
    var source = row_scan_frame(region, 0).column(plan.source)
    var times = HandoffTimings()
    if not len(source):
        if plan.reduction == LIST_UNIQUE:
            var empty = Series.full_null(
                plan.output, DataType.list(DataType.INT32), 0
            )
            return (DataFrame([empty^]), times^)
        if plan.truth:
            return (
                DataFrame(
                    [Series(plan.output.copy(), Column[Bool](List[Bool]()))]
                ),
                times^,
            )
        var dtype = (
            DataType.BOOL if plan.membership
            in [LIST_HAS, LIST_CONTAINS] else DataType.UINT32 if plan.membership
            == LIST_COUNT_MATCHES else DataType.INT64 if plan.lengths else DataType.INT32 if plan.reduction
            in [LIST_MIN, LIST_MAX] else DataType.UINT32 if plan.reduction
            in [
                LIST_ARG_MIN,
                LIST_ARG_MAX,
            ] else DataType.INT64 if plan.reduction
            in [LIST_SUM, LIST_N_UNIQUE] else DataType.FLOAT64 if plan.reduction
            in [
                LIST_MEAN,
                LIST_MEDIAN,
                LIST_STD,
                LIST_VAR,
            ] else source.dtype().inner()
        )
        return (DataFrame([Series.full_null(plan.output, dtype, 0)]), times^)
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    # One extra Int64 boundary plus an input, output and staging word per
    # row. Cap the temporary buffers even with an unlimited device budget.
    var rows = 65536
    var budget = region._plan.device_memory_limit()
    var moments = plan.reduction in [LIST_STD, LIST_VAR]
    var compact = plan.reduction == LIST_UNIQUE
    if (plan.truth or plan.bool_membership) and budget >= 0:
        # Reject even a late oversized list before submitting any work.
        for part in source.chunks():
            var cursor = 0
            while cursor < len(part):
                cursor += _bool_rows(
                    part._data[ListColumn], cursor, budget, plan.bool_membership
                )
    elif (plan.reduction or plan.membership) and budget >= 0:
        # Check every bounded child scan before submitting any work.
        for part in source.chunks():
            var cursor = 0
            while cursor < len(part):
                if plan.probe:
                    cursor += text_rows(
                        part._data[ListColumn],
                        cursor,
                        budget,
                        plan.probe.value(),
                    )
                    continue
                cursor += _int32_reduction_rows(
                    part._data[ListColumn],
                    cursor,
                    budget,
                    moments,
                    compact,
                    plan.membership == LIST_CONTAINS,
                )
    elif budget >= 0:
        _ = scope.check(32)
        rows = min(rows, (budget - 8) // 24)
    var started = Int(perf_counter_ns())
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    var parts = List[Series]()
    for part in source.chunks():
        var start = 0
        while start < len(part):
            var window = min(rows, len(part) - start)
            if plan.probe:
                ref lists = part._data[ListColumn]
                window = text_rows(lists, start, budget, plan.probe.value())
                parts.append(
                    text_window(
                        scope,
                        lists,
                        plan.output,
                        plan.probe.value(),
                        plan.membership == LIST_HAS,
                        start,
                        window,
                        times,
                    )
                )
            elif plan.truth or plan.bool_membership:
                window = _bool_rows(
                    part._data[ListColumn], start, budget, plan.bool_membership
                )
                ref lists = part._data[ListColumn]
                if plan.bool_membership:
                    parts.append(
                        _bool_window[DType.uint32](
                            scope, lists, plan, start, window, times
                        )
                    )
                else:
                    parts.append(
                        _bool_window[DType.uint8](
                            scope, lists, plan, start, window, times
                        )
                    )
            elif plan.membership:
                window = _int32_reduction_rows(
                    part._data[ListColumn],
                    start,
                    budget,
                    moments,
                    compact,
                    plan.membership == LIST_CONTAINS,
                )
                if plan.membership == LIST_CONTAINS:
                    parts.append(
                        _membership_window[DType.int64](
                            scope,
                            part._data[ListColumn],
                            plan,
                            start,
                            window,
                            times,
                        )
                    )
                    start += window
                    continue
                parts.append(
                    _membership_window[DType.int32](
                        scope,
                        part._data[ListColumn],
                        plan,
                        start,
                        window,
                        times,
                    )
                )
            elif plan.reduction:
                window = _int32_reduction_rows(
                    part._data[ListColumn], start, budget, moments, compact
                )
                parts.append(
                    _int32_reduction_window(
                        scope,
                        part._data[ListColumn],
                        plan,
                        start,
                        window,
                        times,
                    )
                )
            else:
                parts.append(
                    _position_window(
                        scope,
                        part._data[ListColumn],
                        plan,
                        start,
                        window,
                        times,
                    )
                )
            start += window
    var result = DataFrame([Series._from_chunks(parts)])
    scope.mark_success()
    return (result^, times^)
