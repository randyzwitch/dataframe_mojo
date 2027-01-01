"""Reduce selected rows without gathering an intermediate frame."""

from std.collections import Dict
from std.memory import ArcPointer, bitcast
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from dataframe import Column, DataFrame, DataType, Series
from dataframe.frame import concat
from dataframe.execution_observation import DeviceObservation
from dataframe.expr import SUM, MEAN, LEN, NULL_COUNT, MIN, MAX
from dataframe.vector.selection_batches import SelectionBatches
from .accelerator.faults import data_fault
from .accelerator.gpu.numeric_view import NumericView
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.selection_group import (
    INTS,
    RECORD_WORDS,
    EXTREMA_WORDS,
    MIN_LOW,
    MAX_LOW,
    REPLAY_FAULT,
    initialize_selected_state,
    selected_group_reduce,
)
from .accelerator.gpu.group_state import GROUP_STATE_WORDS
from .accelerator.gpu.selection_inputs import (
    SelectionInputs,
    _owner,
    _supported_owner,
    map_selection_owner,
)
from .accelerator.gpu.target import METAL_TARGET, MetalContext
from .join_group_pages import GroupTickets, GroupPages
from .accelerator.gpu.typed_storage import _NativeReservation
from .group_finish import _finish_group_float
from .group_layout import GENERAL_TABLE_LIMIT, GROUP_CAPACITY_FAULT
from .group_output import GroupOutput, group_order
from .selection_group_plan import SelectionGroupPlan, SelectedGroupField


@fieldwise_init
struct _Window(Movable):
    var owners: List[Int]
    var mapping: List[UInt64]
    var first: Int
    var rows: Int
    var batch: Int


def _fields(plan: SelectionGroupPlan) -> List[Int]:
    var columns = plan.keys.copy()
    for f in plan.fields:
        columns.append(f.column)
    return columns^


def grouped_selection_inputs_supported(
    plan: SelectionGroupPlan, batches: SelectionBatches
) -> Bool:
    if batches.rows >= Int(Int32.max):
        return False
    var columns = _fields(plan)
    for i in range(len(batches.batches)):
        ref batch = batches.batches[i]
        if not batch.count:
            continue
        for c in columns:
            if not grouped_selection_column_supported(batch.columns[c]):
                return False
    return True


def grouped_selection_column_supported(series: Series) -> Bool:
    if series.is_chunked() or series._residence():
        return False
    if series.dtype() == DataType.INT32:
        return _supported_owner[DType.int32](series)
    if series.dtype() == DataType.INT64:
        return _supported_owner[DType.int64](series)
    return _supported_owner[DType.float32](series)


def _input_words(
    plan: SelectionGroupPlan, batches: SelectionBatches
) raises -> Tuple[Int, Int]:
    var maps = 0
    var populated = 0
    var columns = _fields(plan)
    for i in range(len(batches.batches)):
        ref batch = batches.batches[i]
        if not batch.count:
            continue
        populated += 1
        var used = List[Bool](length=len(batch.rows), fill=False)
        for c in columns:
            var list = batch.lists[c]
            if (
                list >= 0
                and not used[list]
                and not batch.columns[c].is_constant()
            ):
                used[list] = True
                maps = checked_add(maps, batch.count)
    # Constants read a singleton and never bind their selected row list.
    var map_bytes = checked_mul(maps, 8)
    var window_bytes = checked_mul(populated, 64 + 16 * len(columns))
    var descriptors = checked_mul(128 * len(plan.fields), populated)
    return (
        maps,
        checked_add(map_bytes, checked_add(window_bytes, descriptors)),
    )


def _build_windows(
    plan: SelectionGroupPlan,
    batches: SelectionBatches,
    mut sources: SelectionInputs,
    mut maps: List[UInt32],
) raises -> List[_Window]:
    var windows = List[_Window]()
    var known = Dict[Tuple[Int, Int, Int], Int]()
    var columns = _fields(plan)
    var first = 0
    for i in range(len(batches.batches)):
        ref batch = batches.batches[i]
        if not batch.count:
            continue
        var offsets = List[Int](length=len(batch.rows), fill=-1)
        var owners = List[Int]()
        var descriptors = List[UInt64]()
        for c in columns:
            ref series = batch.columns[c]
            var source: Tuple[Int, Int, Bool]
            if series.dtype() == DataType.INT32:
                source = _owner[DType.int32](series, sources, known, 0)
            elif series.dtype() == DataType.INT64:
                source = _owner[DType.int64](series, sources, known, 1)
            else:
                source = _owner[DType.float32](series, sources, known, 2)
            var start = 0 if source[2] else source[1] + batch.starts[c]
            var list = batch.lists[c]
            var at = UInt32.max - 1 if source[2] else UInt32.max
            if not source[2] and list >= 0:
                if offsets[list] < 0:
                    if (
                        checked_add(len(maps), batch.count)
                        >= Int(UInt32.max) - 1
                    ):
                        raise data_fault(
                            "Metal retained grouping has too many row indices"
                        )
                    offsets[list] = len(maps)
                    for row in batch.rows[list]:
                        maps.append(row)
                at = UInt32(offsets[list])
            descriptors.append(UInt64(start) | UInt64(at) << 32)
            owners.append(source[0])
        windows.append(_Window(owners^, descriptors^, first, batch.count, i))
        first += batch.count
    return windows^


def _bits(view: NumericView) -> UInt64:
    return UInt64(view.bit_offset) | UInt64(view.nullable) << 32


def _metadata(
    plan: SelectionGroupPlan, windows: List[_Window], views: List[NumericView]
) -> List[List[UInt64]]:
    var result = List[List[UInt64]]()
    for i in range(len(windows)):
        ref w = windows[i]
        var one: List[UInt64] = [
            w.mapping[0],
            _bits(views[w.owners[0]]),
            UInt64(plan.key_tags[0]),
            UInt64.max,
            UInt64(0),
            UInt64(0),
            UInt64(0),
            UInt64(0),
        ]
        var keys = len(plan.keys)
        if keys == 2:
            one[3] = w.mapping[1]
            one[4] = _bits(views[w.owners[1]])
            one[5] = UInt64(plan.key_tags[1])
        for slot in range(keys, len(w.owners)):
            var words = one.copy()
            words[6] = w.mapping[slot]
            words[7] = _bits(views[w.owners[slot]])
            result.append(words^)
    return result^


def _append_keys[
    D: DType
](
    mut columns: List[Series],
    batches: SelectionBatches,
    windows: List[_Window],
    column: Int,
    order: List[Int],
    first: List[UInt32],
) raises:
    var values = List[Scalar[D]](capacity=len(order))
    var valid = List[Bool](capacity=len(order))
    var w = 0
    for slot in order:
        var row = Int(first[slot])
        while w < len(windows) and row >= windows[w].first + windows[w].rows:
            w += 1
        if w == len(windows) or row < windows[w].first:
            raise Error(
                "Metal selected group returned an invalid source ticket"
            )
        ref batch = batches.batches[windows[w].batch]
        var index = row - windows[w].first
        var map = batch.lists[column]
        if map >= 0:
            index = Int(batch.rows[map][index])
        index += batch.starts[column]
        var source = batch.columns[column].numeric[D]()
        var present: Bool
        if source.is_constant():
            present = source.constant_valid()
            values.append(source.constant_value() if present else Scalar[D](0))
        else:
            present = source.is_valid(index)
            values.append(source._get(index) if present else Scalar[D](0))
        valid.append(present)
    columns.append(
        Series(
            batches.schema._columns[column].name(),
            Column[Scalar[D]](values^, valid),
        )
    )


def _width(field: SelectedGroupField) -> Int:
    if field.dtype == DataType.FLOAT32 and field.needs_sum:
        return GROUP_STATE_WORDS
    if field.needs_extrema:
        return EXTREMA_WORDS
    return INTS + Int(field.needs_rows)


def _wide_value(high: UInt32, low: UInt32) -> Int64:
    return bitcast[DType.int64]((UInt64(high ^ 0x80000000) << 32) | UInt64(low))


def _finish_groups(
    plan: SelectionGroupPlan,
    batches: SelectionBatches,
    windows: List[_Window],
    first: List[UInt32],
    states: List[List[UInt32]],
    pages: GroupPages = None,
) raises -> DataFrame:
    var order = group_order(first)
    var columns = List[Series]()
    for i in range(len(plan.keys)):
        if pages:
            columns.append(pages.value()[].keys(plan.keys[i], order, first))
        elif plan.key_tags[i] == 1:
            _append_keys[DType.int64](
                columns, batches, windows, plan.keys[i], order, first
            )
        else:
            _append_keys[DType.int32](
                columns, batches, windows, plan.keys[i], order, first
            )
    for output in plan.outputs:
        ref field = plan.fields[output.field]
        var dest = GroupOutput(
            output, field.dtype, output.op in [LEN, NULL_COUNT], len(order)
        )
        var width = _width(field)
        for slot in order:
            ref words = states[output.field]
            var at = width * slot
            var count = Int(words[at])
            var total = Int128(0)
            var floating = Float64(0)
            if output.op == MEAN or (
                output.op == SUM and count >= output.min_count
            ):
                if field.dtype == DataType.FLOAT32:
                    var bins = List[Int128](length=9, fill=0)
                    for bin in range(9):
                        var raw = (
                            UInt64(words[at + 10 + bin * 2])
                            | UInt64(words[at + 11 + bin * 2]) << 32
                        )
                        bins[bin] = Int128(bitcast[DType.int64](raw))
                    floating = _finish_group_float(
                        bins,
                        count,
                        Int(words[at + 8]),
                        Int(words[at + 9]),
                        words[at + 6],
                    )
                else:
                    total = (
                        Int128(bitcast[DType.int32](words[at + 3])) << 64
                    ) + Int128(
                        UInt64(words[at + 1]) | UInt64(words[at + 2]) << 32
                    )
            var rows = 0
            var minimum = Int64(0)
            var maximum = Int64(0)
            var numeric = 0
            var flags = UInt32(0)
            if output.op in [LEN, NULL_COUNT]:
                rows = Int(words[at + width - 1])
                if output.op == LEN:
                    rows += count
            elif output.op in [MIN, MAX]:
                var lo = words[at + 4]
                var hi = ~words[at + 5]
                if field.dtype == DataType.INT64:
                    minimum = _wide_value(lo, words[at + MIN_LOW])
                    maximum = _wide_value(hi, ~words[at + MAX_LOW])
                    numeric = count
                elif field.dtype == DataType.INT32:
                    minimum = Int64(bitcast[DType.int32](lo ^ 0x80000000))
                    maximum = Int64(bitcast[DType.int32](hi ^ 0x80000000))
                    numeric = count
                else:
                    minimum = Int64(lo)
                    maximum = Int64(hi)
                    numeric = Int(words[at + 7])
                    var special = words[at + 6]
                    flags = (special & 1) | ((special >> 2) & 6)
            dest.append(
                total, floating, count, minimum, maximum, numeric, flags, rows
            )
        columns.append(dest^.finish())
    return DataFrame(columns^)


def _submit_windows(
    ctx: MetalContext,
    scope: Scope,
    plan: SelectionGroupPlan,
    windows: List[_Window],
    views: List[NumericView],
    descriptors: List[DeviceBuffer[DType.uint64]],
    selection: DeviceBuffer[DType.uint32],
    records: DeviceBuffer[DType.uint32],
    first: DeviceBuffer[DType.uint32],
    control: DeviceBuffer[DType.uint32],
    gpu_states: List[DeviceBuffer[DType.uint32]],
    capacity: Int,
    replay: Bool,
) raises:
    var keys = len(plan.keys)
    for i in range(len(windows)):
        ref w = windows[i]
        ref k0 = views[w.owners[0]]
        ref k1 = views[w.owners[keys - 1]]
        for k in range(len(plan.fields)):
            ref v = views[w.owners[keys + k]]
            ref spec = plan.fields[k]
            if replay and not spec.resolves_low_bits():
                continue
            comptime for tag in range(3):
                comptime D = DType.int32 if tag == 0 else (
                    DType.int64 if tag == 1 else DType.float32
                )
                if v.tag == tag:
                    comptime for sum_flag in range(2):
                        if spec.needs_sum == Bool(sum_flag):
                            ctx.enqueue_function[
                                selected_group_reduce[D, Bool(sum_flag)]
                            ](
                                k0.values,
                                k0.bits,
                                k1.values,
                                k1.bits,
                                v.values,
                                v.bits,
                                descriptors[i * len(plan.fields) + k],
                                selection,
                                records,
                                first,
                                control,
                                gpu_states[k],
                                UInt32(capacity),
                                UInt32(w.first),
                                UInt32(w.rows),
                                UInt32(_width(spec)),
                                UInt32(spec.needs_extrema),
                                UInt32(replay),
                                grid_dim=(w.rows + 255) // 256,
                                block_dim=256,
                            )
            scope.record_launches(1)


def _submit_page(
    ctx: MetalContext,
    scope: Scope,
    plan: SelectionGroupPlan,
    pages: GroupTickets,
    base: Int,
    empty: DeviceBuffer[DType.uint8],
    selection: DeviceBuffer[DType.uint32],
    records: DeviceBuffer[DType.uint32],
    first: DeviceBuffer[DType.uint32],
    control: DeviceBuffer[DType.uint32],
    gpu_states: List[DeviceBuffer[DType.uint32]],
    capacity: Int,
    replay: Bool,
) raises:
    var columns = _fields(plan)
    var rows = min(pages.width, pages.rows - base)
    # Tickets, one host column per input, mapping metadata and the two
    # copies of each descriptor. Native device values have their own holds.
    var staging = rows * (8 + 9 * len(columns)) + 64 + 16 * len(columns)
    var desc_bytes = 64 * len(plan.fields)
    var hold = _NativeReservation(
        scope,
        staging + 2 * desc_bytes,
        staging=staging + desc_bytes,
        owned=desc_bytes,
    )
    var tickets = List[List[UInt32]]()
    for side in range(1 if pages.direct else 2):
        tickets.append(pages.page(side, base))
    var reservations = List[_NativeReservation]()
    var views = List[NumericView]()
    var owners = List[Int]()
    var mapping = List[UInt64]()
    for c in columns:
        ref source = pages.columns[c]
        ref indices = tickets[Int(c >= pages.split)]
        owners.append(len(views))
        # Contiguous page values, no index mapping on the device.
        mapping.append(UInt64(UInt32.max) << 32)
        comptime for tag in range(3):
            comptime D = DType.int32 if tag == 0 else (
                DType.int64 if tag == 1 else DType.float32
            )
            if source.dtype() == DataType.of(D):
                var series = pages.values[D](c, indices)
                views.append(
                    map_selection_owner[D](
                        series, scope, empty, reservations, zero_copy=False
                    )
                )
    var windows = List[_Window]()
    windows.append(_Window(owners^, mapping^, base, rows, 0))
    var metadata = _metadata(plan, windows, views)
    var descriptors = List[DeviceBuffer[DType.uint64]]()
    for _ in range(len(metadata)):
        descriptors.append(ctx.enqueue_create_buffer[DType.uint64](8))
    try:
        for i in range(len(metadata)):
            ctx.enqueue_copy(descriptors[i], metadata[i].unsafe_ptr())
        scope.record_upload(desc_bytes)
        _submit_windows(
            ctx,
            scope,
            plan,
            windows,
            views,
            descriptors,
            selection,
            records,
            first,
            control,
            gpu_states,
            capacity,
            replay,
        )
        # All fields must finish before replacing the descriptors or the
        # packed values. Group records and sums live across every page.
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (views^, reservations^, descriptors^, metadata^, hold^)
        raise error^
    _ = (views^, reservations^, descriptors^, metadata^, hold^)


def execute_selection_group(
    plan: SelectionGroupPlan,
    batches: SelectionBatches,
    observation: Optional[ArcPointer[DeviceObservation]],
    budget: Int,
    *,
    zero_copy: Bool = True,
) raises -> DataFrame:
    var positions = List[UInt32]()
    var result = _try_group(
        plan, batches, observation, budget, positions, zero_copy=zero_copy
    )
    if not result:
        raise data_fault("Metal retained grouping exceeded its group limit")
    return result.take()


def execute_paged_group(
    plan: SelectionGroupPlan,
    schema: DataFrame,
    pages: ArcPointer[GroupTickets],
    observation: Optional[ArcPointer[DeviceObservation]],
    budget: Int,
) raises -> Tuple[DataFrame, Int]:
    var batches = SelectionBatches(schema)
    var stack = List[ArcPointer[GroupTickets]]()
    stack.append(pages.copy())
    var positions = List[UInt32]()
    var pieces = List[DataFrame]()
    var written = 0
    while stack:
        var part = stack.pop()
        var result = _try_group(
            plan,
            batches,
            observation,
            budget,
            positions,
            pages=Optional(part.copy()),
        )
        if result:
            if not part[].partitioned:
                return (result.take(), 0)
            pieces.append(result.take())
        else:
            # The last attempt has drained and released its device buffers.
            # Keep each key wholly in one child. No sum is rounded between
            # partitions, and no partial aggregate needs to cross the boundary.
            written += part[].partition(
                plan.keys, len(plan.keys) + len(plan.fields), budget, stack
            )
    var collected = concat(pieces)
    if collected.height() != len(positions):
        raise Error("Incomplete Metal partitioned group result")
    var order = group_order(positions)
    if len(order) != len(positions):
        raise Error("Invalid Metal partitioned group position")
    return (collected.take(order), written)


def _try_group(
    plan: SelectionGroupPlan,
    batches: SelectionBatches,
    observation: Optional[ArcPointer[DeviceObservation]],
    budget: Int,
    mut positions: List[UInt32],
    *,
    zero_copy: Bool = True,
    pages: GroupPages = None,
) raises -> Optional[DataFrame]:
    var rows = pages.value()[].rows if pages else batches.rows
    if not rows:
        return _finish_groups(
            plan, batches, List[_Window](), List[UInt32](), List[List[UInt32]]()
        )
    comptime if not METAL_TARGET:
        raise Error("Metal selected grouping requires an Apple target")
    else:
        var began = Int(perf_counter_ns())
        var scope = Scope(
            budget=budget, service=shared_service(), observation=observation
        )
        var input_size = _input_words(plan, batches)
        if input_size[0] >= Int(UInt32.max) - 1:
            raise data_fault("Metal retained grouping has too many row indices")
        var input_budget = _NativeReservation(
            scope, checked_add(5, input_size[1])
        )
        var sources = SelectionInputs()
        var maps = List[UInt32](capacity=input_size[0])
        var windows = _build_windows(plan, batches, sources, maps)
        var before_context = Int(perf_counter_ns())
        var ctx = scope.context()
        var context_ready = Int(perf_counter_ns())
        var reservations = List[_NativeReservation]()
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var views = List[NumericView]()
        for i in range(len(sources.owners)):
            comptime for tag in range(3):
                comptime D = DType.int32 if tag == 0 else (
                    DType.int64 if tag == 1 else DType.float32
                )
                if sources.tags[i] == tag:
                    views.append(
                        map_selection_owner[D](
                            sources.owners[i],
                            scope,
                            empty,
                            reservations,
                            zero_copy=zero_copy,
                        )
                    )
        var metadata = _metadata(plan, windows, views)
        var extra = 0
        for f in plan.fields:
            extra += Int(f.resolves_low_bits())
        var chunks = len(windows)
        if pages:
            var width = pages.value()[].width
            chunks = (rows + width - 1) // width
        var dispatches = checked_mul(chunks, len(plan.fields) + extra)
        if dispatches >= Int(UInt32.max):
            raise data_fault("Metal retained grouping has too many dispatches")
        var selection = ctx.enqueue_create_buffer[DType.uint32](
            max(1, len(maps))
        )
        var descriptors = List[DeviceBuffer[DType.uint64]]()
        for _ in range(len(metadata)):
            descriptors.append(ctx.enqueue_create_buffer[DType.uint64](8))
        var submitted = Int(perf_counter_ns())
        var capacity = 512
        while capacity < min(batches.rows, 4096):
            capacity *= 2
        var words_per_group = RECORD_WORDS + 2
        for f in plan.fields:
            words_per_group += 2 * _width(f)
        var largest = GENERAL_TABLE_LIMIT
        if pages:
            # Reserve the page, including the widest native copies, as well
            # as the descriptor pairs, scratch control words and placeholders.
            var fields = len(plan.keys) + len(plan.fields)
            var fixed = 5 + 24 + 64 + 16 * fields + 128 * len(plan.fields)
            fixed += min(rows, pages.value()[].width) * (8 + 18 * fields)
            while (
                largest > 1 and fixed + 4 * words_per_group * largest > budget
            ):
                largest //= 2
            capacity = min(64, largest)
        var attempt = 0
        while True:
            var scratch = _NativeReservation(
                scope, 4 * (capacity * words_per_group + 6)
            )
            var records = ctx.enqueue_create_buffer[DType.uint32](
                capacity * RECORD_WORDS
            )
            var first = ctx.enqueue_create_buffer[DType.uint32](capacity)
            var control = ctx.enqueue_create_buffer[DType.uint32](3)
            var gpu_states = List[DeviceBuffer[DType.uint32]]()
            var states = List[List[UInt32]]()
            for f in plan.fields:
                var size = capacity * _width(f)
                gpu_states.append(ctx.enqueue_create_buffer[DType.uint32](size))
                states.append(List[UInt32](length=size, fill=0))
            var host_first = List[UInt32](length=capacity, fill=0)
            var status = List[UInt32](length=3, fill=0)
            try:
                if attempt == 0:
                    if maps:
                        ctx.enqueue_copy(selection, maps.unsafe_ptr())
                        scope.record_upload(len(maps) * 4)
                    for i in range(len(descriptors)):
                        ctx.enqueue_copy(
                            descriptors[i], metadata[i].unsafe_ptr()
                        )
                    scope.record_upload(len(descriptors) * 64)
                ctx.enqueue_memset(records, UInt32(0))
                ctx.enqueue_memset(first, UInt32.max)
                ctx.enqueue_memset(control, UInt32(0))
                for k in range(len(plan.fields)):
                    var words = len(states[k])
                    var stride = _width(plan.fields[k])
                    if stride >= EXTREMA_WORDS:
                        ctx.enqueue_function[initialize_selected_state](
                            gpu_states[k],
                            UInt32(words),
                            UInt32(stride),
                            grid_dim=(words + 255) // 256,
                            block_dim=256,
                        )
                        scope.record_launches(1)
                    else:
                        ctx.enqueue_memset(gpu_states[k], UInt32(0))
                # The second pass only resolves tied high words of Int64
                # extrema. It must see every page after the last winner.
                for phase in range(1 + Int(extra > 0)):
                    if pages:
                        ref stream = pages.value()[]
                        for base in range(0, stream.rows, stream.width):
                            _submit_page(
                                ctx,
                                scope,
                                plan,
                                stream,
                                base,
                                empty,
                                selection,
                                records,
                                first,
                                control,
                                gpu_states,
                                capacity,
                                Bool(phase),
                            )
                    else:
                        _submit_windows(
                            ctx,
                            scope,
                            plan,
                            windows,
                            views,
                            descriptors,
                            selection,
                            records,
                            first,
                            control,
                            gpu_states,
                            capacity,
                            Bool(phase),
                        )
                ctx.enqueue_copy(status.unsafe_ptr(), control)
                ctx.enqueue_copy(host_first.unsafe_ptr(), first)
                for k in range(len(states)):
                    ctx.enqueue_copy(states[k].unsafe_ptr(), gpu_states[k])
                scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (
                    maps^,
                    metadata^,
                    sources^,
                    views^,
                    reservations^,
                    input_budget^,
                    scratch^,
                    selection^,
                    descriptors^,
                    records^,
                    first^,
                    control^,
                    gpu_states^,
                    host_first^,
                    states^,
                    status^,
                )
                raise error^
            var downloaded = capacity + 3
            for words in states:
                downloaded += len(words)
            scope.record_download(downloaded * 4)
            if Int(status[2]) != dispatches:
                raise Error("Metal retained grouping did not complete")
            if status[1] & REPLAY_FAULT:
                raise Error(
                    "Metal extrema replay could not find an existing group"
                )
            if status[1] & GROUP_CAPACITY_FAULT:
                if capacity >= largest:
                    scope.mark_success()
                    return None
                capacity = min(capacity * 2, largest) if pages else largest
                attempt += 1
                continue
            if pages and pages.value()[].partitioned:
                var original = pages.value()[].locate(
                    2, group_order(host_first), host_first
                )
                for row in original:
                    positions.append(UInt32(row))
            var finishing = Int(perf_counter_ns())
            var result = _finish_groups(
                plan, batches, windows, host_first, states, pages
            )
            scope.mark_success()
            if observation:
                observation.value()[].phases(
                    context_ready - before_context,
                    before_context - began + submitted - context_ready,
                    finishing - submitted,
                    Int(perf_counter_ns()) - finishing,
                )
            # Keep wrapped sources and their accounting alive until after the
            # final drain and result reconstruction (also true on retry).
            _ = (sources^, views^, reservations^, input_budget^, scratch^)
            return result^
