"""Submit unfiltered Int32-key aggregates over native numeric spans."""
from max.gpu.host import DeviceBuffer
from std.ffi import external_call
from std.memory import ArcPointer, Pointer
from std.utils import Variant
from std.time import perf_counter_ns
from dataframe.parallel import (
    Job,
    in_shared_task,
    partitions,
    run_jobs,
    worker_count,
)
from dataframe import DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL, MIN, MAX
from .accelerator.faults import data_fault
from .accelerator.gpu.chunked_numeric import (
    FIELD_EXTREMA,
    FIELD_NULLABLE,
    FIELD_SUM,
    chunked_numeric_partials,
    chunked_numeric_pair,
)
from .accelerator.gpu.erased_input import numeric_views, single_native_span
from .accelerator.gpu.fragment_descriptor import pair_words
from .accelerator.gpu.group_hash import HASH_CAPACITY
from .accelerator.gpu.group_state import initialize_group_states
from .accelerator.gpu.numeric_view import NumericView, intersect_numeric_views
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.shared_pages import SharedPages
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .group_finish import append_group_values, finish_grouped, gather_group_keys
from .group_output import group_order_words
from .group_layout import (
    GENERAL_TABLE_LIMIT,
    GROUP_CAPACITY_FAULT,
    GROUP_CAPACITY_RETRY,
    GROUP_CONTROL_WORDS,
    GroupLayout,
)
from .group_partials import GroupedPartials
from .group_plan import GroupedComposition
from .group_properties import sample_group_tuples


comptime NUMERIC_DEFAULT = 0
comptime NUMERIC_SEGMENTED = 1
comptime NUMERIC_SINGLE_SPAN = 2


def native_numeric_layout(
    region: LazyFrame, plan: GroupedComposition, frame: DataFrame
) raises -> Int:
    if (
        len(region._plan._nodes) != 2
        or len(plan.keys.names) != 1
        or plan.key_dtype != DataType.INT32
        or frame.height() == 0
        or frame.height() >= Int(Int32.max)
    ):
        return NUMERIC_DEFAULT
    ref fields = plan.selected.bundle.fields
    for field in fields:
        if field.op != COL or field.dtype not in [
            DataType.INT32,
            DataType.INT64,
            DataType.FLOAT32,
        ]:
            return NUMERIC_DEFAULT
    for output in plan.outputs:
        if (
            output.op in [MIN, MAX]
            and fields[output.field].dtype == DataType.INT64
        ):
            # The existing resolver can reread Int64 winners from a single span.
            return NUMERIC_DEFAULT
    var key = frame.column(plan.key)
    # The composition planner merges aggregates over the same direct column.
    var multifield_span = len(fields) > 1
    if (multifield_span or key.is_chunked()) and not single_native_span(key):
        if key.is_chunked():
            return NUMERIC_SEGMENTED
        multifield_span = False
    for field in fields:
        var source = frame.column(field.left)
        if (multifield_span or source.is_chunked()) and not single_native_span(
            source
        ):
            if source.is_chunked():
                return NUMERIC_SEGMENTED
            multifield_span = False
    return NUMERIC_SINGLE_SPAN if multifield_span else NUMERIC_DEFAULT


def _descriptor(view: NumericView, flags: UInt64) -> UInt64:
    return (
        (UInt64(view.bit_offset) << 32)
        | UInt64(view.tag)
        | (FIELD_NULLABLE if view.nullable else UInt64(0))
        | flags
    )


@fieldwise_init
struct _SharedNumericGroups(Movable):
    var pages: SharedPages
    var reservation: _NativeReservation
    var layout: GroupLayout

    def words(self) -> Span[UInt32, origin_of(self)]:
        return Span(
            unsafe_ptr=Pointer[UInt32, origin_of(self)](
                unsafe_from_address=self.pages.address
            ).unsafe_mut_cast[False](),
            length=self.layout.words(),
        )


comptime _SharedGroups = ArcPointer[_SharedNumericGroups]
comptime NumericGroupPartials = Variant[GroupedPartials, _SharedGroups]


@fieldwise_init
struct _GroupValueJob(Job):
    # Each job owns a reference to the synchronized state and its reservation.
    var shared: _SharedGroups
    var plan: ArcPointer[GroupedComposition]
    var order: ArcPointer[List[Int]]
    var start: Int
    var end: Int
    var columns: List[Series]

    def run(mut self) raises:
        ref layout = self.shared[].layout
        var words = self.shared[].words()
        append_group_values(
            self.columns,
            self.plan[],
            Span(self.order[])[self.start : self.end],
            layout.state_blocks(),
            words[layout.rows_offset() : layout.states_offset()],
            words[layout.states_offset() :],
            List[Int64](),
        )


def finish_numeric_groups(
    plan: GroupedComposition,
    frame: DataFrame,
    var partials: NumericGroupPartials,
) raises -> DataFrame:
    if partials.isa[GroupedPartials]():
        ref host = partials[GroupedPartials]
        return finish_grouped(
            plan,
            frame,
            host.blocks,
            host.first,
            host.rows,
            host.states,
            host.extrema,
        )
    ref shared = partials[_SharedGroups]
    ref layout = shared[].layout
    var words = shared[].words()
    var first = words[layout.first_offset() : layout.rows_offset()]
    var order = group_order_words(first)
    var answer = gather_group_keys(plan, frame, order, first)
    var workers = 1 if in_shared_task() else worker_count(len(order))
    if workers == 1:
        append_group_values(
            answer,
            plan,
            Span(order),
            layout.state_blocks(),
            words[layout.rows_offset() : layout.states_offset()],
            words[layout.states_offset() :],
            List[Int64](),
        )
    else:
        # Split contiguous output rows after establishing first-seen order.
        # Every worker uses the same arithmetic and owns its output columns.
        var bounds = partitions(len(order), workers, 1)
        var shared_order = ArcPointer(order^)
        var shared_plan = ArcPointer(plan.copy())
        var jobs = List[_GroupValueJob](capacity=workers)
        for w in range(workers):
            jobs.append(
                _GroupValueJob(
                    shared,
                    shared_plan,
                    shared_order,
                    bounds[w],
                    bounds[w + 1],
                    List[Series](),
                )
            )
        run_jobs(jobs)
        # Move finished parts out one column at a time, so flattening needs
        # temporary space for only the column currently being assembled.
        for _ in range(len(plan.outputs)):
            var parts = List[Series](capacity=workers)
            for w in range(workers):
                parts.append(jobs[w].columns.pop(0))
            answer.append(Series._from_chunks(parts).rechunk())
    return DataFrame(answer^)


def _scan(
    segments: List[List[NumericView]],
    bindings: List[Int],
    flags: List[UInt64],
    layout: GroupLayout,
    scope: Scope,
    shared_output: Bool,
    mut timings: HandoffTimings,
) raises -> NumericGroupPartials:
    comptime if not METAL_TARGET:
        raise Error("Metal chunked numeric groups require an Apple GPU")
    else:
        var started = Int(perf_counter_ns())
        layout.check()
        var ctx = scope.context()
        var page_words = (
            Int(external_call["getpagesize", Int32]())
            // 4 if shared_output else 1
        )
        var mapped_words = (
            (layout.words() + page_words - 1) // page_words
        ) * page_words
        var reservation = _NativeReservation(scope, mapped_words * 4)
        var pages = SharedPages(
            mapped_words * 4 if shared_output else 0, page_words * 4
        )
        var scratch: DeviceBuffer[DType.uint32]
        if shared_output:
            scratch = ctx.wrap_host_memory[DType.uint32](
                Pointer[UInt32, MutAnyOrigin](
                    unsafe_from_address=pages.address
                ),
                mapped_words,
            )
        else:
            scratch = ctx.enqueue_create_buffer[DType.uint32](layout.words())
        var state_words = layout.entries() * layout.value_words
        var states = scratch.create_sub_buffer[DType.uint32](
            layout.states_offset(), state_words
        )
        var first = scratch.create_sub_buffer[DType.uint32](
            layout.first_offset(), layout.capacity
        )
        var host_first = List[UInt32]()
        var host_rows = List[UInt32]()
        var host_states = List[UInt32]()
        if not shared_output:
            host_first = List[UInt32](length=layout.capacity, fill=UInt32.max)
            host_rows = List[UInt32](length=layout.capacity, fill=0)
            host_states = List[UInt32](length=state_words, fill=0)
        var control = List[UInt32](length=GROUP_CONTROL_WORDS, fill=0)
        timings.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_memset(
                scratch.create_sub_buffer[DType.uint32](
                    0, layout.states_offset()
                ),
                UInt32(0),
            )
            ctx.enqueue_memset(first, UInt32.max)
            ctx.enqueue_function[initialize_group_states](
                states,
                UInt32(state_words),
                grid_dim=(state_words + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            var base = 0
            for index in range(0, len(segments), 2):
                ref segment = segments[index]
                ref key = segment[0]
                ref a = segment[bindings[0]]
                ref b = segment[bindings[1]]
                ref c = segment[bindings[2]]
                ref d = segment[bindings[3]]
                if index + 1 < len(segments):
                    ref next_segment = segments[index + 1]
                    ref next_key = next_segment[0]
                    ref next_a = next_segment[bindings[0]]
                    ref next_b = next_segment[bindings[1]]
                    ref next_c = next_segment[bindings[2]]
                    ref next_d = next_segment[bindings[3]]
                    # Each view retains a full 32-bit validity offset. Only
                    # dtype, optionality and aggregate flags use five bits.
                    var view_flags = UInt64(0)
                    for j in range(5):
                        var binding = 0 if j == 0 else bindings[j - 1]
                        var ops = UInt64(0) if j == 0 else flags[j - 1]
                        view_flags |= (
                            _descriptor(segment[binding], ops) & 31
                        ) << UInt64(j * 5)
                        view_flags |= (
                            _descriptor(next_segment[binding], ops) & 31
                        ) << UInt64((j + 5) * 5)
                    ctx.enqueue_function[chunked_numeric_pair](
                        key.values,
                        key.bits,
                        a.values,
                        b.values,
                        c.values,
                        d.values,
                        a.bits,
                        b.bits,
                        c.bits,
                        d.bits,
                        next_key.values,
                        next_key.bits,
                        next_a.values,
                        next_b.values,
                        next_c.values,
                        next_d.values,
                        next_a.bits,
                        next_b.bits,
                        next_c.bits,
                        next_d.bits,
                        pair_words(
                            UInt32(key.bit_offset), UInt32(next_key.bit_offset)
                        ),
                        pair_words(
                            UInt32(a.bit_offset), UInt32(next_a.bit_offset)
                        ),
                        pair_words(
                            UInt32(b.bit_offset), UInt32(next_b.bit_offset)
                        ),
                        pair_words(
                            UInt32(c.bit_offset), UInt32(next_c.bit_offset)
                        ),
                        pair_words(
                            UInt32(d.bit_offset), UInt32(next_d.bit_offset)
                        ),
                        view_flags,
                        UInt32(base),
                        pair_words(UInt32(key.rows), UInt32(next_key.rows)),
                        pair_words(
                            UInt32(layout.capacity), UInt32(layout.fields)
                        ),
                        scratch,
                        grid_dim=(key.rows + next_key.rows + 255) // 256,
                        block_dim=256,
                    )
                    base += next_key.rows
                else:
                    ctx.enqueue_function[chunked_numeric_partials](
                        key.values,
                        key.bits,
                        a.values,
                        b.values,
                        c.values,
                        d.values,
                        a.bits,
                        b.bits,
                        c.bits,
                        d.bits,
                        _descriptor(key, 0),
                        _descriptor(a, flags[0]),
                        _descriptor(b, flags[1]),
                        _descriptor(c, flags[2]),
                        _descriptor(d, flags[3]),
                        UInt32(base),
                        UInt32(key.rows),
                        UInt32(layout.capacity),
                        UInt32(layout.fields),
                        scratch,
                        grid_dim=(key.rows + 255) // 256,
                        block_dim=256,
                    )
                scope.record_launches(1)
                base += key.rows
            if not shared_output:
                ctx.enqueue_copy(host_first.unsafe_ptr(), first)
                ctx.enqueue_copy(
                    host_rows.unsafe_ptr(),
                    scratch.create_sub_buffer[DType.uint32](
                        layout.rows_offset(), layout.capacity
                    ),
                )
                ctx.enqueue_copy(host_states.unsafe_ptr(), states)
                ctx.enqueue_copy(
                    control.unsafe_ptr(),
                    scratch.create_sub_buffer[DType.uint32](0, len(control)),
                )
            scope.synchronize()
            if shared_output:
                var header = Pointer[UInt32, ImmutAnyOrigin](
                    unsafe_from_address=pages.address
                )
                for i in range(len(control)):
                    control[i] = header[unsafe_offset=i]
            else:
                scope.record_download(
                    4 * (2 * layout.capacity + state_words + len(control))
                )
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                pages^,
                scratch^,
                states^,
                first^,
                reservation^,
                host_first^,
                host_rows^,
                host_states^,
                control^,
            )
            raise error^
        _ = (scratch^, states^, first^)
        timings.kernel_ns += Int(perf_counter_ns()) - started
        if control[1] & GROUP_CAPACITY_FAULT:
            raise Error(GROUP_CAPACITY_RETRY)
        if control[2] != UInt32(len(segments)):
            raise Error("Metal chunked numeric group scan did not complete")
        if shared_output:
            return NumericGroupPartials(
                ArcPointer(
                    _SharedNumericGroups(pages^, reservation^, layout.copy())
                )
            )
        _ = (pages^, reservation^)
        return NumericGroupPartials(
            GroupedPartials(
                host_first^, host_rows^, host_states^, List[Int64](), 1
            )
        )


def scan_chunked_numeric(
    plan: GroupedComposition,
    frame: DataFrame,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> NumericGroupPartials:
    comptime if not METAL_TARGET:
        raise Error("Metal chunked numeric groups require an Apple GPU")
    else:
        var started = Int(perf_counter_ns())
        var owners = List[NativeColumnAny]()
        var ctx = scope.context()
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var names: List[String] = [plan.key.copy()]
        var inputs = List[List[NumericView]]()
        var bindings = List[Int]()
        ref fields = plan.selected.bundle.fields
        var flags = List[UInt64](length=4, fill=0)
        for i in range(len(fields)):
            ref field = fields[i]
            if field.left not in names:
                names.append(field.left.copy())
            for j in range(len(names)):
                if names[j] == field.left:
                    bindings.append(j)
                    break
            if field.needs_sum:
                flags[i] |= FIELD_SUM
        for output in plan.outputs:
            if output.op in [MIN, MAX]:
                flags[output.field] |= FIELD_EXTREMA
        while len(bindings) < 4:
            bindings.append(0)
        for name in names:
            inputs.append(
                numeric_views(
                    frame, name, scope, zero_copy, empty, owners, coalesce=True
                )
            )
        var segments = intersect_numeric_views(inputs, frame.height())
        var capacity = sample_group_tuples(frame, plan.keys.names).capacity()
        timings.upload_ns += Int(perf_counter_ns()) - started
        var answer: NumericGroupPartials
        for _ in range(2):
            var layout = GroupLayout(capacity, len(fields), 1, True)
            try:
                answer = _scan(
                    segments,
                    bindings,
                    flags,
                    layout,
                    scope,
                    zero_copy and capacity > Int(HASH_CAPACITY),
                    timings,
                )
                _ = (owners^, segments^, empty^)
                return answer^
            except error:
                if String(error) != GROUP_CAPACITY_RETRY:
                    raise error^
                if capacity == GENERAL_TABLE_LIMIT:
                    raise data_fault("grouped reduction exceeded 65536 groups")
                capacity = GENERAL_TABLE_LIMIT
        raise Error(GROUP_CAPACITY_RETRY)
