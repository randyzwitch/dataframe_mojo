"""Direct two-column UTF-8 predicates over independently chunked arrays."""
from regex_mojo.syntax import parse
from std.time import perf_counter_ns
from dataframe import (
    BoolColumn,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import COL, NOT, STR_MATCH_ROWS
from dataframe.lazy import FILTER, SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .regex_program import regex_program_bytes, fixed_regex_bytes
from .accelerator.gpu.regex_program import row_regex_flags
from .accelerator.gpu.row_text import row_text_flags
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection import gather_row_tickets
from .row_selection_layout import gather_supported, row_scan_frame


@fieldwise_init
struct RowTextPlan(Copyable, Movable):
    var source: String
    var pattern: String
    var output: String
    var mode: UInt32
    var invert: Bool
    var project: Bool
    var slots: Dict[String, Int64]
    var programs: List[UInt8]


def _compile_patterns(
    left: Series,
    right: Series,
    strict: Bool,
    mut slots: Dict[String, Int64],
    mut programs: List[UInt8],
) raises -> Bool:
    # Preflight every live pattern before advertising a route. Never
    # interpret a valid program outside the device subset as a null.
    var chunks = left.chunks()
    var i = 0
    var a = 0
    for part in right.chunks():
        if not len(part):
            continue
        ref patterns = part._data[StringColumn]
        for b in range(len(part)):
            while i < len(chunks) and a == len(chunks[i]):
                i += 1
                a = 0
            if i == len(chunks):
                return False
            var valid = chunks[i]._data[StringColumn]._valid(a)
            a += 1
            if not valid or not patterns._valid(b):
                continue
            var pattern = String(patterns._get(b))
            if pattern in slots:
                continue
            if len(slots) >= 128:
                return False
            var code = regex_program_bytes(pattern)
            if not code:
                var choice = False
                var fixed = fixed_regex_bytes(pattern, choice)
                if choice:
                    code = fixed^
                elif fixed:
                    # The per-row dispatcher can also represent a single
                    # exact literal as a one-arm, one-repetition choice.
                    code = [0, 1, UInt8(len(fixed) - 1), 0]
                    code.extend(fixed^)
            if not code:
                if strict:
                    return False
                try:
                    _ = parse(pattern)
                except:
                    slots[pattern] = -1
                    continue
                return False
            if len(programs) + len(code) > 4 * 1024 * 1024:
                return False
            slots[pattern] = Int64(len(programs))
            programs.extend(code^)
    # Even an all-null window needs a nonempty allocation.
    if not programs:
        programs.append(0)
    return True


def _bounded_strings(column: Series, limit: Int) raises -> Bool:
    if column.dtype() != DataType.STRING:
        return False
    for part in column.chunks():
        if not len(part):
            continue
        if not part._data.isa[StringColumn]():
            return False
        ref text = part._data[StringColumn]
        if (
            text._is_view_storage()
            or text._codes
            or text._offsets.repeats()
            or text._bytes.repeats()
            or text._bits.repeats()
        ):
            return False
        var offsets = text.unsafe_offsets().unsafe_offset(
            text.validity_offset()
        )
        var end = offsets[unsafe_offset=len(part)]
        if offsets[] < 0 or end < offsets[] or Int(end) > len(text._bytes):
            return False
        if end - offsets[] > Int64(limit):
            for row in range(len(part)):
                if offsets[unsafe_offset=row + 1] - offsets[
                    unsafe_offset=row
                ] > Int64(limit):
                    return False
    return True


def plan_row_text(region: LazyFrame) raises -> Optional[RowTextPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref selection = nodes[1]
    if (
        selection.kind not in [SELECT, FILTER]
        or selection.left != 0
        or len(selection.exprs) != 1
    ):
        return None
    ref expr = selection.exprs[0]._nodes
    if len(expr) not in [3, 4] or expr[0].op != COL or expr[1].op != COL:
        return None
    ref op = expr[2]
    if (
        op.op != STR_MATCH_ROWS
        or op.left != 0
        or op.right != 1
        or op.integer < 0
        or op.integer > 4
    ):
        return None
    var invert = len(expr) == 4
    if invert and (expr[3].op != NOT or expr[3].left != 2):
        return None
    var frame = row_scan_frame(region, 0)
    var project = selection.kind == SELECT
    if (
        frame.height() >= Int(Int32.max)
        or expr[0].text not in frame.columns()
        or expr[1].text not in frame.columns()
    ):
        return None
    if not project and not gather_supported(frame, frame.columns()):
        return None
    if not _bounded_strings(
        frame.column(expr[0].text), 65536
    ) or not _bounded_strings(frame.column(expr[1].text), 256):
        return None
    var slots = Dict[String, Int64]()
    var programs = List[UInt8]()
    if op.integer >= 3 and not _compile_patterns(
        frame.column(expr[0].text),
        frame.column(expr[1].text),
        op.integer == 3,
        slots,
        programs,
    ):
        return None
    return RowTextPlan(
        expr[0].text.copy(),
        expr[1].text.copy(),
        selection.exprs[0]._name.copy(),
        UInt32(op.integer),
        invert,
        project,
        slots^,
        programs^,
    )


def _span(column: StringColumn, start: Int, rows: Int) -> Int:
    var offsets = column.unsafe_offsets().unsafe_offset(
        column.validity_offset() + start
    )
    return Int(offsets[unsafe_offset=rows] - offsets[])


def _window_cost(
    left: StringColumn,
    right: StringColumn,
    a: Int,
    b: Int,
    rows: Int,
    program_bytes: Int,
) -> Int:
    # Regex batches stage an additional offset per row on the host.
    if program_bytes:
        return (
            8 * (rows + 1)
            + max(1, _span(left, a, rows))
            + 16 * rows
            + program_bytes
            + 2 * rows
        )
    # Two offset buffers, two byte spans and a flag on each side.
    return (
        16 * (rows + 1)
        + max(1, _span(left, a, rows))
        + max(1, _span(right, b, rows))
        + 2 * rows
    )


def _compare_rows(
    scope: Scope,
    left: StringColumn,
    right: StringColumn,
    a: Int,
    b: Int,
    rows: Int,
    plan: RowTextPlan,
    mut times: HandoffTimings,
) raises -> List[UInt8]:
    var started = Int(perf_counter_ns())
    var code = len(plan.programs)
    var cost = _window_cost(left, right, a, b, rows, code)
    var staging = 9 * rows if code else rows
    var memory = _NativeReservation(
        scope, cost, owned=cost - staging, staging=staging
    )
    var ctx = scope.context()
    var x = left.unsafe_offsets().unsafe_offset(left.validity_offset() + a)
    var y = right.unsafe_offsets().unsafe_offset(right.validity_offset() + b)
    var nx = _span(left, a, rows)
    var ny = code if code else _span(right, b, rows)
    var indices = List[Int64](capacity=rows if code else 0)
    if code:
        for row in range(rows):
            var at = Int64(-1)
            if left._valid(a + row) and right._valid(b + row):
                at = plan.slots[String(right._get(b + row))]
            indices.append(at)
    var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var patterns = ctx.enqueue_create_buffer[DType.int64](
        rows if code else rows + 1
    )
    var data = ctx.enqueue_create_buffer[DType.uint8](max(1, nx))
    var needles = ctx.enqueue_create_buffer[DType.uint8](max(1, ny))
    var flags = ctx.enqueue_create_buffer[DType.uint8](rows)
    var host = List[UInt8](length=rows, fill=0)
    try:
        scope.enqueue_upload(ctx, starts, x)
        if code:
            scope.enqueue_upload(ctx, patterns, indices.unsafe_ptr())
            scope.enqueue_upload(ctx, needles, plan.programs.unsafe_ptr())
        else:
            scope.enqueue_upload(ctx, patterns, y)
        if nx:
            scope.enqueue_upload(
                ctx, data, left.unsafe_bytes().unsafe_offset(Int(x[]))
            )
        if not code and ny:
            scope.enqueue_upload(
                ctx, needles, right.unsafe_bytes().unsafe_offset(Int(y[]))
            )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if code:
            ctx.enqueue_function[row_regex_flags](
                starts,
                data,
                patterns,
                needles,
                UInt32(rows),
                flags,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[row_text_flags](
                starts,
                data,
                patterns,
                needles,
                UInt32(rows),
                plan.mode,
                flags,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches(1)
        scope.enqueue_download(ctx, flags, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            starts^,
            patterns^,
            data^,
            needles^,
            flags^,
            host^,
            indices^,
            memory^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    _ = (starts^, patterns^, data^, needles^, flags^, indices^, memory^)
    return host^


def execute_row_text(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error(
            "Metal row text matching requires an Apple compilation target"
        )
    else:
        var offered = plan_row_text(region)
        if not offered:
            raise Error("Unsupported Metal row text predicate")
        var plan = offered.take()
        var frame = row_scan_frame(region, 0)
        var left = frame.column(plan.source).chunks()
        var right = frame.column(plan.pattern).chunks()
        var times = HandoffTimings()
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var n = frame.height()
        var capacity = 0 if plan.project else n
        var scratch = _NativeReservation(
            scope, 4 * capacity, staging=4 * capacity
        )
        var tickets = List[UInt32](capacity=capacity)
        var values = List[Bool](capacity=n if plan.project else 0)
        var validity = List[Bool](capacity=n if plan.project else 0)
        var room = scope.memory_info().budget_headroom
        var limit = 8 * 1024 * 1024
        if room >= 0:
            limit = min(limit, room)
        var started = Int(perf_counter_ns())
        # Preflight before any submission, including a late oversized pair.
        # Walk the same chunk boundaries twice without collecting a list
        # of windows proportional to the number of input rows.
        for phase in range(2):
            if phase:
                _ = scope.context()
                times.context_ns = Int(perf_counter_ns()) - started
            var i = 0
            var j = 0
            var a = 0
            var b = 0
            var base = 0
            while base < n:
                while a == len(left[i]):
                    i += 1
                    a = 0
                while b == len(right[j]):
                    j += 1
                    b = 0
                ref x = left[i]._data[StringColumn]
                ref y = right[j]._data[StringColumn]
                var high = min(65536, min(len(x) - a, len(y) - b))
                var low = 0
                if _window_cost(x, y, a, b, high, len(plan.programs)) <= limit:
                    low = high
                while low < high:
                    var mid = low + (high - low + 1) // 2
                    if (
                        _window_cost(x, y, a, b, mid, len(plan.programs))
                        <= limit
                    ):
                        low = mid
                    else:
                        high = mid - 1
                if not low:
                    raise Error("Metal row text pair exceeds the memory budget")
                if phase:
                    var flags = _compare_rows(
                        scope, x, y, a, b, low, plan, times
                    )
                    started = Int(perf_counter_ns())
                    for row in range(low):
                        var valid = (
                            flags[row] != 2
                            and x._valid(a + row)
                            and y._valid(b + row)
                        )
                        var matched = (flags[row] != 0) != plan.invert
                        if plan.project:
                            values.append(valid and matched)
                            validity.append(valid)
                        elif valid and matched:
                            tickets.append(UInt32(base + row))
                    times.finish_ns += Int(perf_counter_ns()) - started
                base += low
                a += low
                b += low
        started = Int(perf_counter_ns())
        var result: DataFrame
        if plan.project:
            result = DataFrame(
                [Series(plan.output, BoolColumn(values^, validity))]
            )
        else:
            result = gather_row_tickets(frame, tickets, True)
        times.finish_ns += Int(perf_counter_ns()) - started
        _ = (tickets^, scratch^)
        scope.mark_success()
        return (result^, times^)
