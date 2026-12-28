"""Count missing and present rows from validity words and optional device selections."""
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from .row_filter_plan import RowFilterPlan, plan_row_filter, row_filter_key
from .row_filter_reduce import FilterMask, enqueue_filter_mask
from .value_program_metadata import predicate_words
from .accelerator.gpu.erased_input import numeric_views, NumericView
from dataframe import (
    col,
    Column,
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import (
    subtree,
    AND,
    OR,
    NOT,
    IS_NULL,
    IS_NOT_NULL,
    COL,
    COUNT,
    NULL_COUNT,
    LEN,
)
from dataframe.lazy import SCAN_FRAME, FILTER, SELECT
from dataframe.storage.bitmap import _bitmap_word
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.buffer import _Buffer
from dataframe.storage.column import SCALAR_DTYPES
from dataframe.storage.nested import ListColumn, StructColumn
from .accelerator.gpu.filter_sum import BLOCK_SIZE
from .accelerator.gpu.query_scope import Scope, shared_service, checked_add
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET, METAL_SIMD32
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumnAny
from .accelerator.gpu.validity_summary import (
    MAX_INPUTS,
    INTERSECTION,
    UNION,
    INVERT,
    MATCH_FLAGS,
    PACKED_FLAGS,
    validity_partials,
    selection_flags,
)
from .logical_plan import _is_has_nulls, HAS_NULLS_OUTPUT
from .row_selection_layout import row_scan_frame
from .utf8_literal_predicate import (
    LiteralFilter,
    plan_utf8_filter,
    literal_key,
    _enqueue_flags,
    _TextFlags,
    _flag_layout,
)


def _numeric_filter(
    frame: DataFrame, predicates: List[Expr]
) raises -> Optional[RowFilterPlan]:
    # Ask the existing matcher to validate comparisons, logical literal
    # types and physical inputs. A projection here avoids inspecting the
    # gather layout of unrelated nested columns. No gather is executed.
    var region = frame.lazy()
    for predicate in predicates:
        region = region.filter(predicate)
    for name in frame.columns():
        if not frame.column(name).dtype().is_nested():
            var numeric = plan_row_filter(region.select(col(name)))
            if numeric and numeric.value().inputs:
                return numeric^
            break
    return None


@fieldwise_init
struct _Output(Copyable, Movable):
    var name: String
    var op: Int
    var field: Int


struct ValiditySummary(Copyable, Movable):
    var inputs: List[String]
    var code: List[UInt32]
    var measures: List[UInt32]
    var outputs: List[_Output]
    var text: List[LiteralFilter]
    var numeric: List[RowFilterPlan]

    def __init__(out self):
        self.inputs = List[String]()
        self.code = List[UInt32]()
        self.measures = List[UInt32]()
        self.outputs = List[_Output]()
        self.text = List[LiteralFilter]()
        self.numeric = List[RowFilterPlan]()

    def slot(mut self, name: String) -> Int:
        for i in range(len(self.inputs)):
            if self.inputs[i] == name:
                return i
        if len(self.inputs) >= MAX_INPUTS:
            return -1
        self.inputs.append(name.copy())
        return len(self.inputs) - 1

    def condition(
        mut self, expr: Expr, names: List[String], frame: DataFrame
    ) raises -> Bool:
        # Negate text tests at the leaf. Inverting a finished truth mask
        # would accidentally keep missing strings under ordinary NOT.
        ref nodes = expr._nodes
        if not nodes or len(nodes) > 96:
            return False
        var pending = List[Tuple[Int, Bool]]()
        pending.append((len(nodes) - 1, False))
        var prior = Int(Bool(self.code))
        var depth = prior
        while pending:
            if len(self.code) >= 64 or len(pending) > 96:
                return False
            var at, inverted = pending.pop()
            if at < 0:
                self.code.append(UInt32(-at))
                depth -= 1
                continue
            ref node = nodes[at]
            if node.op != COL and (node.left < 0 or node.left >= at):
                return False
            if node.op == AND or node.op == OR:
                if node.right < 0 or node.right >= at:
                    return False
                var combine = (
                    INTERSECTION if (node.op == AND) != inverted else UNION
                )
                pending.append((-combine, False))
                pending.append((node.right, inverted))
                pending.append((node.left, inverted))
                continue
            if node.op == NOT:
                pending.append((node.left, not inverted))
                continue
            if depth >= MAX_INPUTS:
                return False
            if node.op == IS_NULL or node.op == IS_NOT_NULL:
                ref source = nodes[node.left]
                if source.op != COL or source.text not in names:
                    return False
                var slot = self.slot(source.text)
                if slot < 0:
                    return False
                self.code.append(UInt32(slot))
                if (node.op == IS_NULL) != inverted:
                    self.code.append(UInt32(INVERT))
            else:
                if len(self.text) + len(self.numeric) >= MAX_INPUTS:
                    return False
                var literal = Optional[LiteralFilter]()
                var term = subtree(expr, at)
                if inverted:
                    term = ~term
                if term._nodes and term._nodes[0].op == COL:
                    ref name = term._nodes[0].text
                    if name in names and frame.column(name).dtype() in [
                        DataType.STRING,
                        DataType.BINARY,
                    ]:
                        literal = plan_utf8_filter(
                            frame.lazy().filter(term).select(col(name))
                        )
                # Alternate text and packed numeric slot numbers. Slot
                # zero retains the original single-predicate opcodes.
                if literal:
                    ref spec = literal.value()
                    if (
                        spec.project
                        or spec.all_matches()
                        or spec.result_words() != 1
                    ):
                        return False
                    self.code.append(UInt32(MATCH_FLAGS + 2 * len(self.text)))
                    self.text.append(literal.take())
                else:
                    var numeric = _numeric_filter(frame, [term^])
                    if not numeric:
                        return False
                    self.code.append(
                        UInt32(PACKED_FLAGS + 2 * len(self.numeric))
                    )
                    self.numeric.append(numeric.take())
            depth += 1
        return depth == prior + 1

    def key(self, frame: DataFrame) raises -> String:
        var value = String("validity_summary:v1")
        if len(self.text) + len(self.numeric) > 1:
            value = String("mixed_validity:v1")
            for literal in self.text:
                value += ":text:" + literal_key(literal)
            for pred in self.numeric:
                value += ":numeric:" + row_filter_key(pred)
        elif self.text:
            value = String("text_validity:v1:") + literal_key(self.text[0])
        elif self.numeric:
            value = String("predicate_validity:v1:") + row_filter_key(
                self.numeric[0]
            )
        for name in self.inputs:
            value += ":" + frame.column(name).dtype().name()
        value += ":where"
        for op in self.code:
            value += "/" + String(op)
        value += ":measures"
        for index in self.measures:
            value += "/" + String(index)
        for outp in self.outputs:
            value += ":" + String(outp.op) + "/" + String(outp.field)
        return value^


def plan_window_filter(
    region: LazyFrame,
) raises -> Optional[ValiditySummary]:
    ref nodes = region._plan._nodes
    var last = len(nodes) - 1
    if last < 1 or nodes[0].kind != SCAN_FRAME or nodes[0].source_failure:
        return None
    ref root = nodes[last]
    if root.kind != SELECT or root.left != last - 1 or not root.exprs:
        return None
    var frame = row_scan_frame(region, 0)
    var names = frame.columns()
    var plan = ValiditySummary()
    var predicates = List[Expr]()
    for i in range(1, last):
        ref node = nodes[i]
        if node.kind != FILTER or node.left != i - 1 or len(node.exprs) != 1:
            return None
        predicates.append(node.exprs[0].copy())
    var complete = True
    for i in range(len(predicates)):
        if not plan.condition(predicates[i], names, frame):
            complete = False
            break
        if i:
            plan.code.append(UInt32(INTERSECTION))
    # Prefer a single native mask whenever the whole predicate fits,
    # including compounds recognized only by the row filter planner.
    if not complete or (not plan.text and len(plan.numeric) > 1):
        var whole = _numeric_filter(frame, predicates)
        if whole:
            plan = ValiditySummary()
            plan.numeric.append(whole.take())
            plan.code.append(UInt32(PACKED_FLAGS))
        elif not complete:
            return None
    if plan.numeric and not METAL_SIMD32:
        return None
    if len(plan.code) > 64:
        return None
    return plan^


def plan_validity_summary(
    region: LazyFrame,
) raises -> Optional[ValiditySummary]:
    ref nodes = region._plan._nodes
    var last = len(nodes) - 1
    if last < 1 or nodes[0].kind != SCAN_FRAME or nodes[0].source_failure:
        return None
    ref root = nodes[last]
    if root.kind != SELECT or root.left != last - 1 or not root.exprs:
        return None
    for expr in root.exprs:
        if not _is_has_nulls(expr) and (
            len(expr._nodes) != 2
            or expr._nodes[0].op != COL
            or expr._nodes[1].left != 0
            or expr._nodes[1].op not in [LEN, COUNT, NULL_COUNT]
        ):
            return None
    var bound = plan_window_filter(region)
    if not bound:
        return None
    var plan = bound.take()
    var frame = row_scan_frame(region, 0)
    var names = frame.columns()
    var seen = Dict[String, Bool]()
    for expr in root.exprs:
        ref name = expr._nodes[0].text
        if name not in names or expr._name in seen:
            return None
        seen[expr._name] = True
        var op = HAS_NULLS_OUTPUT if _is_has_nulls(expr) else expr._nodes[1].op
        var field = -1
        if op != LEN:
            var slot = plan.slot(name)
            if slot < 0:
                return None
            if UInt32(slot) not in plan.measures:
                plan.measures.append(UInt32(slot))
            field = plan.measures.index(UInt32(slot))
        plan.outputs.append(_Output(expr._name.copy(), op, field))
    if not plan.inputs and not plan.text:
        return None
    # Keep existing narrow numeric and Boolean reductions on their
    # current kernels, including their placement and calibration keys.
    var wider = len(plan.inputs) > 8
    for name in plan.inputs:
        if frame.column(name).dtype() not in [
            DataType.INT32,
            DataType.INT64,
            DataType.FLOAT32,
            DataType.BOOL,
        ]:
            wider = True
    if not wider and not plan.text:
        return None
    return plan^


def _append(
    mut data: List[UInt32],
    base: Int,
    first: Int,
    bits: _Buffer[UInt8],
    offset: Int,
    rows: Int,
) raises:
    # Rebase sliced chunks into a single word-aligned plane. Never
    # materialize a repeated buffer just to read a constant null flag.
    var constant = bits.repeats() or not len(bits[])
    if bits.repeats() and not bits.repeated():
        return
    if not constant and (offset < 0 or (offset + rows + 7) // 8 > len(bits[])):
        raise Error("Invalid validity bitmap extent")
    var i = 0
    while i < rows:
        var dest = first + i
        var shift = dest & 31
        var count = min(32 - shift, rows - i)
        var word = UInt32.max >> UInt32(32 - count)
        if not constant:
            word = _bitmap_word[DType.uint32](bits[].span(), offset + i, count)
        data[base + (dest >> 5)] |= word << UInt32(shift)
        i += count


def _pack_chunk(
    mut data: List[UInt32], base: Int, first: Int, part: Series
) raises:
    comptime for t in range(len(SCALAR_DTYPES)):
        comptime D = SCALAR_DTYPES[t]
        if part._data.isa[Column[Scalar[D]]]():
            ref numeric = part._data[Column[Scalar[D]]]
            _append(
                data, base, first, numeric._bits, numeric._offset, len(part)
            )
            return
    if part._data.isa[BoolColumn]():
        ref flag = part._data[BoolColumn]
        _append(data, base, first, flag._bits, flag._offset, len(part))
    elif part._data.isa[StringColumn]():
        ref text = part._data[StringColumn]
        _append(data, base, first, text._bits, text._offset, len(part))
    elif part._data.isa[ListColumn]():
        ref items = part._data[ListColumn]
        _append(data, base, first, items._bits, items._offset, len(part))
    elif part._data.isa[StructColumn]():
        ref record = part._data[StructColumn]
        _append(data, base, first, record._bits, record._offset, len(part))
    else:
        raise Error("Unsupported validity bitmap layout")


def _size(plan: ValiditySummary, words: Int) -> Int:
    var blocks = (words + BLOCK_SIZE - 1) // BLOCK_SIZE
    return 8 * (
        len(plan.code)
        + len(plan.measures)
        + words * len(plan.inputs)
        + blocks * (len(plan.measures) + 1)
    )


def _program(
    frame: DataFrame, plan: ValiditySummary, start: Int, rows: Int
) raises -> List[UInt32]:
    var fields = len(plan.measures)
    var words = (rows + 31) // 32
    var prefix = len(plan.code) + fields
    var data = List[UInt32](length=prefix + words * len(plan.inputs), fill=0)
    for i in range(len(plan.code)):
        data[i] = plan.code[i]
    for i in range(fields):
        data[len(plan.code) + i] = plan.measures[i]
    for i in range(len(plan.inputs)):
        var source = frame.column(plan.inputs[i]).slice(start, rows)
        var first = 0
        for part in source.chunks():
            if first + len(part) > rows:
                raise Error("Invalid validity chunk extent")
            _pack_chunk(data, prefix + i * words, first, part)
            first += len(part)
        if first != rows:
            raise Error("Incomplete validity bitmap")
    return data^


def _run_window(
    scope: Scope,
    frame: DataFrame,
    plan: ValiditySummary,
    start: Int,
    rows: Int,
    mut totals: List[Int],
    mut times: HandoffTimings,
    flags: Optional[DeviceBuffer[DType.uint32]] = None,
) raises:
    var begin = Int(perf_counter_ns())
    var expected = rows * len(plan.text) + ((rows + 31) // 32) * len(
        plan.numeric
    )
    if Bool(flags) != (Bool(plan.text) or Bool(plan.numeric)) or (
        flags and len(flags.value()) != expected
    ):
        raise Error("Invalid validity selection")
    var words = (rows + 31) // 32
    var blocks = (words + BLOCK_SIZE - 1) // BLOCK_SIZE
    var fields = len(plan.measures)
    var count = blocks * (fields + 1)
    var size = _size(plan, words)
    var charge = _NativeReservation(
        scope, size, owned=size // 2, staging=size // 2
    )
    var data = _program(frame, plan, start, rows)
    var ctx = scope.context()
    var packed = ctx.enqueue_create_buffer[DType.uint32](len(data))
    var result = ctx.enqueue_create_buffer[DType.uint32](count)
    var host = List[UInt32](unsafe_uninit_length=count)
    try:
        scope.enqueue_upload(ctx, packed, data.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - begin
        begin = Int(perf_counter_ns())
        ctx.enqueue_function[validity_partials](
            packed,
            flags.value() if flags else packed,
            UInt32(rows),
            UInt32(words),
            UInt32(len(plan.text)),
            UInt32(len(plan.code)),
            UInt32(fields),
            result,
            grid_dim=blocks,
            block_dim=BLOCK_SIZE,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, result, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (data^, packed^, result^, host^, charge^)
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - begin
    begin = Int(perf_counter_ns())
    for block in range(blocks):
        for i in range(fields + 1):
            totals[i] += Int(host[block * (fields + 1) + i])
    _ = (data^, packed^, result^, host^, charge^)
    times.finish_ns += Int(perf_counter_ns()) - begin


trait WindowSink(Deinitable, Movable):
    """Consume a window before any predicate uploads or flags are released."""

    def scratch(self, plan: ValiditySummary, rows: Int) -> Int:
        ...

    def consume(
        mut self,
        scope: Scope,
        frame: DataFrame,
        plan: ValiditySummary,
        start: Int,
        rows: Int,
        flags: DeviceBuffer[DType.uint32],
        mut times: HandoffTimings,
    ) raises:
        ...


@fieldwise_init
struct _CountSink(WindowSink):
    var totals: List[Int]

    def scratch(self, plan: ValiditySummary, rows: Int) -> Int:
        return _size(plan, (rows + 31) // 32)

    def consume(
        mut self,
        scope: Scope,
        frame: DataFrame,
        plan: ValiditySummary,
        start: Int,
        rows: Int,
        flags: DeviceBuffer[DType.uint32],
        mut times: HandoffTimings,
    ) raises:
        _run_window(
            scope,
            frame,
            plan,
            start,
            rows,
            self.totals,
            times,
            Optional(flags.copy()),
        )


def direct_match(plan: ValiditySummary) -> Bool:
    return len(plan.code) == 1 and plan.code[0] == MATCH_FLAGS


def selection_bytes(plan: ValiditySummary, rows: Int) -> Int:
    if not plan.code or direct_match(plan):
        return 0
    return 4 * rows + 8 * (
        len(plan.code) + ((rows + 31) // 32) * len(plan.inputs)
    )


@fieldwise_init
struct SelectionFlags(Movable):
    var flags: DeviceBuffer[DType.uint32]
    var program: DeviceBuffer[DType.uint32]
    var upload: List[UInt32]
    var charge: Optional[_NativeReservation]


def expand_selection(
    scope: Scope,
    frame: DataFrame,
    plan: ValiditySummary,
    start: Int,
    rows: Int,
    flags: DeviceBuffer[DType.uint32],
    mut times: HandoffTimings,
) raises -> SelectionFlags:
    # One text predicate already has the format needed by numeric consumers.
    if not plan.code or direct_match(plan):
        return SelectionFlags(flags.copy(), flags.copy(), List[UInt32](), None)
    if plan.measures or not plan.code:
        raise Error("Invalid filter-only program")
    var begin = Int(perf_counter_ns())
    var size = selection_bytes(plan, rows)
    var staging = (size - 4 * rows) // 2
    var charge = _NativeReservation(
        scope, size, owned=size - staging, staging=staging
    )
    var data = _program(frame, plan, start, rows)
    var ctx = scope.context()
    var program = ctx.enqueue_create_buffer[DType.uint32](len(data))
    var result = ctx.enqueue_create_buffer[DType.uint32](rows)
    var words = (rows + 31) // 32
    try:
        scope.enqueue_upload(ctx, program, data.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - begin
        begin = Int(perf_counter_ns())
        ctx.enqueue_function[selection_flags](
            program,
            flags,
            UInt32(rows),
            UInt32(words),
            UInt32(len(plan.text)),
            UInt32(len(plan.code)),
            result,
            grid_dim=(words + BLOCK_SIZE - 1) // BLOCK_SIZE,
            block_dim=BLOCK_SIZE,
        )
        scope.record_launches()
        times.kernel_ns += Int(perf_counter_ns()) - begin
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (program^, result^, data^, charge^)
        raise error^
    return SelectionFlags(result^, program^, data^, Optional(charge^))


def _window_bytes[
    S: WindowSink
](
    sink: S,
    plan: ValiditySummary,
    parts: List[Tuple[Series, Int]],
    rows: Int,
    descriptors: Int,
    columns: Int,
) raises -> Int:
    var width = (rows + 31) // 32
    # The dummy buffer, both copies of each native descriptor, and up
    # to eight value bytes and two validity bytes per native input row.
    var size = 1 + 2 * descriptors + 10 * rows * columns
    size += 4 * max(
        Int(not plan.text), width * len(plan.numeric)
    ) + sink.scratch(plan, rows)
    for i in range(len(parts)):
        # Includes the text slot inside the shared selection buffer.
        var layout = _flag_layout(
            parts[i][0]._data[StringColumn], plan.text[i], parts[i][1], rows
        )
        size = checked_add(size, layout[4])
    return size


def _selected_window[
    S: WindowSink
](
    scope: Scope,
    frame: DataFrame,
    plan: ValiditySummary,
    parts: List[Tuple[Series, Int]],
    inputs: List[DataFrame],
    start: Int,
    rows: Int,
    descriptors: Int,
    mut sink: S,
    mut times: HandoffTimings,
) raises:
    var width = (rows + 31) // 32
    var text_words = rows * len(parts)
    var words = max(1, text_words + width * len(plan.numeric))
    var owned = 1 + 4 * words
    var hold = _NativeReservation(
        scope, owned + descriptors, owned=owned, staging=descriptors
    )
    var ctx = scope.context()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var flags = ctx.enqueue_create_buffer[DType.uint32](words)
    var texts = List[_TextFlags]()
    var owners = List[NativeColumnAny]()
    var masks = List[FilterMask]()
    try:
        for i in range(len(parts)):
            texts.append(
                _enqueue_flags(
                    scope,
                    parts[i][0]._data[StringColumn],
                    plan.text[i],
                    times,
                    parts[i][1],
                    rows,
                    reuse=Optional(
                        flags.create_sub_buffer[DType.uint32](i * rows, rows)
                    ),
                )
            )
        for i in range(len(inputs)):
            var begin = Int(perf_counter_ns())
            ref spec = plan.numeric[i]
            var source = inputs[i].slice(start, rows)
            var views = List[NumericView]()
            for name in spec.inputs:
                var pieces = numeric_views(
                    source, name, scope, False, empty, owners
                )
                if len(pieces) != 1 or pieces[0].rows != rows:
                    raise Error("Invalid predicate count window")
                views.append(pieces[0].copy())
            times.upload_ns += Int(perf_counter_ns()) - begin
            begin = Int(perf_counter_ns())
            masks.append(
                enqueue_filter_mask[True](
                    ctx,
                    scope,
                    spec,
                    [views.copy()],
                    empty,
                    rows,
                    reuse=Optional(
                        flags.create_sub_buffer[DType.uint32](
                            text_words + i * width, width
                        )
                    ),
                )
            )
            times.kernel_ns += Int(perf_counter_ns()) - begin
        sink.consume(scope, frame, plan, start, rows, flags, times)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (texts^, masks^, owners^, flags^, empty^, hold^)
        raise error^
    _ = (texts^, masks^, owners^, flags^, empty^, hold^)


def selected_windows[
    S: WindowSink
](
    scope: Scope,
    frame: DataFrame,
    plan: ValiditySummary,
    mut sink: S,
    mut times: HandoffTimings,
) raises:
    var descriptors = 0
    var columns = 0
    var inputs = List[DataFrame]()
    for spec in plan.numeric:
        inputs.append(spec.predicate_frame(frame).select(spec.inputs))
        descriptors += 8 * (2 + predicate_words(spec.predicate))
        columns += len(spec.inputs)
    var sources = List[Series]()
    for literal in plan.text:
        sources.append(frame.column(literal.column))
    var live, _, budget = scope.info()
    # Walk twice to reject even an oversized final row before any
    # submission, without retaining one host record per tiny window.
    for submit in [False, True]:
        if submit:
            var init = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - init
        var start = 0
        while start < frame.height():
            var rows = min(1048576, frame.height() - start)
            var parts = List[Tuple[Series, Int]]()
            for source in sources:
                var part = source._chunk_at(start) if source.is_chunked() else (
                    source.copy(),
                    start,
                )
                rows = min(rows, len(part[0]) - part[1])
                parts.append(part^)
            if rows <= 0:
                raise Error("Invalid text summary chunk")
            var need = _window_bytes(
                sink, plan, parts, rows, descriptors, columns
            )
            if budget >= 0 and need > budget - live:
                var low = 1
                var high = rows - 1
                while low < high:
                    var mid = low + (high - low + 1) // 2
                    if (
                        _window_bytes(
                            sink, plan, parts, mid, descriptors, columns
                        )
                        <= budget - live
                    ):
                        low = mid
                    else:
                        high = mid - 1
                rows = low
                need = _window_bytes(
                    sink, plan, parts, rows, descriptors, columns
                )
            _ = scope.check(need)
            if submit:
                _selected_window(
                    scope,
                    frame,
                    plan,
                    parts,
                    inputs,
                    start,
                    rows,
                    descriptors,
                    sink,
                    times,
                )
            start += rows


def execute_validity_summary(
    region: LazyFrame, plan: ValiditySummary
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Validity summaries require Metal")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var frame = row_scan_frame(region, 0)
        var times = HandoffTimings()
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var sink = _CountSink(List[Int](length=len(plan.measures) + 1, fill=0))
        if frame.height() and (plan.numeric or plan.text):
            selected_windows(scope, frame, plan, sink, times)
        elif frame.height():
            var words = min(32768, (frame.height() - 1) // 32 + 1)
            var live, _, budget = scope.info()
            if budget >= 0:
                while words > 1 and _size(plan, words) > budget - live:
                    words = (words + 1) // 2
            _ = scope.check(_size(plan, words))
            var init = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - init
            var window = words * 32
            for start in range(0, frame.height(), window):
                _run_window(
                    scope,
                    frame,
                    plan,
                    start,
                    min(window, frame.height() - start),
                    sink.totals,
                    times,
                )
        var finish = Int(perf_counter_ns())
        var columns = List[Series]()
        for output in plan.outputs:
            var value = sink.totals[output.field + 1]
            if output.op == NULL_COUNT or output.op == HAS_NULLS_OUTPUT:
                value = sink.totals[0] - value
            if (
                value < 0
                or value > sink.totals[0]
                or sink.totals[0] > frame.height()
            ):
                raise Error("Invalid Metal validity reduction")
            if output.op == HAS_NULLS_OUTPUT:
                columns.append(Series(output.name, BoolColumn([value > 0])))
            else:
                columns.append(
                    Series(output.name, Column[Int64]([Int64(value)]))
                )
        var answer = DataFrame(columns^)
        times.finish_ns += Int(perf_counter_ns()) - finish
        if scope.initialized():
            scope.mark_success()
        return (answer^, times^)
