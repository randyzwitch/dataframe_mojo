"""Count missing and present rows from validity words and optional device selections."""
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from max.gpu.globals import WARP_SIZE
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
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumnAny
from .accelerator.gpu.validity_summary import (
    MAX_INPUTS,
    INTERSECTION,
    UNION,
    INVERT,
    MATCH_FLAGS,
    PACKED_FLAGS,
    validity_partials,
)
from .logical_plan import _is_has_nulls, HAS_NULLS_OUTPUT
from .row_selection_layout import row_scan_frame
from .utf8_literal_predicate import (
    LiteralFilter,
    plan_utf8_filter,
    literal_key,
    _enqueue_flags,
)
from .text_windows import TextWindow, text_windows, TEXT_SUMMARY_WINDOW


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
    var text: Optional[LiteralFilter]
    var numeric: Optional[RowFilterPlan]

    def __init__(out self):
        self.inputs = List[String]()
        self.code = List[UInt32]()
        self.measures = List[UInt32]()
        self.outputs = List[_Output]()
        self.text = None
        self.numeric = None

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
                if self.text or self.numeric:
                    return False
                var term = subtree(expr, at)
                if inverted:
                    term = ~term
                if term._nodes and term._nodes[0].op == COL:
                    ref name = term._nodes[0].text
                    if name in names and frame.column(name).dtype() in [
                        DataType.STRING,
                        DataType.BINARY,
                    ]:
                        self.text = plan_utf8_filter(
                            frame.lazy().filter(term).select(col(name))
                        )
                if self.text:
                    self.code.append(UInt32(MATCH_FLAGS))
                else:
                    self.numeric = _numeric_filter(frame, [term^])
                    if not self.numeric:
                        return False
                    self.code.append(UInt32(PACKED_FLAGS))
            depth += 1
        return depth == prior + 1

    def key(self, frame: DataFrame) raises -> String:
        var value = String("validity_summary:v1")
        if self.text:
            value = String("text_validity:v1:") + literal_key(self.text.value())
        if self.numeric:
            value = String("predicate_validity:v1:") + row_filter_key(
                self.numeric.value()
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
    var frame = row_scan_frame(region, 0)
    var names = frame.columns()
    var plan = ValiditySummary()
    var predicates = List[Expr]()
    for i in range(1, last):
        ref node = nodes[i]
        if node.kind != FILTER or node.left != i - 1 or len(node.exprs) != 1:
            return None
        predicates.append(node.exprs[0].copy())
    for i in range(len(predicates)):
        if not plan.condition(predicates[i], names, frame):
            # A compound numeric expression can have several leaves.
            # Bind it as a single selection instead of using a partial
            # program left over from the mixed validity matcher.
            plan = ValiditySummary()
            plan.numeric = _numeric_filter(frame, predicates)
            if not plan.numeric:
                return None
            plan.code.append(UInt32(PACKED_FLAGS))
            break
        if i:
            plan.code.append(UInt32(INTERSECTION))
    if plan.numeric and WARP_SIZE != 32:
        return None
    if len(plan.code) > 64:
        return None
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
    var expected = (rows + 31) // 32 if plan.numeric else rows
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


def _numeric_counts(
    scope: Scope,
    frame: DataFrame,
    plan: ValiditySummary,
    mut totals: List[Int],
    mut times: HandoffTimings,
) raises:
    ref spec = plan.numeric.value()
    var input = spec.predicate_frame(frame).select(spec.inputs)
    # Copied input windows pack chunks into one segment. Allow up to
    # eight bytes of values and two for device and host validity per
    # row per input. Reserve both copies of the predicate descriptor.
    var descriptor = 8 * (2 + predicate_words(spec.predicate))
    var fixed = 1 + 2 * descriptor
    var live, _, budget = scope.info()
    var window = min(1048576, frame.height())
    if budget >= 0:
        while window > 1:
            var width = (window + 31) // 32
            var need = (
                fixed
                + 10 * window * len(spec.inputs)
                + 4 * width
                + _size(plan, width)
            )
            if need <= budget - live:
                break
            window = (window + 1) // 2
        var width = (window + 31) // 32
        _ = scope.check(
            fixed
            + 10 * window * len(spec.inputs)
            + 4 * width
            + _size(plan, width)
        )
    var start_time = Int(perf_counter_ns())
    var hold = _NativeReservation(
        scope, 1 + descriptor, owned=1, staging=descriptor
    )
    var ctx = scope.context()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    times.context_ns = Int(perf_counter_ns()) - start_time
    for start in range(0, frame.height(), window):
        var rows = min(window, frame.height() - start)
        var begin = Int(perf_counter_ns())
        var source = input.slice(start, rows)
        var owners = List[NativeColumnAny]()
        var views = List[NumericView]()
        var mask = Optional[FilterMask]()
        try:
            for name in spec.inputs:
                var parts = numeric_views(
                    source, name, scope, False, empty, owners
                )
                if len(parts) != 1 or parts[0].rows != rows:
                    raise Error("Invalid predicate count window")
                views.append(parts[0].copy())
            times.upload_ns += Int(perf_counter_ns()) - begin
            begin = Int(perf_counter_ns())
            mask = enqueue_filter_mask[True](
                ctx, scope, spec, [views.copy()], empty, rows
            )
            times.kernel_ns += Int(perf_counter_ns()) - begin
            _run_window(
                scope,
                frame,
                plan,
                start,
                rows,
                totals,
                times,
                Optional(mask.value().flags.copy()),
            )
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (mask^, views^, owners^, source^, empty^, hold^)
            raise error^
        _ = (mask^, views^, owners^, source^)
    _ = (empty^, hold^)


def _text_counts(
    scope: Scope,
    frame: DataFrame,
    plan: ValiditySummary,
    mut totals: List[Int],
    mut times: HandoffTimings,
) raises:
    ref spec = plan.text.value()
    var parts = frame.column(spec.column).chunks()
    var windows = List[List[TextWindow]]()
    var live, _, budget = scope.info()
    var available = -1
    if budget >= 0:
        var header = 8 * (len(plan.code) + len(plan.measures))
        _ = scope.check(header)
        available = budget - live - header
    # Preflight every span before submitting the first match. The text
    # summary allowance covers the 4-byte flags, plus 10 bytes per row
    # and 320 per 1,024 rows. With at most 16 inputs the packed planes
    # use at most 4 bytes per row plus 128 for rounding. Each output
    # block needs at most 136 bytes for device and host partials together.
    for part in parts:
        windows.append(
            text_windows(
                part._data[StringColumn],
                available,
                TEXT_SUMMARY_WINDOW,
                len(spec.literal),
            )
        )
    var init = Int(perf_counter_ns())
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - init
    var base = 0
    for i in range(len(parts)):
        ref column = parts[i]._data[StringColumn]
        for span in windows[i]:
            for offset in range(0, span.rows, 1048576):
                var start = span.start + offset
                var rows = min(1048576, span.rows - offset)
                var owner = _enqueue_flags(
                    scope, column, spec, times, start, rows
                )
                try:
                    _run_window(
                        scope,
                        frame,
                        plan,
                        base + start,
                        rows,
                        totals,
                        times,
                        Optional(owner.flags.copy()),
                    )
                except error:
                    try:
                        scope.synchronize()
                    except:
                        pass
                    _ = owner^
                    raise error^
                _ = owner^
        base += len(parts[i])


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
        var totals = List[Int](length=len(plan.measures) + 1, fill=0)
        if frame.height() and plan.numeric:
            _numeric_counts(scope, frame, plan, totals, times)
        elif frame.height() and plan.text:
            _text_counts(scope, frame, plan, totals, times)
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
                    totals,
                    times,
                )
        var finish = Int(perf_counter_ns())
        var columns = List[Series]()
        for output in plan.outputs:
            var value = totals[output.field + 1]
            if output.op == NULL_COUNT or output.op == HAS_NULLS_OUTPUT:
                value = totals[0] - value
            if value < 0 or value > totals[0] or totals[0] > frame.height():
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
