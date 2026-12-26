"""Count missing and present rows from Arrow validity alone."""
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import (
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
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.validity_summary import (
    MAX_INPUTS,
    INTERSECTION,
    UNION,
    INVERT,
    validity_partials,
)
from .logical_plan import _is_has_nulls, HAS_NULLS_OUTPUT
from .row_selection_layout import row_scan_frame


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

    def __init__(out self):
        self.inputs = List[String]()
        self.code = List[UInt32]()
        self.measures = List[UInt32]()
        self.outputs = List[_Output]()

    def slot(mut self, name: String) -> Int:
        for i in range(len(self.inputs)):
            if self.inputs[i] == name:
                return i
        if len(self.inputs) >= MAX_INPUTS:
            return -1
        self.inputs.append(name.copy())
        return len(self.inputs) - 1

    def condition(mut self, expr: Expr, names: List[String]) -> Bool:
        # Compile only total Boolean leaves. Inverting the resulting
        # words would be incorrect for nullable value comparisons.
        ref nodes = expr._nodes
        if not nodes or len(nodes) > 96:
            return False
        var pending = List[Int]()
        pending.append(len(nodes) - 1)
        var prior = Int(Bool(self.code))
        var depth = prior
        while pending:
            if len(self.code) >= 64 or len(pending) > 96:
                return False
            var at = pending.pop()
            if at < 0:
                self.code.append(UInt32(-at))
                if -at != INVERT:
                    depth -= 1
                continue
            ref node = nodes[at]
            if node.left < 0 or node.left >= at:
                return False
            if node.op == AND or node.op == OR:
                if node.right < 0 or node.right >= at:
                    return False
                pending.append(-INTERSECTION if node.op == AND else -UNION)
                pending.append(node.right)
                pending.append(node.left)
            elif node.op == NOT:
                pending.append(-INVERT)
                pending.append(node.left)
            elif node.op == IS_NULL or node.op == IS_NOT_NULL:
                ref source = nodes[node.left]
                if source.op != COL or source.text not in names:
                    return False
                var slot = self.slot(source.text)
                if slot < 0 or depth >= MAX_INPUTS:
                    return False
                self.code.append(UInt32(slot))
                if node.op == IS_NULL:
                    self.code.append(UInt32(INVERT))
                depth += 1
            else:
                return False
        return depth == prior + 1

    def key(self, frame: DataFrame) raises -> String:
        var value = String("validity_summary:v1")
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
    for i in range(1, last):
        ref node = nodes[i]
        if node.kind != FILTER or node.left != i - 1 or len(node.exprs) != 1:
            return None
        if not plan.condition(node.exprs[0], names):
            return None
        if i > 1:
            plan.code.append(UInt32(INTERSECTION))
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
    if not plan.inputs:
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
    if not wider:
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
) raises:
    var begin = Int(perf_counter_ns())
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
        if frame.height():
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
