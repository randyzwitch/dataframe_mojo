"""Recognize row-preserving projections after a standalone numeric filter."""
from std.memory import bitcast
from std.random.philox import Random
from dataframe import Column, DataFrame, LazyFrame, Series
from dataframe.storage.boolean import BoolColumn
from dataframe.expr import COL, LIT_BOOL
from dataframe.lazy import FILTER, SCAN_FRAME, SELECT
from .predicate_program import (
    PredicateClause,
    PredicateProgram,
    _emit,
    _truth,
    bind_predicate_inputs,
)
from .row_selection_layout import (
    gather_layout,
    gather_supported,
    row_scan_frame,
)


@fieldwise_init
struct RowFilterPlan(Copyable, Movable):
    var predicate: PredicateProgram
    var inputs: List[String]
    var sources: List[String]
    var outputs: List[String]


def _physical_predicate_buffers(part: Series) -> Bool:
    """A pointer read from either repeating buffer would fill its whole extent."""
    if part._data.isa[BoolColumn]():
        ref bits = part._data[BoolColumn]
        return not bits._data.repeats() and not bits._bits.repeats()
    comptime types: Array[DType, 3] = [DType.int32, DType.int64, DType.float32]
    comptime for i in range(len(types)):
        comptime D = types[i]
        if part._data.isa[Column[Scalar[D]]]():
            ref c = part._data[Column[Scalar[D]]]
            return not c._data.repeats() and not c._bits.repeats()
    return False


def plan_row_filter(region: LazyFrame) raises -> Optional[RowFilterPlan]:
    ref plan = region._plan
    var n = len(plan._nodes)
    if (
        n < 2
        or plan._nodes[0].kind != SCAN_FRAME
        or plan._nodes[0].source_failure
    ):
        return None
    var terminal = n - 1
    ref root = plan._nodes[terminal]
    var project = root.kind == SELECT
    var end = terminal if project else n
    if end < 2 or (project and root.left != terminal - 1):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    var names = frame.columns()
    var clauses = List[PredicateClause]()
    var code = List[Int]()
    var always_empty = False
    for i in range(1, end):
        ref node = plan._nodes[i]
        if node.kind != FILTER or node.left != i - 1 or len(node.exprs) != 1:
            return None
        ref expr = node.exprs[0]
        if not expr._nodes:
            return None
        var at = len(expr._nodes) - 1
        if expr._nodes[at].op == LIT_BOOL:
            always_empty |= expr._nodes[at].integer == 0
            continue
        for input in expr._nodes:
            if input.op == COL and input.text not in names:
                return None
        var combine = len(code) != 0
        if not _emit(expr, at, frame, clauses, code, allow_temporal=True):
            return None
        if combine:
            code.append(-1)
    var truth = List[UInt32](length=8, fill=0)
    if not always_empty:
        if code:
            truth = _truth(code, len(clauses))
        else:
            truth[0] = 1
    var program = PredicateProgram(clauses^, truth^, List[Int]())
    var inputs = List[String]()
    if not bind_predicate_inputs(program, inputs):
        return None
    # Payload-only columns can retain compact storage through the gather.
    for name in inputs:
        for part in frame.column(name).chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return None
    var sources = List[String]()
    var outputs = List[String]()
    if project:
        for expr in root.exprs:
            if (
                len(expr._nodes) != 1
                or expr._nodes[0].op != COL
                or expr._name in outputs
            ):
                return None
            sources.append(expr._nodes[0].text.copy())
            outputs.append(expr._name.copy())
    else:
        sources = names^
        outputs = sources.copy()
    if not gather_supported(frame, sources):
        return None
    return RowFilterPlan(program^, inputs^, sources^, outputs^)


def row_filter_key(plan: RowFilterPlan) -> String:
    var key = String("row_filter:v1:outputs=") + String(len(plan.outputs))
    ref p = plan.predicate
    for i in range(len(p.clauses)):
        ref c = p.clauses[i]
        ref b = c.bounds
        key += (
            ":p="
            + String(p.slots[i])
            + "/"
            + b.filter_dtype.name()
            + "/"
            + String(c.kind)
            + "/"
            + String(Int(c.inverted))
            + "/"
            + String(c.comparison)
            + "/"
            + String(c.other_input)
            + "/"
            + String(b.low)
            + "/"
            + String(b.high)
            + "/"
            + String(bitcast[DType.uint32](b.low_float))
            + "/"
            + String(bitcast[DType.uint32](b.high_float))
            + "/"
            + String(b.inclusive)
        )
        for m in c.members:
            key += "," + String(m)
    for word in p.truth:
        key += ":" + String(word)
    return key^


def _sample_density(
    region: LazyFrame, frame: DataFrame, plan: RowFilterPlan
) raises -> String:
    var rows = frame.height()
    if not rows:
        return ":density=empty"
    if not plan.inputs:
        return (
            ":density=all" if plan.predicate.truth[0] != 0 else ":density=none"
        )
    var n = min(rows, 128)
    var positions = List[Int](capacity=n)
    var random = Random(seed=0x9E3779B97F4A7C15)
    for i in range(n):
        var row = i
        if rows > n:
            var draw = random.step()
            row = Int(
                ((UInt64(draw[0]) << 32) | UInt64(draw[1])) % UInt64(rows)
            )
        positions.append(row)
    var sample = frame.select(plan.inputs).take(positions)
    var selected = List[Bool](length=n, fill=True)
    for node in region._plan._nodes:
        if node.kind != FILTER:
            continue
        ref expr = node.exprs[0]
        if expr._nodes[len(expr._nodes) - 1].op == LIT_BOOL:
            if expr._nodes[len(expr._nodes) - 1].integer == 0:
                return ":density=none"
            continue
        # Evaluate on this thread's bounded sample, outside provider dispatch.
        var result = sample._select_exprs([expr.copy()])
        var mask = result._columns[0].bool()
        for i in range(n):
            selected[i] = selected[i] and mask._valid(i) and mask._get(i)
    var kept = 0
    for present in selected:
        kept += Int(present)
    if kept == n:
        return ":density=all"
    if kept == 0:
        return ":density=none"
    return ":density=" + String((kept * 8 + n - 1) // n)


def row_filter_layout_keys(region: LazyFrame) raises -> Tuple[String, String]:
    var accepted = plan_row_filter(region)
    if not accepted:
        return (String(), String())
    var plan = accepted.take()
    var frame = row_scan_frame(region, 0)
    var predicate = gather_layout(frame, plan.inputs)
    var result = gather_layout(frame, plan.sources)
    if not predicate[0] or not result[0]:
        return (String(), String())
    var op = row_filter_key(plan) + _sample_density(region, frame, plan)
    return (
        op + ":input" + predicate[0] + ":output" + result[0],
        op + ":input" + predicate[1] + ":output" + result[1],
    )
