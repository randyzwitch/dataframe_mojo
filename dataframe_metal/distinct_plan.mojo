"""Schema-only exact N_UNIQUE matching over native values and tuple keys."""
from std.memory import bitcast
from dataframe import DataFrame, DataType, LazyFrame
from dataframe.binding import bind
from dataframe.expr import COL, N_UNIQUE, DROP_NULLS, SUM, LEN
from dataframe.lazy import SCAN_FRAME, FILTER, SELECT, AGG
from .ordered_plan import ordered_tag
from .group_keys import GroupKeys, compile_group_keys
from .predicate_program import (
    PredicateProgram,
    PredicateClause,
    _emit,
    _truth,
    bind_predicate_inputs,
)


@fieldwise_init
struct DistinctField(Copyable, Movable):
    var column: String
    var dtype: DataType


@fieldwise_init
struct DistinctOutput(Copyable, Movable):
    var name: String
    var field: Int
    var ignore_nulls: Bool
    var op: Int
    var min_count: Int


@fieldwise_init
struct DistinctPlan(Copyable, Movable):
    var fields: List[DistinctField]
    var outputs: List[DistinctOutput]
    var inputs: List[String]
    var predicate: PredicateProgram
    var keys: Optional[GroupKeys]
    var sums: List[DistinctField]
    var needs_rows: Bool

    def aggregate_stride(self) -> Int:
        return Int(self.needs_rows) + 4 * len(self.sums)


def plan_distinct(region: LazyFrame) raises -> Optional[DistinctPlan]:
    var size = len(region._plan._nodes)
    if size < 2 or region._plan._nodes[0].kind != SCAN_FRAME:
        return None
    ref root = region._plan._nodes[size - 1]
    if root.kind != SELECT and root.kind != AGG:
        return None
    ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
    if frame.height() >= Int(Int32.max):
        return None
    var keys = Optional[GroupKeys]()
    if root.kind == AGG:
        keys = compile_group_keys(root.group_keys(), frame)
        if not keys:
            return None
    # Other grouped reducers also offer SUM and LEN. Claim this family only
    # when a projection requests an exact distinct set.
    var has_distinct = False
    for expression in root.exprs:
        if (
            expression._nodes
            and expression._nodes[len(expression._nodes) - 1].op == N_UNIQUE
        ):
            has_distinct = True
            break
    if not has_distinct:
        return None
    var fields = List[DistinctField]()
    var sums = List[DistinctField]()
    var needs_rows = False
    var outputs = List[DistinctOutput]()
    var inputs = List[String]()
    var names = List[String]()
    for expression in root.exprs:
        var n = len(expression._nodes)
        if n != 2 and n != 3:
            return None
        ref value = expression._nodes[0]
        ref aggregate = expression._nodes[n - 1]
        if (
            value.op != COL
            or value.text not in frame.columns()
            or aggregate.op not in [N_UNIQUE, SUM, LEN]
            or (aggregate.op != N_UNIQUE and (n != 2 or root.kind != AGG))
            or aggregate.left != n - 2
            or aggregate.right >= 0
            or aggregate.extra >= 0
        ):
            return None
        if expression._name in names or (
            keys and expression._name in keys.value().names
        ):
            return None
        names.append(expression._name.copy())
        var drop = n == 3
        if drop:
            ref transform = expression._nodes[1]
            if (
                transform.op != DROP_NULLS
                or transform.left != 0
                or transform.right >= 0
                or transform.extra >= 0
            ):
                return None
        var dtype = frame.column(value.text).dtype()
        try:
            _ = bind(expression, frame._columns, fuse=False)
        except:
            return None
        var field = -1
        if aggregate.op == LEN:
            needs_rows = True
        else:
            if aggregate.op == SUM:
                if dtype != DataType.INT32 and dtype != DataType.INT64:
                    return None
                field = _intern_field(sums, value.text, dtype)
            else:
                if ordered_tag(dtype) < 0:
                    return None
                field = _intern_field(fields, value.text, dtype)
                if field >= 4:
                    return None
            if value.text not in inputs:
                inputs.append(value.text.copy())
        outputs.append(
            DistinctOutput(
                expression._name.copy(),
                field,
                (drop or Bool(aggregate.integer)) if aggregate.op
                == N_UNIQUE else False,
                aggregate.op,
                aggregate.min_count,
            )
        )
    var clauses = List[PredicateClause]()
    var code = List[Int]()
    for i in range(1, size):
        ref node = region._plan._nodes[i]
        if node.left != i - 1:
            return None
        if i == size - 1:
            continue
        if node.kind != FILTER or len(node.exprs) != 1:
            return None
        ref expression = node.exprs[0]
        if not expression._nodes or not _emit(
            expression, len(expression._nodes) - 1, frame, clauses, code
        ):
            return None
        if i > 1:
            code.append(-1)
    var truth = List[UInt32](length=8, fill=0)
    if code:
        truth = _truth(code, len(clauses))
    else:
        truth[0] = 1
    var predicate = PredicateProgram(clauses^, truth^, List[Int]())
    if not bind_predicate_inputs(predicate, inputs):
        return None
    return DistinctPlan(
        fields^, outputs^, inputs^, predicate^, keys^, sums^, needs_rows
    )


def chunked_distinct(plan: DistinctPlan, frame: DataFrame) raises -> Bool:
    """The word-key scan handles one distinct field and direct, unfiltered grouping."""
    from .accelerator.gpu.erased_input import single_native_span

    if (
        frame.height() == 0
        or len(plan.fields) != 1
        or len(plan.sums) > 1
        or plan.predicate.clauses
    ):
        return False
    var value = frame.column(plan.fields[0].column)
    if not plan.keys:
        return (
            plan.fields[0].dtype == DataType.FLOAT64
            and not plan.sums
            and not plan.needs_rows
            and value.is_chunked()
            and not single_native_span(value)
        )
    if (
        len(plan.keys.value().dtypes) != 1
        or plan.keys.value().dtypes[0] != DataType.INT32
    ):
        return False
    var key = frame.column(plan.keys.value().names[0])
    if plan.sums:
        var summed = frame.column(plan.sums[0].column)
        if summed.is_chunked() and not single_native_span(summed):
            return True
    return (key.is_chunked() and not single_native_span(key)) or (
        value.is_chunked() and not single_native_span(value)
    )


def distinct_key(plan: DistinctPlan) -> String:
    var result = String("distinct_reductions:v1:limit1048576:probes512:")
    for field in plan.fields:
        var slot = -1
        for i in range(len(plan.inputs)):
            if plan.inputs[i] == field.column:
                slot = i
        result += ":input" + String(slot) + ":" + field.dtype.name()
    for field in plan.sums:
        var slot = -1
        for i in range(len(plan.inputs)):
            if plan.inputs[i] == field.column:
                slot = i
        result += ":sum" + String(slot) + ":" + field.dtype.name()
    if plan.keys:
        for dtype in plan.keys.value().dtypes:
            result += ":key:" + dtype.name()
    for output in plan.outputs:
        if output.op != N_UNIQUE:
            result += (
                ":op"
                + String(output.op)
                + ":min_count"
                + String(output.min_count)
            )
        result += (
            ":out"
            + String(output.field)
            + ":"
            + String(Int(output.ignore_nulls))
        )
    ref program = plan.predicate
    for i in range(len(program.clauses)):
        ref leaf = program.clauses[i]
        ref bounds = leaf.bounds
        result += (
            ":p"
            + String(program.slots[i])
            + ":"
            + String(leaf.kind)
            + ":"
            + String(leaf.comparison)
            + ":"
            + String(Int(leaf.inverted))
            + ":"
            + String(leaf.other_input)
        )
        result += (
            ":"
            + bounds.filter_dtype.name()
            + ":"
            + String(bounds.low)
            + ":"
            + String(bounds.high)
            + ":"
            + String(bitcast[DType.uint32](bounds.low_float))
            + ":"
            + String(bitcast[DType.uint32](bounds.high_float))
            + ":"
            + String(bounds.inclusive)
        )
        for member in leaf.members:
            result += ":m" + String(member)
    for word in program.truth:
        result += ":t" + String(word)
    return result^


def _intern_field(
    mut fields: List[DistinctField], name: String, dtype: DataType
) -> Int:
    for i in range(len(fields)):
        if fields[i].column == name:
            return i
    var slot = len(fields)
    fields.append(DistinctField(name.copy(), dtype))
    return slot
