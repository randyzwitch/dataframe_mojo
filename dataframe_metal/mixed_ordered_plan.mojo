"""Bind numeric outputs to the existing ordered predicate and tuple scan."""
from dataframe import DataType, Expr, LazyFrame
from dataframe.binding import bind
from dataframe.expr import ARG_MAX, ARG_MIN, COL, COUNT, FIRST, LAST, MEAN, SUM
from dataframe.lazy import AGG, FILTER, SCAN_FRAME, SELECT
from .accelerator.gpu.group_state import GROUP_STATE_WORDS
from .multi_plan import MAX_FIELDS, ReductionField, ReductionOutput
from .ordered_plan import OrderedPlan, plan_ordered, ordered_key


@fieldwise_init
struct MixedNumeric(Copyable, Movable):
    var fields: List[ReductionField]
    var slots: List[Int]
    var offsets: List[Int]
    var stride: Int
    var float_words: Int
    var outputs: List[ReductionOutput]
    var names: List[String]

    def __init__(out self):
        self.fields = List[ReductionField]()
        self.slots = List[Int]()
        self.offsets = List[Int]()
        self.stride = 0
        self.float_words = 0
        self.outputs = List[ReductionOutput]()
        self.names = List[String]()

    def _pack_fields(mut self):
        # A Float32 total uses exponent bins and a nonzero initialization
        # sentinel. Put these states first so the init kernel can identify
        # them without scanning descriptors. Integers only need count + 96
        # sum bits; any field used solely by COUNT only needs one word.
        self.offsets = List[Int](length=len(self.fields), fill=0)
        self.float_words = 0
        for field in self.fields:
            if field.needs_sum and field.dtype == DataType.FLOAT32:
                self.float_words += GROUP_STATE_WORDS
        self.stride = self.float_words
        var floating = 0
        for i in range(len(self.fields)):
            ref field = self.fields[i]
            if field.needs_sum and field.dtype == DataType.FLOAT32:
                self.offsets[i] = floating
                floating += GROUP_STATE_WORDS
            else:
                self.offsets[i] = self.stride
                self.stride += 4 if field.needs_sum else 1


@fieldwise_init
struct MixedOrderedPlan(Copyable, Movable):
    var ordered: OrderedPlan
    var numeric: MixedNumeric


def plan_mixed_ordered(region: LazyFrame) raises -> Optional[MixedOrderedPlan]:
    var size = len(region._plan._nodes)
    if size < 2 or region._plan._nodes[0].kind != SCAN_FRAME:
        return None
    ref root = region._plan._nodes[size - 1]
    if root.kind not in [AGG, SELECT] or root.left != size - 2:
        return None
    # Reject pure regions before building a second lazy projection.
    var has_ordered = False
    var has_numeric = False
    for expr in root.exprs:
        if not expr._nodes:
            return None
        var op = expr._nodes[len(expr._nodes) - 1].op
        if op in [FIRST, LAST, ARG_MIN, ARG_MAX]:
            has_ordered = True
        elif op in [COUNT, MEAN, SUM]:
            has_numeric = True
        else:
            return None
    if not has_ordered or not has_numeric:
        return None
    ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
    var numeric = MixedNumeric()
    var selections = List[Expr]()
    for expr in root.exprs:
        if expr._name in numeric.names or (
            root.kind == AGG and expr._name in root.group_keys()
        ):
            return None
        numeric.names.append(expr._name.copy())
        ref agg = expr._nodes[len(expr._nodes) - 1]
        if agg.op not in [COUNT, MEAN, SUM]:
            selections.append(expr.copy())
            continue
        ref leaf = expr._nodes[0]
        if (
            len(expr._nodes) != 2
            or leaf.op != COL
            or agg.left != 0
            or agg.right >= 0
            or agg.extra >= 0
            or leaf.text not in frame.columns()
        ):
            return None
        var dtype = frame.column(leaf.text).dtype()
        if dtype not in [
            DataType.INT32,
            DataType.INT64,
            DataType.FLOAT32,
        ] and not (dtype == DataType.BOOL and agg.op == COUNT):
            return None
        try:
            _ = bind(expr, frame._columns, fuse=False)
        except:
            return None
        var field = -1
        for i in range(len(numeric.fields)):
            if numeric.fields[i].column == leaf.text:
                field = i
                break
        if field < 0:
            if len(numeric.fields) == MAX_FIELDS:
                return None
            field = len(numeric.fields)
            numeric.fields.append(
                ReductionField(leaf.text.copy(), dtype, False)
            )
        if agg.op != COUNT:
            numeric.fields[field].needs_sum = True
        numeric.outputs.append(
            ReductionOutput(field, expr._name.copy(), agg.op, agg.min_count)
        )
    var offered = LazyFrame(_context=region._plan.with_input(frame))
    for i in range(1, size - 1):
        ref node = region._plan._nodes[i]
        if node.kind != FILTER or node.left != i - 1 or len(node.exprs) != 1:
            return None
        offered = offered.filter(node.exprs[0])
    if root.kind == AGG:
        offered = offered.group_by(
            root.group_keys().copy(), maintain_order=root.maintain_order
        ).agg(selections)
    else:
        offered = offered.select_exprs(selections)
    var matched_ordered = plan_ordered(offered)
    if not matched_ordered:
        return None
    var ordered = matched_ordered.take()
    for field in numeric.fields:
        var slot = -1
        for i in range(len(ordered.inputs)):
            if ordered.inputs[i] == field.column:
                slot = i
                break
        if slot < 0:
            slot = len(ordered.inputs)
            # The ordered dispatch has nine independently bound data/validity pairs.
            if slot == 9:
                return None
            ordered.inputs.append(field.column.copy())
        numeric.slots.append(slot)
    numeric._pack_fields()
    return MixedOrderedPlan(ordered^, numeric^)


def mixed_ordered_key(plan: MixedOrderedPlan) -> String:
    var key = String("mixed_ordered_numeric:v1:") + ordered_key(plan.ordered)
    for i in range(len(plan.numeric.fields)):
        ref field = plan.numeric.fields[i]
        key += (
            ":value" + String(plan.numeric.slots[i]) + ":" + field.dtype.name()
        )
    # Preserve interleaving without embedding caller-specific output names.
    for name in plan.numeric.names:
        for i in range(len(plan.ordered.outputs)):
            if plan.ordered.outputs[i].name == name:
                key += ":ordered" + String(i)
        for output in plan.numeric.outputs:
            if output.name == name:
                key += (
                    ":numeric"
                    + String(output.field)
                    + ":"
                    + String(output.op)
                    + ":"
                    + String(output.min_count)
                )
    return key
