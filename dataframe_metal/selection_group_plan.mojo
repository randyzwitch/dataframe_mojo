"""Grouped reductions over independently mapped retained source columns."""

from dataframe import DataType
from dataframe.expr import COL, COUNT, SUM
from dataframe.planning.context import QueryContext
from dataframe.planning.model import AGG, SCAN_FRAME
from .group_keys import compile_group_keys, group_key_tag
from .multi_plan import ReductionOutput
from .selection_plan import SelectionField


@fieldwise_init
struct SelectionGroupPlan(Copyable, Movable):
    var keys: List[Int]
    var key_tags: List[Int]
    var fields: List[SelectionField]
    var outputs: List[ReductionOutput]


def plan_selection_group(
    region: QueryContext,
) raises -> Optional[SelectionGroupPlan]:
    if len(region._nodes) != 2 or region._nodes[0].kind != SCAN_FRAME:
        return None
    ref root = region._nodes[1]
    if root.kind != AGG or root.left != 0 or not root.exprs:
        return None
    ref schema = region._frames[region._nodes[0].source_slot()]
    ref names = root.group_keys()
    if len(names) > 2:
        return None
    var matched = compile_group_keys(names, schema)
    if not matched:
        return None
    var keys = List[Int]()
    var tags = List[Int]()
    for i in range(len(names)):
        var dtype = matched.value().dtypes[i]
        if dtype != DataType.INT32 and dtype != DataType.INT64:
            return None
        keys.append(schema._index(names[i]))
        tags.append(group_key_tag(dtype))
    var aliases = names.copy()
    var fields = List[SelectionField]()
    var outputs = List[ReductionOutput]()
    for expression in root.exprs:
        if len(expression._nodes) != 2 or expression._nodes[0].op != COL:
            return None
        ref agg = expression._nodes[1]
        var name = expression._nodes[0].text
        if (
            agg.left != 0
            or agg.right >= 0
            or agg.extra >= 0
            or agg.op not in [SUM, COUNT]
            or expression._name in aliases
            or name not in schema.columns()
        ):
            return None
        aliases.append(expression._name.copy())
        var index = schema._index(name)
        var dtype = schema._columns[index].dtype()
        if dtype not in [DataType.INT32, DataType.INT64, DataType.FLOAT32]:
            return None
        var slot = -1
        for i in range(len(fields)):
            if fields[i].column == index:
                slot = i
                break
        if slot < 0:
            if len(fields) == 4:
                return None
            slot = len(fields)
            fields.append(SelectionField(index, dtype, False, False))
        fields[slot].needs_sum |= agg.op == SUM
        outputs.append(
            ReductionOutput(
                slot, expression._name.copy(), agg.op, agg.min_count
            )
        )
    return SelectionGroupPlan(keys^, tags^, fields^, outputs^)
