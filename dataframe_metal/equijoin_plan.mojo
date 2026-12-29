"""Bind projected join inputs, original output columns and their physical roles."""

from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.storage.boolean import BoolColumn
from dataframe.join_type import JOIN_FULL, JOIN_INNER, JOIN_LEFT, JOIN_RIGHT
from dataframe.planning.model import JOIN, SCAN_FRAME
from .group_key_format import KEY_TYPES
from .row_selection_layout import gather_supported, row_scan_frame


@fieldwise_init
struct EquiJoinPlan(Copyable, Movable):
    var left_scan: Int
    var right_scan: Int
    var left_keys: List[String]
    var right_keys: List[String]
    var left_output: List[String]
    var right_output: List[String]
    var right_names: List[String]
    var how: Int
    var validation: Int
    var coalesce: Bool


def _key_supported(source: Series) -> Bool:
    for part in source.chunks():
        if source.dtype() == DataType.STRING:
            if not len(part):
                continue
            if not part._data.isa[StringColumn]():
                return False
            ref col = part._data[StringColumn]
            if col._bits.repeats():
                return False
            if not col._codes:
                if col._offsets.repeats() or col._bytes.repeats():
                    return False
                continue
            ref codes = col._codes.value()[]
            if (
                codes.rows
                or codes.codes.repeats()
                or not codes.dtype.has_dictionary()
            ):
                return False
            if codes.dtype.dictionary()[].grows:
                return False
        elif source.dtype() == DataType.BOOL:
            if not part._data.isa[BoolColumn]():
                return False
            ref col = part._data[BoolColumn]
            if len(part) and (col._data.repeats() or col._bits.repeats()):
                return False
        else:
            var accepted = False
            comptime for i in range(len(KEY_TYPES)):
                comptime D = KEY_TYPES[i]
                comptime if D != DType.bool:
                    if (
                        source.dtype() == DataType.of(D)
                        and part._data.isa[Column[Scalar[D]]]()
                    ):
                        ref col = part._data[Column[Scalar[D]]]
                        accepted = not len(part) or (
                            not col._data.repeats() and not col._bits.repeats()
                        )
            if not accepted:
                return False
    return True


def needs_join_labels(source: Series) -> Bool:
    """For a supported String key, any plain chunk requires joint encoding."""
    for part in source.chunks():
        if len(part) and not part._data[StringColumn]._codes:
            return True
    return False


def plan_equijoin(region: LazyFrame) raises -> Optional[EquiJoinPlan]:
    ref nodes = region._plan._nodes
    if len(nodes) != 3 or nodes[2].kind != JOIN:
        return None
    ref node = nodes[2]
    if node.left not in [0, 1] or node.right != 1 - node.left:
        return None
    if (
        nodes[0].kind != SCAN_FRAME
        or nodes[1].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].source_failure
        or node.how not in [JOIN_INNER, JOIN_LEFT, JOIN_RIGHT, JOIN_FULL]
        or node.join_validate < 0
        or not node.names
        or len(node.names) != len(node.right_keys)
    ):
        return None
    var left = row_scan_frame(region, node.left)
    var right = row_scan_frame(region, node.right)
    if max(left.height(), right.height()) >= Int(UInt32.max):
        return None
    var ln = left.columns()
    var rn = right.columns()
    var seen = List[String]()
    for k in range(len(node.names)):
        var l = node.names[k].copy()
        var r = node.right_keys[k].copy()
        if l in seen or l not in ln or r not in rn:
            return None
        seen.append(l.copy())
        var a = left.column(l)
        var b = right.column(r)
        if (
            a.dtype() != b.dtype()
            or not _key_supported(a)
            or not _key_supported(b)
        ):
            return None
    var left_output = List[String]()
    var right_output = List[String]()
    var names = List[String]()
    for name in ln:
        if not (
            node.how == JOIN_RIGHT and node.coalesce and name in node.names
        ):
            left_output.append(name.copy())
    for name in rn:
        if node.how != JOIN_RIGHT and node.coalesce and name in node.right_keys:
            continue
        var output_name = name.copy()
        if output_name in left_output:
            output_name += node.join_suffix()
        if output_name in left_output or output_name in names:
            return None
        right_output.append(name.copy())
        names.append(output_name^)
    if not gather_supported(left, left_output) or not gather_supported(
        right, right_output
    ):
        return None
    return EquiJoinPlan(
        node.left,
        node.right,
        node.names.copy(),
        node.right_keys.copy(),
        left_output^,
        right_output^,
        names^,
        node.how,
        node.join_validate,
        node.coalesce,
    )


def equijoin_key(region: LazyFrame, plan: EquiJoinPlan) raises -> String:
    var left = row_scan_frame(region, plan.left_scan)
    var key = String("materialized_equijoin:v1:how=") + String(plan.how)
    key += (
        ":validation="
        + String(plan.validation)
        + ":coalesce="
        + String(Int(plan.coalesce))
    )
    for name in plan.left_keys:
        key += ":" + left.column(name).dtype().name()
    return key^
