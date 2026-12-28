from dataframe import StringColumn, Column, DataType, LazyFrame
from dataframe.expr import (
    COL,
    EXPR_EXTEND_CONSTANT,
    LIT_INT,
    LIT_NULL,
    LIT_STRING,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct ExtendPlan(Copyable, Movable):
    var source: String
    var output: String
    var rows: Int
    var fill: Int32
    var valid: UInt32
    var literal: String


def plan_extend(region: LazyFrame) raises -> Optional[ExtendPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[1]
    if root.kind != SELECT or root.left != 0 or len(root.exprs) != 1:
        return None
    ref expr = root.exprs[0]
    ref tree = expr._nodes
    if (
        len(tree) != 3
        or tree[0].op != COL
        or tree[2].op != EXPR_EXTEND_CONSTANT
    ):
        return None
    if tree[2].left != 0 or tree[2].right != 1 or tree[2].integer < 0:
        return None
    var fill = Int32(0)
    if tree[1].op == LIT_INT:
        if tree[1].integer < -2147483648 or tree[1].integer > 2147483647:
            return None
        fill = Int32(tree[1].integer)
    elif tree[1].op != LIT_NULL and tree[1].op != LIT_STRING:
        return None
    var frame = row_scan_frame(region, 0)
    var name = tree[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    if source.is_chunked():
        return None
    if len(source) > 1048576 or tree[2].integer > Int64(1048576 - len(source)):
        return None
    if tree[1].op == LIT_STRING:
        if (
            source.dtype() != DataType.STRING
            or not source._data.isa[StringColumn]()
        ):
            return None
        ref text = source._data[StringColumn]
        if (
            text._codes
            or text._bytes.repeats()
            or text._bits.repeats()
            or text._offsets.repeats()
        ):
            return None
        var remaining = 16777216
        var count = Int(tree[2].integer)
        var width = tree[1].text.byte_length()
        if count:
            if width > remaining // count:
                return None
            remaining -= width * count
        for row in range(len(source)):
            if text._valid(row):
                remaining -= text._byte_length(row)
                if remaining < 0:
                    return None
        return ExtendPlan(
            name.copy(),
            expr._name.copy(),
            len(source) + count,
            Int32(len(source)),
            UInt32(1),
            tree[1].text.copy(),
        )
    if source.dtype() != DataType.INT32:
        return None
    if not source._data.isa[Column[Int32]]():
        return None
    ref physical = source._data[Column[Int32]]
    if physical._data.repeats() or physical._bits.repeats():
        return None
    return ExtendPlan(
        name.copy(),
        expr._name.copy(),
        len(source) + Int(tree[2].integer),
        fill,
        UInt32(tree[1].op == LIT_INT),
        String(),
    )
