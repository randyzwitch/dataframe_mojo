"""Admission for checked native integer powers in direct projections."""
from dataframe import Column, DataFrame, DataType, Expr, LazyFrame, Series
from dataframe.binding import bind, BoundExpr
from dataframe.expr import COL, LIT_INT, POW
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct IntegerPowerPlan(Copyable, Movable):
    var left_column: String
    var right_column: String
    var left_literal: Int64
    var right_literal: Int64
    var left_is_literal: Bool
    var right_is_literal: Bool
    var dtype: DataType
    var output: String
    var rows: Int


def _native_power_input(column: Series, dtype: DataType) -> Bool:
    if column.dtype() != dtype:
        return False
    for part in column.chunks():
        if not len(part):
            continue
        if dtype == DataType.INT32:
            if not part._data.isa[Column[Int32]]():
                return False
            ref values = part._data[Column[Int32]]
            if values._data.repeats() or values._bits.repeats():
                return False
        else:
            if not part._data.isa[Column[Int64]]():
                return False
            ref values = part._data[Column[Int64]]
            if values._data.repeats() or values._bits.repeats():
                return False
    return True


def plan_integer_power(region: LazyFrame) raises -> Optional[IntegerPowerPlan]:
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
    if len(expr._nodes) != 3:
        return None
    ref left = expr._nodes[0]
    ref right = expr._nodes[1]
    ref operation = expr._nodes[2]
    if (
        operation.op != POW
        or operation.left != 0
        or operation.right != 1
        or left.op not in [COL, LIT_INT]
        or right.op not in [COL, LIT_INT]
        or (left.op != COL and right.op != COL)
    ):
        return None
    var frame = row_scan_frame(region, 0)
    var bound: BoundExpr
    try:
        bound = bind(expr, frame._columns, fuse=False)
    except:
        return None
    # Inserted promotion casts change the operand graph.
    if len(bound.dtypes) != 3 or frame.height() >= Int(Int32.max):
        return None
    var dtype = bound.dtypes[2]
    if dtype not in [DataType.INT32, DataType.INT64]:
        return None
    var left_name = String()
    var right_name = String()
    var left_literal = Int64(0)
    var right_literal = Int64(0)
    var left_is_literal = left.op == LIT_INT
    var right_is_literal = right.op == LIT_INT
    if left_is_literal:
        if bound.dtypes[0] != dtype:
            return None
        left_literal = left.integer
        if dtype == DataType.INT32 and (
            left_literal < Int64(Int32.min) or left_literal > Int64(Int32.max)
        ):
            return None
    else:
        if left.text not in frame.columns() or bound.dtypes[0] != dtype:
            return None
        left_name = left.text.copy()
        if not _native_power_input(frame.column(left_name), dtype):
            return None
    if right_is_literal:
        if bound.dtypes[1] != dtype:
            return None
        right_literal = right.integer
        if dtype == DataType.INT32 and (
            right_literal < Int64(Int32.min) or right_literal > Int64(Int32.max)
        ):
            return None
    else:
        if right.text not in frame.columns() or bound.dtypes[1] != dtype:
            return None
        right_name = right.text.copy()
        if not _native_power_input(frame.column(right_name), dtype):
            return None
    return IntegerPowerPlan(
        left_name^,
        right_name^,
        left_literal,
        right_literal,
        left_is_literal,
        right_is_literal,
        dtype,
        expr._name.copy(),
        frame.height(),
    )


def integer_power_key(plan: IntegerPowerPlan) -> String:
    return (
        String("integer_pow_checked:v1:type=")
        + plan.dtype.name()
        + (":literal_base" if plan.left_is_literal else ":column_base")
        + (":literal_exponent" if plan.right_is_literal else ":column_exponent")
    )
