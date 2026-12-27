"""Safe Int32 rolling pair admission for exact co-moment kernels."""
from dataframe import DataType, LazyFrame
from dataframe.expr import (
    COL,
    STRUCT_PACK,
    ROLLING_CORR,
    ROLLING_COV,
    rolling_options,
    SEP,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_rolling_plan import row_rolling_frame, _native_input


@fieldwise_init
struct RowPair(Copyable, Movable):
    var left: String
    var right: String
    var output: String
    var window: Int
    var needed: Int
    var ddof: Int
    var correlation: Bool


def plan_row_pair(region: LazyFrame) raises -> Optional[RowPair]:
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
    if len(expr._nodes) != 4:
        return None
    ref left = expr._nodes[0]
    ref right = expr._nodes[1]
    ref packed = expr._nodes[2]
    ref op = expr._nodes[3]
    if (
        left.op != COL
        or right.op != COL
        or packed.op != STRUCT_PACK
        or packed.left != 0
        or packed.text2 != String("0") + SEP + "1"
        or op.op not in [ROLLING_CORR, ROLLING_COV]
        or op.left != 2
        or op.integer < 1
        or op.floating < -1
        or op.floating >= Float64(Int.max)
        or op.floating > Float64(op.integer)
        or Float64(Int(op.floating)) != op.floating
        or op.min_count < 0
        or (op.op == ROLLING_CORR and op.min_count != 0)
    ):
        return None
    var opts = rolling_options(op)
    if opts.center or opts.weights:
        return None
    var frame = row_rolling_frame(region)
    if (
        frame.height() > Int(Int32.max)
        or left.text not in frame.columns()
        or right.text not in frame.columns()
        or frame.column(left.text).dtype() != DataType.INT32
        or frame.column(right.text).dtype() != DataType.INT32
    ):
        return None
    var x = frame.column(left.text)
    var y = frame.column(right.text)
    if not _native_input[DType.int32](x) or not _native_input[DType.int32](y):
        return None
    var needed = Int(op.integer) if op.floating < 0 else Int(op.floating)
    return RowPair(
        left.text.copy(),
        right.text.copy(),
        expr._name.copy(),
        Int(op.integer),
        needed,
        op.min_count,
        op.op == ROLLING_CORR,
    )
