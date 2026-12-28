"""Direct integer and UTF-8 search_sorted plans for bounded Metal binary search."""
from dataframe import StringColumn, Column, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    LIT_STRING,
    LIT_INT,
    LIT_NULL,
    EXPR_SEARCH_SORTED,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct SearchSortedPlan(Copyable, Movable):
    var source: String
    var target: String
    var literal: Int64
    var literal_null: Bool
    var has_literal: Bool
    var output: String
    var dtype: DataType
    var side: Int
    var descending: Bool
    var target_rows: Int
    var text: String
    var arena_bytes: Int


def _native_integer(column: Series) raises -> Bool:
    if column.dtype() not in [DataType.INT32, DataType.INT64]:
        return False
    if not len(column):
        return True
    for part in column.chunks():
        if not len(part):
            continue
        if column.dtype() == DataType.INT32:
            if not part._data.isa[Column[Int32]]():
                return False
            ref physical32 = part._data[Column[Int32]]
            if physical32._data.repeats() or physical32._bits.repeats():
                return False
        else:
            if not part._data.isa[Column[Int64]]():
                return False
            ref physical64 = part._data[Column[Int64]]
            if physical64._data.repeats() or physical64._bits.repeats():
                return False
    return True


comptime MAX_TEXT_SEARCH_BYTES = 64 * 1024 * 1024


def _text_search_size(column: Series) raises -> Int:
    var total = len(column)
    for part in column.chunks():
        if not len(part):
            continue
        if not part._data.isa[StringColumn]():
            return -1
        ref text = part._data[StringColumn]
        if (
            text._codes
            or text._bytes.repeats()
            or text._bits.repeats()
            or text._offsets.repeats()
        ):
            return -1
        for row in range(len(part)):
            if text._valid(row):
                var size = text._byte_length(row)
                if size < 0 or size > MAX_TEXT_SEARCH_BYTES - total:
                    return -1
                total += size
    return total


def plan_search_sorted(region: LazyFrame) raises -> Optional[SearchSortedPlan]:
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
    ref source_node = expr._nodes[0]
    ref target_node = expr._nodes[1]
    ref op = expr._nodes[2]
    if (
        source_node.op != COL
        or op.op != EXPR_SEARCH_SORTED
        or op.left != 0
        or op.right != 1
        or op.integer < 0
        or op.integer > 2
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if source_node.text not in frame.columns():
        return None
    var source = frame.column(source_node.text)
    var dtype = source.dtype()
    if dtype != DataType.STRING and (
        dtype not in [DataType.INT32, DataType.INT64]
        or not _native_integer(source)
    ):
        return None
    var target = String()
    var literal = Int64(0)
    var literal_null = False
    var has_literal = False
    var target_rows: Int
    if dtype == DataType.STRING and len(source) > 1_048_576:
        return None
    if len(source) > Int(UInt32.max):
        return None
    if target_node.op in [LIT_INT, LIT_NULL] and target_node.dtypes:
        if not target_node.dtypes[0] or target_node.dtypes[0].value() not in [
            DataType.INT32,
            DataType.INT64,
        ]:
            return None
    if target_node.op == COL:
        if target_node.text not in frame.columns():
            return None
        var target_series = frame.column(target_node.text)
        if target_series.dtype() != dtype or (
            dtype != DataType.STRING and not _native_integer(target_series)
        ):
            return None
        target = target_node.text.copy()
        target_rows = len(target_series)
    elif target_node.op == LIT_STRING and dtype == DataType.STRING:
        has_literal = True
        target_rows = 1
    elif dtype == DataType.STRING:
        return None
    elif target_node.op == LIT_INT:
        literal = target_node.integer
        if dtype == DataType.INT32 and (
            literal < Int64(Int32.min) or literal > Int64(Int32.max)
        ):
            return None
        has_literal = True
        target_rows = 1
    elif target_node.op == LIT_NULL:
        literal_null = True
        has_literal = True
        target_rows = 1
    else:
        return None
    var arena = 0
    if dtype == DataType.STRING:
        var left = _text_search_size(source)
        var right = (
            target_node.text.byte_length()
            + 1 if has_literal else _text_search_size(frame.column(target))
        )
        if (
            left < 0
            or right < 0
            or left + right + 4 * (len(source) + 2 * target_rows + 1)
            > MAX_TEXT_SEARCH_BYTES
        ):
            return None
        arena = left + right
    return SearchSortedPlan(
        source_node.text.copy(),
        target^,
        literal,
        literal_null,
        has_literal,
        expr._name.copy(),
        dtype,
        Int(op.integer),
        op.min_count != 0,
        target_rows,
        target_node.text.copy(),
        arena,
    )


def search_sorted_key(plan: SearchSortedPlan) -> String:
    return (
        String(
            "search_sorted_utf8:v1:type=" if plan.dtype
            == DataType.STRING else "search_sorted_int:v1:type="
        )
        + plan.dtype.name()
        + ":side="
        + String(plan.side)
        + (":descending" if plan.descending else ":ascending")
        + (":literal" if plan.has_literal else ":column")
    )
