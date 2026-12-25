"""Admission for direct, ungrouped native row shifts, differences and reversals."""
from .accelerator.gpu.row_shift import MAX_SKIP_ROWS
from dataframe import Column, LazyFrame, DataType, Expr, Series, StringColumn
from dataframe.binding import bind
from dataframe.expr import (
    COL,
    SUB,
    DIV,
    EXPR_REVERSE,
    SHIFT as EXPR_SHIFT,
    SHIFT_IGNORE_NULLS,
    IS_NULL,
    IS_NOT_NULL,
    CUM_COUNT,
    WHEN,
    LIT_INT,
    LIT_FLOAT,
    LIT_NULL,
    LIT_STRING,
)
from dataframe.lazy import SCAN_FRAME, SHIFT, SELECT, REVERSE
from .row_selection_layout import row_scan_frame

comptime MAX_SHIFT_STRING_BYTES = 67_108_864
comptime MAX_SHIFT_STRING_ROWS = 1_000_000


# Reversal copies payloads without arithmetic. Metal natively supports
# these widths, with packed Bool and Float64 left to the CPU.
comptime ROW_MOVE_TYPES: Array[DType, 10] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
    DType.float16,
    DType.float32,
]


def _native_rows(column: Series) -> Bool:
    comptime for i in range(len(ROW_MOVE_TYPES)):
        comptime D = ROW_MOVE_TYPES[i]
        if column.dtype() == DataType.of(D):
            for part in column.chunks():
                if not len(part):
                    continue
                if not part._data.isa[Column[Scalar[D]]]():
                    return False
                ref physical = part._data[Column[Scalar[D]]]
                if physical._data.repeats() or physical._bits.repeats():
                    return False
            return True
    return False


@fieldwise_init
struct RowShiftPlan(Copyable, Movable):
    var rows: Int
    var period: Int32
    var columns: List[String]
    var outputs: List[String]
    var difference: Bool
    var reverse: Bool
    var fill: Optional[Expr]
    var widen: Bool
    var relative: Bool
    var text_fill: Bool
    var string_fill: String
    var output_bytes: Int
    var skip_nulls: Bool


def _literal_shift(expr: Expr) -> Bool:
    # Expr.shift(n, fill) expands into
    # when(col.is_null().cum_count().shift(n).is_not_null())
    #     .then(col.shift(n)).otherwise(fill).
    # Match the entire occupancy test: shifted.is_not_null() would also
    # replace original nulls, and ignore_nulls moves different source rows.
    ref nodes = expr._nodes
    if len(nodes) != 9:
        return False
    return (
        nodes[1].op == IS_NULL
        and nodes[1].left == 0
        and nodes[2].op == CUM_COUNT
        and nodes[2].left == 1
        and nodes[3].op == EXPR_SHIFT
        and nodes[3].left == 2
        and nodes[3].min_count == 0
        and nodes[4].op == IS_NOT_NULL
        and nodes[4].left == 3
        and nodes[5].op == COL
        and nodes[5].text == nodes[0].text
        and nodes[6].op == EXPR_SHIFT
        and nodes[6].left == 5
        and nodes[6].min_count == 0
        and nodes[6].integer == nodes[3].integer
        and nodes[7].op in [LIT_INT, LIT_FLOAT, LIT_NULL, LIT_STRING]
        and nodes[8].op == WHEN
        and nodes[8].left == 4
        and nodes[8].right == 6
        and nodes[8].extra == 7
    )


def _raw_string_rows(column: Series) -> Bool:
    if column.dtype() != DataType.STRING or column.n_chunks() > 1:
        return False
    for part in column.chunks():
        if not len(part):
            continue
        if not part._data.isa[StringColumn]():
            return False
        ref text = part._data[StringColumn]
        if (
            text._is_view_storage()
            or text._codes
            or text._offsets.repeats()
            or text._bits.repeats()
            or text._bytes.repeats()
        ):
            return False
    return True


def plan_row_shift(region: LazyFrame) raises -> Optional[RowShiftPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref node = nodes[1]
    if node.left != 0:
        return None
    var frame = row_scan_frame(region, 0)
    var rows = frame.height()
    if rows >= Int(Int32.max) or not frame.width():
        return None
    var columns = List[String]()
    var outputs = List[String]()
    var n: Int
    var skip_nulls = False
    var difference = False
    var relative = False
    var fill = Optional[Expr]()
    var widen = False
    var text_fill = False
    var string_fill = String()
    var output_bytes = 0
    var reverse = node.kind == REVERSE
    if reverse:
        n = 0
        columns = frame.columns()
        outputs = columns.copy()
    elif node.kind == SHIFT:
        if node.exprs:
            ref scalar = node.exprs[0]
            if (
                len(node.exprs) != 1
                or len(scalar._nodes) != 1
                or scalar._nodes[0].op not in [LIT_INT, LIT_FLOAT, LIT_NULL]
            ):
                return None
            fill = scalar.copy()
        n = node.shift_count()
        columns = frame.columns()
        outputs = columns.copy()
    elif (
        node.kind == SELECT
        and len(node.exprs) > 0
        and len(node.exprs[0]._nodes) == 2
        and node.exprs[0]._nodes[1].op == EXPR_REVERSE
    ):
        reverse = True
        n = 0
        for expression in node.exprs:
            ref tree = expression._nodes
            if (
                len(tree) != 2
                or tree[0].op != COL
                or tree[1].op != EXPR_REVERSE
                or tree[1].left != 0
                or expression._name in outputs
            ):
                return None
            columns.append(tree[0].text.copy())
            outputs.append(expression._name.copy())
    elif node.kind == SELECT and len(node.exprs) == 1:
        ref expr = node.exprs[0]
        if not expr._nodes or expr._nodes[0].op != COL:
            return None
        if len(expr._nodes) in [4, 7]:
            ref current = expr._nodes[0]
            ref previous = expr._nodes[1]
            ref shift = expr._nodes[2]
            ref subtract = expr._nodes[3]
            if (
                current.op != COL
                or previous.op != COL
                or current.text != previous.text
                or shift.op != EXPR_SHIFT
                or shift.left != 1
                or shift.min_count != 0
                or subtract.op != SUB
                or subtract.left != 0
                or subtract.right != 2
            ):
                return None
            n = Int(shift.integer)
            difference = True
            if len(expr._nodes) == 7:
                # pct_change is (x - shift(x, n)) / shift(x, n). Check the
                # denominator independently, including null-skipping flags.
                ref base = expr._nodes[4]
                ref lag = expr._nodes[5]
                ref ratio = expr._nodes[6]
                if (
                    base.op != COL
                    or base.text != current.text
                    or lag.op != EXPR_SHIFT
                    or lag.left != 4
                    or lag.min_count != 0
                    or lag.integer != shift.integer
                    or ratio.op != DIV
                    or ratio.left != 3
                    or ratio.right != 5
                ):
                    return None
                relative = True
        elif len(expr._nodes) == 2:
            ref shift = expr._nodes[1]
            if (
                shift.op != EXPR_SHIFT
                or shift.left != 0
                or shift.min_count not in [0, SHIFT_IGNORE_NULLS]
            ):
                return None
            n = Int(shift.integer)
            skip_nulls = shift.min_count == SHIFT_IGNORE_NULLS
            if skip_nulls and rows > MAX_SKIP_ROWS:
                return None
        elif _literal_shift(expr):
            n = Int(expr._nodes[6].integer)
            # Expression fills follow WHEN promotion, unlike frame casts.
            if frame.column(expr._nodes[0].text).dtype() == DataType.STRING:
                if expr._nodes[7].op != LIT_STRING:
                    return None
                text_fill = True
                string_fill = expr._nodes[7].text.copy()
            else:
                if expr._nodes[7].op == LIT_STRING:
                    return None
                try:
                    var bound = bind(expr, frame._columns, fuse=False)
                    var dtype = bound.dtypes[len(bound.dtypes) - 1]
                    if dtype != bound.dtypes[0]:
                        if (
                            bound.dtypes[0] != DataType.INT32
                            or dtype != DataType.INT64
                        ):
                            return None
                        widen = True
                except:
                    return None
                fill = Expr([expr._nodes[7].copy()], "literal")
        else:
            return None
        columns.append(expr._nodes[0].text.copy())
        outputs.append(expr._name.copy())
    else:
        return None
    var period = Int32(rows if n >= rows else (-rows if n <= -rows else n))
    var names = frame.columns()
    for name in columns:
        if name not in names:
            return None
        var column = frame.column(name)
        if skip_nulls and column.dtype() != DataType.INT32:
            return None
        if text_fill:
            if rows > MAX_SHIFT_STRING_ROWS or not _raw_string_rows(column):
                return None
            var literal_bytes = string_fill.byte_length()
            if literal_bytes > 1_048_576:
                return None
            # Placement first offers an empty schema. Recheck the byte spans
            # on the materialized input before dispatch.
            if not rows:
                continue
            var chunks = column.chunks()
            ref text = chunks[0]._data[StringColumn]
            var row_offset = text.validity_offset()
            var offsets = text.unsafe_offsets().unsafe_offset(row_offset)
            var first = Int(offsets[])
            var last = Int(offsets[unsafe_offset=len(column)])
            if first < 0 or last < first or last > len(text._bytes):
                return None
            if last - first > MAX_SHIFT_STRING_BYTES:
                return None
            for output in range(rows):
                var source_row = output - Int(period)
                var size = literal_bytes
                if source_row >= 0 and source_row < rows:
                    if text._valid(source_row):
                        size = Int(
                            offsets[unsafe_offset=source_row + 1]
                            - offsets[unsafe_offset=source_row]
                        )
                    else:
                        size = 0
                if size < 0 or output_bytes > MAX_SHIFT_STRING_BYTES - size:
                    return None
                output_bytes += size
        else:
            if not reverse and column.dtype() not in [
                DataType.INT32,
                DataType.INT64,
                DataType.FLOAT32,
            ]:
                return None
            if difference and column.dtype() == DataType.FLOAT32:
                return None
            if relative and column.is_chunked():
                return None
            if not _native_rows(column):
                return None
    if n == 0 and not difference and not reverse:
        return None
    return RowShiftPlan(
        rows,
        period,
        columns^,
        outputs^,
        difference,
        reverse,
        fill^,
        widen,
        relative,
        text_fill,
        string_fill^,
        output_bytes,
        skip_nulls,
    )


def row_shift_key(plan: RowShiftPlan) -> String:
    if plan.reverse:
        return (
            String("row_reverse_values:v1:rows=")
            + String(plan.rows)
            + ":columns="
            + String(len(plan.columns))
        )
    var key = (
        String(
            "row_diff_values:v1:rows=" if plan.difference else "row_shift_values:v1:rows="
        )
        + String(plan.rows)
        + ":period="
        + String(plan.period)
        + ":columns="
        + String(len(plan.columns))
    )
    if plan.skip_nulls:
        key += ":skip_nulls"
    if plan.relative:
        key += ":relative"
    if plan.fill:
        key += ":literal:widen=" + String(Int(plan.widen))
    if plan.text_fill:
        key += ":utf8_fill:bytes=" + String(plan.output_bytes)
    return key^
