"""Int32 list and array ordering, shifts, differences, slices and compaction."""
from dataframe import Column, DataFrame, DataType, LazyFrame, ListColumn, Series
from dataframe.expr import (
    ARR_FROM_LIST,
    ARR_TO_LIST,
    COL,
    ELEMENT,
    GT,
    LIST_EVAL,
    LIST_EVAL_FILTER,
    LIT_INT,
    decode_nodes,
    LIST_DROP_NULLS,
    LIST_DIFF,
    LIST_GATHER_EVERY,
    LIST_REVERSE,
    LIST_SHIFT,
    LIST_TO_ARRAY,
    LIST_SLICE,
    LIST_SORT,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


comptime LIST_SORT_LIMIT = 64


@fieldwise_init
struct ListReversePlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var rows: Int
    var to_array: Bool
    var compact: Bool
    var predicate: Bool
    var evaluate: Bool
    var differenced: Bool
    var shifted: Bool
    var sliced: Bool
    var offset: Int
    var length: Int
    var step: Int  # slices advance by one
    var sort_flags: Int  # -1 for positional gathers, otherwise LIST_SORT flags


def plan_list_reverse(region: LazyFrame) raises -> Optional[ListReversePlan]:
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
    var array = False
    var to_array = False
    var compact = False
    var predicate = False
    var evaluate = False
    var differenced = False
    var shifted = False
    var sliced = False
    var offset = 0
    var length = -1
    var step = 0
    var sort_flags = -1
    if len(tree) == 2:
        ref root_op = tree[1]
        if (
            tree[0].op != COL
            or root_op.op
            not in [
                LIST_REVERSE,
                LIST_TO_ARRAY,
                LIST_EVAL,
                LIST_SLICE,
                LIST_GATHER_EVERY,
                LIST_DROP_NULLS,
                LIST_SHIFT,
                LIST_SORT,
                LIST_DIFF,
            ]
            or root_op.left != 0
            or root_op.right >= 0
        ):
            return None
        if root_op.op == LIST_TO_ARRAY:
            to_array = True
            length = Int(root_op.integer)
            if length <= 0 or length > 1048576:
                return None
        elif root_op.op == LIST_DROP_NULLS:
            compact = True
        elif root_op.op == LIST_EVAL:
            var body = decode_nodes(root_op.text)
            if (
                Int(root_op.integer) not in [0, LIST_EVAL_FILTER]
                or len(body) != 3
                or body[0].op != COL
                or body[0].text != ELEMENT
                or body[1].op != LIT_INT
                or body[1].integer < Int64(Int32.min)
                or body[1].integer > Int64(Int32.max)
                or body[2].op != GT
                or body[2].left != 0
                or body[2].right != 1
            ):
                return None
            compact = True
            predicate = True
            evaluate = root_op.integer == 0
            offset = Int(body[1].integer)
        elif root_op.op in [LIST_SHIFT, LIST_DIFF]:
            # Both operations use the same signed lag within each parent.
            shifted = root_op.op == LIST_SHIFT
            differenced = root_op.op == LIST_DIFF
            offset = Int(root_op.integer)
        elif root_op.op == LIST_SORT:
            sort_flags = Int(root_op.integer)
        elif root_op.op == LIST_SLICE:
            # head and tail are lowered to literal LIST_SLICE expressions.
            sliced = True
            step = 1
            offset = Int(root_op.integer)
            length = root_op.min_count
            if length < -1:
                return None
        elif root_op.op == LIST_GATHER_EVERY:
            # Keep invalid arguments on CPU for the public diagnostics.
            step = Int(root_op.integer)
            offset = root_op.min_count
            if step <= 0 or step > Int(UInt32.max) or offset < 0:
                return None
    elif len(tree) == 5:
        if (
            tree[0].op != COL
            or tree[1].op != ARR_TO_LIST
            or tree[1].left != 0
            or tree[2].op not in [LIST_REVERSE, LIST_SORT, LIST_SHIFT]
            or tree[2].left != 1
            or tree[2].right >= 0
            or tree[3].op != COL
            or tree[3].text != tree[0].text
            or tree[4].op != ARR_FROM_LIST
            or tree[4].left != 2
            or tree[4].right != 3
        ):
            return None
        array = True
        if tree[2].op == LIST_SORT:
            sort_flags = Int(tree[2].integer)
        elif tree[2].op == LIST_SHIFT:
            shifted = True
            offset = Int(tree[2].integer)
    else:
        return None
    var frame = row_scan_frame(region, 0)
    var name = tree[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    if array:
        if not dtype.is_array() or dtype.inner() != DataType.INT32:
            return None
    elif not dtype.is_list() or dtype.inner() != DataType.INT32:
        return None
    if source.is_chunked() or not source._data.isa[ListColumn]():
        return None
    ref lists = source._data[ListColumn]
    if lists._offsets.repeats():
        return None
    var child = lists.child()
    if (
        child.dtype() != DataType.INT32
        or child.is_chunked()
        or not child._data.isa[Column[Int32]]()
        or len(child) >= Int(UInt32.max)
        or len(source) >= Int(UInt32.max)
    ):
        return None
    ref physical = child._data[Column[Int32]]
    if physical._data.repeats() or physical._bits.repeats():
        return None
    if sort_flags >= 0:
        # Each child ranks itself against the other children of its parent.
        if array and dtype.width() > LIST_SORT_LIMIT:
            return None
        for row in range(len(lists)):
            if lists._end(row) - lists._start(row) > LIST_SORT_LIMIT:
                return None
    if to_array:
        if len(source) > 1048576 // length:
            return None
        for row in range(len(lists)):
            if lists._valid(row) and lists.element_count(row) != length:
                return None
        dtype = DataType.array(DataType.INT32, length)
    if array and shifted:
        # Null parents may carry hidden children or no physical children.
        # Only visible rows must retain the declared fixed width.
        for row in range(len(lists)):
            if lists._valid(row) and (
                lists._end(row) - lists._start(row) != dtype.width()
            ):
                return None
    if sliced and length >= 0:
        # CPU computes end = begin + length before clipping either endpoint.
        # Reject an overflowing intermediate even on the widest possible row.
        var largest_begin = offset + len(child) if offset < 0 else offset
        if largest_begin > Int.max - length:
            return None
    return ListReversePlan(
        name.copy(),
        expr._name.copy(),
        dtype,
        len(source),
        to_array,
        compact,
        predicate,
        evaluate,
        differenced,
        shifted,
        sliced,
        offset,
        length,
        step,
        sort_flags,
    )


def list_reverse_key(plan: ListReversePlan) -> String:
    if plan.to_array:
        return String("list_to_array_int32:v1:width=") + String(plan.length)
    if plan.predicate:
        var operation = String("eval") if plan.evaluate else String("filter")
        return (
            String("list_") + operation + "_int32_gt:v1:" + String(plan.offset)
        )
    if plan.compact:
        return String("list_drop_nulls_int32:v1")
    if plan.differenced:
        return String("list_diff_int32:v1:period=") + String(plan.offset)
    if plan.shifted:
        if plan.dtype.is_array():
            return (
                String("array_shift_int32:v1:width=")
                + String(plan.dtype.width())
                + ":period="
                + String(plan.offset)
            )
        return String("list_shift_int32:v1:period=") + String(plan.offset)
    if plan.sort_flags >= 0:
        return (
            String("list_sort_int32:v1:")
            + plan.dtype.name()
            + ":flags="
            + String(plan.sort_flags)
        )
    if plan.sliced:
        return (
            String("list_slice_int32:v1:offset=")
            + String(plan.offset)
            + ":length="
            + String(plan.length)
        )
    if plan.step:
        return (
            String("list_gather_every_int32:v1:step=")
            + String(plan.step)
            + ":offset="
            + String(plan.offset)
        )
    return String("list_reverse_int32:v2:") + plan.dtype.name()
