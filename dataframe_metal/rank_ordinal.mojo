"""Stable Metal tickets for direct sorted values, positions and ranks."""
from dataframe import (
    DataType,
    Column,
    DataFrame,
    Expr,
    LazyFrame,
    Series,
    col,
    lit,
)
from dataframe.row_expressions import int_range, len as row_len
from dataframe.planning.properties import _same_expr
from dataframe.storage.boolean import BoolColumn
from dataframe.kernels.binary import validity
from dataframe.kernels.partition import _same_value
from dataframe.expr import (
    COL,
    GT,
    EQ,
    INT_RANGE,
    OVER,
    LEN,
    COUNT,
    CUM_COUNT,
    split_names,
    RANK,
    EXPR_SORT,
    EXPR_UNIQUE,
    N_UNIQUE,
    EXPR_UNIQUE_COUNTS,
    MODE,
    EXPR_ARG_SORT,
    EXPR_SORT_BY,
    EXPR_TOP_K_BY,
    EXPR_BOTTOM_K_BY,
    EXPR_TOP_K,
    EXPR_BOTTOM_K,
    EXPR_MAX_BY,
    EXPR_MIN_BY,
    FIRST,
    LAST,
    DROP_NULLS,
    IS_DUPLICATED,
    IS_UNIQUE,
    IS_FIRST_DISTINCT,
    IS_LAST_DISTINCT,
    STRUCT_PACK,
    struct_pack_children,
)
from dataframe.planning.model import UNIQUE, SORT, ROW_INDEX
from dataframe.planning.node_builders import _drop_node, _unique_node
from .resident_plan import resident_region
from .region_plan import same_plan_shape
from dataframe.lazy import SCAN_FRAME, SELECT
from .general_sort_plan import GeneralSort, plan_general_sort
from .general_sort_reduce import _sorted_rows
from .row_selection_layout import row_scan_frame, gather_supported
from .row_selection import gather_row_tickets
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from std.time import perf_counter_ns


@fieldwise_init
struct OrdinalRankPlan(Copyable, Movable):
    var column: String
    var output: String
    var op: Int
    var method: String
    var sort: GeneralSort
    var skip_nulls: Bool
    var packed_keys: Bool
    # Only the leading fields define equality for ordered row deduplication.
    var subset_size: Int


def _ordered_selection(region: LazyFrame) raises -> Optional[OrdinalRankPlan]:
    ref expression = region._plan._nodes[1].exprs[0]
    ref nodes = expression._nodes
    if len(nodes) < 2 or nodes[0].op != COL:
        return None
    var pos = len(nodes) - 1
    var op = nodes[pos].op
    var skip = False
    if op in [FIRST, LAST]:
        pos -= 1
        skip = nodes[pos].op == DROP_NULLS
        if skip:
            pos -= 1
        if pos < 2 or nodes[pos].op != EXPR_SORT_BY:
            return None
    ref node = nodes[pos]
    if node.op not in [
        EXPR_SORT_BY,
        EXPR_TOP_K_BY,
        EXPR_BOTTOM_K_BY,
        EXPR_TOP_K,
        EXPR_BOTTOM_K,
        EXPR_MAX_BY,
        EXPR_MIN_BY,
    ]:
        return None
    var frame = row_scan_frame(region, 0)
    ref name = nodes[0].text
    if name not in frame.columns():
        return None
    var source = col(name)
    var expected: Expr
    var keys = List[String]()
    var descending = node.op in [EXPR_TOP_K_BY, EXPR_TOP_K, EXPR_MAX_BY]
    var nulls_last = True
    var limit = -1
    var k = Int(node.integer)
    if k < 0:
        return None
    if node.op in [EXPR_TOP_K, EXPR_BOTTOM_K]:
        keys.append(name.copy())
        limit = k
        expected = source.top_k(k) if descending else source.bottom_k(k)
    else:
        var packed = node.text == "keys"
        if packed:
            if node.right != pos - 1 or nodes[node.right].op != STRUCT_PACK:
                return None
            var children = struct_pack_children(nodes[node.right])
            for child_index in children:
                if (
                    child_index < 1
                    or child_index >= node.right
                    or nodes[child_index].op != COL
                ):
                    return None
                keys.append(nodes[child_index].text.copy())
        else:
            for i in range(1, pos):
                if nodes[i].op != COL:
                    return None
                keys.append(nodes[i].text.copy())
        if not keys:
            return None
        if node.op == EXPR_SORT_BY:
            descending = node.min_count != 0
            nulls_last = k != 0
            expected = source.sort_by(
                keys, descending, nulls_last
            ) if packed else source.sort_by(keys[0], descending, nulls_last)
            if op == FIRST:
                expected = expected.first(ignore_nulls=skip)
                if not skip:
                    limit = 1
            elif op == LAST:
                expected = expected.last(ignore_nulls=skip)
        elif node.op == EXPR_TOP_K_BY:
            limit = k
            expected = source.top_k_by(keys, k) if packed else source.top_k_by(
                keys[0], k
            )
        elif node.op == EXPR_BOTTOM_K_BY:
            limit = k
            expected = source.bottom_k_by(
                keys, k
            ) if packed else source.bottom_k_by(keys[0], k)
        else:
            # A packed struct has its own parent validity. Only use
            # scalar validity for the direct extrema case.
            limit = 1
            if packed:
                expected = source.max_by(keys) if descending else source.min_by(
                    keys
                )
            else:
                expected = source.max_by(
                    keys[0]
                ) if descending else source.min_by(keys[0])
    if not _same_expr(expression, expected.alias(expression._name)):
        return None
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var accepted = plan_general_sort(
        prefix.sort(
            keys,
            descending=descending,
            nulls_last=nulls_last,
            maintain_order=True,
        )
    )
    if not accepted:
        return None
    var plan = accepted.take()
    plan.limit = limit
    var method = (
        String("payload=")
        + String(frame._index(name))
        + "/"
        + frame.column(name).dtype().name()
    )
    if skip:
        method += ":skip"
    if node.text == "keys":
        method += ":packed_keys"
    return OrdinalRankPlan(
        name.copy(),
        expression._name.copy(),
        op,
        method^,
        plan^,
        skip,
        node.text == "keys",
        0,
    )


def _pick_ordered(
    frame: DataFrame, tickets: List[UInt32], plan: OrdinalRankPlan
) raises -> Series:
    var payload = frame.column(plan.column)
    var row = -1
    if tickets:
        if plan.op in [EXPR_MIN_BY, EXPR_MAX_BY]:
            if plan.packed_keys or (
                frame.column(plan.sort.fields[0].name).null_count()
                != frame.height()
            ):
                row = Int(tickets[0])
        elif plan.skip_nulls:
            var valid = validity(payload)
            for i in range(len(tickets)):
                var at = i if plan.op == FIRST else len(tickets) - 1 - i
                if valid[Int(tickets[at])]:
                    row = Int(tickets[at])
                    break
        else:
            row = Int(tickets[0])
    return payload.take_or_null([row]).rename(plan.output)


def _plan_unique_rows(region: LazyFrame) raises -> Optional[OrdinalRankPlan]:
    var nodes = len(region._plan._nodes)
    var ordered = nodes != 2
    var restore = nodes == 6
    var index = 3 if restore else nodes - 1
    ref root = region._plan._nodes[index]
    if root.kind != UNIQUE or root.left != index - 1:
        return None
    if root.text not in [String("any"), "first", "last", "none"]:
        return None
    var frame = row_scan_frame(region, 0)
    var keys = root.names.copy() if root.names else frame.columns()
    if not keys:
        return None
    var checked = List[String]()
    for key in keys:
        if key in checked or key not in frame.columns():
            return None
        checked.append(key.copy())
    var prefix = region.copy()
    for _ in range(nodes - 1):
        _ = prefix._plan._nodes.pop()
    var subset_size = len(keys)
    if (
        nodes == 2
        and subset_size == 1
        and frame.column(keys[0]).dtype() == DataType.STRING
    ):
        if (
            not root.maintain_order
            or root.text not in [String("any"), "first"]
            or len(root.names) != 1
            or frame.height() > 1_048_576
            or not gather_supported(frame, frame.columns())
        ):
            return None
        var budget = 16777216
        for part in frame.column(keys[0]).chunks():
            var strings = part.string()
            for row in range(len(part)):
                if strings._valid(row):
                    budget -= strings._byte_length(row)
                    if budget < 0:
                        return None
        # The ticket sorter sees dense Int32 identifiers, including zero for null.
        var schema = DataFrame(
            [Series(keys[0].copy(), Column[Int32](List[Int32]()))]
        )
        prefix = resident_region(schema)
    if ordered:
        ref ordering = region._plan._nodes[index - 1]
        if (
            ordering.kind != SORT
            or not ordering.names
            or root.text not in [String("first"), "last"]
        ):
            return None
        # Match both LazyFrame.unique expansions exactly, including the
        # private index, stable tie policy, sort limits and final drop.
        var expected = prefix.copy()
        if restore:
            ref index_node = region._plan._nodes[1]
            if index_node.kind != ROW_INDEX or len(index_node.names) != 1:
                return None
            var token = index_node.row_index_name().copy()
            if not token or token in frame.columns() or not root.names:
                return None
            expected = (
                prefix.with_row_index(token)
                .sort(ordering.names, maintain_order=True)
                ._push(_unique_node(subset=root.names, keep=root.text))
                .sort([token.copy()])
                ._push(_drop_node(columns=[token.copy()]))
            )
        else:
            expected = prefix.sort(ordering.names, maintain_order=True)._push(
                _unique_node(subset=root.names, keep=root.text)
            )
        if not same_plan_shape(region, expected):
            return None
        # A stable ticket sort clusters each subset, then orders its rows
        # nulls first. Input tickets break equal order_by ties.
        for name in ordering.names:
            if name not in frame.columns():
                return None
            if name not in keys:
                keys.append(name.copy())
    var offered = plan_general_sort(
        prefix.sort(keys, nulls_last=not ordered, maintain_order=True)
    )
    if not offered:
        return None
    return OrdinalRankPlan(
        keys[0].copy(),
        String(),
        EXPR_UNIQUE,
        root.text.copy(),
        offered.take(),
        False,
        False,
        subset_size,
    )


def _string_ids(source: Series) raises -> DataFrame:
    var ids = Dict[String, Int32]()
    var codes = List[Int32](capacity=len(source))
    for part in source.chunks():
        var strings = part.string()
        for i in range(len(strings)):
            if not strings.is_valid(i):
                codes.append(0)
                continue
            # Dict compares full UTF-8 keys on hash collisions.
            var label = String(strings._get(i))
            var code = ids.get(label, Int32(0))
            if code == 0:
                code = Int32(len(ids) + 1)
                ids[label^] = code
            codes.append(code)
    return DataFrame([Series(source.name(), Column[Int32](codes^))])


def _unique_result(
    frame: DataFrame,
    tickets: List[UInt32],
    plan: OrdinalRankPlan,
    payload: DataFrame,
) raises -> DataFrame:
    var keys = List[Series]()
    for field in plan.sort.fields:
        if plan.subset_size > 0 and len(keys) == plan.subset_size:
            break
        var key = frame.column(field.name)
        keys.append(key.rechunk() if key.is_chunked() else key^)
    var rows = len(tickets)
    var selected = List[UInt32]()
    if plan.op == N_UNIQUE:
        var total = Int64(1 if rows else 0)
        for i in range(1, rows):
            if not _same_key(keys, Int(tickets[i - 1]), Int(tickets[i])):
                total += 1
        return DataFrame([Series(plan.output.copy(), Column[Int64]([total]))])
    var counts = List[UInt32](length=0 if plan.op == MODE else rows, fill=0)
    var start = 0
    var best = 0
    while start < rows:
        var end = start + 1
        while end < rows and _same_key(
            keys, Int(tickets[start]), Int(tickets[end])
        ):
            end += 1
        var size = end - start
        if plan.op == MODE:
            # Tickets are already ascending with nulls last.
            if size > best:
                best = size
                selected.clear()
            if size == best:
                selected.append(tickets[start])
        elif plan.method != "none" or size == 1:
            var pick = end - 1 if plan.method == "last" else start
            counts[Int(tickets[pick])] = UInt32(size)
        start = end
    if plan.op == EXPR_UNIQUE_COUNTS:
        var frequencies = List[Int64]()
        for count in counts:
            if count:
                frequencies.append(Int64(count))
        return DataFrame(
            [Series(plan.output.copy(), Column[Int64](frequencies^))]
        )
    # Scan winners in input order, independently of the key order. This
    # also satisfies the unspecified output order of maintain_order=False.
    if plan.op != MODE:
        for i in range(rows):
            if counts[i]:
                selected.append(UInt32(i))
    if plan.method:
        return gather_row_tickets(payload, selected, True)
    var source = DataFrame([frame.column(plan.column).rename(plan.output)])
    return gather_row_tickets(source, selected, plan.op != MODE)


def _plan_partition(
    region: LazyFrame, expression: Expr
) raises -> Optional[OrdinalRankPlan]:
    ref nodes = expression._nodes
    if len(nodes) not in [3, 4] or nodes[0].op != COL:
        return None
    ref window = nodes[len(nodes) - 1]
    ref agg = nodes[len(nodes) - 2]
    var keys = split_names(window.text2)
    var ordering = split_names(window.text) if window.min_count else List[
        String
    ]()
    if not keys or not window.text2:
        return None
    var frame = row_scan_frame(region, 0)
    ref field = nodes[0].text
    if field not in frame.columns() or frame.column(field).dtype().is_nested():
        return None
    var payload = col(field)
    var method: String
    var expected: Expr
    var skip = len(nodes) == 4
    if agg.op == FIRST:
        expected = payload.first(ignore_nulls=skip)
        method = "first"
    elif agg.op == LAST:
        expected = payload.last(ignore_nulls=skip)
        method = "last"
    elif agg.op == LEN:
        expected = payload.len()
        method = "len"
    elif agg.op == COUNT:
        expected = payload.count()
        method = "count"
    elif agg.op == CUM_COUNT:
        expected = payload.cum_count(agg.min_count == 1)
        method = "reverse_count" if agg.min_count == 1 else "cum_count"
    else:
        return None
    var descending = (window.integer & 1) != 0
    var nulls_last = (window.integer & 2) != 0
    if not _same_expr(
        expression,
        expected.over(
            keys,
            order_by=ordering,
            descending=descending,
            nulls_last=nulls_last,
        ).alias(expression._name),
    ):
        return None
    var names = List[String]()
    for name in keys:
        if name in names or name not in frame.columns():
            return None
        names.append(name.copy())
    for name in ordering:
        if name in names or name not in frame.columns():
            return None
        names.append(name.copy())
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    # The partition order is immaterial because the scatter restores every
    # row. Applying the same flags to every key keeps each partition contiguous.
    var candidate = plan_general_sort(
        prefix.sort(
            names,
            descending=descending,
            nulls_last=nulls_last,
            maintain_order=True,
        )
    )
    if not candidate:
        return None
    return OrdinalRankPlan(
        field.copy(),
        expression._name.copy(),
        OVER,
        method^,
        candidate.take(),
        skip,
        False,
        0,
    )


def _scatter_partition(
    frame: DataFrame,
    tickets: List[UInt32],
    plan: OrdinalRankPlan,
    partitions: Int,
) raises -> Series:
    var keys = List[Series]()
    for i in range(partitions):
        var key = frame.column(plan.sort.fields[i].name)
        keys.append(key.rechunk() if key.is_chunked() else key^)
    var source = frame.column(plan.column)
    var edge = plan.method == "first" or plan.method == "last"
    var reverse = plan.method == "last" or plan.method == "reverse_count"
    var cumulative = (
        plan.method == "cum_count" or plan.method == "reverse_count"
    )
    var valid = List[Bool]()
    if plan.skip_nulls or plan.method == "count" or cumulative:
        valid = validity(source)
    var rows = len(tickets)
    var selected = List[Int](length=rows if edge else 0, fill=-1)
    var counts = List[Int64](length=0 if edge else rows, fill=0)
    var start = 0
    while start < rows:
        var end = start + 1
        while end < rows and _same_key(
            keys, Int(tickets[start]), Int(tickets[end])
        ):
            end += 1
        var pick = -1
        var count = Int64(0)
        for i in range(end - start):
            var row = Int(tickets[end - i - 1 if reverse else start + i])
            if edge:
                if not plan.skip_nulls or valid[row]:
                    pick = row
                    break
            else:
                if plan.method == "len" or valid[row]:
                    count += 1
                if cumulative:
                    counts[row] = count
        if not cumulative:
            for i in range(start, end):
                var row = Int(tickets[i])
                if edge:
                    selected[row] = pick
                else:
                    counts[row] = count
        start = end
    if edge:
        return source.take_or_null(selected).rename(plan.output)
    return Series(plan.output.copy(), Column[Int64](counts^))


def _plan_cardinality(region: LazyFrame) raises -> Optional[OrdinalRankPlan]:
    # LazyFrame.n_unique selects its keys, keeps one row per distinct
    # tuple, then counts rows including nulls. No payload is needed.
    ref scan = region._plan._nodes[0]
    ref project = region._plan._nodes[1]
    ref distinct = region._plan._nodes[2]
    ref count = region._plan._nodes[3]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or project.kind != SELECT
        or project.left != 0
        or project.right >= 0
        or not project.exprs
        or distinct.kind != UNIQUE
        or distinct.left != 1
        or distinct.right >= 0
        or distinct.names
        or distinct.text != "any"
        or distinct.maintain_order
        or count.kind != SELECT
        or count.left != 2
        or count.right >= 0
        or len(count.exprs) != 1
    ):
        return None
    var keys = List[String]()
    for key in project.exprs:
        if key._name in keys or not _same_expr(key, col(key._name)):
            return None
        keys.append(key._name.copy())
    ref output = count.exprs[0]
    if not _same_expr(output, col(keys[0]).len().alias(output._name)):
        return None
    var prefix = region.copy()
    for _ in range(3):
        _ = prefix._plan._nodes.pop()
    var sort = plan_general_sort(
        prefix.sort(keys, nulls_last=True, maintain_order=True)
    )
    if not sort:
        return None
    return OrdinalRankPlan(
        keys[0].copy(),
        output._name.copy(),
        N_UNIQUE,
        String(),
        sort.take(),
        False,
        False,
        0,
    )


def _ordered_index(region: LazyFrame) raises -> Optional[OrdinalRankPlan]:
    """Recognize int_range(len()).over(order_by=...) and with_row_index."""
    ref exprs = region._plan._nodes[1].exprs
    ref expr = exprs[0]
    ref nodes = expr._nodes
    if (
        len(nodes) not in [4, 6]
        or nodes[2].op != INT_RANGE
        or nodes[3].op != OVER
    ):
        return None
    ref window = nodes[3]
    if not window.min_count:
        return None
    var frame = row_scan_frame(region, 0)
    var names = frame.columns()
    if len(exprs) > 1:
        if len(exprs) != len(names) + 1 or expr._name in names:
            return None
        for i in range(len(names)):
            if not _same_expr(exprs[i + 1], col(names[i])):
                return None
    var keys = split_names(window.text)
    for key in keys:
        if key not in names:
            return None
    var descending = (window.integer & 1) != 0
    var nulls_last = (window.integer & 2) != 0
    var expected = int_range(row_len()).over(
        order_by=keys, descending=descending, nulls_last=nulls_last
    )
    if len(nodes) == 6:
        var offset = nodes[4].integer
        if frame.height() and offset > Int64.max - Int64(frame.height() - 1):
            return None
        expected = expected + lit(offset)
    if not _same_expr(expr, expected.alias(expr._name)):
        return None
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var accepted = plan_general_sort(
        prefix.sort(
            keys,
            descending=descending,
            nulls_last=nulls_last,
            maintain_order=True,
        )
    )
    if not accepted:
        return None
    var mode = String("with_row_index") if len(exprs) > 1 else String("range")
    return OrdinalRankPlan(
        String(),
        expr._name.copy(),
        INT_RANGE,
        mode^,
        accepted.take(),
        False,
        False,
        0,
    )


def plan_rank_ordinal(region: LazyFrame) raises -> Optional[OrdinalRankPlan]:
    if len(region._plan._nodes) in [3, 6]:
        ref source = region._plan._nodes[0]
        if source.kind != SCAN_FRAME or source.source_failure:
            return None
        return _plan_unique_rows(region)
    if len(region._plan._nodes) == 4:
        return _plan_cardinality(region)
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if scan.kind != SCAN_FRAME or scan.source_failure or root.left != 0:
        return None
    if root.kind == UNIQUE:
        return _plan_unique_rows(region)
    if root.kind != SELECT or not root.exprs:
        return None
    ref tree = root.exprs[0]._nodes
    if len(tree) >= 3 and tree[2].op == INT_RANGE:
        return _ordered_index(region)
    if len(root.exprs) != 1:
        return None
    ref expression = root.exprs[0]
    if (
        len(expression._nodes) >= 3
        and expression._nodes[len(expression._nodes) - 1].op == OVER
    ):
        return _plan_partition(region, expression)
    if len(expression._nodes) == 5 and expression._nodes[2].op == OVER:
        # LazyFrame._key_occurs uses a windowed row count. Match all
        # properties, including comparison, ordering, mapping and literal.
        var op = expression._nodes[4].op
        if op not in [GT, EQ]:
            return None
        var keys = split_names(expression._nodes[2].text2)
        if not keys:
            return None
        var count = col(keys[0]).len().over(keys)
        var flag = count > lit(Int64(1)) if op == GT else count == lit(Int64(1))
        if not _same_expr(expression, flag.alias(expression._name)):
            return None
        var input = region.copy()
        _ = input._plan._nodes.pop()
        var sorted_keys = input.sort(keys, nulls_last=True, maintain_order=True)
        var accepted = plan_general_sort(sorted_keys)
        if not accepted:
            return None
        return OrdinalRankPlan(
            keys[0].copy(),
            expression._name.copy(),
            IS_DUPLICATED if op == GT else IS_UNIQUE,
            String(),
            accepted.take(),
            False,
            False,
            0,
        )
    if len(expression._nodes) != 2 or expression._nodes[1].op in [
        EXPR_TOP_K,
        EXPR_BOTTOM_K,
    ]:
        return _ordered_selection(region)
    ref source = expression._nodes[0]
    ref rank = expression._nodes[1]
    var distinct = rank.op in [
        EXPR_UNIQUE,
        EXPR_UNIQUE_COUNTS,
        MODE,
        IS_DUPLICATED,
        IS_UNIQUE,
        IS_FIRST_DISTINCT,
        IS_LAST_DISTINCT,
    ]
    var nulls_last = rank.op == RANK or rank.integer != 0 or distinct
    if (
        source.op != COL
        or rank.op
        not in [
            RANK,
            EXPR_UNIQUE,
            EXPR_UNIQUE_COUNTS,
            MODE,
            EXPR_SORT,
            EXPR_ARG_SORT,
            IS_DUPLICATED,
            IS_UNIQUE,
            IS_FIRST_DISTINCT,
            IS_LAST_DISTINCT,
        ]
        or (
            rank.op == RANK
            and rank.text not in ["ordinal", "min", "max", "average", "dense"]
        )
        or rank.left != 0
        or rank.right >= 0
        or rank.extra >= 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if source.text not in frame.columns() or frame.height() > Int(UInt32.max):
        return None
    var descending = rank.min_count != 0
    var prefix = region.copy()
    _ = prefix._plan._nodes.pop()
    var sorted = prefix.sort(
        source.text,
        descending=descending,
        nulls_last=nulls_last,
        maintain_order=True,
    )
    var offered = plan_general_sort(sorted)
    if not offered:
        return None
    return OrdinalRankPlan(
        source.text.copy(),
        expression._name.copy(),
        rank.op,
        rank.text.copy(),
        offered.take(),
        False,
        False,
        0,
    )


def execute_rank_ordinal(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal ranking requires an Apple compilation target")
    else:
        var accepted = plan_rank_ordinal(region)
        if not accepted:
            raise Error("Metal unsupported [rank]: ranking was not accepted")
        var plan = accepted.take()
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        var times = HandoffTimings()
        var payload = frame.copy()
        if (
            plan.op == EXPR_UNIQUE
            and plan.method
            and frame.column(plan.column).dtype() == DataType.STRING
        ):
            frame = _string_ids(payload.column(plan.column))
        var sorted_rows = List[UInt32]()
        var limit = min(rows, plan.sort.limit) if plan.sort.limit >= 0 else rows
        if limit:
            var ranks = List[Int]()
            if plan.op == LAST and not plan.skip_nulls:
                ranks.append(limit - 1)
            var scope = Scope(
                budget=region._plan.device_memory_limit(),
                service=shared_service(),
                observation=region._plan._device_observation,
            )
            var started = Int(perf_counter_ns())
            _ = scope.context()
            times.context_ns = Int(perf_counter_ns()) - started
            if plan.sort.compact:
                sorted_rows = _sorted_rows[DType.uint32](
                    scope,
                    frame,
                    plan.sort,
                    limit,
                    zero_copy,
                    times,
                    ranks=ranks,
                )
            else:
                sorted_rows = _sorted_rows[DType.uint64](
                    scope,
                    frame,
                    plan.sort,
                    limit,
                    zero_copy,
                    times,
                    ranks=ranks,
                )
            scope.mark_success()
        var finish = Int(perf_counter_ns())
        var result: DataFrame
        if plan.op == INT_RANGE:
            ref exprs = region._plan._nodes[1].exprs
            ref tree = exprs[0]._nodes
            var offset = tree[4].integer if len(tree) == 6 else Int64(0)
            var positions = List[Int64](length=rows, fill=0)
            for i in range(rows):
                positions[Int(sorted_rows[i])] = offset + Int64(i)
            var columns = List[Series]()
            columns.append(Series(plan.output, Column[Int64](positions^)))
            if len(exprs) > 1:
                for column in frame._columns:
                    columns.append(column.copy())
            result = DataFrame(columns^)
        elif plan.op == OVER:
            ref nodes = region._plan._nodes[1].exprs[0]._nodes
            var partitions = len(split_names(nodes[len(nodes) - 1].text2))
            result = DataFrame(
                [_scatter_partition(frame, sorted_rows, plan, partitions)]
            )
        elif plan.op in [N_UNIQUE, EXPR_UNIQUE, EXPR_UNIQUE_COUNTS, MODE]:
            result = _unique_result(frame, sorted_rows, plan, payload)
        elif plan.op in [FIRST, LAST, EXPR_MIN_BY, EXPR_MAX_BY]:
            result = DataFrame([_pick_ordered(frame, sorted_rows, plan)])
        elif plan.op in [
            EXPR_SORT,
            EXPR_SORT_BY,
            EXPR_TOP_K,
            EXPR_BOTTOM_K,
            EXPR_TOP_K_BY,
            EXPR_BOTTOM_K_BY,
        ]:
            var selected = DataFrame(
                [frame.column(plan.column).rename(plan.output)]
            )
            result = gather_row_tickets(selected, sorted_rows, False)
        elif plan.op == EXPR_ARG_SORT:
            var indices = List[Int64](capacity=rows)
            for ticket in sorted_rows:
                indices.append(Int64(ticket))
            result = DataFrame(
                [Series(plan.output.copy(), Column[Int64](indices^))]
            )
        elif plan.op in [
            IS_DUPLICATED,
            IS_UNIQUE,
            IS_FIRST_DISTINCT,
            IS_LAST_DISTINCT,
        ]:
            result = DataFrame([_scatter_distinct(frame, sorted_rows, plan)])
        else:
            result = DataFrame(
                [_scatter_ranks(frame.column(plan.column), sorted_rows, plan)]
            )
        times.finish_ns += Int(perf_counter_ns()) - finish
        return (result^, times^)


def _scatter_ranks(
    source: Series, tickets: List[UInt32], plan: OrdinalRankPlan
) raises -> Series:
    # NULLS LAST leaves exactly the non-null prefix to scatter. Use the same
    # tie comparison as CPU windows (including signed zeros and NaN payloads).
    var rows = len(source)
    var count = rows - source.null_count()
    var average = plan.method == "average"
    var ordinal = plan.method == "ordinal"
    var values = List[Int64](length=0 if average else rows, fill=0)
    var means = List[Float64](length=rows if average else 0, fill=0)
    var valid = List[Bool](length=rows, fill=False)
    var key = (
        source.rechunk() if not ordinal
        and source.is_chunked() else source.copy()
    )
    var start = 0
    var dense = 0
    while start < count:
        dense += 1
        var end = start + 1
        if not ordinal:
            while end < count and _same_value(
                key, Int(tickets[start]), Int(tickets[end])
            ):
                end += 1
        var rank = (
            dense if plan.method
            == "dense" else end if plan.method
            == "max" else start + 1
        )
        for i in range(start, end):
            var at = Int(tickets[i])
            valid[at] = True
            if average:
                means[at] = Float64(start + 1 + end) * 0.5
            else:
                values[at] = Int64(rank)
        start = end
    if average:
        return Series(plan.output.copy(), Column[Float64](means^, valid))
    return Series(plan.output.copy(), Column[Int64](values^, valid))


def _same_key(keys: List[Series], a: Int, b: Int) -> Bool:
    for key in keys:
        if not _same_value(key, a, b):
            return False
    return True


def _scatter_distinct(
    frame: DataFrame, tickets: List[UInt32], plan: OrdinalRankPlan
) raises -> Series:
    # CPU distinct windows treat nulls as one value, all NaNs as one value,
    # and signed zeros as equal. The ticket sort keeps each such group
    # adjacent; _same_value applies the same equality on the host.
    var rows = frame.height()
    var keys = List[Series]()
    for field in plan.sort.fields:
        var key = frame.column(field.name)
        keys.append(key.rechunk() if key.is_chunked() else key^)
    var packed = List[UInt8](length=(rows + 7) // 8, fill=0)
    var start = 0
    while start < rows:
        var end = start + 1
        while end < rows and _same_key(
            keys, Int(tickets[start]), Int(tickets[end])
        ):
            end += 1
        if plan.op == IS_DUPLICATED or plan.op == IS_UNIQUE:
            var flag = (end - start > 1) if plan.op == IS_DUPLICATED else (
                end - start == 1
            )
            for i in range(start, end):
                if flag:
                    var row = Int(tickets[i])
                    packed[row // 8] |= UInt8(1) << UInt8(row % 8)
        else:
            var i = start if plan.op == IS_FIRST_DISTINCT else end - 1
            var row = Int(tickets[i])
            packed[row // 8] |= UInt8(1) << UInt8(row % 8)
        start = end
    return Series(
        plan.output.copy(),
        BoolColumn(values=packed^, bits=List[UInt8](), length=rows),
    )
