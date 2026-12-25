"""Recognize row-preserving projections after a standalone numeric filter."""
from std.memory import bitcast
from std.random.philox import Random
from dataframe import (
    col,
    Column,
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.storage.buffer import _Buffer
from dataframe.storage.boolean import BoolColumn
from dataframe.expr import (
    COL,
    DROP_NANS,
    DROP_NULLS,
    EXPR_FILTER,
    EXPR_SLICE,
    subtree,
    LIT_BOOL,
    CAST,
    NOT,
    STR_STARTS_WITH,
    STR_ENDS_WITH,
    STR_CONTAINS,
)
from .filter_plan import FilterSum
from .membership_plan import integer_key, MAX_MEMBERS
from dataframe.lazy import (
    DROP,
    FILTER,
    SCAN_FRAME,
    SELECT,
    SLICE,
    TAIL,
    GATHER_EVERY,
)
from .predicate_program import (
    MAX_CLAUSES,
    MEMBERSHIP_CLAUSE,
    PredicateClause,
    PredicateProgram,
    _emit,
    _truth,
    bind_predicate_inputs,
)
from .row_selection_layout import (
    gather_layout,
    gather_supported,
    row_scan_frame,
)


@fieldwise_init
struct FilterPage(Copyable, Movable):
    # Relative to the selected end of the filtered rows. Never based on
    # physical input positions, since the predicate can discard any row.
    var backward: Bool
    var skip: Int
    var stop: Int
    var stride: Int


@fieldwise_init
struct RowFilterPlan(Copyable, Movable):
    var predicate: PredicateProgram
    var inputs: List[String]
    var sources: List[String]
    var outputs: List[String]
    var code_views: List[Series]
    var page: Optional[FilterPage]

    def predicate_frame(self, frame: DataFrame) raises -> DataFrame:
        # Only the filter sees the physical codes. Gather the original payload.
        var inputs = frame.copy()
        for codes in self.code_views:
            inputs = inputs.with_column(codes.copy())
        return inputs^


def _label_membership(
    expr: Expr,
    frame: DataFrame,
    mut clauses: List[PredicateClause],
    mut code: List[Int],
    mut views: List[Series],
) raises -> Bool:
    # Match complete string predicates or the cast emitted by cat().starts_with
    # and cat().ends_with. Evaluate only the bounded dictionary on the host.
    var at = len(expr._nodes) - 1
    if at < 1:
        return False
    var inverted = expr._nodes[at].op == NOT
    if inverted:
        if expr._nodes[at].left != at - 1:
            return False
        at -= 1
    if at not in [1, 2] or len(clauses) >= MAX_CLAUSES:
        return False
    ref root = expr._nodes[at]
    ref col = expr._nodes[0]
    if (
        col.op != COL
        or col.text not in frame.columns()
        or root.left != at - 1
        or root.op not in [STR_STARTS_WITH, STR_ENDS_WITH, STR_CONTAINS]
        or (root.op == STR_CONTAINS and root.integer != 0)
    ):
        return False
    var source = frame.column(col.text)
    var dtype = source.dtype()
    if at == 2:
        ref cast_node = expr._nodes[1]
        if (
            cast_node.op != CAST
            or cast_node.left != 0
            or len(cast_node.dtypes) != 1
            or not cast_node.dtypes[0]
            or cast_node.dtypes[0].value() != DataType.STRING
            or not dtype.is_categorical()
            or dtype.code_type() != DataType.UINT32
        ):
            return False
    elif dtype != DataType.STRING:
        return False
    var parts = List[Series]()
    var owner = Optional[DataType]()
    for part in source.chunks():
        if not len(part):
            continue
        var domain: DataType
        var data: _Buffer[Int32]
        var bits: _Buffer[UInt8]
        var offset: Int
        if at == 2:
            if not part._data.isa[Column[UInt32]]():
                return False
            ref codes = part._data[Column[UInt32]]
            domain = part.dtype()
            if codes._data.repeats() or codes._bits.repeats():
                return False
            data = _Buffer[Int32].borrowed(
                Int(codes._data.unsafe_ptr()),
                len(codes._data),
                codes._data._shared_owner(),
            )
            bits = codes._bits.copy()
            offset = codes._offset
        else:
            if not part._data.isa[StringColumn]():
                return False
            ref strings = part._data[StringColumn]
            if not strings._codes or strings._bits.repeats():
                return False
            ref saved = strings._codes.value()[]
            if (
                saved.rows
                or saved.codes.repeats()
                or strings._offset + len(part) > len(saved.codes)
            ):
                return False
            domain = saved.dtype
            data = _Buffer[Int32].borrowed(
                Int(saved.codes.unsafe_ptr()),
                len(saved.codes),
                saved.codes._shared_owner(),
            )
            bits = strings._bits.copy()
            offset = strings._offset
        if not domain.has_dictionary():
            return False
        if owner and Int(owner.value().dictionary().ptr()) != Int(
            domain.dictionary().ptr()
        ):
            return False
        owner = domain
        parts.append(
            Series(
                col.text.copy(),
                Column[Int32]._from_buffers(data, bits, offset, len(part)),
            )
        )
    # Placement probes an empty schema before materializing input rows.
    # A categorical keeps its domain on the dtype. A decoded string
    # may instead carry dictionary codes on the underlying string slice.
    if not owner and not len(source):
        if at == 2:
            owner = dtype
        elif source._data.isa[StringColumn]():
            ref text = source._data[StringColumn]
            if text._codes and not text._codes.value()[].rows:
                owner = text._codes.value()[].dtype
        parts.append(Series.full_null(col.text, DataType.INT32, 0))
    if not owner or not owner.value().has_dictionary():
        return False
    var labels = owner.value().dictionary()
    # Every admitted UInt32 code fits the signed Int32 membership kernel.
    if (
        labels[].grows
        or len(labels[]) > MAX_MEMBERS
        or len(labels[].bytes) > 1_048_576
    ):
        return False
    var members = List[UInt64]()
    for i in range(len(labels[])):
        var label = String(labels[].get(i))
        var keep = (
            label.startswith(root.text) if root.op
            == STR_STARTS_WITH else label.endswith(root.text) if root.op
            == STR_ENDS_WITH else root.text
            in label
        )
        if keep:
            members.append(integer_key(Int64(i)))
    code.append(len(clauses))
    clauses.append(
        PredicateClause(
            FilterSum(col.text.copy(), col.text.copy(), dtype),
            MEMBERSHIP_CLAUSE,
            inverted,
            comparison=root.op,
            members=members^,
        )
    )
    views.append(Series._from_chunks(parts))
    return True


def _physical_predicate_buffers(part: Series) -> Bool:
    """A pointer read from either repeating buffer would fill its whole extent."""
    if part._data.isa[BoolColumn]():
        ref bits = part._data[BoolColumn]
        return not bits._data.repeats() and not bits._bits.repeats()
    comptime types: Array[DType, 3] = [DType.int32, DType.int64, DType.float32]
    comptime for i in range(len(types)):
        comptime D = types[i]
        if part._data.isa[Column[Scalar[D]]]():
            ref c = part._data[Column[Scalar[D]]]
            return not c._data.repeats() and not c._bits.repeats()
    return False


def plan_row_filter(
    region: LazyFrame, *, allow_page: Bool = False
) raises -> Optional[RowFilterPlan]:
    ref plan = region._plan
    var n = len(plan._nodes)
    if (
        n < 2
        or plan._nodes[0].kind != SCAN_FRAME
        or plan._nodes[0].source_failure
    ):
        return None
    var terminal = n - 1
    ref root = plan._nodes[terminal]
    var project = root.kind == SELECT
    var dropping = allow_page and root.kind == DROP
    # Predicate consumers such as Top-K and paired reductions cannot
    # discard a row limit when borrowing only the predicate program.
    var paged = allow_page and root.kind in [SLICE, TAIL, GATHER_EVERY]
    # A single sequence projection may change height. Its predicate
    # uses the same input coordinates as any preceding row filters.
    var sequence = Optional[Expr]()
    var direct_page = False
    if project and allow_page and len(root.exprs) == 1:
        ref expr = root.exprs[0]
        ref tree = expr._nodes
        if len(tree) >= 2 and tree[0].op == COL:
            ref last = tree[len(tree) - 1]
            if last.left == 0:
                if (
                    last.op == EXPR_FILTER
                    and last.right == len(tree) - 2
                    and last.right > 0
                ):
                    sequence = subtree(expr, last.right)
                elif len(tree) == 2 and last.op == DROP_NULLS:
                    sequence = col(tree[0].text).is_not_null()
                elif len(tree) == 2 and last.op == DROP_NANS:
                    var field = col(tree[0].text)
                    sequence = field.is_not_nan() | field.is_null()
                elif len(tree) == 2 and last.op == EXPR_SLICE:
                    direct_page = True
    var end = (
        terminal if (project and (not sequence or direct_page))
        or paged
        or dropping else n
    )
    if (end < 2 and not direct_page) or (
        (project or paged or dropping) and root.left != terminal - 1
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    var page = Optional[FilterPage]()
    if paged:
        var rows = frame.height()
        if root.kind == GATHER_EVERY:
            if root.gather_offset() < 0 or root.gather_stride() <= 0:
                return None
            page = FilterPage(
                False, root.gather_offset(), rows, root.gather_stride()
            )
        elif root.kind == TAIL:
            var count = root.tail_count()
            if count < 0:
                page = FilterPage(False, -max(-rows, count), rows, 1)
            else:
                page = FilterPage(True, 0, min(rows, count), 1)
        else:
            var offset = root.slice_offset()
            var length = root.slice_length()
            if length < -1 or offset == Int.min:
                return None
            if offset >= 0:
                if length > 0 and offset > Int.max - length:
                    return None
                page = FilterPage(
                    False,
                    offset,
                    rows if length == -1 else min(rows, offset + length),
                    1,
                )
            else:
                # For slice(-k, m), ranks from the end are [k-m, k).
                # Clip each endpoint separately when there are fewer than k.
                page = FilterPage(
                    True,
                    0 if length == -1 else max(0, -offset - length),
                    min(rows, -offset),
                    1,
                )
    elif direct_page:
        ref slice_node = root.exprs[0]._nodes[1]
        var offset = Int(slice_node.integer)
        var length = slice_node.min_count
        var rows = frame.height()
        if length < -1 or (slice_node.text != "" and length < 0):
            return None
        elif offset >= 0:
            if length >= 0 and offset > Int.max - length:
                return None
            page = FilterPage(
                False,
                offset,
                rows if length == -1 else min(rows, offset + length),
                1,
            )
        elif length == 0:
            page = FilterPage(False, 0, 0, 1)
        else:
            var back = -Int128(offset)
            var stop = rows if back >= Int128(rows) else Int(back)
            if length == -1:
                page = FilterPage(True, 0, stop, 1)
            else:
                var skip_wide = max(Int128(0), back - Int128(length))
                var skip = rows if skip_wide >= Int128(rows) else Int(skip_wide)
                page = FilterPage(True, skip, stop, 1)
    var names = frame.columns()
    var clauses = List[PredicateClause]()
    var code = List[Int]()
    var views = List[Series]()
    var always_empty = False
    for i in range(1, end):
        ref node = plan._nodes[i]
        var projected = i == terminal and Bool(sequence)
        if (
            (not projected and node.kind != FILTER)
            or node.left != i - 1
            or len(node.exprs) != 1
        ):
            return None
        var expr = (
            sequence.value().copy() if projected else node.exprs[0].copy()
        )
        if projected:
            ref field = root.exprs[0]._nodes[0]
            if field.text not in names:
                return None
            if (
                root.exprs[0]._nodes[1].op == DROP_NANS
                and frame.column(field.text).dtype() != DataType.FLOAT32
            ):
                return None
        if not expr._nodes:
            return None
        var at = len(expr._nodes) - 1
        if expr._nodes[at].op == LIT_BOOL:
            always_empty |= expr._nodes[at].integer == 0
            continue
        for input in expr._nodes:
            if input.op == COL and input.text not in names:
                return None
        if _label_membership(expr, frame, clauses, code, views):
            if len(code) > 1:
                code.append(-1)
            continue
        var combine = len(code) != 0
        if not _emit(expr, at, frame, clauses, code, allow_temporal=True):
            return None
        if combine:
            code.append(-1)
    var truth = List[UInt32](length=8, fill=0)
    if not always_empty:
        if code:
            truth = _truth(code, len(clauses))
        else:
            truth[0] = 1
    var program = PredicateProgram(clauses^, truth^, List[Int]())
    var inputs = List[String]()
    if not bind_predicate_inputs(program, inputs):
        return None
    # Payload-only columns can retain compact storage through the gather.
    for name in inputs:
        var physical = frame.column(name)
        for view in views:
            if view.name() == name:
                physical = view.copy()
        for part in physical.chunks():
            if len(part) and not _physical_predicate_buffers(part):
                return None
    var sources = List[String]()
    var outputs = List[String]()
    if project:
        for expr in root.exprs:
            var direct_sequence = (
                direct_page
                and len(expr._nodes) == 2
                and expr._nodes[0].op == COL
                and expr._nodes[1].op == EXPR_SLICE
                and expr._nodes[1].left == 0
            )
            if (
                (len(expr._nodes) != 1 and not sequence and not direct_sequence)
                or expr._nodes[0].op != COL
                or expr._name in outputs
            ):
                return None
            sources.append(expr._nodes[0].text.copy())
            outputs.append(expr._name.copy())
    elif dropping:
        # Retain predicate inputs until selection, but never gather
        # columns the caller drops. Leave invalid schemas to the CPU.
        var seen = List[String]()
        for name in root.names:
            if name not in names or name in seen:
                return None
            seen.append(name.copy())
        for name in names:
            if name not in seen:
                sources.append(name.copy())
        if not sources:
            return None
        outputs = sources.copy()
    else:
        sources = names^
        outputs = sources.copy()
    if not gather_supported(frame, sources):
        return None
    return RowFilterPlan(program^, inputs^, sources^, outputs^, views^, page^)


def row_filter_key(plan: RowFilterPlan) -> String:
    var key = String("row_filter:v1:outputs=") + String(len(plan.outputs))
    if plan.page:
        ref page = plan.page.value()
        key += (
            String(":page:v1:")
            + String(page.backward)
            + "/"
            + String(page.skip)
            + "/"
            + String(page.stop)
            + "/"
            + String(page.stride)
        )
    if plan.code_views:
        key += ":dictionary_labels_v1"
    ref p = plan.predicate
    for i in range(len(p.clauses)):
        ref c = p.clauses[i]
        ref b = c.bounds
        key += (
            ":p="
            + String(p.slots[i])
            + "/"
            + b.filter_dtype.name()
            + "/"
            + String(c.kind)
            + "/"
            + String(Int(c.inverted))
            + "/"
            + String(c.comparison)
            + "/"
            + String(c.other_input)
            + "/"
            + String(b.low)
            + "/"
            + String(b.high)
            + "/"
            + String(bitcast[DType.uint32](b.low_float))
            + "/"
            + String(bitcast[DType.uint32](b.high_float))
            + "/"
            + String(b.inclusive)
        )
        for m in c.members:
            key += "," + String(m)
    for word in p.truth:
        key += ":" + String(word)
    return key^


def _sample_density(
    region: LazyFrame, frame: DataFrame, plan: RowFilterPlan
) raises -> String:
    var rows = frame.height()
    if not rows:
        return ":density=empty"
    if not plan.inputs:
        return (
            ":density=all" if plan.predicate.truth[0] != 0 else ":density=none"
        )
    var n = min(rows, 128)
    var positions = List[Int](capacity=n)
    var random = Random(seed=0x9E3779B97F4A7C15)
    for i in range(n):
        var row = i
        if rows > n:
            var draw = random.step()
            row = Int(
                ((UInt64(draw[0]) << 32) | UInt64(draw[1])) % UInt64(rows)
            )
        positions.append(row)
    var sample = frame.select(plan.inputs).take(positions)
    var selected = List[Bool](length=n, fill=True)
    for node in region._plan._nodes:
        if node.kind != FILTER:
            continue
        ref expr = node.exprs[0]
        if expr._nodes[len(expr._nodes) - 1].op == LIT_BOOL:
            if expr._nodes[len(expr._nodes) - 1].integer == 0:
                return ":density=none"
            continue
        # Evaluate on this thread's bounded sample, outside provider dispatch.
        var result = sample._select_exprs([expr.copy()])
        var mask = result._columns[0].bool()
        for i in range(n):
            selected[i] = selected[i] and mask._valid(i) and mask._get(i)
    var kept = 0
    for present in selected:
        kept += Int(present)
    if kept == n:
        return ":density=all"
    if kept == 0:
        return ":density=none"
    return ":density=" + String((kept * 8 + n - 1) // n)


def row_filter_layout_keys(region: LazyFrame) raises -> Tuple[String, String]:
    var accepted = plan_row_filter(region, allow_page=True)
    if not accepted:
        return (String(), String())
    var plan = accepted.take()
    var frame = row_scan_frame(region, 0)
    var predicate = gather_layout(frame, plan.inputs)
    var result = gather_layout(frame, plan.sources)
    if not predicate[0] or not result[0]:
        return (String(), String())
    var op = row_filter_key(plan) + _sample_density(region, frame, plan)
    return (
        op + ":input" + predicate[0] + ":output" + result[0],
        op + ":input" + predicate[1] + ":output" + result[1],
    )
