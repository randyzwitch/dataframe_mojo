"""Logical optimizer passes; runtime evaluation enters through QueryContext ports."""
from dataframe.planning.node_builders import (
    _aggregate_node,
    _filter_node,
    _frame_scan_node,
    _join_node,
    _row_index_node,
    _select_node,
    _sort_node,
    _with_columns_node,
)
from dataframe.expr import (
    AND,
    COL,
    Expr,
    LIT_BOOL,
    MAX,
    Node,
    OVER,
    is_expanding,
    col,
    node_children,
    lit,
    subtree,
)
from dataframe.frame import (
    DataFrame,
)
from dataframe.dtype import DataType
from dataframe.series import (
    Series,
)
from dataframe.trace import (
    trace_path,
)
from dataframe.aggregation.expressions import (
    _row_local,
)
from dataframe.io.csv import (
    CsvSchema,
)
from dataframe.join_type import (
    JOIN_ANTI,
    JOIN_CROSS,
    JOIN_INNER,
    JOIN_LEFT,
    JOIN_MARK,
    JOIN_RIGHT,
    JOIN_RIGHT_ANTI,
    JOIN_RIGHT_SEMI,
    JOIN_SEMI,
    shared_join_key_type,
)
from dataframe.optimizer.aggregate_functions import (
    plan_compute_elementwise_calls,
)
from dataframe.optimizer.join_where import (
    plan_lower_join_where,
    renamed_columns,
)
from dataframe.promotion import common_type
from dataframe.optimizer.enum_order import plan_order_enums
from dataframe.optimizer.expressions import (
    _cannot_raise,
    _emit_replaced,
    _emit_shared,
    has_window,
    computed_window_inputs,
    outer_reductions,
    outer_windows,
    row_steps_over_windows,
    shared_partition_keys,
    top_rows_filter,
    count_shared,
    _fold_casts,
    _fold_constants,
)
from dataframe.planning.context import (
    QueryContext,
    _context_supports,
)
from dataframe.planning.graph import (
    plan_class_refs,
    plan_columns_of,
    plan_cover,
    plan_forget_schema,
    plan_forget_schemas_above,
    plan_parents,
    plan_materialized,
    plan_projection_visits,
    plan_remember_schemas,
    plan_reorder,
    plan_share_copy_schemas,
    plan_subplan_classes,
)
from dataframe.planning.model import (
    PlanNode,
    HANDOFF_FORCED,
    MAP_FRAME,
    AGG,
    ASOF,
    CONCAT,
    DROP,
    EXPLODE,
    FILTER,
    GATHER,
    HCONCAT,
    INSERT_COLUMN,
    JOIN,
    PIVOT,
    RANGE_JOIN,
    ROW_INDEX,
    SCAN_CSV,
    SCAN_FRAME,
    SCAN_IPC,
    SCAN_NDJSON,
    SCAN_PARQUET,
    SELECT,
    SLICE,
    SORT,
    UNIQUE,
    UNNEST,
    UNPIVOT,
    WITH_COLUMNS,
)
from dataframe.planning.properties import (
    _boolean_parts,
    _covers,
    _covers_exclusive,
    _expr_signature,
    _field_list,
    _implied_filters,
    _is_scan,
    _is_time_window,
    _merge_copy_needs,
    _pinned,
    _plain_or_constant,
    _produced_at,
    _reads_input,
    _row_order_step,
    _through_projection,
    _time_window_reads,
)
from dataframe.planning.expression_inputs import (
    _references,
)
from std.collections import (
    Dict,
    Optional,
)
from std.memory import (
    ArcPointer,
)


def plan_optimized(self: QueryContext) raises -> QueryContext:
    # A provider accepting the complete positional update has already
    # checked the exact join, writes, restoration sort and hidden fields.
    # Projection pushdown would split this into independently placed nodes.
    if (
        self._handoff == HANDOFF_FORCED
        and len(self._nodes) == 9
        and self._nodes[8].kind == DROP
        and self._nodes[0].kind == SCAN_FRAME
        and self._nodes[1].kind == ROW_INDEX
        and self._nodes[2].kind == SCAN_FRAME
        and self._nodes[3].kind == ROW_INDEX
        and _context_supports(self)
    ):
        return self.copy()
    var plan = self.copy()
    plan_order_enums(plan)
    plan_fold_casts(plan)
    plan_unique_as_aggregate(plan)
    plan_lower_right_joins(plan)
    # Memoize derived schemas across shared-subplan filtering, predicate
    # and projection pushdown. These passes retain output shape; invalidate
    # memo entries for nodes that are rewritten or renumbered.
    plan._schema_memo = Optional(ArcPointer(Dict[Int, DataFrame]()))
    try:
        plan_align_join_keys(plan)
        plan_filter_shared_subplans(plan)
        plan_push_predicates(plan)
        plan_lower_join_where(plan)
        # A lowered join's keys of two number types take one type.
        plan_align_join_keys(plan)
        plan_drop_repeated_sorts(plan)
        plan_push_slices(plan)
        plan_fuse_top_k(plan)
        plan_eliminate_common_subexpressions(plan)
        plan_lower_whole_input_filters(plan)
        plan_lower_row_steps(plan)
        plan_lower_reductions(plan)
        plan_split_windows(plan)
        plan_compute_elementwise_calls(plan)
        plan_push_projections(plan)
    except e:
        plan._schema_memo = None
        raise e^
    plan._schema_memo = None
    return plan^


def plan_lower_right_joins(mut self: QueryContext) raises:
    """Run each coalesced right join as the right join that keeps both
    sides' keys, under a selection that drops the left keys and names the
    right columns as the coalesced join does. A matched row's keys are equal
    on both sides, and an unmatched build row has only the right's, so the
    right keys are the coalesced keys; the kept-keys join streams, emitting
    its unmatched build rows after the probe. The selection keeps the
    left/right column order. Repeated, missing or colliding output names
    stay on the join, whose validation reports them. Runs with and without
    the optimizer: an eager right join is a plan of one join."""
    var changed = False
    for i in range(len(self._nodes)):
        if (
            self._nodes[i].kind != JOIN
            or self._nodes[i].how != JOIN_RIGHT
            or not self._nodes[i].coalesce
            or len(self._nodes[i].names) == 0
            or len(self._nodes[i].names) != len(self._nodes[i].right_keys)
        ):
            continue
        var node = self._nodes[i].copy()
        var left_cols = plan_columns_of(self, node.left)
        var right_cols = plan_columns_of(self, node.right)
        var suffix = node.join_suffix()
        var valid = True
        for k in range(len(node.names)):
            if (
                node.names[k] not in left_cols
                or node.right_keys[k] not in right_cols
            ):
                valid = False
            for j in range(k):
                if node.names[j] == node.names[k]:
                    valid = False
        if not valid:
            continue
        # Names as the coalesced join gives them (`shown`), which must be
        # free of collisions, and as the kept-keys join holds them (`held`).
        # The kept-keys join's suffix is its own: the selection renames
        # every right column, so a suffix no column name takes keeps the
        # held names apart.
        var held_suffix = suffix
        var free = False
        while not free:
            free = True
            for c in right_cols:
                if c in left_cols and (
                    c + held_suffix in left_cols
                    or c + held_suffix in right_cols
                ):
                    free = False
                    held_suffix += "_"
                    break
        var named = Dict[String, Bool]()
        var exprs = List[Expr]()
        for c in left_cols:
            if c not in node.names:
                named[c] = True
                exprs.append(col(c))
        var others = named.copy()
        for c in right_cols:
            var held = c + held_suffix if c in left_cols else c
            var shown = c + suffix if c in others else c
            if shown in named:
                valid = False
                break
            named[shown] = True
            exprs.append(col(held).alias(shown) if held != shown else col(held))
        if not valid:
            continue
        node.coalesce = False
        node.set_join_suffix(held_suffix)
        self._nodes.append(node^)
        self._nodes[i] = _select_node(left=len(self._nodes) - 1, exprs=exprs)
        changed = True
    if changed:
        trace_path("lazy.lower_right_join")
        plan_reorder(self)


def plan_eliminate_common_subexpressions(mut self: QueryContext) raises:
    """Compute a repeated row-local subexpression once. An aggregation
    or projection that reads it multiple times uses a temporary column
    produced by a `with_columns` node below it. For example, several
    `when` buckets that compare the same date difference compute that
    difference once."""
    var count = len(self._nodes)
    var changed = False
    for i in range(count):
        var kind = self._nodes[i].kind
        if not (kind == AGG or kind == SELECT):
            continue
        if self._nodes[i].left < 0:
            continue
        ref exprs = self._nodes[i].exprs
        # How often each eligible subexpression appears, by its text; one
        # that no occurrence evaluates on every row is not computed once
        # for every row (`count_shared`).
        var seen = Dict[String, Int]()
        var every_row = Dict[String, Int]()
        for e in exprs:
            if len(e._nodes) > 0:
                count_shared(e, len(e._nodes) - 1, False, every_row, seen)
        var texts = List[String]()
        for text in seen.keys():
            texts.append(text)
        for text in texts:
            if every_row.get(text, 0) == 0:
                seen[text] = 1
        var any = False
        for entry in seen.items():
            any = any or entry.value > 1
        if not any:
            continue
        # Hidden column names none of the node's inputs is read as: an
        # input column of the same name that it does not read is
        # dropped by the node anyway, so no schema is needed.
        var taken = List[String]()
        var readable = True
        for e in exprs:
            var reads = _references(e)
            if not reads:
                readable = False
                break
            for name in reads.value():
                taken.append(name)
        if not readable:
            continue
        for name in self._nodes[i].names:
            taken.append(name)
        var shared = List[Expr]()
        var names = Dict[String, String]()
        var rewritten = List[Expr](capacity=len(exprs))
        for e in exprs:
            var out = List[Node]()
            _ = _emit_shared(
                e, len(e._nodes) - 1, seen, names, shared, taken, out
            )
            rewritten.append(Expr(out^, e._name))
        if len(shared) == 0:
            continue
        self._nodes[i].exprs = rewritten^
        self._nodes.append(
            _with_columns_node(left=self._nodes[i].left, exprs=shared)
        )
        self._nodes[i].left = len(self._nodes) - 1
        plan_forget_schema(self, i)
        changed = True
    if changed:
        plan_reorder(self)


def _reduces_input(expr: Expr) -> Bool:
    """Whether `expr` holds a reduction over all of its input's rows."""
    var found = outer_reductions(expr)
    return Bool(found) and len(found.value()[0]) > 0


def plan_lower_whole_input_filters(mut self: QueryContext) raises:
    """Evaluate a filter predicate that holds windows or reductions as a
    column of a projection below the filter, which then reads that
    column: `filter(p)` becomes `select(input columns)` over
    `filter(col(t))` over `with_columns(p as t)`. A window's value at a
    row depends on the other rows of its partition, and a reduction's on
    every row, all of the filter's input, so such a predicate cannot be
    evaluated a batch of rows at a time. As a projection's column, the
    windows run in the operator that evaluates windows over a whole
    input, split by partition into tasks of the query's schedule, the
    reductions in an aggregate (`plan_lower_reductions`), and the filter
    left reads one value per row. Plans collected without the optimizer
    run this pass too, so such a filter takes the same route either way."""
    var count = len(self._nodes)
    var changed = False
    for i in range(count):
        if (
            self._nodes[i].kind != FILTER
            or self._nodes[i].left < 0
            or len(self._nodes[i].exprs) != 1
            or _pinned(self._nodes[i])
            or not (
                has_window(self._nodes[i].exprs[0])
                or _reduces_input(self._nodes[i].exprs[0])
            )
            # Each partition's first k rows are found without a rank
            # column: the filter reads its whole input in one operator.
            or top_rows_filter(self._nodes[i].exprs[0])
        ):
            continue
        var left = self._nodes[i].left
        var names = plan_columns_of(self, left)
        var name = String("__window_filter")
        while name in names:
            name = "_" + name.copy()
        var predicate = self._nodes[i].exprs[0].alias(name)
        self._nodes.append(_with_columns_node(left=left, exprs=[predicate^]))
        self._nodes.append(
            _filter_node(left=len(self._nodes) - 1, exprs=[col(name)])
        )
        var kept = List[Expr](capacity=len(names))
        for c in names:
            kept.append(col(c))
        self._nodes[i] = _select_node(left=len(self._nodes) - 1, exprs=kept)
        plan_forget_schema(self, i)
        changed = True
    if changed:
        trace_path("lazy.lower_whole_input_filter")
        plan_reorder(self)


def plan_copy_subtree(mut self: QueryContext, root: Int) -> Int:
    """A copy of the nodes of the subtree at `root`, appended; the copy's
    root. Both copies compute the same rows; a plan shares the work of
    repeated subtrees when it runs (`plan_subplan_classes`)."""
    var node = self._nodes[root].copy()
    if node.left >= 0:
        node.left = plan_copy_subtree(self, node.left)
    if node.right >= 0:
        node.right = plan_copy_subtree(self, node.right)
    self._nodes.append(node^)
    return len(self._nodes) - 1


def _hidden_name(
    prefix: String, mut hidden: Int, taken: List[String]
) -> String:
    """A column name no column in `taken` has, numbered `hidden`."""
    var name = prefix + String(hidden)
    hidden += 1
    while name in taken:
        name = "_" + name.copy()
    return name^


def plan_lower_row_steps(mut self: QueryContext) raises:
    """Split a projection that applies row-wise steps to window functions
    or sequence steps (`x.cum_sum() * 2`): the windows become hidden
    columns of a projection below it, and what they compute from the
    input's rows (`(x * y).cum_sum()`) hidden columns of one below that.
    A window reads every row, so a projection holding one runs whole; the
    row-wise steps need only their own row, and apart from the windows
    they run morsel by morsel as any projection's do. An over() goes to a
    projection of its own, which runs by its partition keys
    (`plan_split_windows`)."""
    var count = len(self._nodes)
    var changed = False
    for i in range(count):
        var kind = self._nodes[i].kind
        if not (kind == SELECT or kind == WITH_COLUMNS):
            continue
        var left = self._nodes[i].left
        if left < 0:
            continue
        var exprs = self._nodes[i].exprs.copy()
        var places = List[List[Int]]()
        var splits = False
        for e in exprs:
            var found = row_steps_over_windows(e)
            if not found:
                splits = False
                break
            splits = splits or found.value()[1]
            places.append(found.value()[0].copy())
        if not splits:
            continue
        var taken = plan_columns_of(self, left)
        for e in exprs:
            taken.append(e._name)
        var outputs = List[String]()
        if kind == WITH_COLUMNS:
            outputs = plan_columns_of(self, i)
        var hidden = 0

        # The projections below, lowest first: the windows' inputs, the
        # windows, then the over()s.
        var computed = List[List[Expr]](length=3, fill=List[Expr]())
        var rewritten = List[Expr](capacity=len(exprs))
        for e in range(len(exprs)):
            var replaced = Dict[Int, Node]()
            for j in places[e]:
                var window = subtree(exprs[e], j)
                var inputs = Dict[Int, Node]()
                for k in computed_window_inputs(window):
                    var input = _hidden_name("__window_input_", hidden, taken)
                    computed[0].append(subtree(window, k).alias(input))
                    inputs[k] = col(input)._nodes[0].copy()
                if len(inputs) > 0:
                    var nodes = List[Node]()
                    _ = _emit_replaced(
                        window._nodes, inputs, len(window._nodes) - 1, nodes
                    )
                    window = Expr(nodes^, window._name)
                var name = _hidden_name("__window_step_", hidden, taken)
                replaced[j] = col(name)._nodes[0].copy()
                computed[2 if exprs[e]._nodes[j].op == OVER else 1].append(
                    window.alias(name)
                )
            var out = List[Node]()
            _ = _emit_replaced(
                exprs[e]._nodes, replaced, len(exprs[e]._nodes) - 1, out
            )
            rewritten.append(Expr(out^, exprs[e]._name))
        var below = left
        for s in range(len(computed)):
            if len(computed[s]) == 0:
                continue
            self._nodes.append(
                _with_columns_node(left=below, exprs=computed[s].copy())
            )
            below = len(self._nodes) - 1
        if kind == SELECT:
            self._nodes[i].exprs = rewritten^
            self._nodes[i].left = below
        else:
            var moved = self._nodes[i].copy()
            moved.exprs = rewritten^
            moved.left = below
            self._nodes.append(moved^)
            var kept = List[Expr](capacity=len(outputs))
            for c in outputs:
                kept.append(col(c))
            self._nodes[i] = _select_node(left=len(self._nodes) - 1, exprs=kept)
        plan_forget_schema(self, i)
        changed = True
    if changed:
        trace_path("lazy.lower_row_steps")
        plan_reorder(self)


def plan_lower_reductions(mut self: QueryContext) raises:
    """Compute the reductions inside expressions that have a value per row
    in an aggregate of the projection's input, joined to every input row,
    and read them there as columns: `with_columns(x / x.sum())` becomes a
    projection reading `col(t)` over the input crossed with
    `agg(x.sum() as t)` over the input. A reduction reads every row of
    the input before any row's value is known, so the projection cannot
    be evaluated a batch of rows at a time; the aggregate takes the input
    as a sink, with its own tasks, and the projection left reads one
    value per row. The input is written twice in the plan, and computed
    once (`plan_copy_subtree`). An expression that is one value for every
    row (`x.sum()` alone) stays: the projection broadcasts it as a
    constant column."""
    var count = len(self._nodes)
    var changed = False
    for i in range(count):
        var kind = self._nodes[i].kind
        if not (kind == SELECT or kind == WITH_COLUMNS):
            continue
        if self._nodes[i].left < 0:
            continue
        var exprs = self._nodes[i].exprs.copy()
        var places = List[List[Int]]()
        var rows = kind == WITH_COLUMNS
        var reductions = 0
        var lowerable = True
        for e in exprs:
            var found = outer_reductions(e)
            if not found:
                lowerable = False
                break
            ref parts = found.value()
            rows = rows or parts[1]
            if not parts[1]:
                # One value for every row: the projection broadcasts it as
                # a constant column, which a joined column would not be.
                places.append(List[Int]())
                continue
            reductions += len(parts[0])
            # Each reduction reads its input row by row.
            for j in parts[0]:
                for child in node_children(e._nodes[j]):
                    if child >= 0 and not _row_local([subtree(e, child)]):
                        lowerable = False
            places.append(parts[0].copy())
        # A projection of reductions alone is an aggregate already.
        if not lowerable or reductions == 0 or not rows:
            continue
        var left = self._nodes[i].left
        var taken = plan_columns_of(self, left)
        for e in exprs:
            taken.append(e._name)
        var outputs = List[String]()
        if kind == WITH_COLUMNS:
            outputs = plan_columns_of(self, i)
        var reduced = List[Expr]()
        var rewritten = List[Expr](capacity=len(exprs))
        for e in range(len(exprs)):
            var replaced = Dict[Int, Node]()
            for j in places[e]:
                var name = "__reduced_" + String(len(reduced))
                while name in taken:
                    name = "_" + name.copy()
                reduced.append(subtree(exprs[e], j).alias(name))
                replaced[j] = col(name)._nodes[0].copy()
            var out = List[Node]()
            _ = _emit_replaced(
                exprs[e]._nodes, replaced, len(exprs[e]._nodes) - 1, out
            )
            rewritten.append(Expr(out^, exprs[e]._name))
        var copy = plan_copy_subtree(self, left)
        # A projection of reductions alone: an aggregate with no keys.
        self._nodes.append(_select_node(left=copy, exprs=reduced))
        var aggregate = len(self._nodes) - 1
        self._nodes.append(
            _join_node(
                List[String](),
                List[String](),
                "cross",
                JOIN_CROSS,
                left=left,
                right=aggregate,
            )
        )
        var joined = len(self._nodes) - 1
        if kind == SELECT:
            self._nodes[i].exprs = rewritten^
            self._nodes[i].left = joined
        else:
            var moved = self._nodes[i].copy()
            moved.exprs = rewritten^
            moved.left = joined
            self._nodes.append(moved^)
            var kept = List[Expr](capacity=len(outputs))
            for c in outputs:
                kept.append(col(c))
            self._nodes[i] = _select_node(left=len(self._nodes) - 1, exprs=kept)
        plan_forget_schema(self, i)
        changed = True
    if changed:
        trace_path("lazy.lower_reductions")
        plan_reorder(self)


def plan_split_windows(mut self: QueryContext) raises:
    """Split a projection whose windows have no partition key common to
    all of them into one projection per set of windows that do share a
    key, stacked below it, each computing its windows as hidden columns
    that the projection then reads. Rows that differ on a set's shared
    keys are in different partitions of each of its windows, so each
    projection below can be evaluated apart by those keys, as tasks of
    the query's schedule; windows over one partition, or whose own
    windows share no key, form one more projection. The windows each
    still read every row of the projection's input, in the same order,
    so their values are the same."""
    var count = len(self._nodes)
    var changed = False
    for i in range(count):
        var kind = self._nodes[i].kind
        if not (kind == SELECT or kind == WITH_COLUMNS):
            continue
        if self._nodes[i].left < 0:
            continue
        var exprs = self._nodes[i].exprs.copy()
        if len(shared_partition_keys(exprs)) > 0:
            continue
        # The windows each expression reads outside any other window.
        var places = List[List[Int]]()
        var windows = 0
        for e in exprs:
            var found = outer_windows(e)
            if not found:
                windows = 0
                break
            windows += len(found.value())
            places.append(found.take())
        if windows < 2:
            continue
        # Sets of windows by shared keys (the keys all of a set's windows
        # partition by); -1 for the set of windows with none.
        var set_keys = List[List[String]]()
        var set_of = List[List[Int]]()
        var keyless = False
        for e in range(len(exprs)):
            var sets = List[Int]()
            for j in places[e]:
                var keys = shared_partition_keys([subtree(exprs[e], j)])
                var at = -1
                if len(keys) == 0:
                    keyless = True
                else:
                    for s in range(len(set_keys)):
                        var kept = List[String]()
                        for name in set_keys[s]:
                            if name in keys:
                                kept.append(name)
                        if len(kept) > 0:
                            set_keys[s] = kept^
                            at = s
                            break
                    if at < 0:
                        at = len(set_keys)
                        set_keys.append(keys^)
                sets.append(at)
            set_of.append(sets^)
        if len(set_keys) + (1 if keyless else 0) < 2:
            continue
        var left = self._nodes[i].left
        var taken = plan_columns_of(self, left)
        for e in exprs:
            taken.append(e._name)
        var outputs = List[String]()
        if kind == WITH_COLUMNS:
            outputs = plan_columns_of(self, i)
        # Each window as a hidden column of its set's projection.
        var computed = List[List[Expr]](
            length=len(set_keys) + 1, fill=List[Expr]()
        )
        var rewritten = List[Expr](capacity=len(exprs))
        var hidden = 0
        for e in range(len(exprs)):
            var replaced = Dict[Int, Node]()
            for k in range(len(places[e])):
                var name = "__window_" + String(hidden)
                hidden += 1
                while name in taken:
                    name = "_" + name.copy()
                var j = places[e][k]
                computed[set_of[e][k] + 1].append(
                    subtree(exprs[e], j).alias(name)
                )
                replaced[j] = col(name)._nodes[0].copy()
            var out = List[Node]()
            _ = _emit_replaced(
                exprs[e]._nodes, replaced, len(exprs[e]._nodes) - 1, out
            )
            rewritten.append(Expr(out^, exprs[e]._name))
        var below = left
        for s in range(len(computed)):
            if len(computed[s]) == 0:
                continue
            self._nodes.append(
                _with_columns_node(left=below, exprs=computed[s].copy())
            )
            below = len(self._nodes) - 1
        if kind == SELECT:
            self._nodes[i].exprs = rewritten^
            self._nodes[i].left = below
        else:
            var moved = self._nodes[i].copy()
            moved.exprs = rewritten^
            moved.left = below
            self._nodes.append(moved^)
            var kept = List[Expr](capacity=len(outputs))
            for c in outputs:
                kept.append(col(c))
            self._nodes[i] = _select_node(left=len(self._nodes) - 1, exprs=kept)
        plan_forget_schema(self, i)
        changed = True
    if changed:
        trace_path("lazy.split_windows")
        plan_reorder(self)


def plan_fold_casts(mut self: QueryContext) raises:
    """Evaluate a cast expression that reads no column once and
    replace it with a typed literal, rather than repeating the work for
    every batch or morsel. For example, a decimal written as a cast
    string literal is parsed only once."""
    for i in range(len(self._nodes)):
        var kind = self._nodes[i].kind
        if not (
            kind == FILTER
            or kind == SELECT
            or kind == WITH_COLUMNS
            or kind == AGG
        ):
            continue
        for k in range(len(self._nodes[i].exprs)):
            var folded = _fold_casts(self._nodes[i].exprs[k])
            if folded:
                self._nodes[i].exprs[k] = folded.take()


def _reads_files(self: QueryContext, index: Int) -> Bool:
    """Whether plan node `index` reads a file source anywhere below it."""
    var pending: List[Int] = [index]
    while len(pending) > 0:
        var at = pending.pop()
        if at < 0:
            continue
        ref node = self._nodes[at]
        if (
            node.kind == SCAN_CSV
            or node.kind == SCAN_PARQUET
            or node.kind == SCAN_IPC
            or node.kind == SCAN_NDJSON
            or node.has_dataset()
        ):
            return True
        pending.append(node.left)
        pending.append(node.right)
    return False


def _join_side_has_numeric_key(
    self: QueryContext, node: PlanNode
) raises -> Bool:
    """Whether one input of join `node` holds a numeric key, so that key
    alignment could apply. Only one input's schema is resolved: when no
    key there is numeric, no pair can promote, and the other input is never
    resolved by this pass. An input that reads no files is the one asked,
    so a file is opened only when its schema can change the plan; a fault
    in that file then surfaces where the query itself would reach it."""
    var right_side = _reads_files(self, node.left) and not _reads_files(
        self, node.right
    )
    var schema = self._execute(node.right if right_side else node.left, True)
    var keys = node.right_keys.copy() if right_side else node.names.copy()
    for k in range(len(keys)):
        if (
            keys[k] in schema.columns()
            and schema.column(keys[k]).dtype().is_numeric()
        ):
            return True
    return False


def _join_input_schemas(
    self: QueryContext, left: Int, right: Int
) raises -> Tuple[DataFrame, DataFrame]:
    """The empty schemas of a join's two inputs, an input that reads no
    files first (`_join_side_has_numeric_key`)."""
    if _reads_files(self, left) and not _reads_files(self, right):
        var right_schema = self._execute(right, True)
        return (self._execute(left, True), right_schema^)
    var left_schema = self._execute(left, True)
    return (left_schema^, self._execute(right, True))


def _key_output_casts(
    node: PlanNode,
    left_columns: List[String],
    lname: String,
    rname: String,
    ltype: DataType,
    rtype: DataType,
) -> List[Tuple[String, DataType]]:
    """The output columns of join `node` that hold a promoted key pair's
    values, each with the type its side declared. A key column holds
    values of one side only, so the cast back is exact; a full join's
    coalesced key mixes both sides and keeps the promoted type."""
    var out = List[Tuple[String, DataType]]()
    var how = node.how
    if how == JOIN_SEMI or how == JOIN_ANTI or how == JOIN_MARK:
        out.append((lname, ltype))
        return out^
    if how == JOIN_RIGHT_SEMI or how == JOIN_RIGHT_ANTI:
        out.append((rname, rtype))
        return out^
    if node.coalesce:
        if how == JOIN_INNER or how == JOIN_LEFT:
            out.append((lname, ltype))
        elif how == JOIN_RIGHT:
            out.append((rname, rtype))
        return out^
    out.append((lname, ltype))
    var suffix = node.join_suffix()
    out.append((rname + suffix if rname in left_columns else rname, rtype))
    return out^


def plan_align_join_keys(mut self: QueryContext) raises:
    """Give each join key pair of two types a single type, by a cast below
    the join on the side that differs. A decimal held at two storage widths
    takes one width (`shared_join_key_type`), and numeric keys of different
    types take the type that holds both (Int32 and UInt32 match as Int64),
    so keys compare by value. The plan's schema, the hash table, the probe,
    a coalesced key and unmatched rows then all see the same type, as they
    would for keys declared alike. For promoted numeric keys, a cast above
    the join gives each output key column its side's declared type again.
    Pairs of any other types are left for the join to accept or reject.

    Run whether or not the plan is optimized: no join path compares keys
    of two types. Joins are visited children first, so a join's inputs
    already carry the types the joins below them produce."""
    var count = len(self._nodes)
    var changed = False
    var owned = plan_remember_schemas(self)
    for i in range(count):
        if (
            self._nodes[i].kind != JOIN
            or self._nodes[i].left < 0
            or self._nodes[i].right < 0
            or len(self._nodes[i].names) == 0
            or len(self._nodes[i].names) != len(self._nodes[i].right_keys)
        ):
            continue
        var node = self._nodes[i].copy()
        if not _join_side_has_numeric_key(self, node):
            continue
        var schemas: Tuple[DataFrame, DataFrame]
        try:
            schemas = _join_input_schemas(self, node.left, node.right)
        except:
            # An input whose schema cannot be read here (a missing file)
            # is left for the query to reach, so its error surfaces in
            # the order it would without this pass.
            continue
        ref left = schemas[0]
        ref right = schemas[1]
        var left_casts = List[Expr]()
        var right_casts = List[Expr]()
        var left_cast = Dict[String, Bool]()
        var right_cast = Dict[String, Bool]()
        var restore = List[Expr]()
        var restored = Dict[String, Bool]()
        for k in range(len(node.names)):
            ref lname = node.names[k]
            ref rname = node.right_keys[k]
            # A missing key is reported by the join itself.
            if lname not in left.columns() or rname not in right.columns():
                continue
            var ltype = left.column(lname).dtype()
            var rtype = right.column(rname).dtype()
            var shared = shared_join_key_type(ltype, rtype, node.how)
            if not shared and ltype != rtype:
                var promoted = common_type(ltype, rtype)
                if (
                    promoted
                    and ltype.is_numeric()
                    and rtype.is_numeric()
                    and node.how != JOIN_CROSS
                ):
                    shared = promoted
                    for found in _key_output_casts(
                        node, left.columns(), lname, rname, ltype, rtype
                    ):
                        if (
                            found[1] != promoted.value()
                            and found[0] not in restored
                        ):
                            restored[found[0]] = True
                            restore.append(col(found[0]).cast(found[1]))
            if not shared:
                continue
            var target = shared.value()
            if ltype != target and lname not in left_cast:
                left_cast[lname] = True
                left_casts.append(col(lname).cast(target))
            if rtype != target and rname not in right_cast:
                right_cast[rname] = True
                right_casts.append(col(rname).cast(target))
        if len(left_casts) > 0:
            self._nodes.append(
                _with_columns_node(left=node.left, exprs=left_casts)
            )
            self._nodes[i].left = len(self._nodes) - 1
            changed = True
        if len(right_casts) > 0:
            self._nodes.append(
                _with_columns_node(left=node.right, exprs=right_casts)
            )
            self._nodes[i].right = len(self._nodes) - 1
            changed = True
        if len(restore) > 0:
            # The join moves to a new node and its old place, which every
            # parent reads, becomes the cast back above it.
            self._nodes.append(self._nodes[i].copy())
            self._nodes[i] = _with_columns_node(
                left=len(self._nodes) - 1, exprs=restore
            )
    if owned:
        self._schema_memo = None
    if changed:
        trace_path("lazy.align_join_keys")
        plan_reorder(self)


def plan_unique_as_aggregate(mut self: QueryContext) raises:
    """Every unique as a grouping on its subset (every column when none is
    named), so that its rows run through the parallel aggregate table
    instead of being deduplicated after they are collected. Two rows are
    duplicates exactly when they fall in one group, and the row kept for
    a group is the group's first or last row, so each other column is
    that row's value: its `first` or `last` in the group. keep='none'
    keeps the groups of one row, counted by a `len`. The table orders
    groups by their first row, which is the kept row's position for every
    keep but 'last'; an ordered keep='last' numbers the rows and sorts the
    groups by their last row's number instead. A float key comes out as the
    kept row's own value (-0.0 and 0.0, or two NaNs, are one group).
    A select restores the input's column order.

    Run even without optimization. A provider may accept a standalone
    unique directly when explicitly requested."""
    var count = len(self._nodes)
    var changed = False
    var owned = plan_remember_schemas(self)
    for i in range(count):
        if self._nodes[i].kind != UNIQUE or self._nodes[i].left < 0:
            continue
        var node = self._nodes[i].copy()
        var keep = node.text
        if (
            keep != "any"
            and keep != "first"
            and keep != "last"
            and keep != "none"
        ):
            raise Error("keep must be 'any', 'first', 'last', or 'none'")
        var schema = self._execute(node.left, True)
        # Raises for a missing or repeated subset column, or none at all.
        _ = schema._subset_keys(node.names)
        # Validate keep and the subset before offering the original node.
        # In forced mode, preserve the entire supported ordered-unique
        # expansion. Turning its middle UNIQUE into an AGG first would
        # leave the provider with only the final order restoration.
        # CPU, automatic and unsupported plans retain the group rewrite.
        if (
            self._handoff == HANDOFF_FORCED
            and self._nodes[0].kind == SCAN_FRAME
        ):
            var direct = count == 2 and i == 1 and node.left == 0
            var ordered = count == 3 and i == 2 and self._nodes[1].kind == SORT
            var restored = (
                count == 6
                and i == 3
                and self._nodes[1].kind == ROW_INDEX
                and self._nodes[2].kind == SORT
                and self._nodes[4].kind == SORT
                and self._nodes[5].kind == DROP
            )
            if (direct or ordered or restored) and _context_supports(self):
                continue
        var columns = schema.columns()
        var keys = node.names.copy() if len(node.names) > 0 else (
            columns.copy()
        )
        var hidden = "__unique"
        var clash = True
        while clash:
            clash = False
            for c in columns:
                if c.startswith(hidden):
                    clash = True
            if clash:
                hidden += "_"
        var last = keep == "last"
        var by_last_row = last and node.maintain_order
        var input = node.left
        var row = hidden + "_row"
        if by_last_row:
            self._nodes.append(_row_index_node(row, 0, left=input))
            input = len(self._nodes) - 1
        var aggregates = List[Expr]()
        var shown = List[Expr](capacity=len(columns))
        var reads_files = _reads_files(self, node.left)
        for c in columns:
            var value = col(c).last() if last else col(c).first()
            var dtype = schema.column(c).dtype()
            if dtype.is_categorical():
                # Expressions read a categorical as its labels: the kept
                # label goes back into the column's own dictionary. A file
                # source's dictionary is known only once its batches are
                # read, not when the plan is made, so its kept labels are
                # encoded into a dictionary of their own.
                value = value.cast(
                    DataType.CATEGORICAL if reads_files else dtype
                )
            if c not in keys:
                aggregates.append(value.alias(c))
                shown.append(col(c))
            elif dtype.is_float():
                var name = hidden + "_key_" + String(len(aggregates))
                aggregates.append(value.alias(name))
                shown.append(col(name).alias(c))
            else:
                shown.append(col(c))
        var counted = hidden + "_rows"
        if keep == "none" or len(aggregates) == 0:
            aggregates.append(col(keys[0]).len().alias(counted))
        if by_last_row:
            aggregates.append(col(row).last().alias(row))
        self._nodes.append(
            _aggregate_node(
                left=input,
                exprs=aggregates,
                keys=keys,
                maintain_order=node.maintain_order and not by_last_row,
            )
        )
        if keep == "none":
            self._nodes.append(
                _filter_node(
                    left=len(self._nodes) - 1,
                    exprs=[col(counted) == lit(Int64(1))],
                )
            )
        if by_last_row:
            self._nodes.append(
                _sort_node(
                    keys=[row],
                    descending=[False],
                    nulls_last=[False],
                    left=len(self._nodes) - 1,
                )
            )
        self._nodes[i] = _select_node(left=len(self._nodes) - 1, exprs=shown)
        changed = True
    if owned:
        self._schema_memo = None
    if changed:
        plan_reorder(self)


def plan_filter_shared_subplans(mut self: QueryContext) raises:
    """For a shared subplan read only through row-local filters, push the union
    of reader predicates into the shared computation. Keep each reader's own
    filter above it. The retained result then contains every row any reader
    needs while discarding rows none can observe."""
    # Copies need two aggregates or joins alike in their keys, expression count
    # and subtree size at least. This one pass over the nodes finds whether any
    # such pair exists; most plans have none, and for them the costlier search
    # for subplan classes is skipped.
    var subtree = List[Int](capacity=len(self._nodes))
    var shapes = Dict[String, Int]()
    var alike = False
    for i in range(len(self._nodes)):
        ref node = self._nodes[i]
        var size = 1
        if node.left >= 0:
            size += subtree[node.left]
        if node.right >= 0:
            size += subtree[node.right]
        subtree.append(size)
        if node.kind != AGG and node.kind != UNIQUE and node.kind != JOIN:
            continue
        var shape = (
            String(node.kind)
            + "|"
            + _field_list(node.names)
            + "|"
            + String(len(node.exprs))
            + "|"
            + String(size)
        )
        if shape in shapes:
            alike = True
            break
        shapes[shape] = i
    if not alike:
        return
    var computed = plan_subplan_classes(self)
    ref classes = computed[0]
    ref sizes = computed[1]
    var parents = plan_parents(self)
    var covered = List[Bool](length=len(self._nodes), fill=False)
    var count = len(self._nodes)
    while True:
        # The largest materialized subtree written twice or more, under
        # its readers' filters (two readers may share one).
        var best = -1
        for i in range(count):
            if covered[i] or self._nodes[i].kind == FILTER:
                continue
            if best >= 0 and sizes[i] <= sizes[best]:
                continue
            var refs = plan_class_refs(classes, covered, i)
            if refs >= 2 and plan_materialized(self, i, refs):
                best = i
        if best < 0:
            break
        var copies = List[Int]()
        for j in range(count):
            if not covered[j] and classes[j] == classes[best]:
                copies.append(j)
                plan_cover(self, j, covered)
        # Each copy's readers: the run of row-local filters above it.
        var readers = List[List[Int]]()
        var kept = List[Expr]()
        var alike = True
        for copy in copies:
            var run = List[Int]()
            var above = parents[copy]
            while (
                above >= 0
                and self._nodes[above].kind == FILTER
                and _row_local(self._nodes[above].exprs)
                and plan_cannot_raise(
                    self, self._nodes[above].exprs, self._nodes[above].left
                )
                and not _pinned(self._nodes[above])
            ):
                run.append(above)
                above = parents[above]
            if len(run) == 0:
                break
            var keeps = self._nodes[run[0]].exprs[0].copy()
            for k in range(1, len(run)):
                keeps = keeps & self._nodes[run[k]].exprs[0]
            if len(kept) > 0 and _expr_signature(keeps) != _expr_signature(
                kept[0]
            ):
                alike = False
            kept.append(keeps^)
            readers.append(run^)
        # A copy read whole needs every row; readers alike move into
        # their copies alike anyway.
        if len(readers) < len(copies) or alike:
            continue
        var any = kept[0].copy()
        for k in range(1, len(kept)):
            any = any | kept[k]
        for c in range(len(copies)):
            ref run = readers[c]
            for r in run:
                self._nodes[r].pin_filter()
            self._nodes.append(_filter_node(left=copies[c], exprs=[any.copy()]))
            self._nodes[run[0]].left = len(self._nodes) - 1
    if len(self._nodes) > count:
        plan_reorder(self)


def plan_push_predicates(mut self: QueryContext) raises:
    """Move filters as close to the data as they can go, in one
    top-down pass. A filter removes rows; the earlier rows are removed,
    the less work every operator above does on rows that would be
    thrown away. A filter can move below an operator only when doing so
    keeps the same result: the operator must produce, for the rows the
    filter keeps, the same rows it would have produced from all of
    them.

    Each filter is split into its AND-ed parts (conjuncts), since each
    part can move on its own. The parts collect into a set carried down
    the plan. At each operator, the parts that cannot change its result
    continue below it; the rest are combined into one filter just above
    it. The plan is renumbered once at the end."""
    var owned = plan_remember_schemas(self)
    try:
        var root = plan_pushdown(self, len(self._nodes) - 1, List[Expr]())
        plan_reorder(self, root)
    except e:
        if owned:
            self._schema_memo = None
        raise e^
    if owned:
        self._schema_memo = None


def plan_movable(self: QueryContext, index: Int) raises -> Bool:
    """Whether a filter's predicate may join the pushed set: row-local,
    unable to raise over its input's types and not pinned above a shared
    subplan. Any other filter stays where it is and the set stops above
    it."""
    ref node = self._nodes[index]
    return (
        node.kind == FILTER
        and not _pinned(node)
        and _row_local(node.exprs)
        and plan_cannot_raise(self, node.exprs, node.left)
    )


def plan_cannot_raise(
    self: QueryContext, exprs: List[Expr], input: Int
) raises -> Bool:
    """Whether evaluating `exprs` over the output of node `input` is total
    for that output's column types (`_cannot_raise` with an input). The
    untyped check answers first, so the schema is derived only for
    expressions it rejects."""
    if _cannot_raise(exprs):
        return True
    if input < 0:
        return False
    var schema: DataFrame
    try:
        schema = self._execute(input, True)
    except:
        return False
    return _cannot_raise(exprs, schema._columns)


def _literal(predicate: Expr) -> Int:
    """1 for a literal true, 0 for a literal false, else -1."""
    ref nodes = predicate._nodes
    if len(nodes) != 1 or nodes[0].op != LIT_BOOL:
        return -1
    return 1 if nodes[0].integer != 0 else 0


def plan_add_filter(mut filters: List[Expr], predicate: Expr) -> Bool:
    """Split `predicate` into its AND-ed parts and add them to
    `filters`, along with any single-input filter an OR of ANDs implies
    (`_implied_filters`). A literal-true part keeps every row, so it is
    dropped. Returns False when a part is literal false: then no row
    can pass."""
    var unsatisfiable = False
    for part in _boolean_parts(predicate, AND):
        var value = _literal(part)
        if value == 1:
            continue
        if value == 0:
            unsatisfiable = True
        filters.append(part.copy())
        for implied in _implied_filters(part):
            filters.append(implied.copy())
    return not unsatisfiable


def plan_add_conjunct(mut filters: List[Expr], predicate: Expr) -> Bool:
    """Add one conjunct already split by `plan_add_filter` (rewritten
    through a projection, or carried to the other join input): a true
    one goes, a false one makes the set unsatisfiable."""
    var value = _literal(predicate)
    if value != 1:
        filters.append(predicate.copy())
    return value != 0


def plan_empty_result(mut self: QueryContext, index: Int) raises -> Bool:
    """Replace the subtree at `index` with an empty frame of the same
    columns, since a filter that rejects every row makes its work
    pointless. Only done when skipping the subtree cannot hide an error
    it would have raised (`plan_can_discard`)."""
    if not plan_can_discard(self, index):
        return False
    var empty = self._execute(index, True)
    self._frames.append(empty^)
    self._schemas.append(Optional[CsvSchema]())
    self._nodes[index] = _frame_scan_node(slot=len(self._frames) - 1)
    return True


def plan_final_filters(
    mut self: QueryContext, index: Int, filters: List[Expr]
) -> Int:
    """Combine the filters that cannot move below `index` into one
    filter placed just above it."""
    if len(filters) == 0:
        return index
    var predicate = filters[0].copy()
    for k in range(1, len(filters)):
        predicate = predicate & filters[k]
    self._nodes.append(_filter_node(left=index, exprs=[predicate^]))
    return len(self._nodes) - 1


def plan_finish_pushdown(
    mut self: QueryContext, index: Int, filters: List[Expr]
) raises -> Int:
    """For an operator no filter may pass: each input gets a fresh,
    empty pushdown of its own (filters inside it can still move down),
    and the carried filters stop above `index`."""
    var left = self._nodes[index].left
    var right = self._nodes[index].right
    if left >= 0:
        var new_left = plan_pushdown(self, left, List[Expr]())
        self._nodes[index].left = new_left
    if right >= 0:
        var new_right = plan_pushdown(self, right, List[Expr]())
        self._nodes[index].right = new_right
    return plan_final_filters(self, index, filters)


def plan_pushdown(
    mut self: QueryContext, index: Int, var filters: List[Expr]
) raises -> Int:
    """Push `filters`, which applied to the output of `index`, into the
    subtree at `index`; returns the subtree's new root. Every filter
    in `filters` is row-local and cannot raise. One
    reading columns through a selector stays above `index`: below, the
    selector could match other columns."""
    var fixed = List[Expr]()
    for k in range(len(filters) - 1, -1, -1):
        if not _references(filters[k]):
            fixed.append(filters.pop(k))
    if len(fixed) > 0:
        var root = plan_pushdown(self, index, filters^)
        return plan_final_filters(self, root, fixed)
    var kind = self._nodes[index].kind
    if kind == FILTER:
        return plan_pushdown_filter(self, index, filters^)
    if len(filters) == 0:
        # Nothing to place: each operator only rewrites its inputs.
        return plan_finish_pushdown(self, index, filters)
    if kind == SELECT or kind == WITH_COLUMNS:
        return plan_pushdown_projection(self, index, filters^)
    if kind == DROP or kind == SORT:
        # A drop removes no row and a filter above it reads none of
        # the dropped columns; a stable sort keeps the surviving rows'
        # relative order (LOGICAL_ORDER_BY pushes straight through).
        var new_left = plan_pushdown(self, self._nodes[index].left, filters^)
        self._nodes[index].left = new_left
        return index
    if kind == CONCAT:
        return plan_pushdown_set_operation(self, index, filters^)
    if kind == AGG or kind == PIVOT:
        return plan_pushdown_aggregate(self, index, filters^)
    if kind == JOIN:
        var how = self._nodes[index].how
        if how == JOIN_INNER or how == JOIN_LEFT:
            return plan_pushdown_join(self, index, filters^)
        if how == JOIN_SEMI or how == JOIN_ANTI:
            return plan_pushdown_semi_anti_join(self, index, filters^)
    return plan_finish_pushdown(self, index, filters)


def plan_pushdown_filter(
    mut self: QueryContext, index: Int, var filters: List[Expr]
) raises -> Int:
    """A filter that may move adds its parts to the carried set and is
    removed from the plan. A filter that cannot move (pinned,
    not row-local, or able to raise on rows the set would remove) stays
    a boundary: the set stops above it. A row-local one there takes the
    set into its own predicate, after its own, so a scan below sees
    them together."""
    var left = self._nodes[index].left
    if plan_movable(self, index):
        if not plan_add_filter(filters, self._nodes[index].exprs[0]):
            if plan_empty_result(self, left):
                return plan_final_filters(self, left, List[Expr]())
        return plan_pushdown(self, left, filters^)
    left = plan_pushdown(self, left, List[Expr]())
    self._nodes[index].left = left
    var pinned = _pinned(self._nodes[index])
    var local = _row_local(self._nodes[index].exprs)
    # A reader's pinned filters merge with each other, never with the
    # shared subplan's own (`plan_filter_shared_subplans`).
    if (
        pinned
        and local
        and plan_cannot_raise(self, self._nodes[index].exprs, left)
        and _pinned(self._nodes[left])
        and _row_local(self._nodes[left].exprs)
    ):
        var below = self._nodes[left].exprs[0].copy()
        var merged = below & self._nodes[index].exprs[0]
        self._nodes[index].exprs = [merged^]
        self._nodes[index].left = self._nodes[left].left
        plan_forget_schema(self, index)
    if len(filters) > 0 and not pinned and local:
        var merged = self._nodes[index].exprs[0].copy()
        for f in filters:
            merged = merged & f
        self._nodes[index].exprs = [merged^]
        return index
    return plan_final_filters(self, index, filters)


def plan_pushdown_projection(
    mut self: QueryContext, index: Int, var filters: List[Expr]
) raises -> Int:
    """A projection computes each output row from the same input row,
    so a filter reading only columns it passes through unchanged, or
    sets to a constant, can be rewritten in terms of the input and
    applied before it. A filter reading a computed column stays above,
    so the computation isn't repeated. Nothing moves below a projection
    containing a window or aggregate: those read other rows, so
    removing rows first changes their values (a rank computed over all
    years differs from one computed over one year). Nothing moves below
    a select of literals alone either, since it sets the row count."""
    var exprs = self._nodes[index].exprs.copy()
    var select = self._nodes[index].kind == SELECT
    if (
        not plan_cannot_raise(self, exprs, self._nodes[index].left)
        or not _row_local(exprs)
        or (select and not _reads_input(exprs))
    ):
        return plan_finish_pushdown(self, index, filters)
    var below = List[Expr]()
    var remain = List[Expr]()
    var unsatisfiable = False
    for f in filters:
        var reads = _references(f)
        var passes = True
        for name in reads.value():
            var at = _produced_at(exprs, name)
            if at < 0:
                if select:
                    passes = False
                continue
            if not _plain_or_constant(exprs[at]):
                passes = False
        if not passes:
            remain.append(f.copy())
            continue
        var rewritten = _fold_constants(_through_projection(f, exprs))
        if not plan_add_conjunct(below, rewritten):
            unsatisfiable = True
    if unsatisfiable and plan_empty_result(self, index):
        return plan_final_filters(self, index, remain)
    var new_left = plan_pushdown(self, self._nodes[index].left, below^)
    self._nodes[index].left = new_left
    return plan_final_filters(self, index, remain)


def plan_pushdown_set_operation(
    mut self: QueryContext, index: Int, var filters: List[Expr]
) raises -> Int:
    """A vertical concat's output rows are its inputs' rows, and both
    inputs have the same names and types, so filtering the result is
    the same as filtering each input: every filter goes into both."""
    var left = self._nodes[index].left
    var right = self._nodes[index].right
    var copies = filters.copy()
    var new_left = plan_pushdown(self, left, filters^)
    self._nodes[index].left = new_left
    var new_right = plan_pushdown(self, right, copies^)
    self._nodes[index].right = new_right
    return index


def plan_pushdown_aggregate(
    mut self: QueryContext, index: Int, var filters: List[Expr]
) raises -> Int:
    """A filter reading only group keys removes whole groups, so it
    moves below the aggregate and the
    kept groups' values and first-occurrence order stay as they were.
    A pivot's index columns are its keys when it keeps one value per
    cell (min, max, first, last, count, len). Filters on aggregates,
    and every filter over an aggregate without keys, stay above."""
    var keys = List[String]()
    var node = self._nodes[index].copy()
    if node.kind == AGG:
        if plan_cannot_raise(self, node.exprs, node.left):
            keys = node.names.copy()
    elif node.text in ["min", "max", "first", "last", "count", "len"]:
        keys = List[String](node.pivot_columns()[: node.pivot_index_count()])
    var below = List[Expr]()
    var remain = List[Expr]()
    for f in filters:
        var reads = _references(f)
        if len(keys) > 0 and _covers(keys, reads.value()):
            below.append(f.copy())
        else:
            remain.append(f.copy())
    var new_left = plan_pushdown(self, self._nodes[index].left, below^)
    self._nodes[index].left = new_left
    return plan_final_filters(self, index, remain)


def plan_join_sides(
    self: QueryContext, index: Int
) raises -> Tuple[List[String], List[String]]:
    """The names a filter above the join can read from each input.
    Coalesced right keys are not in the join output, so no filter above
    can mean them."""
    ref node = self._nodes[index]
    var left_cols = plan_columns_of(self, node.left)
    var right_cols = List[String]()
    for c in plan_columns_of(self, node.right):
        if not (node.coalesce and c in node.right_keys):
            right_cols.append(c)
    return (left_cols^, right_cols^)


def plan_pushdown_join(
    mut self: QueryContext, index: Int, var filters: List[Expr]
) raises -> Int:
    """A join row comes from one row of each input, so a filter reading
    only one input's columns can be applied to that input first. For a
    left join, filters on the right input's columns stay above: if the
    right input were filtered first, a left row whose match the filter
    rejects would come out with nulls instead of being removed. If
    such a filter rejects nulls, it removes every unmatched row anyway,
    so the left join becomes an inner join (`plan_left_join_to_inner`)
    and the filter can move. A filter on one input's join keys also
    holds for the other input's keys, since joined rows have equal
    keys. Filters reading both inputs stay above."""
    var sides = plan_join_sides(self, index)
    ref left_cols = sides[0]
    ref right_cols = sides[1]
    if self._nodes[index].how == JOIN_LEFT:
        for f in filters:
            if plan_left_join_to_inner(self, f, index, left_cols, right_cols):
                break
    var inner = self._nodes[index].how == JOIN_INNER
    var cross = self._nodes[index].how == JOIN_CROSS
    # A cross join's right output names, and the right input name of each.
    var cross_right = List[String]()
    var cross_names = Dict[String, String]()
    if cross:
        var suffix = self._nodes[index].join_suffix()
        for c in right_cols:
            var shown = c + suffix if c in left_cols else c
            cross_right.append(shown)
            cross_names[shown] = c
    var left_below = List[Expr]()
    var right_below = List[Expr]()
    var remain = List[Expr]()
    for f in filters:
        var reads = _references(f)
        if _covers(left_cols, reads.value()):
            var copy = plan_transfer_key_filter(self, f, index, False)
            if copy:
                _ = plan_add_conjunct(right_below, copy.value())
            left_below.append(f.copy())
        elif inner and _covers_exclusive(right_cols, left_cols, reads.value()):
            var copy = plan_transfer_key_filter(self, f, index, True)
            if copy:
                _ = plan_add_conjunct(left_below, copy.value())
            right_below.append(f.copy())
        elif cross and _covers(cross_right, reads.value()):
            # Every pair of a cross join comes from one right row, so a
            # filter of right columns alone (named as the join outputs
            # them, a suffix on names the left has) filters that input.
            right_below.append(renamed_columns(f, cross_names))
        else:
            remain.append(f.copy())
    var left = self._nodes[index].left
    var right = self._nodes[index].right
    var new_left = plan_pushdown(self, left, left_below^)
    self._nodes[index].left = new_left
    var new_right = plan_pushdown(self, right, right_below^)
    self._nodes[index].right = new_right
    return plan_final_filters(self, index, remain)


def plan_pushdown_semi_anti_join(
    mut self: QueryContext, index: Int, var filters: List[Expr]
) raises -> Int:
    """A semi or anti join's output is a subset of its left input's
    rows, so every filter on them moves into the
    left input; the right input starts a pushdown of its own, with any
    filter on the left join keys carried over to the right keys."""
    var sides = plan_join_sides(self, index)
    ref left_cols = sides[0]
    var left_below = List[Expr]()
    var right_below = List[Expr]()
    var remain = List[Expr]()
    for f in filters:
        var reads = _references(f)
        if not _covers(left_cols, reads.value()):
            remain.append(f.copy())
            continue
        var copy = plan_transfer_key_filter(self, f, index, False)
        if copy:
            _ = plan_add_conjunct(right_below, copy.value())
        left_below.append(f.copy())
    var left = self._nodes[index].left
    var right = self._nodes[index].right
    var new_left = plan_pushdown(self, left, left_below^)
    self._nodes[index].left = new_left
    var new_right = plan_pushdown(self, right, right_below^)
    self._nodes[index].right = new_right
    return plan_final_filters(self, index, remain)


def plan_left_join_to_inner(
    mut self: QueryContext,
    predicate: Expr,
    join: Int,
    left_cols: List[String],
    right_cols: List[String],
) raises -> Bool:
    """Convert a left join to an inner join when a filter above it
    reads only right-side columns and rejects a row whose right-side
    columns are all null. Those are exactly the extra
    unmatched rows supplied by the left join."""
    var reads = _references(predicate)
    if not reads:
        return False
    if not _covers_exclusive(right_cols, left_cols, reads.value()):
        return False
    var schema = self._execute(self._nodes[join].right, True)
    var nulls = List[Series]()
    var names = List[String]()
    for name in reads.value():
        if name in names:
            continue
        names.append(name)
        nulls.append(Series.full_null(name, schema.column(name).dtype(), 1))
    if DataFrame(nulls^)._filter(predicate).height() > 0:
        return False
    self._nodes[join].how = JOIN_INNER
    self._nodes[join].text = "inner"
    trace_path("lazy.left_join_to_inner")
    return True


def plan_transfer_key_filter(
    self: QueryContext, predicate: Expr, join: Int, right_side: Bool
) -> Optional[Expr]:
    """A filter moving into one input of an equi-join that reads only
    that input's join keys also holds for the other input's keys:
    a row there whose key fails it matches no row the filter keeps.
    So the predicate in the other input's key names filters that input
    too. For example, `year = 2000` above a join on `year` can also
    filter the other input's year column before the join."""
    ref node = self._nodes[join]
    if len(node.names) != len(node.right_keys) or len(node.names) == 0:
        return None
    var keys = node.right_keys.copy() if right_side else node.names.copy()
    var other = node.names.copy() if right_side else node.right_keys.copy()
    var copy = predicate.copy()
    for k in range(len(copy._nodes)):
        ref item = copy._nodes[k]
        if is_expanding(item.op):
            return None
        if item.op != COL:
            continue
        var at = -1
        for j in range(len(keys)):
            if keys[j] == item.text:
                at = j
                break
        if at < 0:
            return None
        copy._nodes[k].text = other[at]
    return copy^


def plan_can_discard(self: QueryContext, index: Int) raises -> Bool:
    """Whether skipping this subtree preserves evaluation errors.

    File scans can fail while decoding rows even if their schema is valid.
    Only in-memory scans and operators with proven total expressions qualify.
    """
    var pending: List[Int] = [index]
    while pending:
        var at = pending.pop()
        if at < 0:
            continue
        ref node = self._nodes[at]
        if node.kind == SCAN_FRAME:
            continue
        if node.kind not in [SELECT, WITH_COLUMNS, FILTER, SORT, CONCAT, AGG]:
            return False
        if not plan_cannot_raise(self, node.exprs, node.left):
            return False
        pending.append(node.left)
        pending.append(node.right)
    return True


def plan_push_slices(mut self: QueryContext) raises:
    """Move leading slices below row-local projections; a leading slice
    over CSV becomes n_rows; IPC also pushes nonnegative row offsets."""
    var changed = True
    while changed:
        changed = False
        for i in range(len(self._nodes)):
            ref node = self._nodes[i]
            if (
                node.kind != SLICE
                or node.slice_offset() < 0
                or node.slice_length() < -1
            ):
                continue
            if (
                node.slice_offset() != 0 or node.slice_length() < 0
            ) and not plan_slice_over_ipc(self, node.left):
                continue
            ref below = self._nodes[node.left]
            var preserves_rows = _row_local(below.exprs) and _cannot_raise(
                below.exprs
            )
            if below.kind == SELECT and len(below.exprs):
                # Literal-only selections and selectors matching no
                # columns produce one row, even over an empty input.
                # Until selectors are bound, their shape is unknown.
                var has_column = False
                var has_selector = False
                for expression in below.exprs:
                    for item in expression._nodes:
                        has_column |= item.op == COL
                        has_selector |= is_expanding(item.op)
                preserves_rows &= has_column and not has_selector
            if (
                below.kind == SELECT or below.kind == WITH_COLUMNS
            ) and preserves_rows:
                plan_swap_down(self, i, node.left)
                changed = True
                break
    var pushed = False
    for i in range(len(self._nodes)):
        ref node = self._nodes[i]
        if (
            node.kind != SLICE
            or node.slice_offset() < 0
            or node.slice_length() < -1
        ):
            continue
        ref scan = self._nodes[node.left]
        if scan.kind == SCAN_IPC:
            var replacement = scan.copy()
            var start = Int(scan.ipc_row_offset())
            var advance = (
                min(
                    node.slice_offset(), scan.scan_row_limit()
                ) if scan.scan_row_limit()
                >= 0 else node.slice_offset()
            )
            var remaining = (
                max(0, scan.scan_row_limit() - advance) if scan.scan_row_limit()
                >= 0 else -1
            )
            if node.slice_length() >= 0:
                remaining = (
                    min(remaining, node.slice_length()) if remaining
                    >= 0 else node.slice_length()
                )
            # An offset beyond Int.max is necessarily beyond every file.
            if start > Int.max - advance:
                replacement.set_ipc_slice("0", 0)
            else:
                replacement.set_ipc_slice(String(start + advance), remaining)
            self._nodes[i] = replacement^
            pushed = True
        elif (
            scan.kind in [SCAN_CSV, SCAN_NDJSON]
            and node.slice_offset() == 0
            and node.slice_length() >= 0
            and (
                scan.scan_row_limit() < 0
                or scan.scan_row_limit() > node.slice_length()
            )
        ):
            self._nodes[node.left].set_scan_row_limit(node.slice_length())
    if pushed:
        plan_reorder(self)


def plan_swap_down(mut self: QueryContext, upper: Int, child: Int):
    """Move the single-input node `upper` from above `child` to directly
    above `child`'s input, then renumber."""
    var parents = plan_parents(self)
    var parent = parents[upper]
    self._nodes[upper].left = self._nodes[child].left
    self._nodes[child].left = upper
    if parent >= 0:
        if self._nodes[parent].left == upper:
            self._nodes[parent].left = child
        else:
            self._nodes[parent].right = child
    plan_forget_schema(self, upper)
    plan_reorder(self)


def plan_slice_over_ipc(self: QueryContext, index: Int) -> Bool:
    var cursor = index
    while self._nodes[cursor].kind in [SELECT, WITH_COLUMNS, SLICE]:
        cursor = self._nodes[cursor].left
    return self._nodes[cursor].kind == SCAN_IPC


def plan_drop_repeated_sorts(mut self: QueryContext):
    """A sort directly above a sort on the same keys, directions and null
    placement has nothing left to do: its input is already in that order,
    and the rows with equal keys keep it whether or not the upper sort
    would. The upper sort takes the lower one's place (`merge_sorted`
    followed by a sort on its key is the common case). Not when the upper
    sort keeps only a prefix, nor when the lower one feeds another node
    too."""
    var readers = List[Int](length=len(self._nodes), fill=0)
    for node in self._nodes:
        if node.left >= 0:
            readers[node.left] += 1
        if node.right >= 0:
            readers[node.right] += 1
    for i in range(len(self._nodes)):
        ref node = self._nodes[i]
        if node.kind != SORT or node.sort_limit() >= 0:
            continue
        ref below = self._nodes[node.left]
        if (
            below.kind != SORT
            or readers[node.left] != 1
            or below.sort_keys() != node.sort_keys()
            or below.sort_options() != node.sort_options()
        ):
            continue
        self._nodes[i] = self._nodes[node.left].copy()


def plan_fuse_top_k(mut self: QueryContext):
    """A slice directly above a sort needs only the sort's first
    offset + length rows (SQL's ORDER BY ... LIMIT), so the sort records
    that limit and selects those rows instead of sorting them all
    (#332). The slice stays to apply its offset; a sort holds its limit
    in `length`, which it otherwise leaves at -1."""
    for i in range(len(self._nodes)):
        ref node = self._nodes[i]
        if (
            node.kind != SLICE
            or node.slice_offset() < 0
            or node.slice_length() < 0
        ):
            continue
        ref below = self._nodes[node.left]
        if below.kind != SORT:
            continue
        var limit = node.slice_offset() + node.slice_length()
        if below.sort_limit() < 0 or limit < below.sort_limit():
            self._nodes[node.left].set_sort_limit(limit)


def plan_push_projections(
    mut self: QueryContext, *, prune_outputs: Bool = True
) raises:
    """Scans read only columns that some operator above them uses.

    A join passes each input only its keys and the columns the plan
    above reads from that side, so unused payload columns are never
    read or gathered. A join input that is not a scan gets a plain
    column selection above it.
    """
    var needed = List[Optional[List[String]]](
        length=len(self._nodes), fill=Optional[List[String]]()
    )
    var all_needed = List[Bool](length=len(self._nodes), fill=False)
    all_needed[len(self._nodes) - 1] = True
    var owned = plan_remember_schemas(self)
    var parents = plan_parents(self)
    # (join index, right side?, columns) for join inputs to narrow.
    var narrow_joins = List[Int]()
    var narrow_sides = List[Bool]()
    var narrow_columns = List[List[String]]()
    # Unions whose inputs must each supply exactly the wanted columns.
    var unions = List[Int]()
    var union_columns = List[List[String]]()
    # The copies of a repeated subplan are each pruned to what all
    # their readers need (`_projection_visits`).
    var visits = plan_projection_visits(self)
    ref copy_of = visits[1]
    var merged_copies = Dict[Int, Bool]()
    for i in visits[0]:
        if copy_of[i] >= 0 and copy_of[i] not in merged_copies:
            merged_copies[copy_of[i]] = True
            plan_share_copy_schemas(self, copy_of, copy_of[i])
            _merge_copy_needs(copy_of, copy_of[i], needed, all_needed)
        if prune_outputs and not all_needed[i] and needed[i]:
            plan_prune_outputs(self, i, needed[i].value())
        ref node = self._nodes[i]
        if (
            (node.kind == JOIN or node.kind == RANGE_JOIN)
            and not all_needed[i]
            and needed[i]
        ):
            var sides = plan_join_input_columns(self, i, needed[i].value())
            if sides:
                for side in range(2):
                    var child = node.right if side == 1 else node.left
                    ref keep = sides.value()[side]
                    needed[child] = keep.copy()
                    narrow_joins.append(i)
                    narrow_sides.append(side == 1)
                    narrow_columns.append(keep.copy())
                continue
        if node.kind == CONCAT and not all_needed[i] and needed[i]:
            unions.append(i)
            union_columns.append(needed[i].value().copy())
        if _is_scan(node.kind):
            if not all_needed[i] and needed[i]:
                var columns = plan_columns_of(self, i)
                var keep = List[String]()
                for c in columns:
                    for want in needed[i].value():
                        if want == c:
                            keep.append(c)
                            break
                if (
                    len(keep) > 0 or node.kind == SCAN_IPC or node.has_dataset()
                ) and len(keep) < len(columns):
                    self._nodes[i].set_scan_projection(keep^)
                    # The nodes above it may have remembered its wider
                    # schema in an earlier pass; a union compares them.
                    plan_forget_schemas_above(self, i, parents)
            continue
        # What this node reads from its input(s).
        var reads = List[String]()
        var reads_all = all_needed[i] and (
            node.kind == FILTER
            or node.kind == SORT
            or node.kind == SLICE
            or node.kind == UNIQUE
            or node.kind == WITH_COLUMNS
            or node.kind == DROP
            or node.kind == JOIN
            or node.kind == RANGE_JOIN
            or node.kind == EXPLODE
            or node.kind == UNNEST
            or node.kind == CONCAT
            or _row_order_step(node.kind)
            or node.kind == HCONCAT
            or node.kind == GATHER
        )
        if (
            not prune_outputs
            and node.kind == CONCAT
            and not plan_mask_only_union(self, i)
        ):
            # Without inserting projections, every branch must keep its
            # original output shape. Expressions on an intermediate branch
            # can retain fields that another branch would otherwise drop.
            reads_all = True
        if node.kind == UNNEST:
            reads.append(node.text)
        if node.kind == UNIQUE and len(node.names) == 0:
            reads_all = True
        if node.kind == MAP_FRAME:
            # A user's function may read any column, whatever is read
            # above it.
            reads_all = True
        if node.kind == UNPIVOT:
            # Its output is the index columns and the `on` columns'
            # values, whatever is read above it; with no `on`, every
            # column is a value column.
            reads_all = len(node.names) == 0
            reads = node.unpivot_columns() + node.unpivot_index().copy()
        elif _is_time_window(node.kind):
            # Only what the windows read, whatever is wanted above:
            # their outputs are new columns.
            var window_reads = _time_window_reads(node)
            reads_all = not window_reads
            if window_reads:
                reads = window_reads.take()
        elif not reads_all:
            if needed[i]:
                for n in needed[i].value():
                    reads.append(n)
            for e in node.exprs:
                var r = _references(e)
                if not r:
                    reads_all = True
                else:
                    for n in r.value():
                        reads.append(n)
            for n in node.names:
                reads.append(n)
        for child in [node.left, node.right]:
            if child < 0:
                continue
            if (
                reads_all
                or node.kind == JOIN
                or node.kind == RANGE_JOIN
                or node.kind == ASOF
                or node.kind == INSERT_COLUMN
                or (node.kind == GATHER and child == node.right)
            ):
                all_needed[child] = True
            elif needed[child]:
                var merged = needed[child].value().copy()
                for n in reads:
                    merged.append(n)
                needed[child] = merged^
            else:
                needed[child] = reads.copy()
    if prune_outputs:
        # Narrowing a join's input changes the join's output, and a union
        # can only see whether its inputs agree once they have their final
        # columns; a join over a union reads the union's columns. So each
        # is done after everything below it: in node order, children
        # first.
        var order = List[Int]()
        for k in range(len(narrow_joins)):
            order.append(k)
        for k in range(len(unions)):
            order.append(len(narrow_joins) + k)
        for a in range(1, len(order)):
            var item = order[a]
            var at = _narrow_or_align_node(item, narrow_joins, unions)
            var b = a
            while (
                b > 0
                and _narrow_or_align_node(order[b - 1], narrow_joins, unions)
                > at
            ):
                order[b] = order[b - 1]
                b -= 1
            order[b] = item
        var parents = plan_parents(self)
        var added = False
        for item in order:
            if item < len(narrow_joins):
                added |= _narrow_join_input(
                    self,
                    narrow_joins[item],
                    narrow_sides[item],
                    narrow_columns[item],
                    parents,
                )
            else:
                var k = item - len(narrow_joins)
                added |= _align_union(
                    self, unions[k], union_columns[k], parents
                )
        if added:
            plan_reorder(self)
    if owned:
        self._schema_memo = None


def plan_align_union_inputs(
    mut self: QueryContext, unions: List[Int], columns: List[List[String]]
) raises -> Bool:
    """Give the inputs of each union whose inputs disagree the same
    columns, in its first input's order, as a vertical union needs. Pruning an input's projection
    can leave it wider than another: a select of only typed nulls
    (diagonal concat's padding for a column the input lacks) is not
    pruned, as it would lose its row count. A plain column selection
    above such an input keeps its rows and drops the rest, as the
    join inputs get one (`_narrow_join_inputs`). Inner unions are
    aligned before the unions over them, so each union's first input
    has a schema to read. True when a node was added; the caller
    renumbers the plan."""
    var added = False
    var parents = plan_parents(self)
    for r in range(len(unions)):
        var k = len(unions) - 1 - r
        added |= _align_union(self, unions[k], columns[k], parents)
    return added


def _align_union(
    mut self: QueryContext,
    united: Int,
    columns: List[String],
    parents: List[Int],
) raises -> Bool:
    """Align one union's inputs (`plan_align_union_inputs`). True when a
    node was added."""
    # Inputs that already agree are left as they are.
    if plan_columns_of(self, self._nodes[united].left) == plan_columns_of(
        self, self._nodes[united].right
    ):
        return False
    # In its first input's order: the union's own schema would stack the
    # inputs as they are, which is what fails.
    var keep = List[String]()
    for c in plan_columns_of(self, self._nodes[united].left):
        if c in columns and c not in keep:
            keep.append(c)
    var added = False
    for side in range(2):
        var child = self._nodes[united].right if side == 1 else (
            self._nodes[united].left
        )
        if plan_columns_of(self, child) == keep:
            continue
        var exprs = List[Expr]()
        for name in keep:
            exprs.append(col(name))
        self._nodes.append(_select_node(left=child, exprs=exprs))
        if side == 1:
            self._nodes[united].right = len(self._nodes) - 1
        else:
            self._nodes[united].left = len(self._nodes) - 1
        plan_forget_schemas_above(self, united, parents)
        added = True
    return added


def plan_prune_outputs(
    mut self: QueryContext, index: Int, wanted: List[String]
):
    """Drop the expressions of a select or with_columns whose outputs
    nothing above reads, so the columns only they read are not
    scanned (a rename's select, a cast's with_columns). A select keeps
    its row count: it is pruned only when every expression is
    row-local and one it keeps reads a column."""
    ref node = self._nodes[index]
    if node.kind != SELECT and node.kind != WITH_COLUMNS:
        return
    for e in node.exprs:
        if not _references(e):
            return
    if node.kind == SELECT and not _row_local(node.exprs):
        return
    var kept = List[Expr]()
    for k in range(len(node.exprs)):
        var name = node.exprs[k]._name
        if (
            name in wanted and _produced_at(node.exprs, name) == k
        ) or not _cannot_raise(node.exprs[k]):
            kept.append(node.exprs[k].copy())
    if len(kept) == len(node.exprs):
        return
    if node.kind == SELECT and not _reads_input(kept):
        return
    node.exprs = kept^
    if self._schema_memo:
        try:
            _ = self._schema_memo.value()[].pop(index)
        except:
            pass


def plan_join_input_columns(
    self: QueryContext, index: Int, wanted: List[String]
) raises -> Optional[List[List[String]]]:
    """Columns each join input must supply for the wanted output names.

    Keys are always kept. A right column whose output name carries the
    suffix keeps its colliding left column too, so no output is renamed.
    Returns None when the unpruned join would reject its output names,
    so execution still raises that error.
    """
    ref node = self._nodes[index]
    var left_cols = plan_columns_of(self, node.left)
    var right_cols = plan_columns_of(self, node.right)
    var suffix = node.join_suffix()
    var membership = node.how == JOIN_SEMI or node.how == JOIN_ANTI
    # A coalesced right join outputs the right keys and drops the left
    # ones (`join_frames`), so only the left's other columns take names.
    var right_join = node.how == JOIN_RIGHT and node.coalesce
    # The right keys are outputs of a right join and of any join that
    # keeps both sides' keys, named as the right's other columns are.
    var right_keys_out = right_join or not node.coalesce
    var outputs = Dict[String, Bool]()
    for c in left_cols:
        if not (right_join and c in node.names):
            outputs[c] = True
    var left_names = outputs.copy()
    var want = Dict[String, Bool]()
    for w in wanted:
        want[w] = True
    var keep_left = Dict[String, Bool]()
    var keep_right = Dict[String, Bool]()
    for k in node.names:
        keep_left[k] = True
    for k in node.right_keys:
        keep_right[k] = True
    for c in left_cols:
        if c in want:
            keep_left[c] = True
    if not membership:
        for c in right_cols:
            if c in keep_right and not right_keys_out:
                continue
            var name = c + suffix if c in left_names else c
            if name in outputs:
                return None
            outputs[name] = True
            if name in want:
                keep_right[c] = True
                if c in left_names:
                    keep_left[c] = True
    var left_keep = List[String]()
    for c in left_cols:
        if c in keep_left:
            left_keep.append(c)
    var right_keep = List[String]()
    for c in right_cols:
        if c in keep_right:
            right_keep.append(c)
    var sides = List[List[String]]()
    sides.append(left_keep^)
    sides.append(right_keep^)
    return sides^


def plan_narrow_join_inputs(
    mut self: QueryContext,
    joins: List[Int],
    right_sides: List[Bool],
    columns: List[List[String]],
) raises -> Bool:
    """Select only the kept columns above join inputs that are not scans.

    Scans already read only those columns. Other inputs (a filter, a
    computed column) would otherwise hand the join every column they
    produce. The selection is only added when it drops a column. True
    when a node was added; the caller renumbers the plan.
    """
    var added = False
    var parents = plan_parents(self)
    for k in range(len(joins)):
        added |= _narrow_join_input(
            self, joins[k], right_sides[k], columns[k], parents
        )
    return added


def _narrow_join_input(
    mut self: QueryContext,
    join: Int,
    right_side: Bool,
    columns: List[String],
    parents: List[Int],
) raises -> Bool:
    """Narrow one join input (`plan_narrow_join_inputs`). True when a node
    was added."""
    var child = self._nodes[join].right if right_side else (
        self._nodes[join].left
    )
    if _is_scan(self._nodes[child].kind):
        return False
    var produced = plan_columns_of(self, child)
    if len(columns) >= len(produced):
        return False
    var exprs = List[Expr]()
    for name in columns:
        exprs.append(col(name))
    self._nodes.append(_select_node(left=child, exprs=exprs))
    # The join and the nodes above it may now produce fewer columns.
    plan_forget_schemas_above(self, join, parents)
    if right_side:
        self._nodes[join].right = len(self._nodes) - 1
    else:
        self._nodes[join].left = len(self._nodes) - 1
    return True


def _narrow_or_align_node(
    item: Int, joins: List[Int], unions: List[Int]
) -> Int:
    """The plan node of a join input to narrow (items before
    `len(joins)`) or of a union to align (the rest)."""
    if item < len(joins):
        return joins[item]
    return unions[item - len(joins)]


def plan_mask_only_union(self: QueryContext, index: Int) -> Bool:
    """Whether a union tree can narrow every branch without inserted steps."""
    ref node = self._nodes[index]
    if _is_scan(node.kind):
        # Only dataset masks are transferred back to the original plan.
        # A frame or ordinary scan sibling would retain its original width.
        return node.has_dataset()
    if node.kind != CONCAT:
        return False
    return plan_mask_only_union(self, node.left) and plan_mask_only_union(
        self, node.right
    )


def plan_prepare_dataset_projections(mut self: QueryContext) raises:
    """Resolve required dataset fields without rewriting relational steps.

    Schema reconciliation must not reject an unobserved field merely because
    general optimizer rewrites were disabled. Keep the original expressions
    and operators, and copy only the scan's required physical field mask.
    """
    var present = False
    for node in self._nodes:
        present = present or node.has_dataset()
    if not present:
        return
    var projected = self.copy()
    projected._schema_memo = None
    plan_push_projections(projected, prune_outputs=False)
    for i in range(len(self._nodes)):
        if not self._nodes[i].has_dataset():
            continue
        for candidate in projected._nodes:
            if (
                candidate.kind == self._nodes[i].kind
                and candidate.source_slot() == self._nodes[i].source_slot()
                and candidate.has_dataset()
                and candidate.dataset_projected
                and candidate.dataset_spec().signature()
                == self._nodes[i].dataset_spec().signature()
            ):
                self._nodes[i].set_scan_projection(candidate.names.copy())
                break
    self._schema_memo = None
