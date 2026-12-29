"""Time windows, `group_by_dynamic` and `rolling`, run as rounds of tasks of
the query's schedule rather than as one task that runs whole-frame kernels.

A time window aggregates the rows whose index time falls in a window: a
calendar-aligned span for `group_by_dynamic`, a span ending at each row's
time for `rolling`. Windows may overlap, so a row can belong to several of
them, and every window's rows are only known once the whole input has
been read and each group's rows are in time order. The work is in three
parts:

- the serial step first checks the request, numbers the `group_by` keys
  and puts each group's rows in time order (a group already in order is
  left as it is).
- a round lists the windows: each task takes whole groups, or for
  `rolling` ranges of one group's rows (each row's window is found by
  binary search over its group's times, independent of the others), and
  lists each window's label, first row and bounds: a window is a range of
  positions in its group's time-ordered rows, so listing it costs the same
  however many rows it holds.
- a round aggregates them: the windows are cut into contiguous ranges of
  about the same number of rows, and each task reduces its range's
  windows. A count of rows is read from the bounds. When windows hold
  more rows in all than the input has, a count of values or nulls, and a
  sum, mean, minimum, maximum, standard deviation or variance of a
  numeric column, are read from the bounds too: from running counts and
  integer sums in time order (one step) or a segment tree of float sums,
  extremes or running moments (O(log n) steps),
  each built in one pass over the input. A bitwise `and`, `or` or
  exclusive or of an integer or Boolean column is read from the bounds
  as well: an exclusive or undoes itself, so the fold of the rows before
  each position answers a window in one step, while `and` and `or`
  cannot drop a row that leaves a window and read a segment tree. The
  first or last value of any
  column is one row at an end of the window (when nulls are skipped,
  the nearest row with a value, from a pass that records for each
  position where the next and previous values are). A median or
  quantile slides one
  frame over each of a task's windows in turn (`frame_quantiles`),
  adding and removing the rows that enter and leave it, over the rows
  those windows span. Other aggregations, and all of
  these when windows overlap little, gather the range's rows and reduce
  them with the grouped reducers, a window a group. A task's output
  columns are one chunk of the result's, in window order.
"""
from std.collections import Dict, Optional
from std.math import isnan, sqrt
from std.sys import size_of

from dataframe.checked import OVERFLOW
from dataframe.aggregation.expressions import _bind_all
from dataframe.aggregation.keys import _expand_struct_keys
from dataframe.binding import AGGREGATE, ROWS, SCALAR, BoundExpr
from dataframe.dtype import DataType, BELOW_UINT128, NUMERIC_DTYPES
from dataframe.expr import (
    BITWISE_AND,
    BITWISE_OR,
    BITWISE_XOR,
    COL,
    COUNT,
    DROP_NULLS,
    Expr,
    FIRST,
    LAST,
    LEN,
    MAX,
    MEAN,
    MEDIAN,
    MIN,
    NULL_COUNT,
    QUANTILE,
    Node,
    ROW_LEN,
    STD,
    SUM,
    VAR,
    _node,
)
from dataframe.aggregation.scalar_states import VarState
from dataframe.kernels.binary import validity
from dataframe.execution import _row_local_nodes, evaluate
from dataframe.frame import DataFrame
from dataframe.kernels.hashing import encode_rows
from dataframe.parallel import (
    Rounds,
    partitions,
    round_width,
    run_rounds,
    worker_count,
)
from dataframe.planning.model import PlanNode, ROLLING
from dataframe.series import ChunkMergeRound, Series, rechunk_here
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.time.temporal import parse_interval, zone_of
from dataframe.time.timezone import TimeZone
from dataframe.time.windows import (
    check_time_index,
    closed_sides,
    negate_period,
    positive_period,
    search_time,
    shift_time,
    sort_time_groups,
    truncate_time,
)
from dataframe.window import partitions as window_partitions
from dataframe.window_quantile import frame_quantiles

# The round that ran last.
comptime _START = 0
comptime _WINDOWS = 1
comptime _AGGREGATE = 2
comptime _DONE = 3
comptime _MERGE = 4

# How an aggregation is computed: from each window's rows gathered and
# reduced, or from the window's bounds (a count of rows, values or nulls,
# a sum, mean, minimum, maximum, standard deviation or variance of a
# numeric column, the first or last value of any column, optionally
# skipping nulls, or the bits of an integer or Boolean column folded with
# `and`, `or` or exclusive or).
comptime _GATHER = 0
comptime _ROWS = 1
comptime _VALUES = 2
comptime _NULLS = 3
comptime _SUM = 4
comptime _MEAN = 5
comptime _MIN = 6
comptime _MAX = 7
comptime _STD = 8
comptime _VAR = 9
comptime _QUANTILE = 10
comptime _FIRST = 11
comptime _LAST = 12
comptime _FIRST_VALID = 13
comptime _LAST_VALID = 14
comptime _BIT_AND = 15
comptime _BIT_OR = 16
comptime _BIT_XOR = 17


def _takes_an_end(kind: Int) -> Bool:
    """Whether `kind` takes one row at an end of the window."""
    return kind >= _FIRST and kind <= _LAST_VALID


def _numeric_column(column: Series) -> Bool:
    """Whether `column` holds plain numbers (no decimal, temporal or
    Boolean meaning on top of its storage) of up to 64 bits, whose running
    sums fit 128."""
    if column.dtype().bit_width() == 128:
        return False
    comptime for k in range(BELOW_UINT128):
        comptime D = NUMERIC_DTYPES[k]
        if column.dtype() == DataType.of(D):
            return True
    return False


def _bit_column(column: Series) -> Bool:
    """Whether `column` holds Booleans or plain integers of up to 64 bits,
    the values a bitwise reduction folds."""
    if column.dtype() == DataType.BOOL:
        return True
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        comptime if D.is_integral() and size_of[Scalar[D]]() <= 8:
            if column.dtype() == DataType.of(D):
                return True
    return False


def _integer_decimal(column: Series) -> Bool:
    """Whether `column` is a decimal held as one of the integer types the
    bounds' segment trees read."""
    if not column.dtype().is_decimal():
        return False
    if column._data.isa[Column[Int128]]():
        return True
    comptime for k in range(BELOW_UINT128):
        comptime D = NUMERIC_DTYPES[k]
        comptime if D.is_integral():
            if column._data.isa[Column[Scalar[D]]]():
                return True
    return False


def _reads_a_value_per_row(op: Int) -> Bool:
    """Whether reduction `op` reads one value per row of its argument, so
    the argument can be computed once for every input row before the
    windows are read."""
    return (
        op == COUNT
        or op == NULL_COUNT
        or op == SUM
        or op == MEAN
        or op == MIN
        or op == MAX
        or op == STD
        or op == VAR
        or op == MEDIAN
        or op == QUANTILE
        or op == FIRST
        or op == LAST
        or op == BITWISE_AND
        or op == BITWISE_OR
        or op == BITWISE_XOR
    )


def _window_reduction(
    expression: BoundExpr, columns: List[Series]
) -> Tuple[Int, Int]:
    """How `expression` is computed over windows: the kind (`_GATHER`, or
    a reduction a window's bounds answer) and the input column it reads
    (-1 for none)."""
    ref nodes = expression.expr._nodes
    var dtype = expression.dtypes[len(nodes) - 1]
    if len(nodes) == 1 and nodes[0].op == ROW_LEN:
        return (_ROWS, -1) if dtype == DataType.INT64 else (_GATHER, -1)
    if (
        len(nodes) == 3
        and nodes[0].op == COL
        and nodes[1].op == DROP_NULLS
        and nodes[1].left == 0
        and nodes[2].left == 1
        and (nodes[2].op == FIRST or nodes[2].op == LAST)
        and expression.sources[0] >= 0
        and columns[expression.sources[0]].dtype() == dtype
    ):
        # The first or last value that is not null: one row of the
        # window, found from where the next and previous values are.
        return (
            _FIRST_VALID if nodes[2].op == FIRST else _LAST_VALID,
            expression.sources[0],
        )
    if len(nodes) != 2 or nodes[0].op != COL or nodes[1].left != 0:
        return (_GATHER, -1)
    var source = expression.sources[0]
    if source < 0:
        return (_GATHER, -1)
    var op = nodes[1].op
    if (op == FIRST or op == LAST) and columns[source].dtype() == dtype:
        # One row of the window, whatever the column holds.
        return (_FIRST if op == FIRST else _LAST, source)
    if op == LEN or op == COUNT or op == NULL_COUNT:
        if dtype != DataType.INT64:
            return (_GATHER, -1)
        if op == LEN:
            return (_ROWS, -1)
        return (_VALUES if op == COUNT else _NULLS, source)
    if (
        (op == BITWISE_AND or op == BITWISE_OR or op == BITWISE_XOR)
        and columns[source].dtype() == dtype
        and _bit_column(columns[source])
    ):
        # The folded bits keep the column's type.
        if op == BITWISE_AND:
            return (_BIT_AND, source)
        return (_BIT_OR if op == BITWISE_OR else _BIT_XOR, source)
    if (op == MIN or op == MAX) and _integer_decimal(columns[source]):
        # A decimal's extreme is the extreme of its stored integers.
        return (_MIN if op == MIN else _MAX, source)
    if not _numeric_column(columns[source]):
        return (_GATHER, -1)
    if op == SUM:
        return (_SUM, source)
    if op == MEAN and dtype == DataType.FLOAT64:
        return (_MEAN, source)
    if op == MIN:
        return (_MIN, source)
    if op == MAX:
        return (_MAX, source)
    if (op == STD or op == VAR) and dtype == DataType.FLOAT64:
        return (_STD if op == STD else _VAR, source)
    if (op == MEDIAN or op == QUANTILE) and dtype == DataType.FLOAT64:
        return (_QUANTILE, source)
    return (_GATHER, -1)


def _moment_tree(var leaves: List[VarState]) -> List[VarState]:
    """A segment tree of running moments (as `_tree`): node i merges
    nodes 2i and 2i + 1."""
    var size = 1
    while size < len(leaves):
        size *= 2
    var tree = List[VarState](length=2 * size, fill=VarState())
    for i in range(len(leaves)):
        tree[size + i] = leaves[i].copy()
    for i in range(size - 1, 0, -1):
        var node = tree[2 * i].copy()
        node.merge(tree[2 * i + 1])
        tree[i] = node^
    return tree^


def _moment_range(tree: List[VarState], first: Int, end: Int) -> VarState:
    """The moments of leaves [first, end) of `tree`."""
    var size = len(tree) // 2
    var lo = first + size
    var hi = end + size
    var left = VarState()
    var right = VarState()
    while lo < hi:
        if lo & 1:
            left.merge(tree[lo])
            lo += 1
        if hi & 1:
            hi -= 1
            var node = tree[hi].copy()
            node.merge(right)
            right = node^
        lo >>= 1
        hi >>= 1
    left.merge(right)
    return left^


@always_inline
def _combine[op: Int, T: DType](a: Scalar[T], b: Scalar[T]) -> Scalar[T]:
    comptime if op == _SUM:
        return a + b
    elif op == _MIN:
        return min(a, b)
    elif op == _MAX:
        return max(a, b)
    elif op == _BIT_AND:
        return a & b
    else:
        return a | b


def _tree[
    op: Int, T: DType
](var leaves: List[Scalar[T]], identity: Scalar[T]) -> List[Scalar[T]]:
    """A segment tree over `leaves`: node i combines nodes 2i and 2i + 1,
    and the leaves start at the first power of two not below their
    count, so any range combines O(log n) nodes."""
    var size = 1
    while size < len(leaves):
        size *= 2
    var tree = List[Scalar[T]](length=2 * size, fill=identity)
    for i in range(len(leaves)):
        tree[size + i] = leaves[i]
    for i in range(size - 1, 0, -1):
        tree[i] = _combine[op, T](tree[2 * i], tree[2 * i + 1])
    return tree^


@always_inline
def _tree_range[
    op: Int, T: DType
](tree: List[Scalar[T]], first: Int, end: Int, identity: Scalar[T]) -> Scalar[
    T
]:
    """Leaves [first, end) of `tree` combined, left to right."""
    var size = len(tree) // 2
    var lo = first + size
    var hi = end + size
    var left = identity
    var right = identity
    while lo < hi:
        if lo & 1:
            left = _combine[op, T](left, tree[lo])
            lo += 1
        if hi & 1:
            hi -= 1
            right = _combine[op, T](tree[hi], right)
        lo >>= 1
        hi >>= 1
    return _combine[op, T](left, right)


def _fixed_width(interval: String, dtype: DataType) raises -> Bool:
    """Whether shifting a time of `dtype` by `interval` always moves it by
    the same amount: no months (their lengths vary), no calendar days in a
    time zone (23 or 25 hours across a clock change), and for a Date no
    unit below a day (a Date holds whole days)."""
    var parts = parse_interval(interval)
    if parts[0] != 0:
        return False
    if parts[1] != 0 and dtype.is_datetime() and dtype.time_zone() != "":
        return False
    return not (parts[2] != 0 and dtype.is_date())


def time_window_bound(
    input: DataFrame, node: PlanNode
) raises -> List[BoundExpr]:
    """Check time window node `node` (`group_by_dynamic` or `rolling`)
    against its input's columns, raising what the request gets wrong, and
    bind its aggregations."""
    var rolling = node.kind == ROLLING
    positive_period(node.window_period())
    _ = parse_interval(node.window_offset())
    _ = closed_sides(node.window_closed())
    if node.window_label() not in ["left", "right", "datapoint"]:
        raise Error("label must be left, right or datapoint")
    if node.window_batch_size() <= 0:
        raise Error("batch_size must be positive")
    var index = input.column(node.window_columns()[0])
    if not (index.dtype().is_date() or index.dtype().is_datetime()):
        raise Error(
            "time windows require a Date or Datetime index: " + index.name()
        )
    ref names = node.window_columns()
    for k in range(1, len(names)):
        for j in range(k):
            if names[j] == names[k]:
                raise Error("duplicate time grouping key: " + names[k])
        _ = input.column(names[k])
    if not rolling:
        positive_period(node.window_every())
    var bound = _bind_all(node.exprs, input._columns)
    for expression in bound:
        # A value without rows (a literal, or arithmetic over literals) is
        # every window's value.
        if expression.shape() != AGGREGATE and expression.shape() != SCALAR:
            raise Error("Time grouping requires scalar aggregate expressions")
        if expression.expr._name in names:
            raise Error(
                "Aggregate output name collides with time grouping key: "
                + expression.expr._name
            )
    return bound^


@always_inline
def _skip_to(start: Int64, time: Int64, step: Int64, span: Int64) -> Int64:
    """The latest window start reached from `start` in whole steps of
    `step` whose window (of length `span`) cannot reach past `time`: every
    window skipped ends before `time`, so it holds no row at or after
    `time`, and none of the windows that can hold `time` is skipped."""
    var gap = time - start
    if gap <= step + span:
        return start
    return start + ((gap - span) // step) * step


struct TimeWindowSink(Movable, Rounds):
    """Time window node `node` over all rows of `input`, as rounds (see the
    module docstring); `take_result` once no round is left."""

    var input: DataFrame
    var node: PlanNode
    var stage: Int
    var height: Int
    var bound: List[BoundExpr]
    var index: Series
    var keys: List[Series]
    # Each group's rows in time order and, for a rolling window over
    # groups that were not, in row order (the order of its output).
    var groups: List[List[Int]]
    var inputs: List[List[Int]]
    # The window round's pieces (group, first and end position in the
    # group's output order) and by piece its windows: their labels, first
    # rows, and first and end positions in their group's time-ordered rows.
    var pieces: List[Tuple[Int, Int, Int]]
    var labels: List[List[Int64]]
    var firsts: List[List[Int]]
    var lows: List[List[Int]]
    var highs: List[List[Int]]
    # By expression how it is computed and the column it reads
    # (`_window_reduction`), and whether any expression gathers rows.
    # Reductions read from window bounds use the groups' time-ordered
    # rows laid end to end (`offsets` is where each group starts in that
    # order): by input column (empty when it has no nulls) the nulls
    # before each position, and by expression the running Int128 sums
    # of an integer column, a segment tree of a float column's sums or of
    # a column's extremes, the NaNs before each position of a float
    # column whose extremes are taken, and a column's folded bits: for an
    # exclusive or the fold of the rows before each position, for `and`
    # and `or` a segment tree.
    var counts: List[Tuple[Int, Int]]
    var gathers: Bool
    var offsets: List[Int]
    var nulls: List[List[Int]]
    var int_sums: List[List[Int128]]
    var float_trees: List[List[Float64]]
    var int_trees: List[List[Int128]]
    var moment_trees: List[List[VarState]]
    var nans: List[List[Int]]
    var bit_folds: List[List[UInt64]]
    # For first and last values: the rows laid end to end in that order,
    # and by expression that skips nulls, for each position the nearest
    # position at or after it (first) or before it (last) holding a
    # value.
    var order: List[Int]
    var valid_steps: List[List[Int]]
    # The windows before each piece, and the first window of each
    # aggregate task (then the window count); by task its output columns.
    var before: List[Int]
    var cuts: List[Int]
    var parts: List[List[Series]]
    var width: Int
    # The round that makes the input's chunked columns one chunk each.
    var merging: ChunkMergeRound
    var result: DataFrame

    def __init__(out self, var input: DataFrame, node: PlanNode) raises:
        self.height = input.height()
        self.input = input^
        self.node = node.copy()
        self.stage = _START
        self.bound = List[BoundExpr]()
        self.index = Series("", Column[Int64](List[Int64]()))
        self.keys = List[Series]()
        self.groups = List[List[Int]]()
        self.inputs = List[List[Int]]()
        self.pieces = List[Tuple[Int, Int, Int]]()
        self.labels = List[List[Int64]]()
        self.firsts = List[List[Int]]()
        self.lows = List[List[Int]]()
        self.highs = List[List[Int]]()
        self.counts = List[Tuple[Int, Int]]()
        self.gathers = False
        self.offsets = List[Int]()
        self.nulls = List[List[Int]]()
        self.int_sums = List[List[Int128]]()
        self.float_trees = List[List[Float64]]()
        self.int_trees = List[List[Int128]]()
        self.moment_trees = List[List[VarState]]()
        self.nans = List[List[Int]]()
        self.bit_folds = List[List[UInt64]]()
        self.order = List[Int]()
        self.valid_steps = List[List[Int]]()
        self.before = List[Int]()
        self.cuts = List[Int]()
        self.parts = List[List[Series]]()
        self.width = 0
        self.merging = ChunkMergeRound()
        self.result = DataFrame(List[Series]())

    def next_round(mut self) raises -> Int:
        if self.stage == _START:
            self.bound = time_window_bound(self.input, self.node)
            self._lift_row_arguments()
            # The aggregate tasks gather from whole arrays, none of them
            # rechunking a shared column: chunked columns are copied into
            # one chunk each by a round of their own first.
            for column in self.input._columns:
                _ = self.merging.add(column)
            self.stage = _MERGE
            self.width = self.merging.tasks()
            if self.width > 0:
                return self.width
        if self.stage == _MERGE:
            var columns = List[Series](capacity=self.input.width())
            for c in range(self.input.width()):
                columns.append(self.merging.take(c))
            self.merging = ChunkMergeRound()
            self.input = DataFrame(columns^, height=self.height)
            return self._order()
        if self.stage == _WINDOWS:
            return self._cut()
        if self.stage == _AGGREGATE:
            self._assemble()
        return 0

    def round_task(mut self, task: Int) raises:
        if self.stage == _MERGE:
            self.merging.run_task(task)
        elif self.stage == _WINDOWS:
            for p in range(task, len(self.pieces), self.width):
                if self.node.kind == ROLLING:
                    self._rolling(p)
                else:
                    self._dynamic(p)
        elif self.stage == _AGGREGATE:
            for t in range(task, len(self.cuts) - 1, self.width):
                self._aggregate(t)

    def _order(mut self) raises -> Int:
        """Each group's rows in time order, and the round that lists the
        windows."""
        ref names = self.node.window_columns()
        self.index = self.input.column(names[0])
        for k in range(1, len(names)):
            self.keys.append(self.input.column(names[k]))
        var ids = List[Int]()
        if len(self.keys):
            ids = encode_rows(_expand_struct_keys(self.keys), True).ids.copy()
        self.groups = window_partitions(self.height, ids)
        if not check_time_index(self.index, self.groups):
            # Rolling output rows still follow input row order within
            # each group.
            if self.node.kind == ROLLING:
                self.inputs = self.groups.copy()
            sort_time_groups(self.index, self.groups)
        self._classify()
        for g in range(len(self.groups)):
            var n = len(self.groups[g])
            if n == 0:
                continue
            if self.node.kind != ROLLING:
                self.pieces.append((g, 0, n))
                continue
            # Each row's window is found on its own: a large group splits
            # into ranges of its rows.
            var bounds = partitions(n, worker_count(n), 64)
            for w in range(len(bounds) - 1):
                if bounds[w] < bounds[w + 1]:
                    self.pieces.append((g, bounds[w], bounds[w + 1]))
        var n = len(self.pieces)
        self.labels = List[List[Int64]](length=n, fill=List[Int64]())
        self.firsts = List[List[Int]](length=n, fill=List[Int]())
        self.lows = List[List[Int]](length=n, fill=List[Int]())
        self.highs = List[List[Int]](length=n, fill=List[Int]())
        self.stage = _WINDOWS
        self.width = round_width(n)
        if self.width == 0:
            return self._cut()
        return self.width

    def _lift_row_arguments(mut self) raises:
        """Compute once over the input the argument of each reduction that
        reads a value per row from an expression of the row (`(a /
        b).null_count()`), as a column of its own, and reduce that column.
        Windows overlap, so a row can be in many of them: the expression
        then runs once per row, not once per window the row is in, and
        the reduction of a plain column can be read from the window
        bounds instead of gathering every window's rows."""
        var lifted = List[Expr]()
        var exprs = self.node.exprs.copy()
        for e in range(len(self.bound)):
            ref expression = self.bound[e]
            ref nodes = expression.expr._nodes
            var n = len(nodes)
            if n < 3:
                continue
            ref top = nodes[n - 1]
            # Only an argument whose value at a row reads that row alone
            # is the same computed over the input as over a window's rows:
            # a shift, a cumulative sum or a filter of the window's rows
            # is not.
            if (
                not _row_local_nodes(expression.expr)[n - 2]
                or not _reads_a_value_per_row(top.op)
                or top.left != n - 2
                or top.right >= 0
                or top.extra >= 0
                or expression.shapes[n - 2] != ROWS
                or expression.aggregated[n - 2]
            ):
                continue
            var name = "__window_argument_" + String(len(lifted))
            while name in self.input.columns():
                name += "_"
            var argument = List[Node](capacity=n - 1)
            for k in range(n - 1):
                argument.append(nodes[k].copy())
            lifted.append(Expr(argument^, name))
            var reduction = top.copy()
            reduction.left = 0
            exprs[e] = Expr(
                [_node(COL, text=name), reduction^], expression.expr._name
            )
        if len(lifted) == 0:
            return
        var computed = self.input._select_exprs(lifted)
        var columns = self.input._columns.copy()
        for column in computed._columns:
            columns.append(column.copy())
        self.input = DataFrame(columns^, height=self.height)
        self.node.exprs = exprs^
        self.bound = time_window_bound(self.input, self.node)

    def _classify(mut self):
        """How each expression is computed."""
        for expression in self.bound:
            var count = _window_reduction(expression, self.input._columns)
            self.counts.append(count)
            if count[0] == _GATHER:
                self.gathers = True

    def _prepare_bounds(mut self) raises:
        """What the reductions read from window bounds use (see the
        fields): one pass over the input for each."""
        self.offsets = List[Int](capacity=len(self.groups) + 1)
        self.offsets.append(0)
        for g in range(len(self.groups)):
            self.offsets.append(self.offsets[g] + len(self.groups[g]))
        var columns = len(self.input._columns)
        var expressions = len(self.counts)
        self.nulls = List[List[Int]](length=columns, fill=List[Int]())
        self.int_sums = List[List[Int128]](
            length=expressions, fill=List[Int128]()
        )
        self.float_trees = List[List[Float64]](
            length=expressions, fill=List[Float64]()
        )
        self.int_trees = List[List[Int128]](
            length=expressions, fill=List[Int128]()
        )
        self.moment_trees = List[List[VarState]](
            length=expressions, fill=List[VarState]()
        )
        self.nans = List[List[Int]](length=expressions, fill=List[Int]())
        self.bit_folds = List[List[UInt64]](
            length=expressions, fill=List[UInt64]()
        )
        self.valid_steps = List[List[Int]](length=expressions, fill=List[Int]())
        for count in self.counts:
            var c = count[1]
            if c < 0 or len(self.nulls[c]) > 0 or _takes_an_end(count[0]):
                continue
            if self.input._columns[c].null_count() == 0:
                continue
            var valid = validity(self.input._columns[c])
            var running = List[Int](capacity=self.height + 1)
            running.append(0)
            for rows in self.groups:
                for row in rows:
                    running.append(
                        running[len(running) - 1] + (0 if valid[row] else 1)
                    )
            self.nulls[c] = running^
        for e in range(expressions):
            var kind = self.counts[e][0]
            if _takes_an_end(kind):
                self._prepare_ends(e)
            elif kind >= _BIT_AND:
                self._prepare_bits(e)
            elif kind >= _SUM:
                self._prepare_reduction(e)

    def _prepare_ends(mut self, e: Int) raises:
        """For expression `e`, a first or last value: the rows laid end to
        end in the groups' time order (once for all such expressions),
        and when it skips nulls, the nearest position holding a value.
        A window then reads one position, however many rows it holds."""
        if len(self.order) == 0:
            self.order = List[Int](capacity=self.height)
            for rows in self.groups:
                for row in rows:
                    self.order.append(row)
        var kind = self.counts[e][0]
        if kind != _FIRST_VALID and kind != _LAST_VALID:
            return
        var valid = validity(self.input._columns[self.counts[e][1]])
        var n = len(self.order)
        var steps = List[Int](length=n + 1, fill=0)
        if kind == _FIRST_VALID:
            # steps[k]: the first position at or after k holding a value
            # (n for none).
            steps[n] = n
            for k in range(n - 1, -1, -1):
                steps[k] = k if valid[self.order[k]] else steps[k + 1]
        else:
            # steps[k]: the last position before k holding a value (-1
            # for none).
            steps[0] = -1
            for k in range(n):
                steps[k + 1] = k if valid[self.order[k]] else steps[k]
        self.valid_steps[e] = steps^

    def _prepare_bits(mut self, e: Int) raises:
        """Expression `e`'s folded bits over its column, in the groups'
        time order. A null folds as the reduction's identity, and adds
        nothing. Folding a value twice with exclusive or removes it, so
        the fold of every row before each position gives any window's as
        the fold of its two ends. No such step undoes an `and` or an `or`:
        they read a segment tree, O(log n) nodes a window."""
        var kind = self.counts[e][0]
        var column = self.input._columns[self.counts[e][1]].copy()
        var valid = validity(column)
        if column._data.isa[BoolColumn]():
            column = column.cast(DataType.UINT8)
        var identity = ~UInt64(0) if kind == _BIT_AND else UInt64(0)
        var leaves = List[UInt64](capacity=self.height)
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            comptime if D.is_integral() and size_of[Scalar[D]]() <= 8:
                if column._data.isa[Column[Scalar[D]]]():
                    ref values = column._data[Column[Scalar[D]]]
                    for rows in self.groups:
                        for row in rows:
                            # A signed value's sign fills the upper bits;
                            # the result narrows to the column's own.
                            leaves.append(
                                values._get(row).cast[DType.uint64]() if valid[
                                    row
                                ] else identity
                            )
        if len(leaves) != self.height:
            raise Error(
                "bitwise reductions require integers of at most 64 bits or"
                " Bool"
            )
        if kind == _BIT_XOR:
            var running = List[UInt64](capacity=self.height + 1)
            running.append(0)
            for i in range(len(leaves)):
                running.append(running[i] ^ leaves[i])
            self.bit_folds[e] = running^
        elif kind == _BIT_AND:
            self.bit_folds[e] = _tree[_BIT_AND, DType.uint64](leaves^, identity)
        else:
            self.bit_folds[e] = _tree[_BIT_OR, DType.uint64](leaves^, identity)

    def _prepare_reduction(mut self, e: Int) raises:
        """Expression `e`'s sums or extremes over its column, in the
        groups' time order. Null values add nothing and are never an
        extreme; NaN is never an extreme either (a window's extreme is NaN
        only when all its values are NaN, from the NaN counts)."""
        var kind = self.counts[e][0]
        if kind == _QUANTILE:
            # Read by each aggregate task from its windows' rows.
            return
        ref column = self.input._columns[self.counts[e][1]]
        var valid = validity(column)
        if kind == _STD or kind == _VAR:
            var floats = column.cast(DataType.FLOAT64)
            ref values = floats._data[Column[Float64]]
            var leaves = List[VarState](capacity=self.height)
            for rows in self.groups:
                for row in rows:
                    var state = VarState()
                    if valid[row]:
                        state.add(values._get(row))
                    leaves.append(state^)
            self.moment_trees[e] = _moment_tree(leaves^)
            return
        if column._data.isa[Column[Int128]]():
            # A wide decimal: its extremes are its stored integers'.
            ref wide = column._data[Column[Int128]]
            var low = kind == _MIN
            var identity = Int128.max if low else Int128.min
            var leaves = List[Int128](capacity=self.height)
            for rows in self.groups:
                for row in rows:
                    leaves.append(wide._get(row) if valid[row] else identity)
            if low:
                self.int_trees[e] = _tree[_MIN, DType.int128](leaves^, identity)
            else:
                self.int_trees[e] = _tree[_MAX, DType.int128](leaves^, identity)
            return
        comptime for k in range(BELOW_UINT128):
            comptime D = NUMERIC_DTYPES[k]
            if column._data.isa[Column[Scalar[D]]]():
                ref values = column._data[Column[Scalar[D]]]
                comptime if D.is_integral():
                    var leaves = List[Int128](capacity=self.height)
                    for rows in self.groups:
                        for row in rows:
                            leaves.append(
                                values._get(row).cast[DType.int128]() if valid[
                                    row
                                ] else 0
                            )
                    if kind == _SUM or kind == _MEAN:
                        var running = List[Int128](capacity=self.height + 1)
                        running.append(0)
                        for i in range(len(leaves)):
                            running.append(running[i] + leaves[i])
                        self.int_sums[e] = running^
                    else:
                        var low = kind == _MIN
                        var identity = Int128.max if low else Int128.min
                        var at = 0
                        for rows in self.groups:
                            for row in rows:
                                if not valid[row]:
                                    leaves[at] = identity
                                at += 1
                        if low:
                            self.int_trees[e] = _tree[_MIN, DType.int128](
                                leaves^, identity
                            )
                        else:
                            self.int_trees[e] = _tree[_MAX, DType.int128](
                                leaves^, identity
                            )
                else:
                    var extreme = kind == _MIN or kind == _MAX
                    var inf = Float64(1) / Float64(0)
                    var identity = Float64(0)
                    if kind == _MIN:
                        identity = inf
                    elif kind == _MAX:
                        identity = -inf
                    var leaves = List[Float64](capacity=self.height)
                    var nans = List[Int](capacity=self.height + 1)
                    nans.append(0)
                    for rows in self.groups:
                        for row in rows:
                            var value = values._get(row).cast[DType.float64]()
                            var is_nan = valid[row] and isnan(value)
                            if extreme:
                                nans.append(
                                    nans[len(nans) - 1] + (1 if is_nan else 0)
                                )
                            if not valid[row] or (extreme and is_nan):
                                value = identity
                            leaves.append(value)
                    if kind == _MIN:
                        self.float_trees[e] = _tree[_MIN, DType.float64](
                            leaves^, identity
                        )
                    elif kind == _MAX:
                        self.float_trees[e] = _tree[_MAX, DType.float64](
                            leaves^, identity
                        )
                    else:
                        self.float_trees[e] = _tree[_SUM, DType.float64](
                            leaves^, identity
                        )
                    if extreme:
                        self.nans[e] = nans^
                return

    def _quantiles(
        self,
        e: Int,
        groups: List[Int],
        lows: List[Int],
        highs: List[Int],
    ) raises -> Series:
        """Expression `e`'s median or quantile of a task's windows (by
        window its group and positions in the group's time-ordered rows):
        the rows each group's windows span, laid end to end, with the
        windows as frames over them."""
        ref top = self.bound[e].expr._nodes[1]
        ref column = self.input._columns[self.counts[e][1]]
        var rows = List[Int]()
        var starts = List[Int]()
        var begins = List[Int](capacity=len(lows))
        var ends = List[Int](capacity=len(lows))
        var frame_starts = List[Int]()
        var w = 0
        while w < len(lows):
            # The windows of one group, and the rows they span.
            var end = w
            var first = lows[w]
            var last = highs[w]
            while end < len(lows) and groups[end] == groups[w]:
                first = min(first, lows[end])
                last = max(last, highs[end])
                end += 1
            var base = len(rows)
            starts.append(base)
            frame_starts.append(w)
            ref group = self.groups[groups[w]]
            for k in range(first, last):
                rows.append(group[k])
            for v in range(w, end):
                begins.append(base + lows[v] - first)
                ends.append(base + highs[v] - first)
            w = end
        starts.append(len(rows))
        frame_starts.append(len(lows))
        # A reduction's result is Float64 whatever the number type.
        return frame_quantiles(
            column.take(rows).cast(DataType.FLOAT64),
            starts,
            begins,
            ends,
            frame_starts,
            1,
            top.floating,
            top.text,
        ).rename(self.bound[e].expr._name)

    def _rolling(mut self, p: Int) raises:
        """Piece `p`'s windows: one for each of its rows, from the row's
        time back by the period (or from its offset)."""
        var piece = self.pieces[p]
        ref rows = self.groups[piece[0]]
        var dtype = self.index.dtype()
        var zone = zone_of(dtype)
        ref times = self.index._data[Column[Int64]]
        var sides = closed_sides(self.node.window_closed())
        var period = self.node.window_period()
        var offset = self.node.window_offset()
        var default_offset = offset == negate_period(period)
        var labels = List[Int64](capacity=piece[2] - piece[1])
        var firsts = List[Int](capacity=piece[2] - piece[1])
        var lows = List[Int](capacity=piece[2] - piece[1])
        var highs = List[Int](capacity=piece[2] - piece[1])
        var ordered = len(self.inputs) == 0
        for j in range(piece[1], piece[2]):
            var row = rows[j] if ordered else self.inputs[piece[0]][j]
            var time = times._get(row)
            var start = shift_time(time, dtype, offset, zone)
            # Calendar month subtraction then addition need not round-trip.
            var end = time if default_offset else shift_time(
                start, dtype, period, zone
            )
            var lo = search_time(times, rows, start, not sides[0])
            var hi = search_time(times, rows, end, sides[1])
            labels.append(time)
            firsts.append(row)
            lows.append(lo)
            highs.append(hi)
        self.labels[p] = labels^
        self.firsts[p] = firsts^
        self.lows[p] = lows^
        self.highs[p] = highs^

    def _dynamic(mut self, p: Int) raises:
        """Piece `p`'s windows: the calendar-aligned windows of one group
        that hold some of its rows."""
        ref rows = self.groups[self.pieces[p][0]]
        var dtype = self.index.dtype()
        var zone = zone_of(dtype)
        ref times = self.index._data[Column[Int64]]
        var sides = closed_sides(self.node.window_closed())
        var every = self.node.window_every()
        var period = self.node.window_period()
        var label = self.node.window_label()
        var labels = List[Int64]()
        var firsts = List[Int]()
        var lows = List[Int]()
        var highs = List[Int]()
        var first = times._get(rows[0])
        var last = times._get(rows[len(rows) - 1])
        var origin = shift_time(
            truncate_time(first, dtype, every, zone),
            dtype,
            self.node.window_offset(),
            zone,
        )
        # Window k starts `every` times k after the origin, each computed
        # from the origin: stepping from the previous start instead would
        # carry a month-end clamp forward (Jan 30, Feb 28, Mar 28, ...).
        # When every and period move a time by a constant amount, start k
        # is the origin plus k steps, and the windows that hold no row up
        # to some time can be stepped over in one move: work then follows
        # the rows and windows found, not the length of the gaps between
        # rows.
        var fixed = _fixed_width(every, dtype) and _fixed_width(period, dtype)
        var step = Int64(0)
        var span = Int64(0)
        if fixed:
            step = shift_time(origin, dtype, every, zone) - origin
            span = shift_time(origin, dtype, period, zone) - origin
            fixed = step > 0 and span > 0
        var k = 0
        var start = origin
        if fixed and start > first:
            # Back to within one step after the first row.
            k -= Int((start - first) // step)
            start = origin + Int64(k) * step
        while start > first or (start == first and not sides[0]):
            var previous = self._window_start(
                origin, k - 1, fixed, step, every, dtype, zone
            )
            if previous >= start:
                raise Error("every does not advance the time index")
            k -= 1
            start = previous
        # Large negative offsets can start before the first useful window.
        if fixed:
            k += Int((_skip_to(start, first, step, span) - start) // step)
            start = origin + Int64(k) * step
        while shift_time(start, dtype, period, zone) < first:
            k += 1
            start = self._window_start(
                origin, k, fixed, step, every, dtype, zone
            )
        while start <= last:
            if fixed:
                # The first row this window or a later one can hold.
                var next_row = search_time(times, rows, start, not sides[0])
                if next_row == len(rows):
                    break
                var target = times._get(rows[next_row])
                k += Int((_skip_to(start, target, step, span) - start) // step)
                start = origin + Int64(k) * step
            var end = shift_time(start, dtype, period, zone)
            var lo = search_time(times, rows, start, not sides[0])
            var hi = search_time(times, rows, end, sides[1])
            if lo < hi:
                labels.append(
                    start if label
                    == "left" else end if label
                    == "right" else times._get(rows[lo])
                )
                firsts.append(rows[lo])
                lows.append(lo)
                highs.append(hi)
            var next = self._window_start(
                origin, k + 1, fixed, step, every, dtype, zone
            )
            if next <= start:
                raise Error("every does not advance the time index")
            k += 1
            start = next
        self.labels[p] = labels^
        self.firsts[p] = firsts^
        self.lows[p] = lows^
        self.highs[p] = highs^

    def _window_start(
        self,
        origin: Int64,
        k: Int,
        fixed: Bool,
        step: Int64,
        every: String,
        dtype: DataType,
        zone: TimeZone,
    ) raises -> Int64:
        """Where window `k` starts: `every` times `k` after `origin`."""
        if fixed:
            return origin + Int64(k) * step
        if k == 0:
            return origin
        var parts = parse_interval(every)
        var scale = Int64(abs(k))
        var text = String("-") if k < 0 else String("")
        if parts[0] != 0:
            text += String(parts[0] * scale) + "mo"
        if parts[1] != 0:
            text += String(parts[1] * scale) + "d"
        if parts[2] != 0:
            text += String(parts[2] * scale) + "ns"
        return shift_time(origin, dtype, text, zone)

    def _cut(mut self) raises -> Int:
        """The aggregate round: the windows cut into ranges of about the
        same work, a task a range. Gathering or reading a window's rows
        costs its row count; reading a count from its bounds costs one."""
        # A reduction costs the window's rows when they are gathered and
        # reduced. Read from the window's bounds it costs one step (a
        # count) or O(log n) (an extreme or a float sum), after one pass
        # over the input to prepare. Bounds are used when windows hold
        # more rows in all than the input has; otherwise every reduction
        # but a count of rows is gathered.
        var members = 0
        for p in range(len(self.pieces)):
            for j in range(len(self.labels[p])):
                members += self.highs[p][j] - self.lows[p][j]
        if members > self.height:
            self._prepare_bounds()
        else:
            for e in range(len(self.counts)):
                if self.counts[e][0] != _ROWS:
                    self.counts[e] = (_GATHER, -1)
                    self.gathers = True
        var reads_rows = self.gathers
        self.before = List[Int](capacity=len(self.pieces) + 1)
        var reads = List[Int](capacity=len(self.pieces) + 1)
        # By piece, where each window's work starts in the piece's.
        var starts = List[List[Int]](capacity=len(self.pieces))
        self.before.append(0)
        reads.append(0)
        for p in range(len(self.pieces)):
            var windows = len(self.labels[p])
            self.before.append(self.before[p] + windows)
            var piece_starts = List[Int](capacity=windows + 1)
            piece_starts.append(0)
            for j in range(windows):
                var work = (
                    self.highs[p][j] - self.lows[p][j] if reads_rows else 1
                )
                piece_starts.append(piece_starts[j] + work)
            reads.append(reads[p] + piece_starts[windows])
            starts.append(piece_starts^)
        var windows = self.before[len(self.pieces)]
        var total = reads[len(self.pieces)]
        var tasks = max(1, min(worker_count(max(total, windows)), windows))
        self.cuts = List[Int](capacity=tasks + 1)
        self.cuts.append(0)
        var p = 0
        for k in range(1, tasks):
            # The first window whose rows start at or after this task's
            # share of them.
            var target = total * k // tasks
            while p + 1 < len(self.pieces) and reads[p + 1] <= target:
                p += 1
            var at = windows
            if p < len(self.pieces):
                ref piece_starts = starts[p]
                var lo = 0
                var hi = len(self.labels[p])
                while lo < hi:
                    var mid = (lo + hi) // 2
                    if reads[p] + piece_starts[mid] < target:
                        lo = mid + 1
                    else:
                        hi = mid
                at = self.before[p] + lo
            self.cuts.append(max(at, self.cuts[k - 1]))
        self.cuts.append(windows)
        self.parts = List[List[Series]](length=tasks, fill=List[Series]())
        self.stage = _AGGREGATE
        self.width = round_width(tasks)
        return self.width

    def _aggregate(mut self, t: Int) raises:
        """Task `t`'s windows: their keys, labels and aggregations."""
        var w0 = self.cuts[t]
        var w1 = self.cuts[t + 1]
        var firsts = List[Int](capacity=w1 - w0)
        var labels = List[Int64](capacity=w1 - w0)
        # By window its group and first and end positions in the group's
        # time-ordered rows.
        var groups = List[Int](capacity=w1 - w0)
        var lows = List[Int](capacity=w1 - w0)
        var highs = List[Int](capacity=w1 - w0)
        # The piece holding window w0.
        var lo = 0
        var hi = len(self.pieces)
        while lo < hi:
            var mid = (lo + hi) // 2
            if self.before[mid + 1] <= w0:
                lo = mid + 1
            else:
                hi = mid
        var p = lo
        while p < len(self.pieces) and self.before[p] < w1:
            var group = self.pieces[p][0]
            var first = max(w0 - self.before[p], 0)
            var end = min(w1 - self.before[p], len(self.labels[p]))
            for j in range(first, end):
                firsts.append(self.firsts[p][j])
                labels.append(self.labels[p][j])
                groups.append(group)
                lows.append(self.lows[p][j])
                highs.append(self.highs[p][j])
            p += 1
        var columns = List[Series]()
        for key in self.keys:
            columns.append(key.take(firsts))
        columns.append(
            Series(self.index.name(), Column[Int64](labels^)).with_dtype(
                self.index.dtype()
            )
        )
        # Gathered aggregations run over batches of windows holding at most
        # as many rows as the input (one window never holds more), so the
        # rows gathered stay within the input's size however much the
        # windows overlap; by expression the batches' outputs.
        var batches = List[List[Series]](
            length=len(self.bound), fill=List[Series]()
        )
        var w = 0
        while self.gathers and (w < len(lows) or w == 0):
            var end = w
            var members = 0
            while end < len(lows) and (
                end == w or members + highs[end] - lows[end] <= self.height
            ):
                members += highs[end] - lows[end]
                end += 1
            var rows = List[Int](capacity=members)
            var ids = List[Int](capacity=members)
            for v in range(w, end):
                ref group = self.groups[groups[v]]
                for k in range(lows[v], highs[v]):
                    rows.append(group[k])
                    ids.append(v - w)
            # The batch's rows of each column, on this task's thread.
            var gathered = List[Series](capacity=self.input.width())
            for column in self.input._columns:
                gathered.append(column.take(rows))
            for e in range(len(self.bound)):
                if self.counts[e][0] == _GATHER:
                    var value = evaluate(
                        self.bound[e],
                        gathered,
                        len(rows),
                        batch_size=self.node.window_batch_size(),
                        grouped=True,
                        groups=ids,
                        group_count=end - w,
                        workers=1,
                    )
                    if self.bound[e].shape() == SCALAR and len(value) != (
                        end - w
                    ):
                        # One value that reads no rows: the same for
                        # every window.
                        value = value._broadcast(
                            end - w
                        ) if end > w else value.slice(0, 0)
                    batches[e].append(value^)
            if end == len(lows):
                break
            w = end
        for e in range(len(self.bound)):
            var count = self.counts[e]
            if count[0] == _QUANTILE:
                columns.append(self._quantiles(e, groups, lows, highs))
                continue
            if count[0] == _GATHER:
                if len(batches[e]) == 1:
                    columns.append(batches[e][0].copy())
                else:
                    # One array per task, as the output assembly expects,
                    # copied by this task.
                    columns.append(
                        rechunk_here(Series._from_chunks(batches[e]))
                    )
                continue
            var flat_lows = List[Int](capacity=len(lows))
            var flat_highs = List[Int](capacity=len(lows))
            for w in range(len(lows)):
                var offset = (
                    self.offsets[groups[w]] if len(self.offsets) > 0 else 0
                )
                flat_lows.append(offset + lows[w])
                flat_highs.append(offset + highs[w])
            columns.append(self._from_bounds(e, flat_lows, flat_highs))
        self.parts[t] = columns^

    def _from_bounds(
        self, e: Int, lows: List[Int], highs: List[Int]
    ) raises -> Series:
        """Expression `e` over the windows whose rows are positions
        [lows[w], highs[w]) of the groups' time-ordered rows laid end to
        end, read from what `_prepare_bounds` made."""
        var kind = self.counts[e][0]
        var c = self.counts[e][1]
        ref expression = self.bound[e]
        var name = expression.expr._name
        var dtype = expression.dtypes[len(expression.dtypes) - 1]
        var n = len(lows)
        if _takes_an_end(kind):
            # The row at the window's chosen end, or null when the window
            # holds no row (or no value, when nulls are skipped).
            var rows = List[Int](capacity=n)
            for w in range(n):
                var at: Int
                if kind == _FIRST:
                    at = lows[w] if lows[w] < highs[w] else -1
                elif kind == _LAST:
                    at = highs[w] - 1 if lows[w] < highs[w] else -1
                elif kind == _FIRST_VALID:
                    at = self.valid_steps[e][lows[w]]
                    at = at if at < highs[w] else -1
                else:
                    at = self.valid_steps[e][highs[w]]
                    at = at if at >= lows[w] else -1
                rows.append(self.order[at] if at >= 0 else -1)
            return self.input._columns[c].take_or_null(rows).rename(name)
        # Each window's count of values.
        var counts = List[Int](capacity=n)
        for w in range(n):
            var total = highs[w] - lows[w]
            if c >= 0 and len(self.nulls[c]) > 0:
                total -= self.nulls[c][highs[w]] - self.nulls[c][lows[w]]
            counts.append(total)
        if kind == _ROWS or kind == _VALUES or kind == _NULLS:
            var values = List[Int64](capacity=n)
            for w in range(n):
                var rows = highs[w] - lows[w]
                if kind == _ROWS:
                    values.append(Int64(rows))
                elif kind == _VALUES:
                    values.append(Int64(counts[w]))
                else:
                    values.append(Int64(rows - counts[w]))
            return Series(name, Column[Int64](values^))
        if kind >= _BIT_AND:
            # The folded bits of the window's values, null when it holds
            # none.
            ref folds = self.bit_folds[e]
            var present = List[Bool](capacity=n)
            var bits = List[UInt64](length=n, fill=0)
            for w in range(n):
                present.append(counts[w] > 0)
                if counts[w] == 0:
                    continue
                if kind == _BIT_XOR:
                    bits[w] = folds[highs[w]] ^ folds[lows[w]]
                elif kind == _BIT_AND:
                    bits[w] = _tree_range[_BIT_AND, DType.uint64](
                        folds, lows[w], highs[w], ~UInt64(0)
                    )
                else:
                    bits[w] = _tree_range[_BIT_OR, DType.uint64](
                        folds, lows[w], highs[w], 0
                    )
            var storage = DataType.UINT8 if dtype == DataType.BOOL else dtype
            comptime for k in range(len(NUMERIC_DTYPES)):
                comptime D = NUMERIC_DTYPES[k]
                comptime if D.is_integral() and size_of[Scalar[D]]() <= 8:
                    if storage == DataType.of(D):
                        var out = List[Scalar[D]](capacity=n)
                        for w in range(n):
                            # The narrowing cast keeps the column's own bits.
                            out.append(bits[w].cast[D]())
                        var folded = Series(
                            name, Column[Scalar[D]](out^, present)
                        )
                        if dtype == DataType.BOOL:
                            return folded.cast(DataType.BOOL)
                        return folded^
            raise Error("Unsupported bitwise reduction type: " + dtype.name())
        if kind == _STD or kind == _VAR:
            var ddof = Int(expression.expr._nodes[1].integer)
            var out = List[Float64](length=n, fill=0)
            var present = List[Bool](length=n, fill=False)
            for w in range(n):
                var state = _moment_range(
                    self.moment_trees[e], lows[w], highs[w]
                )
                var value = state.std(ddof) if kind == _STD else state.variance(
                    ddof
                )
                if value:
                    out[w] = value.value()
                    present[w] = True
            return Series(name, Column[Float64](out^, present))
        var valid = List[Bool](capacity=n)
        var min_count = expression.expr._nodes[1].min_count
        for w in range(n):
            if kind == _SUM:
                valid.append(counts[w] >= min_count)
            else:
                valid.append(counts[w] > 0)
        if len(self.int_sums[e]) > 0:
            ref sums = self.int_sums[e]
            if kind == _MEAN:
                var means = List[Float64](length=n, fill=0)
                for w in range(n):
                    if valid[w]:
                        var total = sums[highs[w]] - sums[lows[w]]
                        means[w] = total.cast[DType.float64]() / Float64(
                            counts[w]
                        )
                return Series(name, Column[Float64](means^, valid))
            comptime for k in range(BELOW_UINT128):
                comptime D = NUMERIC_DTYPES[k]
                comptime if D.is_integral():
                    if dtype == DataType.of(D):
                        var out = List[Scalar[D]](length=n, fill=0)
                        for w in range(n):
                            if not valid[w]:
                                continue
                            var total = sums[highs[w]] - sums[lows[w]]
                            if (
                                total > Scalar[D].max.cast[DType.int128]()
                                or total < Scalar[D].min.cast[DType.int128]()
                            ):
                                raise Error(
                                    dtype.name() + " expression sum" + OVERFLOW
                                )
                            out[w] = total.cast[D]()
                        return Series(name, Column[Scalar[D]](out^, valid))
            raise Error("Unsupported sum type " + dtype.name())
        if len(self.int_trees[e]) > 0:
            ref tree = self.int_trees[e]
            var low = kind == _MIN
            var identity = Int128.max if low else Int128.min
            ref source = self.input._columns[c]
            if dtype.is_decimal() and source._data.isa[Column[Int128]]():
                var wide = List[Int128](length=n, fill=0)
                for w in range(n):
                    if not valid[w]:
                        continue
                    if low:
                        wide[w] = _tree_range[_MIN, DType.int128](
                            tree, lows[w], highs[w], identity
                        )
                    else:
                        wide[w] = _tree_range[_MAX, DType.int128](
                            tree, lows[w], highs[w], identity
                        )
                return Series(name, Column[Int128](wide^, valid)).with_dtype(
                    dtype
                )
            comptime for k in range(BELOW_UINT128):
                comptime D = NUMERIC_DTYPES[k]
                comptime if D.is_integral():
                    # A decimal's extremes are its stored integers'.
                    var stored = (
                        dtype.is_decimal()
                        and source._data.isa[Column[Scalar[D]]]()
                    )
                    if dtype == DataType.of(D) or stored:
                        var out = List[Scalar[D]](length=n, fill=0)
                        for w in range(n):
                            if not valid[w]:
                                continue
                            var value: Int128
                            if low:
                                value = _tree_range[_MIN, DType.int128](
                                    tree, lows[w], highs[w], identity
                                )
                            else:
                                value = _tree_range[_MAX, DType.int128](
                                    tree, lows[w], highs[w], identity
                                )
                            out[w] = value.cast[D]()
                        var extremes = Series(
                            name, Column[Scalar[D]](out^, valid)
                        )
                        if stored:
                            return extremes.with_dtype(dtype)
                        return extremes^
            raise Error("Unsupported extreme type " + dtype.name())
        # A float column: its sums or extremes from the tree.
        ref tree = self.float_trees[e]
        var inf = Float64(1) / Float64(0)
        var nan = Float64(0) / Float64(0)
        var out = List[Float64](length=n, fill=0)
        for w in range(n):
            if not valid[w]:
                continue
            if kind == _SUM or kind == _MEAN:
                var total = _tree_range[_SUM, DType.float64](
                    tree, lows[w], highs[w], 0
                )
                out[w] = total / Float64(counts[w]) if kind == _MEAN else total
            elif self.nans[e][highs[w]] - self.nans[e][lows[w]] == counts[w]:
                out[w] = nan
            elif kind == _MIN:
                out[w] = _tree_range[_MIN, DType.float64](
                    tree, lows[w], highs[w], inf
                )
            else:
                out[w] = _tree_range[_MAX, DType.float64](
                    tree, lows[w], highs[w], -inf
                )
        if dtype == DataType.FLOAT32:
            var narrow = List[Float32](capacity=n)
            for value in out:
                narrow.append(value.cast[DType.float32]())
            return Series(name, Column[Float32](narrow^, valid))
        if dtype == DataType.FLOAT16:
            return Series(name, Column[Float64](out^, valid)).cast(dtype)
        return Series(name, Column[Float64](out^, valid))

    def _assemble(mut self) raises:
        """The output: each task's columns, one chunk each in window
        order."""
        var columns = List[Series]()
        if len(self.parts) == 1:
            swap(columns, self.parts[0])
        else:
            for c in range(len(self.parts[0])):
                var chunks = List[Series](capacity=len(self.parts))
                for t in range(len(self.parts)):
                    if len(self.parts[t][c]) > 0:
                        chunks.append(self.parts[t][c].copy())
                if len(chunks) == 0:
                    columns.append(self.parts[0][c].copy())
                elif len(chunks) == 1:
                    columns.append(chunks[0].copy())
                else:
                    columns.append(Series._from_chunks(chunks))
        self.parts = List[List[Series]]()
        self.lows = List[List[Int]]()
        self.highs = List[List[Int]]()
        self.nulls = List[List[Int]]()
        self.int_sums = List[List[Int128]]()
        self.float_trees = List[List[Float64]]()
        self.int_trees = List[List[Int128]]()
        self.moment_trees = List[List[VarState]]()
        self.nans = List[List[Int]]()
        self.bit_folds = List[List[UInt64]]()
        self.order = List[Int]()
        self.valid_steps = List[List[Int]]()
        self.result = DataFrame(columns^, height=self.cuts[len(self.cuts) - 1])
        self.stage = _DONE

    def take_result(mut self) raises -> DataFrame:
        """The output, moved out once no round is left."""
        var taken = DataFrame(List[Series]())
        swap(taken, self.result)
        return taken^


def time_window(var input: DataFrame, node: PlanNode) raises -> DataFrame:
    """Time window node `node` over `input`, its rounds run here: for a
    node the plan's executor runs over its executed input, which may be
    inside a pipeline's task, where no schedule may start."""
    var sink = TimeWindowSink(input^, node)
    run_rounds(sink)
    return sink.take_result()
