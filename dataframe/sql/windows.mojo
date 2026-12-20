"""Window functions as expressions over rows already in the window's order.

The binder sorts the rows by the window's ORDER BY and names two columns:
each row's number within its partition, from 1, and the partition's row
count. Everything here is then computed `over` the partition columns, which
keeps the rows in their order, or over the partition and ORDER BY columns
together, whose groups are the rows that tie: the current row's peers.

A frame is two edges. A sum or count over a frame is the difference of a
running total read at its two edges, so it takes one pass whatever the
frame's size.
"""
from std.collections import Optional

from dataframe.dtype import DataType
from dataframe.expr import Expr, col, lit, when

# Where a frame starts or ends.
comptime PARTITION_EDGE = 0  # the partition's first or last row
comptime PEER_EDGE = 1  # the first or last row that ties with the current one
comptime ROW_EDGE = 2  # a number of rows after the current one


@fieldwise_init
struct WindowFrame(Copyable):
    """The rows a window function reads for each row. Offsets count rows
    after the current one, so `2 PRECEDING` is -2."""

    var first: Int
    var first_offset: Int
    var last: Int
    var last_offset: Int

    def whole(self) -> Bool:
        """Whether every row reads its whole partition."""
        return self.first == PARTITION_EDGE and self.last == PARTITION_EDGE

    def peers(self) -> Bool:
        """Whether every row reads exactly the rows that tie with it."""
        return self.first == PEER_EDGE and self.last == PEER_EDGE


@fieldwise_init
struct WindowColumns(Copyable):
    """The columns a window's functions are computed from."""

    var partition: List[String]
    var peers: List[String]
    """The partition columns and the ORDER BY columns."""
    var row: String
    """Each row's number in its partition, from 1."""
    var rows: String
    """The partition's row count."""


struct WindowSteps(Copyable):
    """Columns to add before the results that read them: an expression
    cannot apply `over` to the result of another `over`."""

    var helpers: List[Expr]
    var stem: String

    def __init__(out self, var stem: String):
        self.helpers = List[Expr]()
        self.stem = stem^

    def column(mut self, value: Expr) -> Expr:
        var name = self.stem + "_" + String(len(self.helpers))
        self.helpers.append(value.alias(name))
        return col(name)


def _edge(
    kind: String, bound: String, offset: Int, ordered: Bool
) raises -> Tuple[Int, Int]:
    if bound.startswith("unbounded"):
        return (PARTITION_EDGE, 0)
    if bound == "current row":
        if kind == "rows":
            return (ROW_EDGE, 0)
        # Without ORDER BY every row of the partition ties.
        return (PEER_EDGE if ordered else PARTITION_EDGE, 0)
    if kind == "range":
        raise Error("RANGE frames with an offset are not supported yet")
    return (ROW_EDGE, -offset if bound == "preceding" else offset)


def window_frame(
    kind: String,
    from_bound: String,
    from_offset: Int,
    to_bound: String,
    to_offset: Int,
    ordered: Bool,
) raises -> WindowFrame:
    """The frame a window's clause describes. Without one, an ordered
    window reads from the partition's first row to the current row's last
    peer, and an unordered one reads the partition."""
    if kind == "":
        var last = PEER_EDGE if ordered else PARTITION_EDGE
        return WindowFrame(PARTITION_EDGE, 0, last, 0)
    if kind == "groups":
        raise Error("GROUPS frames are not supported yet")
    if from_bound == "unbounded following":
        raise Error("a frame cannot start at UNBOUNDED FOLLOWING")
    if to_bound == "unbounded preceding":
        raise Error("a frame cannot end at UNBOUNDED PRECEDING")
    var first = _edge(kind, from_bound, from_offset, ordered)
    var last = _edge(kind, to_bound, to_offset, ordered)
    if first[0] == PEER_EDGE and last[0] == ROW_EDGE:
        raise Error("a frame cannot end before it starts")
    if first[0] == ROW_EDGE and last[0] == ROW_EDGE and first[1] > last[1]:
        raise Error("a frame that ends before it starts is not supported yet")
    return WindowFrame(first[0], first[1], last[0], last[1])


def _number(value: Int) -> Expr:
    return lit(Int64(value))


def _row_at(
    value: Expr,
    offset: Int,
    columns: WindowColumns,
    before: Optional[Expr],
    after: Optional[Expr],
) -> Expr:
    """`value` as it is `offset` rows after the current row. Where that is
    before the partition's first row the result is `before`, and where it is
    after the last row `after`; without them it is null."""
    if offset == 0:
        return value.copy()
    var moved = value.shift(-offset).over(columns.partition)
    var row = col(columns.row) + _number(offset)
    if offset > 0 and after:
        return (
            when(row > col(columns.rows)).then(after.value()).otherwise(moved)
        )
    if offset < 0 and before:
        return when(row < _number(1)).then(before.value()).otherwise(moved)
    return moved^


def _total_at_last(
    total: Expr, frame: WindowFrame, columns: WindowColumns
) -> Expr:
    """A running total at the frame's last row; null where the frame ends
    before the partition's first row."""
    if frame.last == PARTITION_EDGE:
        return total.last().over(columns.partition)
    if frame.last == PEER_EDGE:
        return total.last().over(columns.peers)
    return _row_at(
        total,
        frame.last_offset,
        columns,
        Optional[Expr](),
        Optional[Expr](total.last().over(columns.partition)),
    )


def _total_before_first(
    total: Expr, previous: Expr, frame: WindowFrame, columns: WindowColumns
) -> Expr:
    """A running total at the row before the frame's first; null where the
    frame starts at the partition's first row. `previous` is the total at
    each row's previous row."""
    if frame.first == PEER_EDGE:
        return previous.first().over(columns.peers)
    return _row_at(
        total,
        frame.first_offset - 1,
        columns,
        Optional[Expr](),
        Optional[Expr](total.last().over(columns.partition)),
    )


def window_count(
    value: Optional[Expr],
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) -> Expr:
    """The frame's count of values that are not null, or of rows without
    `value`."""
    var zero = _number(0)
    var total = col(columns.row)
    var previous = col(columns.row) - _number(1)
    if value:
        var running = value.value().cum_count()
        total = steps.column(running.over(columns.partition))
        if frame.first == PEER_EDGE:
            previous = steps.column(running.shift(1).over(columns.partition))
    var last = _total_at_last(total, frame, columns).fill_null(zero)
    if frame.first == PARTITION_EDGE:
        return last^
    var first = _total_before_first(total, previous, frame, columns)
    var count = last - first.fill_null(zero)
    return when(count > zero).then(count).otherwise(zero)


def window_sum(
    value: Expr,
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) -> Expr:
    """The frame's sum, skipping nulls; null for a frame without values."""
    # A null row keeps the total so far; before the first value the total
    # is null, which stands for zero.
    var running = value.cum_sum().forward_fill()
    var total = steps.column(running.over(columns.partition))
    var last = _total_at_last(total, frame, columns)
    if frame.first == PARTITION_EDGE:
        return last^
    var previous = total.copy()
    if frame.first == PEER_EDGE:
        previous = steps.column(running.shift(1).over(columns.partition))
    var first = _total_before_first(total, previous, frame, columns)
    var sum = when(first.is_null()).then(last).otherwise(last - first)
    var count = window_count(
        Optional[Expr](value.copy()), frame, columns, steps
    )
    return when(count > _number(0)).then(sum).end()


def window_mean(
    value: Expr,
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) -> Expr:
    var sum = window_sum(value, frame, columns, steps)
    var count = window_count(
        Optional[Expr](value.copy()), frame, columns, steps
    )
    return (
        when(count > _number(0))
        .then(sum.cast(DataType.FLOAT64) / count.cast(DataType.FLOAT64))
        .end()
    )


def window_extreme(
    value: Expr,
    greatest: Bool,
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) raises -> Expr:
    """The frame's least or greatest value, for a frame that starts with
    the partition or ends with it: a running value read at the other edge."""
    if frame.first == PARTITION_EDGE:
        var running = value.cum_max() if greatest else value.cum_min()
        var best = steps.column(running.forward_fill().over(columns.partition))
        if frame.last == PEER_EDGE:
            return best.last().over(columns.peers)
        return _row_at(
            best,
            frame.last_offset,
            columns,
            Optional[Expr](),
            Optional[Expr](best.last().over(columns.partition)),
        )
    if frame.last == PARTITION_EDGE:
        var running = value.cum_min(reverse=True)
        if greatest:
            running = value.cum_max(reverse=True)
        var best = steps.column(running.backward_fill().over(columns.partition))
        if frame.first == PEER_EDGE:
            return best.first().over(columns.peers)
        return _row_at(
            best,
            frame.first_offset,
            columns,
            Optional[Expr](best.first().over(columns.partition)),
            Optional[Expr](),
        )
    raise Error(
        "MIN and MAX over a frame with a bound on both sides are not"
        " supported yet"
    )


def window_first(
    value: Expr, frame: WindowFrame, columns: WindowColumns
) -> Expr:
    """The value at the frame's first row; null for an empty frame."""
    var found: Expr
    if frame.first == PARTITION_EDGE:
        found = value.first().over(columns.partition)
    elif frame.first == PEER_EDGE:
        found = value.first().over(columns.peers)
    else:
        found = _row_at(
            value,
            frame.first_offset,
            columns,
            Optional[Expr](value.first().over(columns.partition)),
            Optional[Expr](),
        )
    if frame.last == ROW_EDGE and frame.last_offset < 0:
        # The frame is empty where it ends before the partition's first row.
        var last = col(columns.row) + _number(frame.last_offset)
        return when(last >= _number(1)).then(found).end()
    return found^


def window_last(
    value: Expr, frame: WindowFrame, columns: WindowColumns
) -> Expr:
    """The value at the frame's last row; null for an empty frame."""
    var found: Expr
    if frame.last == PARTITION_EDGE:
        found = value.last().over(columns.partition)
    elif frame.last == PEER_EDGE:
        found = value.last().over(columns.peers)
    else:
        found = _row_at(
            value,
            frame.last_offset,
            columns,
            Optional[Expr](),
            Optional[Expr](value.last().over(columns.partition)),
        )
    if frame.first == ROW_EDGE and frame.first_offset > 0:
        var first = col(columns.row) + _number(frame.first_offset)
        return when(first <= col(columns.rows)).then(found).end()
    return found^


def window_nth(
    value: Expr, position: Int, frame: WindowFrame, columns: WindowColumns
) raises -> Expr:
    """The value at the frame's `position`th row, from 1; null if the frame
    has fewer rows."""
    if position < 1:
        raise Error("NTH_VALUE's position must be 1 or more")
    if frame.first != PARTITION_EDGE:
        raise Error(
            "NTH_VALUE over a frame that starts after its partition does is"
            " not supported yet"
        )
    var found = value.implode().list().get(position - 1).over(columns.partition)
    if frame.last == PARTITION_EDGE:
        return found^
    var last = col(columns.row) + _number(frame.last_offset)
    if frame.last == PEER_EDGE:
        last = col(columns.row).max().over(columns.peers)
    return when(last >= _number(position)).then(found).end()


def window_shift(
    value: Expr, offset: Int, fill: Optional[Expr], columns: WindowColumns
) -> Expr:
    """LAG for a positive offset and LEAD for a negative one: the value that
    many rows earlier in the partition, or `fill` (else null) if there is no
    such row."""
    var moved = value.shift(offset).over(columns.partition)
    if not fill or offset == 0:
        return moved^
    var row = col(columns.row) - _number(offset)
    if offset > 0:
        return when(row < _number(1)).then(fill.value()).otherwise(moved)
    return when(row > col(columns.rows)).then(fill.value()).otherwise(moved)


def is_ranking(name: String) -> Bool:
    return name in [
        "row_number",
        "rank",
        "dense_rank",
        "percent_rank",
        "cume_dist",
        "ntile",
    ]


def window_ranking(
    name: String, buckets: Int, columns: WindowColumns, mut steps: WindowSteps
) raises -> Expr:
    """A function of the row's place in its partition. Rows that tie in
    ORDER BY share a rank; without ORDER BY they all tie."""
    var row = col(columns.row)
    var rows = col(columns.rows)
    var one = _number(1)
    if name == "row_number":
        return row^
    # The first of the rows that tie has the rank they share.
    var rank = row.min().over(columns.peers)
    if name == "rank":
        return rank^
    if name == "dense_rank":
        # One more for each row that starts a new group of ties.
        var first = steps.column(rank)
        var starts = (row == first).cast(DataType.INT64)
        return starts.cum_sum().over(columns.partition)
    if name == "percent_rank":
        var above = (rank - one).cast(DataType.FLOAT64)
        var others = (rows - one).cast(DataType.FLOAT64)
        return when(rows > one).then(above / others).otherwise(lit(0.0))
    if name == "cume_dist":
        var last = row.max().over(columns.peers)
        return last.cast(DataType.FLOAT64) / rows.cast(DataType.FLOAT64)
    if buckets < 1:
        raise Error("NTILE needs 1 or more buckets")
    # Buckets as even as possible: the first `extra` hold one row more.
    var count = _number(buckets)
    var place = row - one
    var size = rows // count
    var extra = rows % count
    var boundary = (size + one) * extra
    # More buckets than rows leaves `size` zero; that branch is then unused.
    var safe = when(size > _number(0)).then(size).otherwise(one)
    return (
        when(place < boundary)
        .then(place // (size + one) + one)
        .otherwise((place - boundary) // safe + extra + one)
    )
