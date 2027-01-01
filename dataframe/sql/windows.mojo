"""Window functions as expressions over rows already in the window's order.

The binder sorts the rows by the window's ORDER BY and names two columns:
each row's number within its partition, from 1, and the partition's row
count. Everything here is then computed `over` the partition columns, which
keeps the rows in their order, or over the partition and ORDER BY columns
together, whose groups are the rows that tie: the current row's peers.

A frame is two edges. A sum or count over a frame is the difference of a
running total read at its two edges, so it takes one pass whatever the
frame's size.

A frame whose edges are measured in key values (RANGE with an offset) or in
groups of peers (GROUPS) is a different run of rows for each row, found by
the engine's range frame (`Expr._range_frame`) from the sorted key: the
ORDER BY value, or for GROUPS each row's peer group number.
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

    def empty(self) -> Bool:
        """Whether no row reads any row: the frame's last row comes before
        its first, as in `ROWS BETWEEN 2 PRECEDING AND 3 PRECEDING`."""
        return (
            self.first == ROW_EDGE
            and self.last == ROW_EDGE
            and self.first_offset > self.last_offset
        )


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
    var order: List[String]
    """The ORDER BY columns."""
    var descending: List[Bool]
    """Whether each ORDER BY column sorts from largest to smallest."""


struct WindowSteps(Copyable):
    """Columns to add before the results that read them, so that no `over`
    is applied to the result of another."""

    var helpers: List[Expr]
    var stem: String
    var breaks: List[Int]
    """Where a helper starts that reads a helper before it: each stage is
    added after the one before."""

    def __init__(out self, var stem: String):
        self.helpers = List[Expr]()
        self.stem = stem^
        self.breaks = List[Int]()

    def column(mut self, value: Expr) -> Expr:
        var name = self.stem + "_" + String(len(self.helpers))
        self.helpers.append(value.alias(name))
        return col(name)

    def later(mut self):
        """Helpers from here on may read the ones before."""
        if len(self.helpers) > 0:
            self.breaks.append(len(self.helpers))

    def stages(self) -> List[List[Expr]]:
        """The helpers, in groups to add one after another."""
        var out = List[List[Expr]]()
        var at = 0
        for i in range(len(self.breaks) + 1):
            var stop = self.breaks[i] if i < len(self.breaks) else len(
                self.helpers
            )
            if stop > at:
                var stage = List[Expr](capacity=stop - at)
                for k in range(at, stop):
                    stage.append(self.helpers[k].copy())
                out.append(stage^)
            at = stop
        return out^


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
        # Measured in key values instead: KeyedFrame.
        raise Error("a RANGE frame with an offset is a KeyedFrame")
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
        # Measured in groups of peers instead: KeyedFrame.
        raise Error("a GROUPS frame is a KeyedFrame")
    if from_bound == "unbounded following":
        raise Error("a frame cannot start at UNBOUNDED FOLLOWING")
    if to_bound == "unbounded preceding":
        raise Error("a frame cannot end at UNBOUNDED PRECEDING")
    # A frame written to run backward, whatever its offsets, is a mistake
    # in the query. One whose two offsets leave nothing between them, as in
    # `2 PRECEDING AND 3 PRECEDING`, is a frame without rows.
    if from_bound == "following" and (
        to_bound == "current row" or to_bound == "preceding"
    ):
        raise Error(
            "a frame that starts at a FOLLOWING row cannot end at the"
            " current row or a PRECEDING one"
        )
    if from_bound == "current row" and to_bound == "preceding":
        raise Error(
            "a frame that starts at the current row cannot end at a"
            " PRECEDING one"
        )
    var first = _edge(kind, from_bound, from_offset, ordered)
    var last = _edge(kind, to_bound, to_offset, ordered)
    return WindowFrame(first[0], first[1], last[0], last[1])


def no_rows(value: Expr, columns: WindowColumns) -> Expr:
    """What a function of a frame's values gives for a frame without rows:
    a null of `value`'s type in every row."""
    # Rows are numbered from 1, so the condition holds for none of them.
    return when(col(columns.row) < _number(1)).then(value).end()


def no_rows_count(columns: WindowColumns) -> Expr:
    """The count of a frame without rows: zero in every row, as Int64."""
    return col(columns.row) - col(columns.row)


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
    dtype: DataType,
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) raises -> Expr:
    """The frame's least or greatest value, skipping nulls; null for a
    frame without values. `dtype` is `value`'s type. For floats NaN orders
    above every number, infinity included: the least value is NaN only in a
    frame that holds nothing else, and the greatest is NaN in any frame that
    holds one."""
    if not dtype.is_float():
        return _extreme(value, greatest, frame, columns, steps)
    # The running values skip NaN and the rolling ones return it, so either
    # would order NaN its own way. Both read the numbers alone, and how many
    # NaN each frame holds decides the rest.
    var numbers = when(value.is_not_nan()).then(value).end()
    var best = _extreme(numbers, greatest, frame, columns, steps)
    var nan_rows = when(value.is_nan()).then(lit(True)).end()
    var nans = window_count(Optional[Expr](nan_rows^), frame, columns, steps)
    var has_nan = nans > _number(0)
    var nan = lit(Float64(FloatLiteral.nan)).cast(dtype)
    if greatest:
        return when(has_nan).then(nan).otherwise(best)
    return when(best.is_null() & has_nan).then(nan).otherwise(best)


def _extreme(
    value: Expr,
    greatest: Bool,
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) raises -> Expr:
    """The frame's least or greatest value, skipping nulls, for values
    without NaN. A frame that starts with the partition or ends with it
    reads a running value at its other edge."""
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
    var running = value.cum_min(reverse=True)
    if greatest:
        running = value.cum_max(reverse=True)
    var rest = steps.column(running.backward_fill().over(columns.partition))
    if frame.last == PARTITION_EDGE and frame.first == PEER_EDGE:
        return rest.first().over(columns.peers)
    # The best value from the frame's first row to the partition's last.
    var to_end = _row_at(
        rest,
        frame.first_offset,
        columns,
        Optional[Expr](rest.first().over(columns.partition)),
        Optional[Expr](),
    )
    if frame.last == PARTITION_EDGE:
        return to_end^
    if frame.first != ROW_EDGE or frame.last != ROW_EDGE:
        raise Error("a RANGE frame cannot start or end at a row offset")
    # Both edges are rows. Every frame that lies inside the partition has
    # `size` rows, and the best of the `size` rows ending at a row is a
    # rolling value, so a frame's answer is that value at its last row.
    # Near the partition's first row the rolling value covers fewer rows,
    # which are the rows such a frame has. A frame that runs past the
    # partition's last row is the case above.
    var size = frame.last_offset - frame.first_offset + 1
    var rolling = value.rolling_min(size, 1)
    if greatest:
        rolling = value.rolling_max(size, 1)
    var ending = steps.column(rolling.over(columns.partition))
    var at_last = _row_at(
        ending, frame.last_offset, columns, Optional[Expr](), Optional[Expr]()
    )
    var last = col(columns.row) + _number(frame.last_offset)
    return when(last <= col(columns.rows)).then(at_last).otherwise(to_end)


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


def _valid_row(
    value: Expr, columns: WindowColumns, reverse: Bool, mut steps: WindowSteps
) -> Tuple[Expr, Expr]:
    """For each row, the nearest value that is not null at or before it (at
    or after it with `reverse`), and the number of the row that value is in.
    Both are null where there is no such value."""
    var place = when(value.is_not_null()).then(col(columns.row)).end()
    if reverse:
        return (
            steps.column(value.backward_fill().over(columns.partition)),
            steps.column(place.backward_fill().over(columns.partition)),
        )
    return (
        steps.column(value.forward_fill().over(columns.partition)),
        steps.column(place.forward_fill().over(columns.partition)),
    )


def window_first_valid(
    value: Expr,
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) -> Expr:
    """The frame's first value that is not null; null if it has none."""
    # The first such value at or after the frame's first row is the answer
    # if its row is not past the frame's last.
    var next = _valid_row(value, columns, True, steps)
    var found: Expr
    var place: Expr
    if frame.first == PARTITION_EDGE:
        found = next[0].first().over(columns.partition)
        place = next[1].first().over(columns.partition)
    elif frame.first == PEER_EDGE:
        found = next[0].first().over(columns.peers)
        place = next[1].first().over(columns.peers)
    else:
        found = _row_at(
            next[0],
            frame.first_offset,
            columns,
            Optional[Expr](next[0].first().over(columns.partition)),
            Optional[Expr](),
        )
        place = _row_at(
            next[1],
            frame.first_offset,
            columns,
            Optional[Expr](next[1].first().over(columns.partition)),
            Optional[Expr](),
        )
    if frame.last == PARTITION_EDGE:
        return found^
    var last = col(columns.row) + _number(frame.last_offset)
    if frame.last == PEER_EDGE:
        last = col(columns.row).max().over(columns.peers)
    return when(place <= last).then(found).end()


def window_last_valid(
    value: Expr,
    frame: WindowFrame,
    columns: WindowColumns,
    mut steps: WindowSteps,
) -> Expr:
    """The frame's last value that is not null; null if it has none."""
    var previous = _valid_row(value, columns, False, steps)
    var found: Expr
    var place: Expr
    if frame.last == PARTITION_EDGE:
        found = previous[0].last().over(columns.partition)
        place = previous[1].last().over(columns.partition)
    elif frame.last == PEER_EDGE:
        found = previous[0].last().over(columns.peers)
        place = previous[1].last().over(columns.peers)
    else:
        found = _row_at(
            previous[0],
            frame.last_offset,
            columns,
            Optional[Expr](),
            Optional[Expr](previous[0].last().over(columns.partition)),
        )
        place = _row_at(
            previous[1],
            frame.last_offset,
            columns,
            Optional[Expr](),
            Optional[Expr](previous[1].last().over(columns.partition)),
        )
    if frame.first == PARTITION_EDGE:
        return found^
    var first = col(columns.row) + _number(frame.first_offset)
    if frame.first == PEER_EDGE:
        first = col(columns.row).min().over(columns.peers)
    return when(place >= first).then(found).end()


def window_nth(
    value: Expr, position: Int, frame: WindowFrame, columns: WindowColumns
) raises -> Expr:
    """The value at the frame's `position`th row, from 1; null if the frame
    has fewer rows."""
    if position < 1:
        raise Error("NTH_VALUE's position must be 1 or more")
    if frame.first == PEER_EDGE:
        # The frame's first row is then a different number of rows away for
        # each row, and no fixed shift reaches the one wanted (`keyed_from`
        # finds such frames).
        raise Error("NTH_VALUE needs a frame that starts at a row offset")
    var found = value.implode().list().get(position - 1).over(columns.partition)
    var target = _number(position)
    if frame.first == ROW_EDGE:
        # The frame starts `first_offset` rows after the current one, so
        # its nth row is a fixed number of rows away, unless the frame
        # would start before the partition: it then starts with it.
        var first = col(columns.row) + _number(frame.first_offset)
        var inside = _row_at(
            value,
            frame.first_offset + position - 1,
            columns,
            Optional[Expr](),
            Optional[Expr](),
        )
        var starts_inside = first >= _number(1)
        found = when(starts_inside).then(inside).otherwise(found)
        target = (
            when(starts_inside)
            .then(first + _number(position - 1))
            .otherwise(_number(position))
        )
    if frame.last == PARTITION_EDGE:
        return found^
    var last = col(columns.row) + _number(frame.last_offset)
    if frame.last == PEER_EDGE:
        last = col(columns.row).max().over(columns.peers)
    return when(last >= target).then(found).end()


def window_shift(
    value: Expr,
    offset: Int,
    fill: Optional[Expr],
    columns: WindowColumns,
    ignore_nulls: Bool = False,
) -> Expr:
    """LAG for a positive offset and LEAD for a negative one: the value that
    many rows earlier in the partition, or `fill` (else null) if there is no
    such row. With `ignore_nulls` only rows whose value is not null are
    counted, so the result is null only where there are too few of them."""
    if ignore_nulls and offset != 0:
        var valid = value.shift(offset, ignore_nulls=True).over(
            columns.partition
        )
        if not fill:
            return valid^
        return when(valid.is_not_null()).then(valid).otherwise(fill.value())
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


@fieldwise_init
struct KeyedFrame(Copyable):
    """A frame whose edges are measured in values of `key`, within which
    the rows of a partition are in order. Edges are written as
    `Expr._range_frame` takes them: "u" for UNBOUNDED, else "-" (PRECEDING)
    or "+" (FOLLOWING) and an amount, so CURRENT ROW is "+0"."""

    var key: Expr
    var first: String
    var last: String
    var descending: Bool


def _over_keyed(
    value: Expr,
    function: String,
    frame: KeyedFrame,
    columns: WindowColumns,
    position: Int = 0,
    quantile: Float64 = 0.5,
) -> Expr:
    return value._range_frame(
        frame.key,
        function,
        frame.first,
        frame.last,
        frame.descending,
        position,
        quantile,
    ).over(columns.partition)


def keyed_count(
    value: Optional[Expr], frame: KeyedFrame, columns: WindowColumns
) -> Expr:
    """The frame's count of values that are not null, or of rows without
    `value`."""
    if value:
        return _over_keyed(value.value(), "count", frame, columns)
    return _over_keyed(frame.key, "count_rows", frame, columns)


def keyed_sum(value: Expr, frame: KeyedFrame, columns: WindowColumns) -> Expr:
    """The frame's sum, skipping nulls; null for a frame without values."""
    return _over_keyed(value, "sum", frame, columns)


def keyed_mean(value: Expr, frame: KeyedFrame, columns: WindowColumns) -> Expr:
    return _over_keyed(value, "mean", frame, columns)


def keyed_extreme(
    value: Expr,
    greatest: Bool,
    dtype: DataType,
    frame: KeyedFrame,
    columns: WindowColumns,
) -> Expr:
    """The frame's least or greatest value, skipping nulls, with NaN ordered
    above every number as `window_extreme` orders it."""
    var function = String("max") if greatest else String("min")
    if not dtype.is_float():
        return _over_keyed(value, function, frame, columns)
    var numbers = when(value.is_not_nan()).then(value).end()
    var best = _over_keyed(numbers, function, frame, columns)
    var nan_rows = when(value.is_nan()).then(lit(True)).end()
    var has_nan = keyed_count(
        Optional[Expr](nan_rows^), frame, columns
    ) > _number(0)
    var nan = lit(Float64(FloatLiteral.nan)).cast(dtype)
    if greatest:
        return when(has_nan).then(nan).otherwise(best)
    return when(best.is_null() & has_nan).then(nan).otherwise(best)


def keyed_value(
    value: Expr,
    function: String,
    frame: KeyedFrame,
    columns: WindowColumns,
    position: Int = 0,
) -> Expr:
    """The value at a row of the frame: "first", "last" or "nth" (the
    `position`th, from 1), or with "_valid" after the name the same among
    the frame's values that are not null. Null where there is no such
    row."""
    return _over_keyed(value, function, frame, columns, position)


def keyed_moment(
    value: Expr,
    function: String,
    ddof: Int,
    frame: KeyedFrame,
    columns: WindowColumns,
) -> Expr:
    """The frame's standard deviation ("std") or variance ("var") of the
    values that are not null, as Float64, dividing by their count less
    `ddof`; null where that leaves no more than zero."""
    return _over_keyed(value, function, frame, columns, ddof)


def keyed_quantile(
    value: Expr,
    function: String,
    quantile: Float64,
    frame: KeyedFrame,
    columns: WindowColumns,
) -> Expr:
    """The frame's `quantile` of the values that are not null, interpolated
    between the two nearest ("quantile_cont") or the frame's value at that
    place ("quantile_disc"); null for a frame without values."""
    return _over_keyed(value, function, frame, columns, 0, quantile)


def peer_groups(columns: WindowColumns, mut steps: WindowSteps) raises -> Expr:
    """Each row's group of peers, numbered from 1 in its partition: a frame
    edge n groups before the current row's is n below its number."""
    var groups = window_ranking("dense_rank", 1, columns, steps)
    steps.later()
    return steps.column(groups)


def keyed_from(
    frame: WindowFrame, columns: WindowColumns, mut steps: WindowSteps
) raises -> KeyedFrame:
    """`frame` measured in row numbers, when an edge is a number of rows,
    or else in groups of peers."""
    var key: Expr
    if frame.first == ROW_EDGE or frame.last == ROW_EDGE:
        key = col(columns.row)
    else:
        key = peer_groups(columns, steps)
    return KeyedFrame(
        key^,
        _keyed_edge(frame.first, frame.first_offset),
        _keyed_edge(frame.last, frame.last_offset),
        False,
    )


def _keyed_edge(kind: Int, offset: Int) -> String:
    if kind == PARTITION_EDGE:
        return "u"
    return ("-" if offset < 0 else "+") + String(abs(offset))
