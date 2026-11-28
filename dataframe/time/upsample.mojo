"""Upsampling: one row per step of a regular time grid.

Each group's grid runs from its first time through its last, every
`every` (a calendar step such as "1mo" counts from the first time, so
month ends do not drift). The output row of a grid time is the input row
at that time, or, when no row has it, a new row with nulls outside the
group keys and the time column. Rows whose time is not on the grid are
left out, and several rows at one grid time are all kept.

The time column must be ascending within each group. Nulls may lead a
group (they are left out, as no grid time is null); a null after a time,
or a time earlier than the one before it, raises.

The work is in two parts. Here each output row is mapped to the input row
it reads (or to none) and given its time and group; the rows are then
gathered column by column, as rounds of tasks of the plan's schedule
(`RowOrderSink`).
"""
from dataframe.aggregation.keys import _group_keys
from dataframe.dtype import DataType
from dataframe.frame import DataFrame
from dataframe.kernels.hashing import encode_rows
from dataframe.kernels.partition import encode_partitioned
from dataframe.kernels.temporal import time_grid
from dataframe.parallel import worker_count
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.time.temporal import parse_interval


struct UpsampledRows(Movable):
    """Each output row's input row (-1: a new row), time, and the first
    row of its group (where its group key values are read)."""

    var order: List[Int]
    var times: List[Int64]
    var key_rows: List[Int]

    def __init__(out self):
        self.order = List[Int]()
        self.times = List[Int64]()
        self.key_rows = List[Int]()


def _integer_index(dtype: DataType) -> Bool:
    return (
        dtype == DataType.INT32
        or dtype == DataType.INT64
        or dtype == DataType.UINT32
        or dtype == DataType.UINT64
    )


def _integer_step(every: String) raises -> Int64:
    """The step of an integer time column: a positive count of index units
    written with an `i` ("3i")."""
    var bytes = every.as_bytes()
    var digits = len(bytes) - 1
    if digits < 1 or bytes[digits] != 105:
        raise Error(
            "upsample: an integer time column needs `every` in index units,"
            " such as '2i'; found '" + every + "'"
        )
    var step = Int64(0)
    for k in range(digits):
        var b = bytes[k]
        if b < 48 or b > 57 or step > Int64.MAX // 10 - 9:
            raise Error("upsample: invalid `every` '" + every + "'")
        step = step * 10 + Int64(b - 48)
    if step <= 0:
        raise Error("upsample: `every` must be positive; found '" + every + "'")
    return step


def check_upsample(
    schema: DataFrame,
    time_column: String,
    every: String,
    group_by: List[String],
) raises:
    """Raise on arguments `upsample` cannot run with over a frame of this
    schema; the rows (order, nulls) are checked when it runs."""
    var dtype = schema.column(time_column).dtype()
    if _integer_index(dtype):
        _ = _integer_step(every)
    elif dtype.is_date() or dtype.is_datetime():
        var step = parse_interval(every)
        if (
            step[0] < 0
            or step[1] < 0
            or step[2] < 0
            or (step[0] == 0 and step[1] == 0 and step[2] == 0)
        ):
            raise Error(
                "upsample: `every` must be positive; found '" + every + "'"
            )
        if dtype.is_date() and step[2] != 0:
            raise Error(
                "upsample: a Date column steps by whole days, weeks, months"
                " or years; found '" + every + "' (cast to Datetime first)"
            )
    else:
        raise Error(
            "upsample needs a Date, Datetime, Int32, Int64, UInt32 or UInt64"
            " time column; "
            + time_column
            + " is "
            + dtype.name()
        )
    var seen = List[String]()
    for name in group_by:
        _ = schema.column(name)
        if name == time_column:
            raise Error("upsample: the time column cannot be a group_by key")
        if name in seen:
            raise Error("upsample: group_by key listed twice: " + name)
        seen.append(name)


def _group_order(
    input: DataFrame, group_by: List[String]
) raises -> Tuple[List[Int], List[Int]]:
    """Each row's group, numbered in order of first appearance, and each
    group's first row."""
    var n = input.height()
    if len(group_by) == 0:
        var first = List[Int]()
        if n > 0:
            first.append(0)
        return (List[Int](length=n, fill=0), first^)
    var columns = List[Series](capacity=len(group_by))
    for name in group_by:
        columns.append(input.column(name))
    var keys = _group_keys(columns)
    var workers = worker_count(n)
    if workers <= 1:
        var encoded = encode_rows(keys, nulls_equal=True)
        return (encoded.ids.copy(), encoded.representatives.copy())
    # Ids from the parallel encoder come in no set order; renumber them
    # by first row, which each id's representative is.
    var encoded = encode_partitioned(keys, workers, nulls_equal=True)
    var firsts = List[Int](length=n, fill=-1)
    for g in range(encoded.count()):
        firsts[encoded.representatives[g]] = g
    var rank = List[Int](length=encoded.count(), fill=0)
    var representatives = List[Int](capacity=encoded.count())
    for row in range(n):
        if firsts[row] >= 0:
            rank[firsts[row]] = len(representatives)
            representatives.append(row)
    var ids = encoded^.into_ids()
    for row in range(n):
        ids[row] = rank[ids[row]]
    return (ids^, representatives^)


def upsampled_rows(
    input: DataFrame,
    time_column: String,
    every: String,
    group_by: List[String],
) raises -> UpsampledRows:
    """The output rows of `upsample` (see the module docstring): groups in
    order of first appearance, each group's grid in time order."""
    check_upsample(input, time_column, every, group_by)
    var out = UpsampledRows()
    var n = input.height()
    if n == 0:
        return out^
    var index = input.column(time_column).rechunk()
    var dtype = index.dtype()
    var integer = _integer_index(dtype)
    var step = _integer_step(every) if integer else Int64(0)
    if integer and dtype != DataType.INT64:
        index = index.cast(DataType.INT64)
    ref times = index._data[Column[Int64]]
    var grouping = _group_order(input, group_by)
    ref ids = grouping[0]
    ref representatives = grouping[1]
    var count = len(representatives)
    # Rows bucketed by group, each group's rows in row order.
    var starts = List[Int](length=count + 1, fill=0)
    for row in range(n):
        starts[ids[row] + 1] += 1
    for g in range(count):
        starts[g + 1] += starts[g]
    var rows = List[Int](length=n, fill=0)
    var next = starts.copy()
    for row in range(n):
        var g = ids[row]
        rows[next[g]] = row
        next[g] += 1
    out.order = List[Int](capacity=n)
    out.times = List[Int64](capacity=n)
    out.key_rows = List[Int](capacity=n)
    for g in range(count):
        var start = starts[g]
        var end = starts[g + 1]
        while start < end and not times._valid(rows[start]):
            start += 1
        if start == end:
            raise Error(
                "upsample: a group's time column "
                + time_column
                + " is all null"
            )
        for k in range(start + 1, end):
            if not times._valid(rows[k]) or times._get(rows[k]) < times._get(
                rows[k - 1]
            ):
                raise Error(
                    "upsample: time column "
                    + time_column
                    + " must be sorted ascending"
                    + (" within each group" if len(group_by) > 0 else "")
                )
        var first = times._get(rows[start])
        var last = times._get(rows[end - 1])
        var grid: List[Int64]
        if integer:
            grid = List[Int64](capacity=Int((last - first) // step) + 1)
            var t = first
            while t <= last:
                grid.append(t)
                if t > Int64.MAX - step:
                    break
                t += step
        else:
            grid = time_grid(first, last, every, dtype)
        var key_row = representatives[g]
        var at = start
        for t in grid:
            while at < end and times._get(rows[at]) < t:
                at += 1
            if at < end and times._get(rows[at]) == t:
                while at < end and times._get(rows[at]) == t:
                    out.order.append(rows[at])
                    out.times.append(t)
                    out.key_rows.append(key_row)
                    at += 1
            else:
                out.order.append(-1)
                out.times.append(t)
                out.key_rows.append(key_row)
    _ = index^
    return out^


def upsampled_time(source: Series, var times: List[Int64]) raises -> Series:
    """The output time column: `times` in the type and name of `source`."""
    var column = Series(source.name(), Column[Int64](times^))
    if source.dtype().is_date() or source.dtype().is_datetime():
        return column.with_dtype(source.dtype())
    return column.cast(source.dtype())
