"""`Expr.rolling`: an aggregation of each row's duration window, as a value
per row.

The windows are those of `DataFrame.rolling`, which runs here over the
columns the aggregation reads. The index must already be in order within
each partition, so a window's result belongs to the row at the same
position.
"""
from dataframe.expr import (
    ROLLING_INDEX,
    Expr,
    Node,
    decode_nodes,
    split_names,
)
from dataframe.planning.node_builders import _rolling_window_node
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.storage.nested import StructColumn
from dataframe.window import _contiguous

# The partition of each row, and the result's column.
comptime _PARTITION = "\x1fpartition"
comptime _VALUE = "\x1fvalue"


def rolling_agg(node: Node, input: Series, ids: List[Int]) raises -> Series:
    """Evaluate a ROLLING_AGG node over its struct `input`, with windows
    inside each partition `ids` gives (none: one partition)."""
    from dataframe.frame import DataFrame
    from dataframe.query_execution.time_window_sink import time_window

    var n = len(input)
    var parts = _contiguous(n, ids)
    var laid_out = (
        input.take(parts.order) if len(parts.order) > 0 else input.rechunk()
    )
    var columns = List[Series]()
    ref fields = laid_out._data[StructColumn]
    for k in range(fields.field_count()):
        columns.append(fields.field(k))
    _check_index(columns[0], parts.starts)
    var keys = List[String]()
    if len(parts.starts) > 2:
        var partition = List[Int64](capacity=n)
        for p in range(len(parts.starts) - 1):
            for _ in range(parts.starts[p], parts.starts[p + 1]):
                partition.append(Int64(p))
        columns.append(Series(_PARTITION, Column[Int64](partition^)))
        keys.append(_PARTITION)
    var window = split_names(node.text2)
    var plan = _rolling_window_node(
        ROLLING_INDEX, keys, window[0], window[1], window[2]
    )
    plan.set_window_aggregations([Expr(decode_nodes(node.text), _VALUE)], 1024)
    # One row per input row: partitions in order of first appearance, which
    # is the order they are laid out in, and each one's rows in index order.
    var result = (
        time_window(DataFrame(columns^, height=n), plan)
        .column(_VALUE)
        .renamed("")
    )
    if len(parts.order) == 0:
        return result^
    var inverse = List[Int](length=n, fill=0)
    for k in range(n):
        inverse[parts.order[k]] = k
    return result.take(inverse)


def _check_index(index: Series, starts: List[Int]) raises:
    """Raise unless `index` ascends without nulls in each row range."""
    if index.null_count() > 0:
        raise Error("the index of rolling contains nulls")
    var times = index.rechunk()
    ref values = times._data[Column[Int64]]
    for p in range(len(starts) - 1):
        for row in range(starts[p] + 1, starts[p + 1]):
            if values._get(row) < values._get(row - 1):
                raise Error(
                    "the index of rolling is not sorted; sort by it first"
                )
