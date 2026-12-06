"""Indicator columns: one UInt8 column per distinct value of a column,
holding 1 on the rows that have the value and 0 elsewhere.

The column's rows are encoded to dense value ids first (every NaN is one
value, -0.0 equals 0.0 and a null is one value of its own, as grouping
defines equality). The output is then a scatter: every indicator column
starts as zeros and each row writes a single 1, into the column of its own
id. Rows split into contiguous ranges, one task each; a task zeroes and
fills its range of every column, so no two tasks write the same byte.
"""
from std.memory import Pointer

from dataframe.kernels.hashing import RowKeys, encode_rows
from dataframe.kernels.partition import encode_partitioned
from dataframe.parallel import Job, partitions, run_jobs, worker_count
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn
from dataframe.value import AnyValue


struct _IndicatorJob(Job):
    """Rows [first, last) of every indicator column: zeros, then a 1 in
    the column of each row's value id (`slots[id]`, -1 for a value that
    gets no column)."""

    var columns: Int
    var ids: Int
    var slots: Int
    var first: Int
    var last: Int

    def __init__(
        out self, columns: Int, ids: Int, slots: Int, first: Int, last: Int
    ):
        self.columns = columns
        self.ids = ids
        self.slots = slots
        self.first = first
        self.last = last

    def run(mut self) raises:
        ref columns = Pointer[List[List[UInt8]], MutAnyOrigin](
            unsafe_from_address=self.columns
        )[]
        var ids = Pointer[List[Int], MutAnyOrigin](
            unsafe_from_address=self.ids
        )[].unsafe_ptr()
        var slots = Pointer[List[Int], MutAnyOrigin](
            unsafe_from_address=self.slots
        )[].unsafe_ptr()
        for k in range(len(columns)):
            var out = columns[k].unsafe_ptr()
            for i in range(self.first, self.last):
                out[unsafe_offset=i] = 0
        for i in range(self.first, self.last):
            var slot = slots[unsafe_offset=ids[unsafe_offset=i]]
            if slot >= 0:
                columns[slot].unsafe_ptr()[unsafe_offset=i] = 1


def indicator_columns(
    column: Series, separator: String, drop_first: Bool, drop_nulls: Bool
) raises -> List[Series]:
    """One UInt8 column per distinct value of `column`, named
    `{name}{separator}{value}` (a null value reads as "null"), in byte
    order of those names.

    `drop_first` leaves out the column of the first non-null value in row
    order; `drop_nulls` leaves out the column of the null value."""
    var n = len(column)
    var workers = worker_count(n)
    var keys: RowKeys
    if workers > 1:
        # Ids come in no set order here, but each id's representative is
        # its first row, which is all the row order this needs.
        keys = encode_partitioned([column.copy()], workers, nulls_equal=True)
    else:
        keys = encode_rows([column.copy()], nulls_equal=True)
    var count = keys.count()
    var values = List[AnyValue](capacity=count)
    for g in range(count):
        values.append(column.get(keys.representatives[g]))
    var first_valid = -1
    for g in range(count):
        if not values[g].is_null() and (
            first_valid < 0
            or keys.representatives[g] < keys.representatives[first_valid]
        ):
            first_valid = g
    var kept = List[Int]()
    var labels = List[String]()
    for g in range(count):
        if drop_nulls and values[g].is_null():
            continue
        if drop_first and g == first_valid:
            continue
        kept.append(g)
        labels.append(column.name() + separator + String(values[g]))
    var order = Series("", StringColumn(labels)).arg_sort()
    var slots = List[Int](length=count, fill=-1)
    for k in range(len(order)):
        slots[kept[order[k]]] = k
    var buffers = List[List[UInt8]](capacity=len(order))
    for _ in range(len(order)):
        buffers.append(List[UInt8](unsafe_uninit_length=n))
    if len(order) > 0 and n > 0:
        var bounds = partitions(n, workers, 64)
        var jobs = List[_IndicatorJob](capacity=workers)
        for w in range(workers):
            if bounds[w + 1] > bounds[w]:
                jobs.append(
                    _IndicatorJob(
                        Int(Pointer(to=buffers)),
                        Int(Pointer(to=keys.ids)),
                        Int(Pointer(to=slots)),
                        bounds[w],
                        bounds[w + 1],
                    )
                )
        run_jobs(jobs)
    _ = keys^
    _ = slots^
    var out = List[Series](capacity=len(order))
    for k in range(len(order)):
        var bytes = List[UInt8]()
        swap(bytes, buffers[k])
        out.append(Series(labels[order[k]], Column[UInt8](bytes^)))
    return out^
