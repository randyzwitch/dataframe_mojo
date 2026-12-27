"""Indicator columns: one UInt8 column per distinct value of a column,
holding 1 on the rows that have the value and 0 elsewhere.

The column's rows are encoded to dense value ids first (every NaN is one
value, -0.0 equals 0.0 and a null is one value of its own, as grouping
defines equality). The output is then a scatter: every indicator column
starts as zeros and each row writes a single 1, into the column of its own
id. Rows split into contiguous ranges, one task each; a task zeroes and
fills its range of every column, so no two tasks write the same byte.

The output holds one byte for every row and distinct value, so its size is
the product of two counts that are each modest alone: a million rows of
ten thousand values is 10 GB. Once the values are counted the size is
known exactly, so it is reserved against the memory limit before any
indicator column is allocated; an output that does not fit raises there,
holding nothing, rather than part-way through the allocations.
"""
from std.memory import Pointer

from dataframe.kernels.hashing import RowKeys, encode_rows
from dataframe.kernels.partition import encode_partitioned
from dataframe.parallel import Job, partitions, run_jobs, worker_count
from dataframe.series import Series
from dataframe.storage.allocation import MemoryReservation
from dataframe.storage.column import Column
from dataframe.storage.memory_limit import format_bytes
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


def indicator_bytes(rows: Int, values: Int) raises -> Int:
    """The bytes of `values` indicator columns of `rows` rows: one byte
    each. Raises when the product is more than an Int holds, which no
    memory can either."""
    if values > 0 and rows > Int.max // values:
        raise Error(
            "out of memory: "
            + String(rows)
            + " rows of "
            + String(values)
            + " indicator columns is more bytes than can be addressed"
        )
    return rows * values


def _reserve_indicators(
    name: String, rows: Int, values: Int
) raises -> MemoryReservation:
    """Count the indicator columns' bytes toward the memory limit before
    they are allocated, or raise when they do not fit, saying what the
    encoding needs and what holds the same information in less."""
    var bytes = indicator_bytes(rows, values)
    try:
        return MemoryReservation(bytes)
    except e:
        raise Error(
            String(e)
            + " to_dummies of column "
            + name
            + " needs "
            + format_bytes(bytes)
            + ": one byte for each of "
            + String(rows)
            + " rows and "
            + String(values)
            + " distinct values. Integer codes hold the same information"
            " in one value per row: cast the column to"
            " DataType.CATEGORICAL, or encode fewer rows or a column of"
            " fewer distinct values."
        )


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
    # How many values get a column is known from the counts alone: every
    # null is one value, left out by `drop_nulls`, and `drop_first` leaves
    # out one value when any is not null. Every buffer below is written in
    # full, so all of the output's bytes become resident before any of
    # them is a column the limit counts: they are reserved here, before
    # the values' names or any of the output is made.
    var null_values = 1 if column.null_count() > 0 else 0
    var retained = count
    if drop_nulls:
        retained -= null_values
    if drop_first and count > null_values:
        retained -= 1
    var reservation = _reserve_indicators(column.name(), n, retained)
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
    # Each column counts its own buffer from here on.
    _ = reservation^
    var out = List[Series](capacity=len(order))
    for k in range(len(order)):
        var bytes = List[UInt8]()
        swap(bytes, buffers[k])
        out.append(Series(labels[order[k]], Column[UInt8](bytes^)))
    return out^
