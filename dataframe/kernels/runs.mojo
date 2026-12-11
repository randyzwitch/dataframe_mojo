"""Runs of equal values (rle, rle_id) and local extremes (peak_max,
peak_min), over one column or partition in row order."""
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.kernels.binary import validity
from dataframe.kernels.canonical_labels import canonical_labels
from dataframe.kernels.hashing import encode_rows
from dataframe.kernels.partition import encode_partitioned
from dataframe.parallel import worker_count
from dataframe.series import Series
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.storage.nested import StructColumn


def distinct_keys(input: Series) raises -> List[Series]:
    """Key columns under which two rows encode alike exactly when their
    values are equal: a null equals only a null, every NaN is one value and
    -0.0 equals 0.0 (`encode_rows`). A struct compares field by field, with
    the fields of a null struct read as null and the struct's own validity
    as one more key."""
    var keys = List[Series]()
    if input.dtype().is_struct():
        var structs = input.struct_column()
        var picks = List[Int]()
        if input.null_count() > 0:
            for row in range(len(input)):
                picks.append(row if structs._valid(row) else -1)
        for k in range(structs.field_count()):
            var field = structs.field(k)
            if len(picks) > 0:
                field = field.take_or_null(picks)
            keys.append(canonical_labels(field))
        keys.append(Series("", BoolColumn(structs.validity())))
    else:
        keys.append(canonical_labels(input))
    return keys^


def value_ids(input: Series) raises -> List[Int]:
    """A dense id per row, equal for equal values (see `distinct_keys`)."""
    var keys = distinct_keys(input)
    var workers = worker_count(len(input))
    var encoded = encode_partitioned(
        keys, workers, nulls_equal=True
    ) if workers > 1 else encode_rows(keys, nulls_equal=True)
    return encoded.ids.copy()


def run_starts(input: Series) raises -> List[Int]:
    """The first row of each run of equal values, in row order. Consecutive
    nulls form one run, as do consecutive NaN."""
    var ids = value_ids(input)
    var starts = List[Int]()
    for row in range(len(ids)):
        if row == 0 or ids[row] != ids[row - 1]:
            starts.append(row)
    return starts^


def rle(input: Series) raises -> Series:
    """One row per run of equal values: a struct of the run's length
    (`len`, UInt32) and its first value (`value`)."""
    var flat = input.rechunk() if input.is_chunked() else input.copy()
    var starts = run_starts(flat)
    var lengths = List[UInt32](capacity=len(starts))
    for k in range(len(starts)):
        var end = starts[k + 1] if k + 1 < len(starts) else len(flat)
        lengths.append(UInt32(end - starts[k]))
    var values = flat.take(starts).rename("value")
    return Series(
        "",
        StructColumn(
            [Series("len", Column[UInt32](lengths^)), values^],
        ),
    )


def rle_ids(input: Series, partitions: List[List[Int]]) raises -> Series:
    """A UInt32 run number per row, counted from 0 within each partition
    (its rows in order): it goes up by one at every row whose value differs
    from the row before it. Never null."""
    var flat = input.rechunk() if input.is_chunked() else input.copy()
    var ids = value_ids(flat)
    var out = List[UInt32](length=len(flat), fill=0)
    for rows in partitions:
        var run = UInt32(0)
        for k in range(len(rows)):
            var row = rows[k]
            if k > 0 and ids[row] != ids[rows[k - 1]]:
                run += 1
            out[row] = run
    return Series("", Column[UInt32](out^))


def _beats[D: DType](maximum: Bool, a: Scalar[D], b: Scalar[D]) -> Bool:
    """Whether `a` is above `b` (below it unless `maximum`), NaN being the
    largest value and equal to itself."""
    comptime if D.is_floating_point():
        var a_nan = a != a
        var b_nan = b != b
        if a_nan or b_nan:
            return (a_nan and not b_nan) if maximum else (
                b_nan and not a_nan
            )
    return a > b if maximum else a < b


def _peaks[
    D: DType
](
    column: Column[Scalar[D]],
    partitions: List[List[Int]],
    maximum: Bool,
) -> Tuple[List[Bool], List[Bool]]:
    """Values and validity of `peaks` for one numeric storage type."""
    var n = len(column)
    var values = List[Bool](length=n, fill=False)
    var valid = List[Bool](length=n, fill=True)
    var zero = Scalar[D](0)
    for rows in partitions:
        var m = len(rows)
        for k in range(m):
            var row = rows[k]
            if not column._valid(row):
                valid[row] = False
                continue
            var x = column._get(row)
            # Each side is true, false or unknown (a null neighbour); the
            # result is their AND, false if either side is false.
            var left_known = True
            var left = True
            if k > 0:
                var before = rows[k - 1]
                if column._valid(before):
                    left = _beats[D](maximum, x, column._get(before))
                else:
                    left_known = False
            else:
                left = _beats[D](maximum, x, zero)
            var right_known = True
            var right = True
            if k + 1 < m:
                var after = rows[k + 1]
                if column._valid(after):
                    right = _beats[D](maximum, x, column._get(after))
                else:
                    right_known = False
            else:
                right = _beats[D](maximum, x, zero)
            if (left_known and not left) or (right_known and not right):
                continue
            if left_known and right_known:
                values[row] = True
            else:
                valid[row] = False
    return (values^, valid^)


def peaks(
    input: Series, partitions: List[List[Int]], maximum: Bool
) raises -> Series:
    """Whether each value is a local maximum (`maximum`) or minimum: greater
    (less) than the value before it and the value after it within its
    partition. A row at either end of a partition compares with 0 in place
    of the missing neighbour. NaN is the largest value. A null value is
    null, and so is a row whose comparison with a null neighbour decides the
    answer; a comparison that fails on the other side still gives false.
    Bool reads as 0 and 1; decimals compare by their stored integers."""
    var flat = input.rechunk() if input.is_chunked() else input.copy()
    if flat.dtype() == DataType.BOOL:
        flat = flat.cast(DataType.INT8)
    var result = Tuple[List[Bool], List[Bool]](List[Bool](), List[Bool]())
    var found = False
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if not found and flat._data.isa[Column[Scalar[D]]]():
            result = _peaks[D](
                flat._data[Column[Scalar[D]]], partitions, maximum
            )
            found = True
    if not found:
        raise Error(
            ("peak_max" if maximum else "peak_min")
            + " requires a numeric expression, found "
            + input.dtype().name()
        )
    var any_null = False
    for v in result[1]:
        if not v:
            any_null = True
            break
    if any_null:
        return Series("", BoolColumn(result[0], result[1]))
    return Series("", BoolColumn(result[0]))
