"""Runs of equal values (rle, rle_id) and local extremes (peak_max,
peak_min), over one column or partition in row order."""
from std.memory import Pointer, unsafe_memcmp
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
from dataframe.storage.string import StringColumn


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


def _numeric_changes[
    D: DType
](column: Column[Scalar[D]], before: List[Int]) -> List[Bool]:
    """Whether each row's stored number differs from the one in the row
    `before` names for it (the row above when `before` is empty); true
    for a row with none before it. Equal as values: IEEE equality has
    -0.0 equal to 0.0 already, and every NaN equals every NaN. Validity
    is not read here (`_changes` settles null rows)."""
    var n = len(column)
    var changes = List[Bool](unsafe_uninit_length=n)
    var out = changes.unsafe_ptr()
    var values = column._ptr()
    var adjacent = len(before) == 0
    var prior = before.unsafe_ptr()
    for i in range(n):
        var j = i - 1 if adjacent else prior[unsafe_offset=i]
        if j < 0:
            out[unsafe_offset=i] = True
            continue
        var a = values[unsafe_offset=i]
        var b = values[unsafe_offset=j]
        var same = a == b
        comptime if D.is_floating_point():
            same = same or (a != a and b != b)
        out[unsafe_offset=i] = not same
    return changes^


def _bool_changes(column: BoolColumn, before: List[Int]) -> List[Bool]:
    """`_numeric_changes` for Booleans."""
    var n = len(column)
    var changes = List[Bool](unsafe_uninit_length=n)
    var adjacent = len(before) == 0
    for i in range(n):
        var j = i - 1 if adjacent else before[i]
        changes[i] = j < 0 or column._get(i) != column._get(j)
    return changes^


def _same_bytes(a: Int, b: Int, length: Int) -> Bool:
    """Whether `length` bytes at two addresses are the same."""
    return (
        length == 0
        or unsafe_memcmp(
            Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=a),
            Pointer[UInt8, ImmAnyOrigin](unsafe_from_address=b),
            length,
        )
        == 0
    )


def _string_changes(column: StringColumn, before: List[Int]) -> List[Bool]:
    """`_numeric_changes` for strings and binary values, equal when their
    bytes are. The column's buffers are read through pointers taken once.
    Lengths are compared first, then the bytes a word at a time, so equal
    neighbours with long values cost a few instructions per eight bytes.
    A row held as a view carries its length and first four bytes in its
    descriptor, and a short value all of its bytes: most neighbours that
    differ are told apart without reading the value's bytes at all."""
    var n = len(column)
    var changes = List[Bool](unsafe_uninit_length=n)
    var out = changes.unsafe_ptr()
    var adjacent = len(before) == 0
    var prior = before.unsafe_ptr()
    if column._is_view_storage():
        ref views = column._view_storage.value()
        var base = column._offset
        for i in range(n):
            var j = i - 1 if adjacent else prior[unsafe_offset=i]
            if j < 0:
                out[unsafe_offset=i] = True
                continue
            var a = views._view_unchecked(base + i)
            var b = views._view_unchecked(base + j)
            var differs: Bool
            if a.length != b.length or a.prefix != b.prefix:
                differs = True
            elif a.is_inline():
                # The rest of a short value's bytes fill these two words.
                differs = a.buffer_index != b.buffer_index or (
                    a.offset != b.offset
                )
            else:
                var x = views._get_unchecked(base + i).as_bytes()
                var y = views._get_unchecked(base + j).as_bytes()
                differs = not _same_bytes(
                    Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), len(x)
                )
            out[unsafe_offset=i] = differs
        return changes^
    var offsets = column._offsets[].unsafe_ptr().unsafe_offset(column._offset)
    var bytes = Int(column._bytes[].unsafe_ptr())
    for i in range(n):
        var j = i - 1 if adjacent else prior[unsafe_offset=i]
        if j < 0:
            out[unsafe_offset=i] = True
            continue
        var start = Int(offsets[unsafe_offset=i])
        var length = Int(offsets[unsafe_offset=i + 1]) - start
        var other = Int(offsets[unsafe_offset=j])
        out[unsafe_offset=i] = length != Int(
            offsets[unsafe_offset=j + 1]
        ) - other or not _same_bytes(bytes + start, bytes + other, length)
    return changes^


def _changes(input: Series, before: List[Int]) raises -> Optional[List[Bool]]:
    """Whether each row's value differs from that of the row `before`
    names for it (-1 for none; empty `before`: the row above), by
    comparing the two rows' stored values. A run ends where a row differs
    from the one before it, so finding runs needs only this comparison of
    neighbours: no hash of any row and no table of the distinct values.
    Equality is `distinct_keys`': a null equals only a null, every NaN is
    one value and -0.0 equals 0.0. A row with none before it differs.

    For numbers (decimals and temporal values by their stored integers),
    Booleans, strings, binary and categoricals (by the first code of each
    label). None for a struct or list, compared through `value_ids`."""
    if input.dtype().is_nested():
        return None
    var keys = canonical_labels(input)
    if keys.is_chunked():
        keys = keys.rechunk()
    var n = len(keys)
    var adjacent = len(before) == 0
    var changes = List[Bool]()
    var found = False
    if keys.is_constant():
        # One value in every row: only a row with none before it differs.
        changes = List[Bool](length=n, fill=False)
        for i in range(n):
            if (i - 1 if adjacent else before[i]) < 0:
                changes[i] = True
        return Optional(changes^)
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if not found and keys._data.isa[Column[Scalar[D]]]():
            changes = _numeric_changes[D](keys._data[Column[Scalar[D]]], before)
            found = True
    if not found and keys._data.isa[BoolColumn]():
        changes = _bool_changes(keys._data[BoolColumn], before)
        found = True
    if not found and keys._data.isa[StringColumn]():
        changes = _string_changes(keys._data[StringColumn], before)
        found = True
    if not found:
        return None
    if keys.null_count() > 0:
        # What is stored under a null is not a value: two nulls are equal,
        # and a null differs from any value.
        var valid = validity(keys)
        for i in range(n):
            var j = i - 1 if adjacent else before[i]
            if j < 0:
                continue
            if valid[i] != valid[j]:
                changes[i] = True
            elif not valid[i]:
                changes[i] = False
    return Optional(changes^)


def run_starts(input: Series) raises -> List[Int]:
    """The first row of each run of equal values, in row order. Consecutive
    nulls form one run, as do consecutive NaN."""
    var starts = List[Int]()
    var changes = _changes(input, List[Int]())
    if changes:
        ref differs = changes.value()
        for row in range(len(differs)):
            if differs[row]:
                starts.append(row)
        return starts^
    var ids = value_ids(input)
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


def _row_before(n: Int, partitions: List[List[Int]]) -> List[Int]:
    """For each of `n` rows, the row before it in its partition (-1 for a
    partition's first row); empty when the partitions are every row in
    order as one, where that is the row above."""
    if len(partitions) == 1 and len(partitions[0]) == n:
        var in_order = True
        for k in range(n):
            if partitions[0][k] != k:
                in_order = False
                break
        if in_order and n > 0:
            return List[Int]()
    var before = List[Int](length=n, fill=-1)
    for rows in partitions:
        for k in range(1, len(rows)):
            before[rows[k]] = rows[k - 1]
    return before^


def rle_ids(input: Series, partitions: List[List[Int]]) raises -> Series:
    """A UInt32 run number per row, counted from 0 within each partition
    (its rows in order): it goes up by one at every row whose value differs
    from the row before it. Never null."""
    var flat = input.rechunk() if input.is_chunked() else input.copy()
    var out = List[UInt32](length=len(flat), fill=0)
    var changes = _changes(flat, _row_before(len(flat), partitions))
    if changes:
        ref differs = changes.value()
        for rows in partitions:
            var run = UInt32(0)
            for k in range(len(rows)):
                var row = rows[k]
                if k > 0 and differs[row]:
                    run += 1
                out[row] = run
        return Series("", Column[UInt32](out^))
    var ids = value_ids(flat)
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
            return (a_nan and not b_nan) if maximum else (b_nan and not a_nan)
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
