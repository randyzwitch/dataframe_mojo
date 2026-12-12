"""Each value repeated as a list (repeat_by)."""
from dataframe.dtype import DataType
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.storage.nested import ListColumn


def repeat_by(
    values: Series, counts: Series, observed: List[Bool] = List[Bool]()
) raises -> Series:
    """A list per row holding the row's value `counts` times (nulls
    included). A null count gives a null list, and a negative one raises.
    Either side may be one row, which pairs with every row of the other.
    Rows `observed` marks false (when it is not empty) are never read: they
    give null lists, so a count there cannot raise."""
    var a = values.rechunk() if values.is_chunked() else values.copy()
    var b = counts.cast(DataType.INT64)
    if b.is_chunked():
        b = b.rechunk()
    if len(a) != len(b) and len(a) != 1 and len(b) != 1:
        raise Error("repeat_by operands have different lengths")
    var n = 0 if len(a) == 0 or len(b) == 0 else max(len(a), len(b))
    var a_step = 0 if len(a) == 1 else 1
    var b_step = 0 if len(b) == 1 else 1
    ref times = b._data[Column[Int64]]
    var offsets = List[Int64](capacity=n + 1)
    offsets.append(0)
    var picks = List[Int]()
    var valid = List[Bool](capacity=n)
    var any_null = False
    var total = Int64(0)
    for row in range(n):
        var j = row * b_step
        if not times._valid(j) or (len(observed) > 0 and not observed[row]):
            valid.append(False)
            any_null = True
            offsets.append(total)
            continue
        var k = times._get(j)
        if k < 0:
            raise Error(
                "repeat_by needs a count of zero or more, found " + String(k)
            )
        var source = row * a_step
        for _ in range(Int(k)):
            picks.append(source)
        total += k
        offsets.append(total)
        valid.append(True)
    var child = a.take(picks).rename("item")
    var bits = List[UInt8]()
    if any_null:
        bits = List[UInt8](length=(n + 7) // 8, fill=0)
        for row in range(n):
            if valid[row]:
                bits[row // 8] |= UInt8(1) << UInt8(row % 8)
    return Series("", ListColumn(offsets^, child^, bits^))
