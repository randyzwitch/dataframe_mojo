"""Insertion positions in a sorted column, found by binary search."""
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.kernels.binary import validity
from dataframe.promotion import common_type
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn

# Which end of a run of equal values a position goes to.
comptime SIDE_ANY = 0
comptime SIDE_LEFT = 1
comptime SIDE_RIGHT = 2


def _flat(series: Series) raises -> Series:
    return series.rechunk() if series.is_chunked() else series.copy()


def _less[D: DType](a: Scalar[D], b: Scalar[D]) -> Bool:
    """Total order: NaN is the largest value and equal to itself."""
    comptime if D.is_floating_point():
        var a_nan = a != a
        var b_nan = b != b
        if a_nan or b_nan:
            return b_nan and not a_nan
    return a < b


def _less_bytes(a: Span[UInt8, _], b: Span[UInt8, _]) -> Bool:
    """Byte-wise order of two strings, a prefix first."""
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return a[i] < b[i]
    return len(a) < len(b)


struct _Region(Copyable):
    """Where the valid values of a sorted column lie, and the position a
    null search value gets."""

    var lo: Int
    var hi: Int
    var null_at: Int

    def __init__(out self, valid: List[Bool], side: Int):
        var n = len(valid)
        var nulls = 0
        for v in valid:
            if not v:
                nulls += 1
        # Nulls sit at one end of a sorted column: after the values when
        # the first row holds one, before them otherwise.
        var nulls_last = nulls > 0 and valid[0]
        if nulls_last:
            self.lo = 0
            self.hi = n - nulls
            self.null_at = n if side == SIDE_RIGHT else n - nulls
        else:
            self.lo = nulls
            self.hi = n
            self.null_at = nulls if side == SIDE_RIGHT else 0


def _after[
    D: DType
](x: Scalar[D], v: Scalar[D], right: Bool, descending: Bool) -> Bool:
    """Whether `x`, a value of the sorted column, lies past where `v` goes:
    beyond `v`'s run of equal values (right) or within or beyond it (left),
    in the column's direction."""
    if descending:
        return _less[D](x, v) if right else not _less[D](v, x)
    return _less[D](v, x) if right else not _less[D](x, v)


def _after_bytes(
    x: Span[UInt8, _], v: Span[UInt8, _], right: Bool, descending: Bool
) -> Bool:
    """`_after` for strings."""
    if descending:
        return _less_bytes(x, v) if right else not _less_bytes(v, x)
    return _less_bytes(v, x) if right else not _less_bytes(x, v)


def search_sorted(
    input: Series, elements: Series, side: Int, descending: Bool
) raises -> Series:
    """For each value of `elements`, the UInt32 position at which inserting
    it keeps `input` sorted (ascending, or descending): before the values
    equal to it with SIDE_LEFT or SIDE_ANY, after them with SIDE_RIGHT.

    `input` must be sorted, with any nulls together at one end; an unsorted
    input gives some position, not a defined one. NaN is the largest value.
    A null search value goes to the near (left) or far (right) end of the
    nulls, or to position 0 when there are none. Both sides are read in
    their common type."""
    var a = _flat(input)
    var b = _flat(elements)
    if a.dtype() != b.dtype():
        var common = common_type(a.dtype(), b.dtype())
        if not common:
            raise Error(
                "search_sorted needs comparable types, found "
                + a.dtype().name()
                + " and "
                + b.dtype().name()
            )
        a = a.cast(common.value())
        b = b.cast(common.value())
    if a.dtype() == DataType.BOOL:
        a = a.cast(DataType.INT8)
        b = b.cast(DataType.INT8)
    var region = _Region(validity(a), side)
    var right = side == SIDE_RIGHT
    var out = List[UInt32](capacity=len(b))
    var done = False
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if not done and a._data.isa[Column[Scalar[D]]]():
            ref values = a._data[Column[Scalar[D]]]
            ref targets = b._data[Column[Scalar[D]]]
            for j in range(len(targets)):
                if not targets._valid(j):
                    out.append(UInt32(region.null_at))
                    continue
                var v = targets._get(j)
                # The first position past where v goes, by binary search.
                var low = region.lo
                var high = region.hi
                while low < high:
                    var mid = (low + high) // 2
                    if _after[D](values._get(mid), v, right, descending):
                        high = mid
                    else:
                        low = mid + 1
                out.append(UInt32(low))
            done = True
    if not done and a._data.isa[StringColumn]():
        ref values = a._data[StringColumn]
        ref targets = b._data[StringColumn]
        for j in range(len(targets)):
            if not targets._valid(j):
                out.append(UInt32(region.null_at))
                continue
            var v = targets._get(j).as_bytes()
            var low = region.lo
            var high = region.hi
            while low < high:
                var mid = (low + high) // 2
                if _after_bytes(
                    values._get(mid).as_bytes(), v, right, descending
                ):
                    high = mid
                else:
                    low = mid + 1
            out.append(UInt32(low))
        done = True
    if not done:
        raise Error(
            "search_sorted does not support " + input.dtype().name() + " values"
        )
    return Series("", Column[UInt32](out^))
