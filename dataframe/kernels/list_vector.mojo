"""Row-wise operations that pair the elements of two list columns by
position: the element-wise product, and the float folds over vectors held
as lists or arrays (inner product, cosine similarity, Euclidean distance).
A null row on either side gives a null row."""
from std.math import isfinite, isnan, nan, sqrt
from dataframe.dtype import DataType
from dataframe.expr import (
    MUL,
    VECTOR_INNER_PRODUCT,
    VECTOR_COSINE_SIMILARITY,
    VECTOR_DISTANCE,
)
from dataframe.kernels.binary import binary
from dataframe.kernels.list_transforms import _elements
from dataframe.series import Series
from dataframe.storage.column import Column
from dataframe.storage.nested import ListColumn


def vector_fold_name(kind: Int, arrays: Bool) -> String:
    var stem = "inner_product"
    if kind == VECTOR_COSINE_SIMILARITY:
        stem = "cosine_similarity"
    elif kind == VECTOR_DISTANCE:
        stem = "distance"
    return ("array_" if arrays else "list_") + stem


def vector_fold_dtype(
    left: DataType, right: DataType, kind: Int, arrays: Bool
) raises -> DataType:
    """The float type a fold of left and right computes in and returns:
    Float64 when either side holds Float64, else Float32 when either holds
    Float32. Lists of other numbers compute in Float64; arrays must hold a
    float on at least one side."""
    var name = vector_fold_name(kind, arrays)
    if arrays:
        if not left.is_array() or not right.is_array():
            raise Error(name + ": arguments must be arrays of float elements")
        if left.width() != right.width():
            raise Error(
                name
                + ": array arguments must have the same width, found "
                + String(left.width())
                + " and "
                + String(right.width())
            )
    elif not left.is_list_like() or not right.is_list_like():
        raise Error(
            name
            + " needs two list or array expressions, found "
            + left.name()
            + " and "
            + right.name()
        )
    var a = left.inner()
    var b = right.inner()
    for t in [a, b]:
        if t.is_categorical() or not (t.is_numeric() or t == DataType.NULL):
            raise Error(
                name
                + " needs numeric elements, found "
                + left.name()
                + " and "
                + right.name()
            )
    if a == DataType.FLOAT64 or b == DataType.FLOAT64:
        return DataType.FLOAT64
    if a.is_float() or b.is_float():
        # Float16 widens to Float32: it rounds sums too coarsely.
        return DataType.FLOAT32
    if arrays:
        raise Error(name + ": arguments must be arrays of float elements")
    return DataType.FLOAT64


def _lists(value: Series) raises -> ListColumn:
    if value.is_constant() and len(value) > 1:
        return _lists(value._constant_resized(1))
    if value.is_chunked():
        return value.rechunk().list_column()
    return value.list_column()


def _pair(left: Series, right: Series) raises -> Tuple[ListColumn, ListColumn]:
    """Both operands as list columns of one length; a one-row operand is
    repeated, as a query vector against a column."""
    var a = _lists(left)
    var b = _lists(right)
    if len(a) == 1 and len(b) != 1:
        a = a._broadcast(len(b))
    elif len(b) == 1 and len(a) != 1:
        b = b._broadcast(len(a))
    if len(a) != len(b):
        raise Error(
            "vector operands have different lengths: "
            + String(len(a))
            + " and "
            + String(len(b))
        )
    return (a^, b^)


def _length_error(name: String, row: Int, a: Int, b: Int) -> Error:
    return Error(
        name
        + ": list lengths must be equal, found "
        + String(a)
        + " and "
        + String(b)
        + " in row "
        + String(row)
    )


struct _Paired(Movable):
    """Two list columns' elements side by side, row after row: `left[k]`
    and `right[k]` meet, `offsets` cut both into rows, and `bits` is the
    rows' validity (empty when every row is valid)."""

    var offsets: List[Int64]
    var left: Series
    var right: Series
    var bits: List[UInt8]

    def __init__(
        out self,
        left: Series,
        right: Series,
        name: String,
        mask: List[Bool] = List[Bool](),
    ) raises:
        """Pair the rows valid on both sides and set in `mask` (every row
        when empty). Lists of one row with different lengths raise."""
        var pair = _pair(left, right)
        ref a = pair[0]
        ref b = pair[1]
        var n = len(a)
        self.offsets = List[Int64](unsafe_uninit_length=n + 1)
        self.offsets[0] = 0
        self.bits = List[UInt8]()
        var valid = _observed(a, b, mask)
        var total = 0
        for i in range(n):
            if len(valid) == 0 or valid[i]:
                var la = a._physical_count(i)
                var lb = b._physical_count(i)
                if la != lb:
                    raise _length_error(name, i, la, lb)
                total += la
            self.offsets[i + 1] = Int64(total)
        if len(valid) == 0:
            # Every row counts, so each side's elements are in order
            # already.
            self.left = _elements(a)
            self.right = _elements(b)
            return
        self.bits = _packed(valid)
        var left_rows = List[Int](capacity=total)
        var right_rows = List[Int](capacity=total)
        for i in range(n):
            if valid[i]:
                var start = a._start(i)
                var other = b._start(i)
                for k in range(a._physical_count(i)):
                    left_rows.append(start + k)
                    right_rows.append(other + k)
        self.left = a.child().take(left_rows)
        self.right = b.child().take(right_rows)


def _observed(
    a: ListColumn, b: ListColumn, mask: List[Bool]
) raises -> List[Bool]:
    """The rows valid on both sides and set in `mask`; empty when that is
    every row."""
    if a.null_count() == 0 and b.null_count() == 0 and len(mask) == 0:
        return List[Bool]()
    var valid = List[Bool](capacity=len(a))
    for i in range(len(a)):
        valid.append(
            a._valid(i) and b._valid(i) and (len(mask) != len(a) or mask[i])
        )
    return valid^


def _packed(valid: List[Bool]) -> List[UInt8]:
    var bits = List[UInt8](length=(len(valid) + 7) // 8, fill=0)
    for i in range(len(valid)):
        if valid[i]:
            bits[i // 8] |= UInt8(1) << UInt8(i % 8)
    return bits^


def list_product(
    left: Series, right: Series, inner: DataType, name: String
) raises -> Series:
    """Each row's elements multiplied pairwise, in `inner` (the common
    element type): a list of the same length, with a null element where
    either factor is null. Lists of one row with different lengths raise."""
    var paired = _Paired(left, right, name)
    var x = paired.left.copy()
    var y = paired.right.copy()
    if x.dtype() != inner:
        x = x.cast(inner)
    if y.dtype() != inner:
        y = y.cast(inner)
    var product = binary[MUL](x, y).rename("item")
    return Series(
        "", ListColumn(paired.offsets.copy(), product^, paired.bits.copy())
    )


def vector_fold(
    left: Series,
    right: Series,
    kind: Int,
    arrays: Bool,
    dtype: DataType,
) raises -> Series:
    """The inner product, cosine similarity or Euclidean distance of each
    row's two vectors, in `dtype` (Float32 or Float64). A null element in
    a row whose vectors are both valid raises, as do lists of different
    lengths. Empty vectors give 0 (inner product, distance) or null
    (cosine similarity, which needs a direction)."""
    if dtype == DataType.FLOAT32:
        return _fold[DType.float32](left, right, kind, arrays)
    return _fold[DType.float64](left, right, kind, arrays)


struct _QueryNorms[D: DType](Copyable, Movable):
    """What cosine similarity needs from a vector that meets every row of
    a column: its squared norm, its largest magnitude, and its squared
    norm after dividing by that magnitude. Each is a sum over the query's
    own elements in index order, so computing it once gives the bits a
    per-row recomputation would."""

    var norm: Scalar[Self.D]
    var largest: Scalar[Self.D]
    var scaled_norm: Scalar[Self.D]

    def __init__(out self):
        self.norm = 0
        self.largest = 0
        self.scaled_norm = 0

    def __init__(out self, values: Column[Scalar[Self.D]]):
        self.norm = 0
        self.largest = 0
        self.scaled_norm = 0
        for k in range(len(values)):
            var x = values._get(k)
            self.norm += x * x
            self.largest = max(self.largest, abs(x))
        if self.largest != 0 and isfinite(self.largest):
            for k in range(len(values)):
                var x = values._get(k) / self.largest
                self.scaled_norm += x * x


def _first_null[
    D: DType
](values: Column[Scalar[D]], start: Int, count: Int) -> Int:
    """The place of the first null among `count` values from `start`, or
    `count` when every one is valid."""
    for k in range(count):
        if not values._valid(start + k):
            return k
    return count


def _fold[
    D: DType
](left: Series, right: Series, kind: Int, arrays: Bool) raises -> Series:
    var name = vector_fold_name(kind, arrays)
    var a = _lists(left)
    var b = _lists(right)
    # A one-row operand is a query vector that meets every row of the
    # other side. It stays one row: its elements are read again for each
    # row, so nothing of size rows x width is built for it.
    var query_a = len(a) == 1 and len(b) != 1
    var query_b = len(b) == 1 and len(a) != 1
    if not query_a and not query_b and len(a) != len(b):
        raise Error(
            "vector operands have different lengths: "
            + String(len(a))
            + " and "
            + String(len(b))
        )
    var n = len(b) if query_a else len(a)
    var float_type = DataType.FLOAT32 if D == DType.float32 else (
        DataType.FLOAT64
    )
    # The query's elements alone are cast, not the child they sit in.
    var xa = a.row(0) if query_a else a.child()
    var xb = b.row(0) if query_b else b.child()
    if xa.dtype() != float_type:
        xa = xa.cast(float_type)
    if xb.dtype() != float_type:
        xb = xb.cast(float_type)
    ref ca = xa._data[Column[Scalar[D]]]
    ref cb = xb._data[Column[Scalar[D]]]
    var out = List[Scalar[D]](unsafe_uninit_length=n)
    var valid = List[Bool](unsafe_uninit_length=n)
    var a_valid = a._valid(0) if query_a else True
    var b_valid = b._valid(0) if query_b else True
    # Where the query's first null element is (its length when it has
    # none): found once, it fails every row the query meets.
    var a_hole = _first_null[D](ca, 0, len(ca)) if query_a else 0
    var b_hole = _first_null[D](cb, 0, len(cb)) if query_b else 0
    var reuse = kind == VECTOR_COSINE_SIMILARITY and (query_a or query_b)
    var norms = _QueryNorms[D]()
    if reuse and query_a:
        norms = _QueryNorms[D](ca)
    elif reuse:
        norms = _QueryNorms[D](cb)
    for i in range(n):
        out[i] = 0
        valid[i] = (a_valid if query_a else a._valid(i)) and (
            b_valid if query_b else b._valid(i)
        )
        if not valid[i]:
            continue
        var count = len(ca) if query_a else a._physical_count(i)
        var other = len(cb) if query_b else b._physical_count(i)
        if count != other:
            raise _length_error(name, i, count, other)
        var sa = 0 if query_a else a._start(i)
        var sb = 0 if query_b else b._start(i)
        # The first null element of the row fails it, the left one when
        # both sides hold one at the same place.
        var hole_a = a_hole if query_a else _first_null[D](ca, sa, count)
        var hole_b = b_hole if query_b else _first_null[D](cb, sb, count)
        if hole_a < count and hole_a <= hole_b:
            raise Error(name + ": left argument can not contain nulls")
        if hole_b < count:
            raise Error(name + ": right argument can not contain nulls")
        if kind == VECTOR_COSINE_SIMILARITY:
            if count == 0:
                valid[i] = False
                continue
            if reuse:
                # Products commute exactly, so one routine serves a query
                # on either side.
                if query_a:
                    out[i] = _cosine_query[D](ca, cb, sb, count, norms)
                else:
                    out[i] = _cosine_query[D](cb, ca, sa, count, norms)
            else:
                out[i] = _cosine[D](ca, cb, sa, sb, count)
        elif kind == VECTOR_DISTANCE:
            var total = Scalar[D](0)
            for k in range(count):
                var d = ca._get(sa + k) - cb._get(sb + k)
                total += d * d
            out[i] = sqrt(total)
        else:
            var total = Scalar[D](0)
            for k in range(count):
                total += ca._get(sa + k) * cb._get(sb + k)
            out[i] = total
    return Series("", Column[Scalar[D]](out^, valid))


def _cosine[
    D: DType
](
    ca: Column[Scalar[D]], cb: Column[Scalar[D]], sa: Int, sb: Int, count: Int
) -> Scalar[D]:
    """dot(a, b) / (|a| |b|), clamped to [-1, 1]. When the sums overflow or
    underflow, both vectors are first divided by their largest magnitude,
    which leaves the angle unchanged. A zero, infinite or NaN vector has
    no direction: NaN."""
    var dot = Scalar[D](0)
    var norm_a = Scalar[D](0)
    var norm_b = Scalar[D](0)
    for k in range(count):
        var x = ca._get(sa + k)
        var y = cb._get(sb + k)
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    # The smallest normal float: a smaller product of norms has lost
    # precision to underflow.
    comptime TINY = Scalar[D](
        1.1754943508222875e-38
    ) if D == DType.float32 else Scalar[D](2.2250738585072014e-308)
    var norms = norm_a * norm_b
    if isfinite(dot) and isfinite(norms) and norms >= TINY:
        return _clamp(dot / sqrt(norms))
    var max_a = Scalar[D](0)
    var max_b = Scalar[D](0)
    for k in range(count):
        max_a = max(max_a, abs(ca._get(sa + k)))
        max_b = max(max_b, abs(cb._get(sb + k)))
    if max_a == 0 or max_b == 0 or not isfinite(max_a) or not isfinite(max_b):
        return nan[D]()
    dot = 0
    norm_a = 0
    norm_b = 0
    for k in range(count):
        var x = ca._get(sa + k) / max_a
        var y = cb._get(sb + k) / max_b
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    return _clamp(dot / sqrt(norm_a * norm_b))


def _cosine_query[
    D: DType
](
    query: Column[Scalar[D]],
    rows: Column[Scalar[D]],
    start: Int,
    count: Int,
    known: _QueryNorms[D],
) -> Scalar[D]:
    """_cosine of the whole of `query` with `count` elements of `rows`
    from `start`, taking the query's sums from `known`. Each sum runs over
    the same elements in the same order as in _cosine, and the products
    that join the two sides commute, so the result has the same bits."""
    var dot = Scalar[D](0)
    var norm = Scalar[D](0)
    for k in range(count):
        var y = rows._get(start + k)
        dot += query._get(k) * y
        norm += y * y
    # As in _cosine: below the smallest normal float the product has
    # lost precision.
    comptime TINY = Scalar[D](
        1.1754943508222875e-38
    ) if D == DType.float32 else Scalar[D](2.2250738585072014e-308)
    var norms = known.norm * norm
    if isfinite(dot) and isfinite(norms) and norms >= TINY:
        return _clamp(dot / sqrt(norms))
    var largest = Scalar[D](0)
    for k in range(count):
        largest = max(largest, abs(rows._get(start + k)))
    if (
        known.largest == 0
        or largest == 0
        or not isfinite(known.largest)
        or not isfinite(largest)
    ):
        return nan[D]()
    dot = 0
    norm = 0
    for k in range(count):
        var x = query._get(k) / known.largest
        var y = rows._get(start + k) / largest
        dot += x * y
        norm += y * y
    return _clamp(dot / sqrt(known.scaled_norm * norm))


def _clamp[D: DType](value: Scalar[D]) -> Scalar[D]:
    if isnan(value):
        return value
    return max(Scalar[D](-1), min(value, Scalar[D](1)))
