"""Row-wise operations that pair the elements of two list columns by
position: the element-wise product, and the float folds over vectors held
as lists or arrays (inner product, cosine similarity, Euclidean distance).
A null row on either side gives a null row.

The order of a fold's sums. Adding a row's terms one at a time makes every
addition wait for the one before it. The folds instead keep L partial sums
side by side (L lanes: eight Float32 or four Float64 values, 256 bits),
element k going to lane k mod L, and where the row is long enough several
such accumulators in turn, so that additions overlap. The accumulators are
added together, the lanes are added together, and the elements left over
after the last whole group of L are added one at a time. This lane order
depends only on the row's length and the element type, never on the
machine, so a row gives the same bits everywhere. A row shorter than L has
no whole group and is summed one element at a time.

The lane order adds the same terms as the one-at-a-time order (the
reference order, kept behind `reference`), so the two results differ only
by rounding: for n terms, by at most 2 (n - 1) eps times the sum of the
terms' magnitudes. They are equal where no addition rounds, and where a
row is shorter than L. Where partial sums leave the float range the order
decides which of them overflow, as it does for any sum."""
from std.math import isfinite, isnan, nan, sqrt
from std.memory import Pointer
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
    reference: Bool = False,
) raises -> Series:
    """The inner product, cosine similarity or Euclidean distance of each
    row's two vectors, in `dtype` (Float32 or Float64). A null element in
    a row whose vectors are both valid raises, as do lists of different
    lengths. Empty vectors give 0 (inner product, distance) or null
    (cosine similarity, which needs a direction).

    `reference` adds every sum one element at a time, in index order: the
    order the lane order is checked against."""
    if dtype == DataType.FLOAT32:
        return _fold[DType.float32](left, right, kind, arrays, not reference)
    return _fold[DType.float64](left, right, kind, arrays, not reference)


@always_inline
def _dot[
    D: DType
](
    x: Pointer[Scalar[D], MutAnyOrigin],
    y: Pointer[Scalar[D], MutAnyOrigin],
    count: Int,
    lanes: Bool,
) -> Scalar[D]:
    """The sum of x[k] * y[k] over `count` elements, in the lane order
    when `lanes` (four accumulators: one sum, so four independent chains
    of additions) and one element at a time otherwise."""
    comptime L = 8 if D == DType.float32 else 4
    var total = Scalar[D](0)
    var k = 0
    if lanes and count >= L:
        var s0 = SIMD[D, L](0)
        if 4 * L <= count:
            var s1 = SIMD[D, L](0)
            var s2 = SIMD[D, L](0)
            var s3 = SIMD[D, L](0)
            while k + 4 * L <= count:
                s0 += x.unsafe_load[width=L](k) * y.unsafe_load[width=L](k)
                s1 += x.unsafe_load[width=L](k + L) * y.unsafe_load[width=L](
                    k + L
                )
                s2 += x.unsafe_load[width=L](k + 2 * L) * y.unsafe_load[
                    width=L
                ](k + 2 * L)
                s3 += x.unsafe_load[width=L](k + 3 * L) * y.unsafe_load[
                    width=L
                ](k + 3 * L)
                k += 4 * L
            s0 = (s0 + s1) + (s2 + s3)
        while k + L <= count:
            s0 += x.unsafe_load[width=L](k) * y.unsafe_load[width=L](k)
            k += L
        total = s0.reduce_add()
    while k < count:
        total += x[unsafe_offset=k] * y[unsafe_offset=k]
        k += 1
    return total


@always_inline
def _squared_distance[
    D: DType
](
    x: Pointer[Scalar[D], MutAnyOrigin],
    y: Pointer[Scalar[D], MutAnyOrigin],
    count: Int,
    lanes: Bool,
) -> Scalar[D]:
    """The sum of (x[k] - y[k])^2 over `count` elements, ordered as _dot
    orders its sum."""
    comptime L = 8 if D == DType.float32 else 4
    var total = Scalar[D](0)
    var k = 0
    if lanes and count >= L:
        var s0 = SIMD[D, L](0)
        if 4 * L <= count:
            var s1 = SIMD[D, L](0)
            var s2 = SIMD[D, L](0)
            var s3 = SIMD[D, L](0)
            while k + 4 * L <= count:
                var d0 = x.unsafe_load[width=L](k) - y.unsafe_load[width=L](k)
                var d1 = x.unsafe_load[width=L](k + L) - y.unsafe_load[width=L](
                    k + L
                )
                var d2 = x.unsafe_load[width=L](k + 2 * L) - y.unsafe_load[
                    width=L
                ](k + 2 * L)
                var d3 = x.unsafe_load[width=L](k + 3 * L) - y.unsafe_load[
                    width=L
                ](k + 3 * L)
                s0 += d0 * d0
                s1 += d1 * d1
                s2 += d2 * d2
                s3 += d3 * d3
                k += 4 * L
            s0 = (s0 + s1) + (s2 + s3)
        while k + L <= count:
            var d = x.unsafe_load[width=L](k) - y.unsafe_load[width=L](k)
            s0 += d * d
            k += L
        total = s0.reduce_add()
    while k < count:
        var d = x[unsafe_offset=k] - y[unsafe_offset=k]
        total += d * d
        k += 1
    return total


@fieldwise_init
struct _CosineSums[D: DType](Copyable, Movable):
    """The three sums cosine similarity is made of: x·y, x·x and y·y."""

    var dot: Scalar[Self.D]
    var norm_x: Scalar[Self.D]
    var norm_y: Scalar[Self.D]


@always_inline
def _cosine_sums[
    D: DType
](
    x: Pointer[Scalar[D], MutAnyOrigin],
    y: Pointer[Scalar[D], MutAnyOrigin],
    count: Int,
    lanes: Bool,
) -> _CosineSums[D]:
    """x·y, x·x and y·y over `count` elements in one pass. Three sums at
    once leave room for two accumulators each, so the lane order here has
    two chains where _dot has four."""
    comptime L = 8 if D == DType.float32 else 4
    var dot = Scalar[D](0)
    var norm_x = Scalar[D](0)
    var norm_y = Scalar[D](0)
    var k = 0
    if lanes and count >= L:
        var d0 = SIMD[D, L](0)
        var x0 = SIMD[D, L](0)
        var y0 = SIMD[D, L](0)
        if 2 * L <= count:
            var d1 = SIMD[D, L](0)
            var x1 = SIMD[D, L](0)
            var y1 = SIMD[D, L](0)
            while k + 2 * L <= count:
                var a = x.unsafe_load[width=L](k)
                var b = y.unsafe_load[width=L](k)
                d0 += a * b
                x0 += a * a
                y0 += b * b
                var c = x.unsafe_load[width=L](k + L)
                var d = y.unsafe_load[width=L](k + L)
                d1 += c * d
                x1 += c * c
                y1 += d * d
                k += 2 * L
            d0 += d1
            x0 += x1
            y0 += y1
        while k + L <= count:
            var a = x.unsafe_load[width=L](k)
            var b = y.unsafe_load[width=L](k)
            d0 += a * b
            x0 += a * a
            y0 += b * b
            k += L
        dot = d0.reduce_add()
        norm_x = x0.reduce_add()
        norm_y = y0.reduce_add()
    while k < count:
        var a = x[unsafe_offset=k]
        var b = y[unsafe_offset=k]
        dot += a * b
        norm_x += a * a
        norm_y += b * b
        k += 1
    return _CosineSums[D](dot, norm_x, norm_y)


@always_inline
def _query_sums[
    D: DType
](
    query: Pointer[Scalar[D], MutAnyOrigin],
    y: Pointer[Scalar[D], MutAnyOrigin],
    count: Int,
    lanes: Bool,
) -> _CosineSums[D]:
    """_cosine_sums without the query's own sum (left 0): query·y and y·y,
    each element in the lane and chain _cosine_sums gives it, so both have
    the bits they have there."""
    comptime L = 8 if D == DType.float32 else 4
    var dot = Scalar[D](0)
    var norm_y = Scalar[D](0)
    var k = 0
    if lanes and count >= L:
        var d0 = SIMD[D, L](0)
        var y0 = SIMD[D, L](0)
        if 2 * L <= count:
            var d1 = SIMD[D, L](0)
            var y1 = SIMD[D, L](0)
            while k + 2 * L <= count:
                var b = y.unsafe_load[width=L](k)
                d0 += query.unsafe_load[width=L](k) * b
                y0 += b * b
                var d = y.unsafe_load[width=L](k + L)
                d1 += query.unsafe_load[width=L](k + L) * d
                y1 += d * d
                k += 2 * L
            d0 += d1
            y0 += y1
        while k + L <= count:
            var b = y.unsafe_load[width=L](k)
            d0 += query.unsafe_load[width=L](k) * b
            y0 += b * b
            k += L
        dot = d0.reduce_add()
        norm_y = y0.reduce_add()
    while k < count:
        var b = y[unsafe_offset=k]
        dot += query[unsafe_offset=k] * b
        norm_y += b * b
        k += 1
    return _CosineSums[D](dot, Scalar[D](0), norm_y)


def _squares[
    D: DType
](x: Pointer[Scalar[D], MutAnyOrigin], count: Int, lanes: Bool) -> Scalar[D]:
    """x·x over `count` elements, ordered as _cosine_sums orders it."""
    comptime L = 8 if D == DType.float32 else 4
    var total = Scalar[D](0)
    var k = 0
    if lanes and count >= L:
        var x0 = SIMD[D, L](0)
        if 2 * L <= count:
            var x1 = SIMD[D, L](0)
            while k + 2 * L <= count:
                var a = x.unsafe_load[width=L](k)
                x0 += a * a
                var c = x.unsafe_load[width=L](k + L)
                x1 += c * c
                k += 2 * L
            x0 += x1
        while k + L <= count:
            var a = x.unsafe_load[width=L](k)
            x0 += a * a
            k += L
        total = x0.reduce_add()
    while k < count:
        var a = x[unsafe_offset=k]
        total += a * a
        k += 1
    return total


def _largest[
    D: DType
](x: Pointer[Scalar[D], MutAnyOrigin], count: Int) -> Scalar[D]:
    """The largest magnitude among `count` elements."""
    var largest = Scalar[D](0)
    for k in range(count):
        largest = max(largest, abs(x[unsafe_offset=k]))
    return largest


struct _QueryNorms[D: DType](Copyable, Movable):
    """What cosine similarity needs from a vector that meets every row of
    a column: its squared norm and its largest magnitude. Each depends on
    the query's elements alone and is computed as a row's is, so computing
    it once gives the bits a per-row recomputation would."""

    var norm: Scalar[Self.D]
    var largest: Scalar[Self.D]

    def __init__(out self):
        self.norm = 0
        self.largest = 0

    def __init__(
        out self,
        query: Pointer[Scalar[Self.D], MutAnyOrigin],
        count: Int,
        lanes: Bool,
    ):
        self.norm = _squares[Self.D](query, count, lanes)
        self.largest = _largest[Self.D](query, count)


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
](
    left: Series, right: Series, kind: Int, arrays: Bool, lanes: Bool
) raises -> Series:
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
    # A side whose elements are all valid needs no look at its validity
    # row by row.
    var scan_a = not query_a and ca.null_count() != 0
    var scan_b = not query_b and cb.null_count() != 0
    var reuse = kind == VECTOR_COSINE_SIMILARITY and (query_a or query_b)
    var norms = _QueryNorms[D]()
    if reuse and query_a and len(ca) > 0:
        norms = _QueryNorms[D](ca._ptr(), len(ca), lanes)
    elif reuse and query_b and len(cb) > 0:
        norms = _QueryNorms[D](cb._ptr(), len(cb), lanes)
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
        if count == 0:
            # Nothing to read: 0, or no direction for cosine similarity.
            valid[i] = kind != VECTOR_COSINE_SIMILARITY
            continue
        var sa = 0 if query_a else a._start(i)
        var sb = 0 if query_b else b._start(i)
        # The first null element of the row fails it, the left one when
        # both sides hold one at the same place.
        var hole_a = count
        if query_a:
            hole_a = a_hole
        elif scan_a:
            hole_a = _first_null[D](ca, sa, count)
        var hole_b = count
        if query_b:
            hole_b = b_hole
        elif scan_b:
            hole_b = _first_null[D](cb, sb, count)
        if hole_a < count and hole_a <= hole_b:
            raise Error(name + ": left argument can not contain nulls")
        if hole_b < count:
            raise Error(name + ": right argument can not contain nulls")
        var x = ca._ptr().unsafe_offset(sa)
        var y = cb._ptr().unsafe_offset(sb)
        if kind == VECTOR_COSINE_SIMILARITY:
            if reuse:
                # Products commute exactly, so one routine serves a query
                # on either side.
                if query_a:
                    out[i] = _cosine_query[D](x, y, count, norms, lanes)
                else:
                    out[i] = _cosine_query[D](y, x, count, norms, lanes)
            else:
                out[i] = _cosine[D](x, y, count, lanes)
        elif kind == VECTOR_DISTANCE:
            out[i] = sqrt(_squared_distance[D](x, y, count, lanes))
        else:
            out[i] = _dot[D](x, y, count, lanes)
    var result = Series("", Column[Scalar[D]](out^, valid))
    # The elements were read through pointers: their columns live to here.
    _ = xa^
    _ = xb^
    return result^


def _cosine[
    D: DType
](
    x: Pointer[Scalar[D], MutAnyOrigin],
    y: Pointer[Scalar[D], MutAnyOrigin],
    count: Int,
    lanes: Bool,
) -> Scalar[D]:
    """dot(x, y) / (|x| |y|), clamped to [-1, 1]. When the sums overflow or
    underflow, both vectors are first divided by their largest magnitude,
    which leaves the angle unchanged. A zero, infinite or NaN vector has
    no direction: NaN."""
    var sums = _cosine_sums[D](x, y, count, lanes)
    # The smallest normal float: a smaller product of norms has lost
    # precision to underflow.
    comptime TINY = Scalar[D](
        1.1754943508222875e-38
    ) if D == DType.float32 else Scalar[D](2.2250738585072014e-308)
    var norms = sums.norm_x * sums.norm_y
    if isfinite(sums.dot) and isfinite(norms) and norms >= TINY:
        return _clamp(sums.dot / sqrt(norms))
    return _cosine_rescaled[D](
        x, y, count, _largest[D](x, count), _largest[D](y, count)
    )


def _cosine_query[
    D: DType
](
    query: Pointer[Scalar[D], MutAnyOrigin],
    y: Pointer[Scalar[D], MutAnyOrigin],
    count: Int,
    known: _QueryNorms[D],
    lanes: Bool,
) -> Scalar[D]:
    """_cosine of `query` and `y`, taking the query's own sums from
    `known`. The sums left to compute are ordered as _cosine orders them,
    and the products that join the two sides commute, so the result has
    the bits _cosine gives."""
    var sums = _query_sums[D](query, y, count, lanes)
    comptime TINY = Scalar[D](
        1.1754943508222875e-38
    ) if D == DType.float32 else Scalar[D](2.2250738585072014e-308)
    var norms = known.norm * sums.norm_y
    if isfinite(sums.dot) and isfinite(norms) and norms >= TINY:
        return _clamp(sums.dot / sqrt(norms))
    return _cosine_rescaled[D](
        query, y, count, known.largest, _largest[D](y, count)
    )


def _cosine_rescaled[
    D: DType
](
    x: Pointer[Scalar[D], MutAnyOrigin],
    y: Pointer[Scalar[D], MutAnyOrigin],
    count: Int,
    largest_x: Scalar[D],
    largest_y: Scalar[D],
) -> Scalar[D]:
    """Cosine similarity of x / largest_x and y / largest_y, one element
    at a time: the rare path for sums that left the float range."""
    if (
        largest_x == 0
        or largest_y == 0
        or not isfinite(largest_x)
        or not isfinite(largest_y)
    ):
        return nan[D]()
    var dot = Scalar[D](0)
    var norm_x = Scalar[D](0)
    var norm_y = Scalar[D](0)
    for k in range(count):
        var a = x[unsafe_offset=k] / largest_x
        var b = y[unsafe_offset=k] / largest_y
        dot += a * b
        norm_x += a * a
        norm_y += b * b
    return _clamp(dot / sqrt(norm_x * norm_y))


def _clamp[D: DType](value: Scalar[D]) -> Scalar[D]:
    if isnan(value):
        return value
    return max(Scalar[D](-1), min(value, Scalar[D](1)))
