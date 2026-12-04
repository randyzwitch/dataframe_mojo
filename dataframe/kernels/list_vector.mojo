"""Row-wise operations that pair the elements of two list columns by
position: element-wise arithmetic (also between lists and scalars), and the float folds over vectors held
as lists or arrays (inner product, cosine similarity, Euclidean distance).
A null row on either side gives a null row."""
from std.math import isfinite, isnan, nan, sqrt
from dataframe.dtype import DataType
from dataframe.expr import (
    MUL,
    VECTOR_INNER_PRODUCT,
    VECTOR_COSINE_SIMILARITY,
    VECTOR_DISTANCE,
    col,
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
    var product = binary[MUL](x, y).renamed("item")
    return Series(
        "", ListColumn(paired.offsets.copy(), product^, paired.bits.copy())
    )


def list_arithmetic(
    op: Int, left: Series, right: Series, mask: List[Bool]
) raises -> Series:
    """Arithmetic `op` on the elements of two lists of one length, or of a
    list and its row's scalar. A row whose list is null is null, as is one
    `mask` leaves out; a null scalar makes its row's elements null."""
    if left.dtype().is_list_like() and right.dtype().is_list_like():
        var paired = _Paired(left, right, "list arithmetic", mask)
        var values = _element_arithmetic(op, paired.left, paired.right)
        return Series(
            "", ListColumn(paired.offsets.copy(), values^, paired.bits.copy())
        )
    var list_first = left.dtype().is_list_like()
    var lists = _lists(left if list_first else right)
    var scalar = right.copy() if list_first else left.copy()
    if len(lists) == 1 and len(scalar) != 1:
        lists = lists._broadcast(len(scalar))
    var n = len(lists)
    var valid = _observed(lists, lists, mask)
    var offsets = List[Int64](unsafe_uninit_length=n + 1)
    offsets[0] = 0
    var positions = List[Int]()
    var owners = List[Int]()
    for i in range(n):
        if len(valid) == 0 or valid[i]:
            var start = lists._start(i)
            for k in range(lists._physical_count(i)):
                if len(valid) > 0:
                    positions.append(start + k)
                owners.append(i if len(scalar) > 1 else 0)
        offsets[i + 1] = Int64(len(owners))
    var elements = _elements(lists) if len(valid) == 0 else (
        lists.child().take(positions)
    )
    var beside = scalar.take(owners)
    var values = _element_arithmetic(
        op, elements, beside
    ) if list_first else _element_arithmetic(op, beside, elements)
    return Series("", ListColumn(offsets^, values^, _packed(valid)))


def _element_arithmetic(op: Int, left: Series, right: Series) raises -> Series:
    """`left op right` as an expression over two columns evaluates it: the
    same promotion, overflow and division rules."""
    from dataframe.frame import DataFrame

    return (
        DataFrame([left.renamed("l"), right.renamed("r")])
        ._select_exprs([col("l")._binary(col("r"), op)])
        ._columns[0]
        .renamed("item")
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


def _fold[
    D: DType
](left: Series, right: Series, kind: Int, arrays: Bool) raises -> Series:
    var name = vector_fold_name(kind, arrays)
    var pair = _pair(left, right)
    ref a = pair[0]
    ref b = pair[1]
    var n = len(a)
    var float_type = DataType.FLOAT32 if D == DType.float32 else (
        DataType.FLOAT64
    )
    var xa = a.child()
    var xb = b.child()
    if xa.dtype() != float_type:
        xa = xa.cast(float_type)
    if xb.dtype() != float_type:
        xb = xb.cast(float_type)
    ref ca = xa._data[Column[Scalar[D]]]
    ref cb = xb._data[Column[Scalar[D]]]
    var out = List[Scalar[D]](unsafe_uninit_length=n)
    var valid = List[Bool](unsafe_uninit_length=n)
    for i in range(n):
        out[i] = 0
        valid[i] = a._valid(i) and b._valid(i)
        if not valid[i]:
            continue
        var count = a._physical_count(i)
        if count != b._physical_count(i):
            raise _length_error(name, i, count, b._physical_count(i))
        var sa = a._start(i)
        var sb = b._start(i)
        for k in range(count):
            if not ca._valid(sa + k):
                raise Error(name + ": left argument can not contain nulls")
            if not cb._valid(sb + k):
                raise Error(name + ": right argument can not contain nulls")
        if kind == VECTOR_COSINE_SIMILARITY:
            if count == 0:
                valid[i] = False
                continue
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


def _clamp[D: DType](value: Scalar[D]) -> Scalar[D]:
    if isnan(value):
        return value
    return max(Scalar[D](-1), min(value, Scalar[D](1)))
