"""The vector folds (inner product, cosine similarity, Euclidean distance)
with a one-row query operand give the bits the same fold gives when the
query is repeated into a column of its own: either side, lists and arrays,
null and empty rows, sliced and chunked inputs, casts, and values that send
cosine similarity down its rescaled path.

The folds' lane order against the reference order (one element at a time):
within the rounding bound of a reordered sum at every width, the same bits
for rows shorter than one vector and where no addition rounds, over sliced
children, null rows, zero vectors, NaN, infinities, sums outside the float
range, cancelling terms and Float16 elements."""
# contract-group: types.array
from std.math import inf, isnan, nan
from std.memory import bitcast
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, ListColumn, Series
from dataframe.dtype import DataType
from dataframe.expr import (
    VECTOR_COSINE_SIMILARITY,
    VECTOR_DISTANCE,
    VECTOR_INNER_PRODUCT,
)
from dataframe.kernels.list_vector import vector_fold


def _vectors[
    D: DType
](
    values: List[Scalar[D]], width: Int, valid: List[Bool] = List[Bool]()
) raises -> Series:
    """Rows of `width` values each; row i null where not valid[i]."""
    var rows = len(values) // width
    var offsets = List[Int64]()
    for i in range(rows + 1):
        offsets.append(Int64(width * i))
    var bits = List[UInt8]()
    if len(valid) != 0:
        bits = List[UInt8](length=(rows + 7) // 8, fill=0)
        for i in range(rows):
            if valid[i]:
                bits[i // 8] |= UInt8(1) << UInt8(i % 8)
    return Series(
        "v",
        ListColumn(
            offsets^, Series("item", Column[Scalar[D]](values.copy())), bits^
        ),
    )


def _repeated(query: Series, rows: Int) raises -> Series:
    """The one-row `query` as a column of `rows` rows with their own child
    values: the operand the folds would otherwise have to build."""
    return Series("q", query.list_column()._broadcast(rows))


def _same_bits[D: DType](got: Series, expected: Series, what: String) raises:
    assert_equal(len(got), len(expected), what)
    assert_true(got.dtype() == expected.dtype(), what)
    ref x = got._data[Column[Scalar[D]]]
    ref y = expected._data[Column[Scalar[D]]]
    for i in range(len(got)):
        var at = what + String(" row ", i)
        assert_equal(x._valid(i), y._valid(i), at)
        if not x._valid(i):
            continue
        comptime if D == DType.float32:
            assert_equal(
                bitcast[DType.uint32, 1](SIMD[D, 1](x._get(i)))[0],
                bitcast[DType.uint32, 1](SIMD[D, 1](y._get(i)))[0],
                at,
            )
        else:
            assert_equal(
                bitcast[DType.uint64, 1](SIMD[D, 1](x._get(i)))[0],
                bitcast[DType.uint64, 1](SIMD[D, 1](y._get(i)))[0],
                at,
            )


def _kinds() -> List[Int]:
    return [VECTOR_INNER_PRODUCT, VECTOR_COSINE_SIMILARITY, VECTOR_DISTANCE]


def _check_query[
    D: DType
](column: Series, query: Series, dtype: DataType, what: String) raises:
    """Every fold of `column` with the one-row `query`, on either side,
    against the fold with the query repeated."""
    var repeated = _repeated(query, len(column))
    for kind in _kinds():
        var label = what + String(" kind ", kind)
        _same_bits[D](
            vector_fold(query, column, kind, False, dtype),
            vector_fold(repeated, column, kind, False, dtype),
            label + " query left",
        )
        _same_bits[D](
            vector_fold(column, query, kind, False, dtype),
            vector_fold(column, repeated, kind, False, dtype),
            label + " query right",
        )


def _column[D: DType](rows: Int, width: Int) raises -> Series:
    """Values of mixed sign and size, different in every row."""
    var values = List[Scalar[D]]()
    for i in range(rows * width):
        var x = Scalar[D](((i * 37 + 11) % 101) - 50) / Scalar[D](7)
        values.append(x)
    return _vectors[D](values, width)


def test_query_row_matches_repeated_query() raises:
    for width in [1, 3, 8, 17]:
        var column32 = _column[DType.float32](9, width)
        var column64 = _column[DType.float64](9, width)
        var what = String("width ", width)
        _check_query[DType.float32](
            column32, column32.slice(4, 1), DataType.FLOAT32, what
        )
        _check_query[DType.float64](
            column64, column64.slice(4, 1), DataType.FLOAT64, what
        )
        # A Float32 query against Float64 rows is cast once, to Float64.
        _check_query[DType.float64](
            column64, column32.slice(2, 1), DataType.FLOAT64, what + " cast"
        )
        _check_query[DType.float64](
            column32, column64.slice(2, 1), DataType.FLOAT64, what + " cast"
        )


def test_query_row_of_integers_is_cast_alone() raises:
    # The query sits in the middle of a longer child: only its own three
    # elements are cast and read.
    var queries = Series(
        "q",
        ListColumn(
            [0, 2, 5, 6],
            Series("item", Column[Int64]([9, 9, 1, -2, 3, 9])),
        ),
    )
    var column = _column[DType.float32](5, 3)
    _check_query[DType.float32](
        column, queries.slice(1, 1), DataType.FLOAT32, "integer query"
    )
    var wide = _column[DType.float64](5, 3)
    _check_query[DType.float64](
        wide, queries.slice(1, 1), DataType.FLOAT64, "integer query"
    )


def test_query_row_with_null_and_empty_rows() raises:
    var column = Series(
        "v",
        ListColumn(
            [0, 2, 2, 4, 4, 6],
            Series("item", Column[Float64]([1, 2, 3, 4, -5, 0.5])),
            [UInt8(0b10101)],
        ),
    )
    # Rows 1 and 3 are null (row 1 over an empty span); the query has two
    # elements like every valid row.
    var query = _vectors[DType.float64]([0.25, -3], 2)
    _check_query[DType.float64](column, query, DataType.FLOAT64, "null rows")
    var out = vector_fold(
        query, column, VECTOR_INNER_PRODUCT, False, DataType.FLOAT64
    )
    assert_equal(out.null_count(), 2)
    # A null query gives a null for every row, whatever the rows hold.
    var missing = _vectors[DType.float64]([1, 2], 2, [False])
    _check_query[DType.float64](column, missing, DataType.FLOAT64, "null query")
    assert_equal(
        vector_fold(
            column, missing, VECTOR_DISTANCE, False, DataType.FLOAT64
        ).null_count(),
        5,
    )
    # Empty query against empty rows: 0, or null for cosine similarity.
    var empties = Series(
        "e",
        ListColumn(
            [0, 0, 0, 0], Series("item", Column[Float64](List[Float64]()))
        ),
    )
    var empty = empties.slice(0, 1)
    _check_query[DType.float64](empties, empty, DataType.FLOAT64, "empty")
    assert_equal(
        vector_fold(
            empties, empty, VECTOR_COSINE_SIMILARITY, False, DataType.FLOAT64
        ).null_count(),
        3,
    )
    # No rows at all: a result of no rows.
    var none = empties.slice(0, 0)
    assert_equal(
        len(
            vector_fold(
                query, none, VECTOR_INNER_PRODUCT, False, DataType.FLOAT64
            )
        ),
        0,
    )
    assert_equal(
        len(
            vector_fold(
                none, query, VECTOR_COSINE_SIMILARITY, False, DataType.FLOAT64
            )
        ),
        0,
    )


def test_query_row_on_rescaled_cosine_path() raises:
    # Norms that overflow or underflow, zero vectors, infinities and NaN,
    # as rows and as the query.
    var column = _vectors[DType.float32](
        [
            Float32(1e30),
            1e30,
            0,
            1e-30,
            2e-30,
            -1e-30,
            0,
            0,
            0,
            1,
            -2,
            3,
            inf[DType.float32](),
            1,
            1,
            nan[DType.float32](),
            1,
            1,
            -3e25,
            4e-25,
            1,
        ],
        3,
    )
    for row in range(len(column)):
        _check_query[DType.float32](
            column,
            column.slice(row, 1),
            DataType.FLOAT32,
            String("query row ", row),
        )
    var wide = _vectors[DType.float64](
        [1e200, -1e200, 1e-200, 3e-200, 0, 0, 2, -1, 1e308, 1e308],
        2,
    )
    for row in range(len(wide)):
        _check_query[DType.float64](
            wide, wide.slice(row, 1), DataType.FLOAT64, String("wide ", row)
        )


def test_query_row_against_sliced_and_chunked_rows() raises:
    var column = _column[DType.float32](12, 5)
    var query = column.slice(7, 1)
    _check_query[DType.float32](
        column.slice(3, 6), query, DataType.FLOAT32, "sliced"
    )
    var chunked = Series._from_chunks(
        [column.slice(0, 4), column.slice(4, 1), column.slice(5, 7)]
    )
    assert_true(chunked.is_chunked())
    for kind in _kinds():
        _same_bits[DType.float32](
            vector_fold(query, chunked, kind, False, DataType.FLOAT32),
            vector_fold(query, column, kind, False, DataType.FLOAT32),
            "chunked rows",
        )
        _same_bits[DType.float32](
            vector_fold(chunked, query, kind, False, DataType.FLOAT32),
            vector_fold(column, query, kind, False, DataType.FLOAT32),
            "chunked rows",
        )
    # Arrays take the same route as lists.
    var arrays = column.cast(DataType.array(DataType.FLOAT32, 5))
    var array_query = arrays.slice(7, 1)
    for kind in _kinds():
        _same_bits[DType.float32](
            vector_fold(array_query, arrays, kind, True, DataType.FLOAT32),
            vector_fold(query, column, kind, False, DataType.FLOAT32),
            "arrays",
        )
        _same_bits[DType.float32](
            vector_fold(arrays, array_query, kind, True, DataType.FLOAT32),
            vector_fold(column, query, kind, False, DataType.FLOAT32),
            "arrays",
        )


def test_query_row_errors() raises:
    var column = _column[DType.float64](4, 3)
    var short = _vectors[DType.float64]([1, 2], 2)
    with assert_raises(
        contains="list_distance: list lengths must be equal, found 2 and 3 in"
        " row 0"
    ):
        _ = vector_fold(short, column, VECTOR_DISTANCE, False, DataType.FLOAT64)
    with assert_raises(
        contains="list_distance: list lengths must be equal, found 3 and 2 in"
        " row 0"
    ):
        _ = vector_fold(column, short, VECTOR_DISTANCE, False, DataType.FLOAT64)
    # Two columns of different lengths, neither of one row, do not pair.
    with assert_raises(contains="vector operands have different lengths"):
        _ = vector_fold(
            column,
            column.slice(0, 3),
            VECTOR_DISTANCE,
            False,
            DataType.FLOAT64,
        )
    # A null element in the query fails on the side the query is on.
    var holed = Series(
        "q",
        ListColumn(
            [0, 3],
            Series("item", Column[Float64]([1, 2, 3], [True, False, True])),
        ),
    )
    with assert_raises(
        contains="list_inner_product: left argument can not contain nulls"
    ):
        _ = vector_fold(
            holed, column, VECTOR_INNER_PRODUCT, False, DataType.FLOAT64
        )
    with assert_raises(
        contains="list_inner_product: right argument can not contain nulls"
    ):
        _ = vector_fold(
            column, holed, VECTOR_INNER_PRODUCT, False, DataType.FLOAT64
        )
    # A null element in a row fails when the query reaches that row.
    var rows = Series(
        "v",
        ListColumn(
            [0, 3, 6],
            Series(
                "item",
                Column[Float64](
                    [1, 2, 3, 4, 5, 6], [True, True, True, True, False, True]
                ),
            ),
        ),
    )
    var query = _vectors[DType.float64]([1, 1, 1], 3)
    with assert_raises(
        contains="list_cosine_similarity: right argument can not contain"
        " nulls"
    ):
        _ = vector_fold(
            query, rows, VECTOR_COSINE_SIMILARITY, False, DataType.FLOAT64
        )
    # With a null on both sides of a row, the earlier one is reported, and
    # the left one when they sit at the same place: the same whether the
    # other operand is a column or one row.
    var early = Series(
        "q",
        ListColumn(
            [0, 3],
            Series("item", Column[Float64]([1, 2, 3], [False, True, True])),
        ),
    )
    var late = Series(
        "v",
        ListColumn(
            [0, 3, 6],
            Series(
                "item",
                Column[Float64](
                    [1, 2, 3, 4, 5, 6], [True, True, True, True, True, False]
                ),
            ),
        ),
    )
    for query in [early.copy(), _repeated(early, 2)]:
        with assert_raises(
            contains="list_distance: right argument can not contain nulls"
        ):
            _ = vector_fold(
                rows, query, VECTOR_DISTANCE, False, DataType.FLOAT64
            )
        with assert_raises(
            contains="list_distance: left argument can not contain nulls"
        ):
            _ = vector_fold(
                query, rows, VECTOR_DISTANCE, False, DataType.FLOAT64
            )
        with assert_raises(
            contains="list_distance: left argument can not contain nulls"
        ):
            _ = vector_fold(
                query, query, VECTOR_DISTANCE, False, DataType.FLOAT64
            )
    for query in [holed.copy(), _repeated(holed, 2)]:
        # holed's null is at 1: before late's (row 1, place 2) either way.
        with assert_raises(
            contains="list_distance: left argument can not contain nulls"
        ):
            _ = vector_fold(
                query, late, VECTOR_DISTANCE, False, DataType.FLOAT64
            )
        with assert_raises(
            contains="list_distance: right argument can not contain nulls"
        ):
            _ = vector_fold(
                late, query, VECTOR_DISTANCE, False, DataType.FLOAT64
            )
    # ... unless that row is null itself.
    var hidden = Series(
        "v",
        ListColumn(
            [0, 3, 6],
            Series(
                "item",
                Column[Float64](
                    [1, 2, 3, 4, 5, 6], [True, True, True, True, False, True]
                ),
            ),
            [UInt8(0b01)],
        ),
    )
    var out = vector_fold(
        query, hidden, VECTOR_INNER_PRODUCT, False, DataType.FLOAT64
    )
    assert_equal(out.null_count(), 1)
    assert_equal(out.get(0).numeric[DType.float64](), 6.0)


# The lane order against the reference order
# ===----------------------------------------------------------------------=== #


def _mixed[D: DType](rows: Int, width: Int, salt: Int) raises -> Series:
    """Values of mixed sign and size, different in every row and for
    every `salt`."""
    var values = List[Scalar[D]]()
    for i in range(rows * width):
        var x = Scalar[D](((i * 37 + salt * 59 + 11) % 101) - 50) / Scalar[D](7)
        values.append(x)
    if width == 0:
        # Empty rows: the offsets say how many.
        return Series(
            "v",
            ListColumn(
                List[Int64](length=rows + 1, fill=0),
                Series("item", Column[Scalar[D]](values^)),
            ),
        )
    return _vectors[D](values, width)


def _floats[D: DType](series: Series) raises -> List[Float64]:
    """A float column's values as Float64 (0 for a null)."""
    ref column = series._data[Column[Scalar[D]]]
    var values = List[Float64]()
    for i in range(len(series)):
        values.append(Float64(column._get(i)) if column._valid(i) else 0.0)
    return values^


def _within_bound[
    D: DType
](left: Series, right: Series, kind: Int, what: String) raises:
    """The lane-order fold of two columns against the reference fold.

    Both add the same products, in different orders. A sum of n terms
    computed in any order is within (n - 1) * eps * sum(|term|) of the
    exact sum, so two orders differ by at most twice that; the bounds
    below follow from it (for cosine similarity through Cauchy-Schwarz,
    sum(|x y|) <= |x| |y|), with room for the square root and the
    division."""
    var dtype = DataType.FLOAT32 if D == DType.float32 else DataType.FLOAT64
    var eps = 1.1920929e-07 if D == DType.float32 else 2.220446049250313e-16
    var got = vector_fold(left, right, kind, False, dtype)
    var reference = vector_fold(left, right, kind, False, dtype, reference=True)
    assert_equal(len(got), len(reference), what)
    var x = _floats[D](got)
    var y = _floats[D](reference)
    var a = left.list_column()
    var b = right.list_column()
    var xs = _floats[D](a.child().cast(dtype))
    var ys = _floats[D](b.child().cast(dtype))
    for i in range(len(got)):
        var at = what + String(" kind ", kind, " row ", i)
        assert_equal(got.get(i).is_null(), reference.get(i).is_null(), at)
        if got.get(i).is_null():
            continue
        var n = a._physical_count(i)
        var products = Float64(0)
        for k in range(n):
            products += abs(xs[a._start(i) + k] * ys[b._start(i) + k])
        var bound = Float64(0)
        if kind == VECTOR_INNER_PRODUCT:
            bound = 2 * Float64(n) * eps * products
        elif kind == VECTOR_DISTANCE:
            bound = 2 * Float64(n) * eps * abs(y[i])
        else:
            bound = 6 * Float64(n) * eps
        var gap = abs(x[i] - y[i])
        assert_true(
            gap <= bound,
            at + String(": ", x[i], " against ", y[i], " bound ", bound),
        )


def _exact[D: DType](left: Series, right: Series, what: String) raises:
    """Folds whose two orders must give the same bits."""
    var dtype = DataType.FLOAT32 if D == DType.float32 else DataType.FLOAT64
    for kind in _kinds():
        _same_bits[D](
            vector_fold(left, right, kind, False, dtype),
            vector_fold(left, right, kind, False, dtype, reference=True),
            what + String(" kind ", kind),
        )


def test_lane_order_stays_within_the_rounding_bound() raises:
    for width in [0, 3, 127, 128, 384, 768]:
        var what = String("width ", width)
        var a32 = _mixed[DType.float32](5, width, 1)
        var b32 = _mixed[DType.float32](5, width, 2)
        var a64 = _mixed[DType.float64](5, width, 1)
        var b64 = _mixed[DType.float64](5, width, 2)
        for kind in _kinds():
            _within_bound[DType.float32](a32, b32, kind, what)
            _within_bound[DType.float64](a64, b64, kind, what)
            # One query row against the column, from either side.
            _within_bound[DType.float32](a32, a32, kind, what + " self")
        if width > 0:
            _check_query[DType.float32](
                a32, b32.slice(3, 1), DataType.FLOAT32, what
            )
            _check_query[DType.float64](
                a64, b64.slice(3, 1), DataType.FLOAT64, what
            )


def test_rows_shorter_than_one_vector_keep_the_reference_bits() raises:
    # Below eight Float32 or four Float64 elements there is no full vector
    # of lanes: every element is added one at a time, as the reference
    # adds it.
    for width in [0, 1, 3, 7]:
        _exact[DType.float32](
            _mixed[DType.float32](6, width, 3),
            _mixed[DType.float32](6, width, 4),
            String("f32 width ", width),
        )
    for width in [0, 1, 3]:
        _exact[DType.float64](
            _mixed[DType.float64](6, width, 3),
            _mixed[DType.float64](6, width, 4),
            String("f64 width ", width),
        )


def test_lane_order_is_exact_where_sums_are() raises:
    # Small integers: every product and partial sum is an integer a float
    # holds exactly, so no order rounds and both give the same bits.
    for width in [8, 127, 128, 384, 768]:
        var left = List[Float32]()
        var right = List[Float32]()
        for i in range(3 * width):
            left.append(Float32((i * 7) % 13 - 6))
            right.append(Float32((i * 5) % 11 - 5))
        var a = _vectors[DType.float32](left, width)
        var b = _vectors[DType.float32](right, width)
        # Cosine similarity too: its three sums are exact, and the rest is
        # the same arithmetic on the same numbers.
        _exact[DType.float32](a, b, String("width ", width))


def test_lane_order_over_sliced_children() raises:
    # The lists' offsets do not start at 0 and the child is a window of a
    # longer column: the loads start where the row starts.
    var width = 40
    var whole = _mixed[DType.float64](9, width, 5)
    var other = _mixed[DType.float64](9, width, 6)
    var sliced = whole.slice(2, 5)
    var others = other.slice(3, 5)
    for kind in _kinds():
        _within_bound[DType.float64](sliced, others, kind, "sliced lists")
    var child = other.list_column().child().slice(3 * width, 5 * width)
    var offsets = List[Int64]()
    for i in range(6):
        offsets.append(Int64(i * width))
    var windowed = Series("w", ListColumn(offsets^, child^))
    for kind in _kinds():
        _same_bits[DType.float64](
            vector_fold(sliced, windowed, kind, False, DataType.FLOAT64),
            vector_fold(sliced, others, kind, False, DataType.FLOAT64),
            "windowed child",
        )


def test_lane_order_with_nulls() raises:
    var width = 20
    var a = _mixed[DType.float32](4, width, 7)
    var b = _mixed[DType.float32](4, width, 8)
    # Row 2 is null; its stored elements hold a null of their own, which
    # is not read. The other rows give what they give without any nulls.
    var holes = List[Bool](length=4 * width, fill=True)
    holes[2 * width + 5] = False
    var offsets = List[Int64]()
    for i in range(5):
        offsets.append(Int64(i * width))
    var values = b.list_column().child()._data[Column[Float32]].to_list()
    var holed = Series(
        "h",
        ListColumn(
            offsets.copy(),
            Series("item", Column[Float32](values.copy(), holes)),
            [UInt8(0b1011)],
        ),
    )
    for kind in _kinds():
        var got = vector_fold(a, holed, kind, False, DataType.FLOAT32)
        var plain = vector_fold(a, b, kind, False, DataType.FLOAT32)
        assert_true(got.get(2).is_null())
        for i in [0, 1, 3]:
            assert_true(got.get(i) == plain.get(i), String("row ", i))
        _within_bound[DType.float32](a, holed, kind, "null row")
        _within_bound[DType.float32](holed, a, kind, "null row")
    # The same null in a valid row raises, in either order of summing.
    var exposed = Series(
        "h",
        ListColumn(
            offsets.copy(),
            Series("item", Column[Float32](values.copy(), holes)),
        ),
    )
    for reference in [False, True]:
        with assert_raises(
            contains="list_distance: right argument can not contain nulls"
        ):
            _ = vector_fold(
                a,
                exposed,
                VECTOR_DISTANCE,
                False,
                DataType.FLOAT32,
                reference=reference,
            )
        with assert_raises(
            contains="list_distance: left argument can not contain nulls"
        ):
            _ = vector_fold(
                exposed,
                a,
                VECTOR_DISTANCE,
                False,
                DataType.FLOAT32,
                reference=reference,
            )


def _wide[D: DType](rows: List[List[Scalar[D]]]) raises -> Series:
    var values = List[Scalar[D]]()
    for row in rows:
        values.extend(row.copy())
    return _vectors[D](values, len(rows[0]))


def _spread[D: DType](first: List[Scalar[D]], width: Int) -> List[Scalar[D]]:
    """`first` repeated to `width` elements."""
    var row = List[Scalar[D]]()
    for k in range(width):
        row.append(first[k % len(first)])
    return row^


def test_lane_order_special_values() raises:
    var width = 70
    var zero = _spread[DType.float32]([Float32(0)], width)
    var ones = _spread[DType.float32]([Float32(1), -2, 3], width)
    var huge = _spread[DType.float32]([Float32(1e30), 2e30], width)
    var tiny = _spread[DType.float32]([Float32(1e-30), -3e-30], width)
    var with_nan = ones.copy()
    with_nan[33] = nan[DType.float32]()
    var with_inf = ones.copy()
    with_inf[41] = inf[DType.float32]()
    var both_inf = with_inf.copy()
    both_inf[2] = -inf[DType.float32]()
    var a = _wide[DType.float32](
        [
            zero.copy(),
            ones.copy(),
            huge.copy(),
            tiny.copy(),
            with_nan.copy(),
            with_inf.copy(),
            both_inf.copy(),
            ones.copy(),
        ]
    )
    var b = _wide[DType.float32](
        [
            ones.copy(),
            zero.copy(),
            huge.copy(),
            tiny.copy(),
            ones.copy(),
            ones.copy(),
            ones.copy(),
            huge.copy(),
        ]
    )
    var f32 = DataType.FLOAT32
    var cos = vector_fold(a, b, VECTOR_COSINE_SIMILARITY, False, f32)
    var cos_ref = vector_fold(
        a, b, VECTOR_COSINE_SIMILARITY, False, f32, reference=True
    )
    var dot = vector_fold(a, b, VECTOR_INNER_PRODUCT, False, f32)
    var dist = vector_fold(a, b, VECTOR_DISTANCE, False, f32)
    var c = _floats[DType.float32](cos)
    var c_ref = _floats[DType.float32](cos_ref)
    var d = _floats[DType.float32](dot)
    var e = _floats[DType.float32](dist)
    # A zero vector on either side: no direction; product 0.
    assert_true(isnan(c[0]) and isnan(c[1]))
    assert_equal(d[0], 0.0)
    assert_equal(d[1], 0.0)
    # Squares past the float range: the sums are infinite in any order,
    # so both orders take the rescaled path, which adds one element at a
    # time: the same bits, and the angle is kept.
    assert_true(d[2] > 1e300)
    assert_equal(e[2], 0.0)
    assert_equal(c[2], c_ref[2])
    assert_true(abs(c[2] - 1.0) <= 1e-6)
    # Squares below it: the same path from the other end.
    assert_equal(c[3], c_ref[3])
    assert_true(abs(c[3] - 1.0) <= 1e-6)
    assert_equal(c[7], c_ref[7])
    # NaN and infinities spread to the result.
    assert_true(isnan(c[4]) and isnan(d[4]) and isnan(e[4]))
    assert_true(isnan(c[5]) and d[5] > 1e300 and e[5] > 1e300)
    assert_true(isnan(c[6]) and isnan(d[6]) and e[6] > 1e300)
    for i in [4, 5, 6]:
        assert_true(isnan(c_ref[i]))


def test_lane_order_under_cancellation() raises:
    # Large terms that cancel to a small sum: the two orders round
    # differently, and may differ by much more than the result's own
    # size, but never by more than the bound on a sum of these terms.
    for width in [64, 127, 384]:
        var left = List[Float64]()
        var right = List[Float64]()
        for row in range(3):
            for k in range(width):
                var sign = Float64(1) if (k + row) % 2 == 0 else Float64(-1)
                left.append(sign * (1e8 + Float64(k) * 0.37 + Float64(row)))
                right.append(1e8 - Float64(k % 5) * 0.11)
        var a = _vectors[DType.float64](left, width)
        var b = _vectors[DType.float64](right, width)
        _within_bound[DType.float64](
            a, b, VECTOR_INNER_PRODUCT, String("width ", width)
        )
        var narrow_left = List[Float32]()
        var narrow_right = List[Float32]()
        for i in range(len(left)):
            narrow_left.append(Float32(left[i] / 1e4))
            narrow_right.append(Float32(right[i] / 1e4))
        _within_bound[DType.float32](
            _vectors[DType.float32](narrow_left, width),
            _vectors[DType.float32](narrow_right, width),
            VECTOR_INNER_PRODUCT,
            String("f32 width ", width),
        )


def test_float16_lists_widen_before_the_lanes() raises:
    # Float16 elements are summed as Float32, in either order.
    var width = 24
    var values = List[Float16]()
    var wide = List[Float32]()
    for i in range(3 * width):
        var x = Float16((i * 5) % 17 - 8) / Float16(4)
        values.append(x)
        wide.append(Float32(x))
    var offsets = List[Int64]()
    for i in range(4):
        offsets.append(Int64(i * width))
    var halves = Series(
        "h", ListColumn(offsets^, Series("item", Column[Float16](values^)))
    )
    var singles = _vectors[DType.float32](wide, width)
    for kind in _kinds():
        _same_bits[DType.float32](
            vector_fold(halves, halves, kind, False, DataType.FLOAT32),
            vector_fold(singles, singles, kind, False, DataType.FLOAT32),
            "float16",
        )
        _same_bits[DType.float32](
            vector_fold(
                halves, singles, kind, False, DataType.FLOAT32, reference=True
            ),
            vector_fold(
                singles, singles, kind, False, DataType.FLOAT32, reference=True
            ),
            "float16 reference",
        )
