"""The vector folds (inner product, cosine similarity, Euclidean distance)
with a one-row query operand give the bits the same fold gives when the
query is repeated into a column of its own: either side, lists and arrays,
null and empty rows, sliced and chunked inputs, casts, and values that send
cosine similarity down its rescaled path."""
# contract-group: types.array
from std.math import inf, nan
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
