"""Integer bit operations and the bitwise reductions, eager and lazy."""
# contract-group: expr.bitwise
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Expr, Series, col, lit
from tests.support.coverage_generators import chunk_layout, offset_layout

comptime NULL = Int64.min


def _values(series: Series) raises -> List[Int64]:
    """The series as Int64 values, NULL for a null row."""
    var wide = series.cast(DataType.INT64).rechunk()
    ref column = wide._data[Column[Int64]]
    var out = List[Int64]()
    for i in range(len(column)):
        out.append(column._get(i) if column._valid(i) else NULL)
    return out^


def _check(
    frame: DataFrame, name: String, dtype: DataType, expected: List[Int64]
) raises:
    var column = frame.column(name)
    assert_equal(column.dtype(), dtype)
    var got = _values(column)
    assert_equal(len(got), len(expected))
    for i in range(len(got)):
        assert_equal(got[i], expected[i], name + " row " + String(i))


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2, 2, 3])),
            Series(
                "x",
                Column[Int16](
                    [5, 3, -8, 12, 7], [True, True, True, True, False]
                ),
            ),
            Series("u", Column[UInt8]([1, 2, 255, 4, 5])),
            Series("n", Column[Int64]([0, 1, 2, 15, 70])),
            Series("b", Column[Bool]([True, False, True, True, False])),
        ]
    )


def _elementwise() -> List[Expr]:
    return [
        (col("x") & 6).alias("and"),
        (col("x") | col("u")).alias("or"),
        (col("x") ^ 1).alias("xor"),
        (~col("x")).alias("not"),
        (~col("u")).alias("not_u"),
        col("x").shift_left(col("n")).alias("shl"),
        (col("x") >> 1).alias("shr"),
        col("u").shift_right(col("n")).alias("shr_u"),
        col("x").bitwise_count_ones().alias("ones"),
        col("x").bitwise_count_zeros().alias("zeros"),
        col("x").bitwise_leading_zeros().alias("lz"),
        col("x").bitwise_trailing_zeros().alias("tz"),
        col("x").bitwise_leading_ones().alias("lo"),
        col("u").bitwise_trailing_ones().alias("to"),
    ]


def _check_elementwise(result: DataFrame) raises:
    _check(result, "and", DataType.INT16, [4, 2, 0, 4, NULL])
    # Int16 | UInt8 meet in Int16.
    _check(result, "or", DataType.INT16, [5, 3, -1, 12, NULL])
    _check(result, "xor", DataType.INT16, [4, 2, -7, 13, NULL])
    _check(result, "not", DataType.INT16, [-6, -4, 7, -13, NULL])
    _check(result, "not_u", DataType.UINT8, [254, 253, 0, 251, 250])
    # Bits past the top are dropped; 15 places moves 12's bits out.
    _check(result, "shl", DataType.INT16, [5, 6, -32, 0, NULL])
    _check(result, "shr", DataType.INT16, [2, 1, -4, 6, NULL])
    _check(result, "shr_u", DataType.UINT8, [1, 1, 63, 0, 0])
    _check(result, "ones", DataType.UINT32, [2, 2, 13, 2, NULL])
    _check(result, "zeros", DataType.UINT32, [14, 14, 3, 14, NULL])
    _check(result, "lz", DataType.UINT32, [13, 14, 0, 12, NULL])
    _check(result, "tz", DataType.UINT32, [0, 0, 3, 2, NULL])
    _check(result, "lo", DataType.UINT32, [0, 0, 13, 0, NULL])
    _check(result, "to", DataType.UINT32, [1, 0, 8, 0, 1])


def test_integer_bit_operations_eager_lazy_and_layouts() raises:
    var frame = _frame()
    for source in [frame.copy(), offset_layout(frame), chunk_layout(frame)]:
        _check_elementwise(source.select_exprs(_elementwise()))
        _check_elementwise(
            source.lazy()
            .select_exprs(_elementwise())
            .collect(engine="cpu", batch_size=2)
        )


def test_bit_operations_edges_and_errors() raises:
    var frame = DataFrame(
        [
            Series("i8", Column[Int8]([-128, 127, -1, 0])),
            Series("u64", Column[UInt64]([UInt64.max, 1, 0, 1 << 63])),
            Series("f", Column[Float64]([1.0, 2.0, 3.0, 4.0])),
            Series("b", Column[Bool]([True, False, True, False])),
        ]
    )
    var result = frame.select_exprs(
        [
            (col("i8") << 7).alias("shl"),
            col("i8").shift_right(8).alias("shr"),
            col("i8").shift_left(200).alias("far"),
            col("u64").bitwise_leading_zeros().alias("lz"),
            col("u64").bitwise_count_ones().alias("ones"),
            col("i8").bitwise_trailing_zeros().alias("tz"),
        ]
    )
    _check(result, "shl", DataType.INT8, [0, -128, -128, 0])
    _check(result, "shr", DataType.INT8, [-1, 0, -1, 0])
    _check(result, "far", DataType.INT8, [0, 0, 0, 0])
    _check(result, "lz", DataType.UINT32, [0, 63, 64, 0])
    _check(result, "ones", DataType.UINT32, [64, 1, 0, 1])
    _check(result, "tz", DataType.UINT32, [7, 0, 0, 8])
    _check(
        frame.select((lit(6) & lit(3)).alias("lits")),
        "lits",
        DataType.INT64,
        [2],
    )
    # Mixed Bool and integer operands raise rather than coerce.
    with assert_raises(contains="does not mix Bool and integer"):
        _ = frame.select(col("i8") & col("b"))
    with assert_raises(contains="cannot be used with bool"):
        _ = frame.select(col("b") | 4)
    with assert_raises(contains="requires"):
        _ = frame.select(col("f") & col("f"))
    with assert_raises(contains="requires"):
        _ = frame.select(col("f").bitwise_count_ones())
    with assert_raises(contains="negative number of places"):
        _ = frame.select(col("i8").shift_left(-1))
    with assert_raises(contains="negative number of places"):
        _ = frame.lazy().select(col("i8") >> -2).collect()
    # Bool logic is unchanged.
    var logic = frame.select((col("b") & ~col("b")).alias("x"))
    assert_equal(logic.column("x").dtype(), DataType.BOOL)


def _reductions() -> List[Expr]:
    return [
        col("x").bitwise_and().alias("and"),
        col("x").bitwise_or().alias("or"),
        col("x").bitwise_xor().alias("xor"),
        col("u").bitwise_and().alias("and_u"),
        col("b").bitwise_or().alias("or_b"),
        col("b").bitwise_and().alias("and_b"),
    ]


def test_bitwise_reductions_select_agg_and_over() raises:
    var frame = _frame()
    for source in [frame.copy(), offset_layout(frame), chunk_layout(frame)]:
        for result in [
            source.select_exprs(_reductions()),
            source.lazy()
            .select_exprs(_reductions())
            .collect(engine="cpu", batch_size=2),
        ]:
            _check(result, "and", DataType.INT16, [0])
            _check(result, "or", DataType.INT16, [-1])
            _check(result, "xor", DataType.INT16, [-14])
            _check(result, "and_u", DataType.UINT8, [0])
            assert_equal(result.column("or_b").dtype(), DataType.BOOL)
            _check(result, "or_b", DataType.BOOL, [1])
            _check(result, "and_b", DataType.BOOL, [0])
        for result in [
            source.group_by("g").agg(_reductions()).sort("g"),
            source.lazy()
            .group_by("g")
            .agg(_reductions())
            .sort("g")
            .collect(engine="cpu", batch_size=2),
        ]:
            _check(result, "and", DataType.INT16, [1, 8, NULL])
            _check(result, "or", DataType.INT16, [7, -4, NULL])
            _check(result, "xor", DataType.INT16, [6, -12, NULL])
            _check(result, "and_u", DataType.UINT8, [0, 4, 5])
            _check(result, "or_b", DataType.BOOL, [1, 1, 0])
            _check(result, "and_b", DataType.BOOL, [0, 1, 0])
        var window = (
            source.lazy()
            .select(col("x").bitwise_or().over("g").alias("w"))
            .collect(engine="cpu", batch_size=2)
        )
        _check(window, "w", DataType.INT16, [7, 7, -4, -4, NULL])
        _check(
            source.select(col("x").bitwise_xor().over("g").alias("w")),
            "w",
            DataType.INT16,
            [6, 6, -12, -12, NULL],
        )
    var empty = frame.clear().select_exprs(_reductions())
    _check(empty, "and", DataType.INT16, [NULL])
    _check(empty, "xor", DataType.INT16, [NULL])
    with assert_raises(contains="bitwise_and requires"):
        _ = DataFrame([Series("f", Column[Float64]([1.0]))]).select(
            col("f").bitwise_and()
        )


def test_bitwise_reductions_merge_across_workers() raises:
    var values = List[Int64]()
    var groups = List[Int64]()
    for row in range(20000):
        values.append(Int64((row * 2654435761) % 1048576))
        groups.append(Int64(row % 7))
    var frame = DataFrame(
        [
            Series("g", Column[Int64](groups^)),
            Series("x", Column[Int64](values.copy())),
        ]
    )
    var all_and = Int64(-1)
    var all_or = Int64(0)
    var all_xor = Int64(0)
    for value in values:
        all_and &= value
        all_or |= value
        all_xor ^= value
    var exprs: List[Expr] = [
        col("x").bitwise_and().alias("a"),
        col("x").bitwise_or().alias("o"),
        col("x").bitwise_xor().alias("x"),
    ]
    var whole = frame.lazy().select_exprs(exprs).collect(batch_size=1000)
    _check(whole, "a", DataType.INT64, [all_and])
    _check(whole, "o", DataType.INT64, [all_or])
    _check(whole, "x", DataType.INT64, [all_xor])
    var grouped = (
        frame.lazy().group_by("g").agg(exprs).sort("g").collect(batch_size=999)
    )
    var eager = frame.group_by("g").agg(exprs).sort("g")
    for name in ["a", "o", "x"]:
        var lazy_values = _values(grouped.column(name))
        var eager_values = _values(eager.column(name))
        for i in range(7):
            assert_equal(lazy_values[i], eager_values[i])
    var xor_total = Int64(0)
    for value in _values(grouped.column("x")):
        xor_total ^= value
    assert_equal(xor_total, all_xor)
