"""fill_null, coalesce and when/then/otherwise move whole rows, so they
apply to list, array and struct columns as to any other: a row is taken from
one input or the other with everything beneath it. The same eager and lazy,
whatever the columns' chunks."""
# contract-group: expr.nested
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    BoolColumn,
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    StringColumn,
    StructColumn,
    coalesce,
    col,
    null,
    when,
)
from tests.support.coverage_generators import offset_layout, chunk_layout


def _lists(
    name: String, var offsets: List[Int64], var values: List[Int64], bits: Int
) raises -> Series:
    return Series(
        name,
        ListColumn(
            offsets^, Series("item", Column[Int64](values^)), [UInt8(bits)]
        ),
    )


def _records(
    name: String,
    var a: List[Int64],
    var a_valid: List[Bool],
    var b: List[String],
    bits: Int,
) raises -> Series:
    return Series(
        name,
        StructColumn(
            [
                Series("a", Column[Int64](a^, a_valid^)),
                Series("b", StringColumn(b^)),
            ],
            [UInt8(bits)],
        ),
    )


def _frame() raises -> DataFrame:
    """p: true, false, null, false, true
    l: [1], null, [2, 3], null, []
    m: [9], [8, 7], null, null, [6]
    s: {1, x}, null, {null, z}, null, {5, v}
    t: {5, q}, {6, r}, null, null, {9, u}
    a, b: one-element arrays; l32: m as lists of Int32.
    w: [7, 1], [8, 1], null, null, [6, 2] as two-element arrays
    v32: [1, 2], [3, 4], [5, 6], null, null as two-element arrays of Int32"""
    var frame = DataFrame(
        [
            Series("k", Column[Int64]([1, 2, 3, 4, 5])),
            Series(
                "p",
                BoolColumn(
                    [True, False, False, False, True],
                    [True, True, False, True, True],
                ),
            ),
            _lists("l", [0, 1, 1, 3, 3, 3], [1, 2, 3], 0b10101),
            _lists("m", [0, 1, 3, 3, 3, 4], [9, 8, 7, 6], 0b10011),
            _records(
                "s",
                [1, 0, 0, 4, 5],
                [True, True, False, True, True],
                ["x", "", "z", "w", "v"],
                0b10101,
            ),
            _records(
                "t",
                [5, 6, 7, 8, 9],
                [True, True, True, True, True],
                ["q", "r", "s", "t", "u"],
                0b10011,
            ),
            _lists("a", [0, 1, 1, 2, 2, 3], [1, 3, 5], 0b10101),
            _lists("b", [0, 1, 2, 2, 2, 3], [7, 8, 9], 0b10011),
            _lists("w", [0, 2, 4, 4, 4, 6], [7, 1, 8, 1, 6, 2], 0b10011),
            _lists("v32", [0, 2, 4, 6, 6, 6], [1, 2, 3, 4, 5, 6], 0b00111),
        ]
    )
    return frame.with_columns(
        [
            col("a").list().to_array(1),
            col("b").list().to_array(1),
            col("m").cast(DataType.list(DataType.INT32)).alias("l32"),
            col("w").list().to_array(2),
            col("v32").cast(DataType.array(DataType.INT32, 2)),
        ]
    )


def _check(exprs: List[Expr], expected: DataFrame) raises:
    """`exprs` over the frame give `expected`: eager and lazy, over one
    chunk, a window of a larger one and several chunks."""
    var source = _frame()
    for variant in range(3):
        var frame = (
            source.copy() if variant
            == 0 else offset_layout(source) if variant
            == 1 else chunk_layout(source)
        )
        var eager = frame.select_exprs(exprs)
        assert_true(eager.equals(expected), String("eager, layout ", variant))
        for optimize in [False, True]:
            for streaming in [False, True]:
                for batch in [1, 2, 64]:
                    var lazy = (
                        frame.lazy()
                        .select_exprs(exprs)
                        .collect(
                            engine="cpu",
                            optimize=optimize,
                            streaming=streaming,
                            batch_size=batch,
                        )
                    )
                    assert_true(
                        lazy.equals(expected),
                        String("lazy, layout ", variant, ", batch ", batch),
                    )


def _arrays(lists: Series) raises -> DataFrame:
    return DataFrame([lists.copy()]).with_columns([col("o").list().to_array(1)])


def test_fill_null_lists() raises:
    var expected = DataFrame(
        [_lists("o", [0, 1, 3, 5, 5, 5], [1, 8, 7, 2, 3], 0b10111)]
    )
    _check([col("l").fill_null(col("m")).alias("o")], expected)
    _check([coalesce(col("l"), col("m")).alias("o")], expected)
    # A typed null fills nothing.
    _check(
        [col("l").fill_null(null(DataType.list(DataType.INT64))).alias("o")],
        DataFrame([_lists("o", [0, 1, 1, 3, 3, 3], [1, 2, 3], 0b10101)]),
    )
    # One list for every null row: [9].
    _check(
        [col("l").fill_null(col("m").first()).alias("o")],
        DataFrame([_lists("o", [0, 1, 2, 4, 5, 5], [1, 9, 2, 3, 9], 0b11111)]),
    )
    # Lists of narrower elements widen to the common element type.
    _check([col("l").fill_null(col("l32")).alias("o")], expected)


def test_fill_null_arrays() raises:
    _check(
        [col("a").fill_null(col("b")).alias("o")],
        _arrays(_lists("o", [0, 1, 2, 3, 3, 4], [1, 8, 3, 5], 0b10111)),
    )
    _check(
        [coalesce(col("b"), col("a")).alias("o")],
        _arrays(_lists("o", [0, 1, 2, 3, 3, 4], [7, 8, 3, 9], 0b10111)),
    )


def test_fill_null_structs() raises:
    _check(
        [col("s").fill_null(col("t")).alias("o")],
        DataFrame(
            [
                _records(
                    "o",
                    [1, 6, 0, 0, 5],
                    [True, True, False, False, True],
                    ["x", "r", "z", "", "v"],
                    0b10111,
                )
            ]
        ),
    )


def test_when_lists() raises:
    # then where p is true, otherwise where it is false or null.
    var expected = DataFrame(
        [_lists("o", [0, 1, 3, 3, 3, 3], [1, 8, 7], 0b10011)]
    )
    _check(
        [when(col("p")).then(col("l")).otherwise(col("m")).alias("o")],
        expected,
    )
    _check(
        [when(col("p")).then(col("l")).otherwise(col("l32")).alias("o")],
        expected,
    )
    # No otherwise, or a null one: null where p is not true.
    var only_then = DataFrame([_lists("o", [0, 1, 1, 1, 1, 1], [1], 0b10001)])
    _check([when(col("p")).then(col("l")).alias("o")], only_then)
    _check(
        [
            when(col("p"))
            .then(col("l"))
            .otherwise(null(DataType.list(DataType.INT64)))
            .alias("o")
        ],
        only_then,
    )
    _check(
        [
            when(col("p"))
            .then(null(DataType.list(DataType.INT64)))
            .otherwise(col("l"))
            .alias("o")
        ],
        DataFrame([_lists("o", [0, 0, 0, 2, 2, 2], [2, 3], 0b00100)]),
    )
    # A one-row branch stands for every row.
    _check(
        [when(col("p")).then(col("l").first()).otherwise(col("m")).alias("o")],
        DataFrame([_lists("o", [0, 1, 3, 3, 3, 4], [1, 8, 7, 1], 0b10011)]),
    )


def test_when_arrays_and_structs() raises:
    _check(
        [when(col("p")).then(col("a")).otherwise(col("b")).alias("o")],
        _arrays(_lists("o", [0, 1, 2, 2, 2, 3], [1, 8, 5], 0b10011)),
    )
    _check(
        [when(col("p")).then(col("s")).otherwise(col("t")).alias("o")],
        DataFrame(
            [
                _records(
                    "o",
                    [1, 6, 0, 0, 5],
                    [True, True, False, False, True],
                    ["x", "r", "", "", "v"],
                    0b10011,
                )
            ]
        ),
    )


def test_nested_fill_and_choice_need_one_type() raises:
    var frame = _frame()
    for lazy in [False, True]:
        with assert_raises(contains="requires matching dtypes"):
            var exprs: List[Expr] = [col("l").fill_null(col("s"))]
            if lazy:
                _ = frame.lazy().select_exprs(exprs).collect()
            else:
                _ = frame.select_exprs(exprs)
        with assert_raises(contains="require matching dtypes"):
            var exprs: List[Expr] = [
                when(col("p")).then(col("l")).otherwise(col("s"))
            ]
            if lazy:
                _ = frame.lazy().select_exprs(exprs).collect()
            else:
                _ = frame.select_exprs(exprs)
        with assert_raises(contains="require matching dtypes"):
            var exprs: List[Expr] = [
                when(col("p")).then(col("a")).otherwise(col("s"))
            ]
            if lazy:
                _ = frame.lazy().select_exprs(exprs).collect()
            else:
                _ = frame.select_exprs(exprs)
        with assert_raises(contains="requires matching dtypes"):
            var exprs: List[Expr] = [col("a").fill_null(col("s"))]
            if lazy:
                _ = frame.lazy().select_exprs(exprs).collect()
            else:
                _ = frame.select_exprs(exprs)


def _pairs(lists: Series) raises -> DataFrame:
    return DataFrame([lists.copy()]).with_columns([col("o").list().to_array(2)])


def test_fill_null_between_lists_and_arrays() raises:
    """The rows of a fill come from both sides, so its type holds the rows
    of each: a list when either side is one, or when two arrays differ in
    width; an array when both are arrays of one width."""
    # Arrays of one and of two elements.
    _check(
        [col("a").fill_null(col("w")).alias("o")],
        DataFrame([_lists("o", [0, 1, 3, 4, 4, 5], [1, 8, 1, 3, 5], 0b10111)]),
    )
    _check(
        [col("w").fill_null(col("a")).alias("o")],
        DataFrame(
            [_lists("o", [0, 2, 4, 5, 5, 7], [7, 1, 8, 1, 3, 6, 2], 0b10111)]
        ),
    )
    # A list and an array, either way round, also of other elements.
    _check(
        [col("l").fill_null(col("b")).alias("o")],
        DataFrame([_lists("o", [0, 1, 2, 4, 4, 4], [1, 8, 2, 3], 0b10111)]),
    )
    var filled = DataFrame(
        [_lists("o", [0, 1, 3, 4, 4, 5], [1, 8, 7, 3, 5], 0b10111)]
    )
    _check([col("a").fill_null(col("m")).alias("o")], filled)
    _check([col("a").fill_null(col("l32")).alias("o")], filled)
    # Arrays of one width whose elements differ stay arrays of that width.
    _check(
        [col("w").fill_null(col("v32")).alias("o")],
        _pairs(
            _lists("o", [0, 2, 4, 6, 6, 8], [7, 1, 8, 1, 5, 6, 6, 2], 0b10111)
        ),
    )
    _check(
        [col("v32").fill_null(col("w")).alias("o")],
        _pairs(
            _lists("o", [0, 2, 4, 6, 6, 8], [1, 2, 3, 4, 5, 6, 6, 2], 0b10111)
        ),
    )
    # coalesce is a chain of fills: the first list or other width makes
    # the rest lists.
    _check(
        [coalesce(col("a"), col("w"), col("l")).alias("o")],
        DataFrame([_lists("o", [0, 1, 3, 4, 4, 5], [1, 8, 1, 3, 5], 0b10111)]),
    )
    _check(
        [coalesce(col("w"), col("l"), col("a")).alias("o")],
        DataFrame(
            [_lists("o", [0, 2, 4, 6, 6, 8], [7, 1, 8, 1, 2, 3, 6, 2], 0b10111)]
        ),
    )


def test_when_between_lists_and_arrays() raises:
    """A choice's rows come from both branches, as a fill's do."""
    # then where p is true (rows 0 and 4), otherwise elsewhere.
    _check(
        [when(col("p")).then(col("a")).otherwise(col("w")).alias("o")],
        DataFrame([_lists("o", [0, 1, 3, 3, 3, 4], [1, 8, 1, 5], 0b10011)]),
    )
    _check(
        [when(col("p")).then(col("l")).otherwise(col("a")).alias("o")],
        DataFrame([_lists("o", [0, 1, 1, 2, 2, 2], [1, 3], 0b10101)]),
    )
    _check(
        [when(col("p")).then(col("b")).otherwise(col("l32")).alias("o")],
        DataFrame([_lists("o", [0, 1, 3, 3, 3, 4], [7, 8, 7, 9], 0b10011)]),
    )
    _check(
        [when(col("p")).then(col("w")).otherwise(col("v32")).alias("o")],
        _pairs(
            _lists("o", [0, 2, 4, 6, 6, 8], [7, 1, 3, 4, 5, 6, 6, 2], 0b10111)
        ),
    )


def test_update_writes_nested_columns() raises:
    """update fills each shared column from the other frame's non-null
    values (or every matched value with include_nulls)."""
    var source = _frame()
    var left = source.select_exprs([col("k"), col("l"), col("s")])
    var right = source.select_exprs(
        [col("k"), col("m").alias("l"), col("t").alias("s")]
    )
    var expected = DataFrame(
        [
            Series("k", Column[Int64]([1, 2, 3, 4, 5])),
            _lists("l", [0, 1, 3, 5, 5, 6], [9, 8, 7, 2, 3, 6], 0b10111),
            _records(
                "s",
                [5, 6, 0, 0, 9],
                [True, True, False, False, True],
                ["q", "r", "z", "", "u"],
                0b10111,
            ),
        ]
    )
    assert_true(left.update(right, ["k"]).equals(expected))
    assert_true(
        left.lazy().update(right.lazy(), ["k"]).collect().equals(expected)
    )
    var overwritten = right.select_exprs([col("k"), col("l"), col("s")])
    assert_true(
        left.update(right, ["k"], include_nulls=True).equals(overwritten)
    )
    assert_true(
        left.lazy()
        .update(right.lazy(), ["k"], include_nulls=True)
        .collect()
        .equals(overwritten)
    )
