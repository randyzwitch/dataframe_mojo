"""Array (fixed-size list) is a list type whose every valid row holds the
same number of elements. It is named, parsed and compared as its own type,
casts to and from lists with a width check, keeps its type through row
operations, and round-trips through Arrow, IPC and Parquet as Arrow's
fixed_size_list. The `.arr()` namespace runs the list operations, the same
eager and lazy."""
# contract-group: types.array
from std.os import getenv
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import (
    ArrowArray,
    ArrowSchema,
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    col,
    concat_list,
    concat,
    export_arrow,
    import_arrow,
    null,
    read_ipc,
    read_parquet,
    write_ipc,
    write_parquet,
)


def _int_lists() raises -> Series:
    """[1, 2, 3], [4, null, 6], null, [null, null, null]; the null row
    keeps a payload of its own beneath it."""
    var child = Series(
        "item",
        Column[Int64](
            [1, 2, 3, 4, 0, 6, 9, 9, 9, 0, 0, 0],
            [
                True,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                False,
                False,
                False,
            ],
        ),
    )
    return Series("a", ListColumn([0, 3, 6, 9, 12], child^, [UInt8(0b1011)]))


def _frame() raises -> DataFrame:
    var arrays = _int_lists().cast(DataType.array(DataType.INT64, 3))
    return DataFrame([Series("id", Column[Int64]([0, 1, 2, 3])), arrays^])


def _run(frame: DataFrame, exprs: List[Expr], lazy: Bool) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


# Stands for null in expected integer rows.
comptime NA = Int64.min


def _assert_ints(series: Series, expected: List[Int64]) raises:
    assert_equal(len(series), len(expected))
    for i in range(len(series)):
        var value = series.get(i)
        var got = NA if value.is_null() else value.numeric[DType.int64]()
        assert_equal(got, expected[i], String("row ", i))


def test_array_dtype_identity() raises:
    var dtype = DataType.array(DataType.INT64, 3)
    assert_equal(dtype.name(), "array[int64, 3]")
    assert_equal(dtype.short_name(), "array[i64, 3]")
    assert_true(dtype.is_array())
    assert_true(dtype.is_nested())
    assert_true(dtype.is_list_like())
    assert_false(dtype.is_list())
    assert_equal(dtype.width(), 3)
    assert_true(dtype.inner() == DataType.INT64)
    assert_true(DataType.parse("array[int64, 3]") == dtype)
    assert_true(DataType.parse("array[int64,3]") == dtype)
    assert_true(dtype != DataType.array(DataType.INT64, 2))
    assert_true(dtype != DataType.array(DataType.INT32, 3))
    assert_true(dtype != DataType.list(DataType.INT64))
    assert_true(dtype.physical() == DataType.list(DataType.INT64))
    # Nested: an array of arrays, and an array inside a list and a struct.
    var nested = DataType.array(DataType.array(DataType.STRING, 2), 4)
    assert_equal(nested.name(), "array[array[string, 2], 4]")
    assert_true(DataType.parse(nested.name()) == nested)
    assert_true(nested.inner().inner() == DataType.STRING)
    var listed = DataType.list(dtype)
    assert_true(DataType.parse(listed.name()) == listed)
    assert_true(listed.inner() == dtype)
    var record = DataType.struct(["v"], [dtype])
    assert_true(record.field_dtype(0) == dtype)
    with assert_raises(contains="width must not be negative"):
        _ = DataType.array(DataType.INT64, -1)


def test_list_array_casts_check_widths() raises:
    var lists = _int_lists()
    var arrays = lists.cast(DataType.array(DataType.INT64, 3))
    assert_equal(arrays.dtype().name(), "array[int64, 3]")
    assert_true(arrays.get(2).is_null())
    assert_equal(arrays.null_count(), 1)
    var back = arrays.cast(DataType.list(DataType.INT64))
    assert_true(back.dtype() == DataType.list(DataType.INT64))
    assert_true(back.equals(lists))
    # Elements cast too; payload under the null row is never read.
    var floats = lists.cast(DataType.array(DataType.FLOAT64, 3))
    assert_equal(floats.dtype().name(), "array[float64, 3]")
    assert_equal(floats.get(1).list().get(2).numeric[DType.float64](), 6.0)
    with assert_raises(contains="not all elements have the specified width 2"):
        _ = lists.cast(DataType.array(DataType.INT64, 2))
    with assert_raises(contains="not all elements have the specified width 2"):
        _ = arrays.cast(DataType.array(DataType.INT64, 2))
    var ragged = Series(
        "r",
        ListColumn([0, 2, 3], Series("item", Column[Int64]([1, 2, 3]))),
    )
    with assert_raises(contains="row 1 has 1"):
        _ = ragged.cast(DataType.array(DataType.INT64, 2))
    var frame = DataFrame([lists.copy()])
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("a").cast(DataType.array(DataType.INT64, 3)).alias("c"),
                col("a").list().to_array(3).alias("t"),
            ],
            lazy,
        )
        assert_true(out.column("c").equals(arrays.renamed("c")))
        assert_true(out.column("t").equals(arrays.renamed("t")))
        with assert_raises(contains="specified width 4"):
            _ = _run(frame, [col("a").list().to_array(4)], lazy)
    with assert_raises(contains="list.to_array requires a list expression"):
        _ = _frame().select_exprs([col("a").list().to_array(3)])
    with assert_raises(contains="arr operations require an array"):
        _ = frame.select_exprs([col("a").arr().sum()])
    with assert_raises(contains="requires a list expression"):
        _ = _frame().select_exprs([col("a").list().sum()])


def test_arr_reductions_match_polars() raises:
    # Expected values from polars 2.0.0 on the same column.
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("a").arr().sum().alias("sum"),
                col("a").arr().min().alias("min"),
                col("a").arr().max().alias("max"),
                col("a").arr().len().alias("len"),
                col("a").arr().first().alias("first"),
                col("a").arr().last().alias("last"),
                col("a").arr().get(-1).alias("get"),
                col("a").arr().get(1).alias("get1"),
                col("a").arr().get(5, null_on_oob=True).alias("oob"),
                col("a").arr().n_unique().alias("n_unique"),
                col("a").arr().mean().alias("mean"),
                col("a").arr().contains(4).alias("has4"),
                col("a").arr().contains(null(DataType.INT64)).alias("has_null"),
                col("a")
                .arr()
                .count_matches(lit_int(4))
                .cast(DataType.INT64)
                .alias("count4"),
            ],
            lazy,
        )
        _assert_ints(out.column("sum"), [6, 10, NA, 0])
        _assert_ints(out.column("min"), [1, 4, NA, NA])
        _assert_ints(out.column("max"), [3, 6, NA, NA])
        _assert_ints(out.column("len"), [3, 3, NA, 3])
        _assert_ints(out.column("first"), [1, 4, NA, NA])
        _assert_ints(out.column("last"), [3, 6, NA, NA])
        _assert_ints(out.column("get"), [3, 6, NA, NA])
        _assert_ints(out.column("get1"), [2, NA, NA, NA])
        _assert_ints(out.column("oob"), [NA, NA, NA, NA])
        _assert_ints(out.column("n_unique"), [3, 3, NA, 1])
        _assert_ints(out.column("count4"), [0, 1, NA, 0])
        assert_equal(out.column("sum").dtype(), DataType.INT64)
        assert_equal(out.column("mean").dtype(), DataType.FLOAT64)
        assert_equal(out.item(0, "mean").numeric[DType.float64](), 2.0)
        assert_equal(out.item(1, "mean").numeric[DType.float64](), 5.0)
        assert_true(out.item(2, "mean").is_null())
        assert_true(out.item(3, "mean").is_null())
        assert_false(out.item(0, "has4").bool())
        assert_true(out.item(1, "has4").bool())
        assert_true(out.item(2, "has4").is_null())
        assert_false(out.item(3, "has4").bool())
        assert_false(out.item(0, "has_null").bool())
        assert_true(out.item(1, "has_null").bool())
        assert_true(out.item(3, "has_null").bool())
        with assert_raises(
            contains="get index 5 is out of bounds for array of width 3"
        ):
            _ = _run(frame, [col("a").arr().get(5)], lazy)
        with assert_raises(contains="out of bounds"):
            _ = _run(frame, [col("a").arr().get(-4)], lazy)


def lit_int(value: Int64) -> Expr:
    return Expr(Int(value))


def test_arr_list_shaped_results() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("a").arr().to_list().alias("list"),
                col("a").arr().unique(maintain_order=True).alias("unique"),
            ],
            lazy,
        )
        assert_true(out.column("list").dtype() == DataType.list(DataType.INT64))
        assert_true(out.column("list").equals(_int_lists().renamed("list")))
        var unique = out.column("unique")
        assert_true(unique.dtype() == DataType.list(DataType.INT64))
        _assert_ints(unique.get(0).list(), [1, 2, 3])
        _assert_ints(unique.get(1).list(), [4, NA, 6])
        assert_true(unique.get(2).is_null())
        _assert_ints(unique.get(3).list(), [NA])
        var exploded = _run(frame, [col("a").arr().explode()], lazy)
        _assert_ints(
            exploded.column("a"),
            [1, 2, 3, 4, NA, 6, NA, NA, NA, NA],
        )
    _assert_ints(
        frame.explode(["a"]).column("a"),
        [1, 2, 3, 4, NA, 6, NA, NA, NA, NA],
    )
    _assert_ints(
        frame.lazy().explode(["a"]).collect().column("id"),
        [0, 0, 0, 1, 1, 1, 2, 3, 3, 3],
    )


def test_arr_string_join_and_contains() raises:
    var child = Series(
        "item",
        Column[String](
            ["a", "b", "", "c", "x", "y"],
            [True, True, False, True, True, True],
        ),
    )
    var strings = Series(
        "s", ListColumn([0, 2, 4, 6], child^, [UInt8(0b011)])
    ).cast(DataType.array(DataType.STRING, 2))
    var frame = DataFrame([strings^])
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("s").arr().join("-").alias("joined"),
                col("s").arr().contains("c").alias("has_c"),
            ],
            lazy,
        )
        # polars 2.0.0: ['a-b', 'c', None] and [False, True, None].
        assert_equal(out.item(0, "joined").string(), "a-b")
        assert_equal(out.item(1, "joined").string(), "c")
        assert_true(out.item(2, "joined").is_null())
        assert_false(out.item(0, "has_c").bool())
        assert_true(out.item(1, "has_c").bool())
        assert_true(out.item(2, "has_c").is_null())


def test_row_operations_keep_the_array_type() raises:
    var frame = _frame()
    var dtype = DataType.array(DataType.INT64, 3)
    for lazy in [False, True]:
        var filtered = (
            frame.lazy()
            .filter(col("id") != 2)
            .collect() if lazy else frame.filter(col("id") != 2)
        )
        assert_true(filtered.column("a").dtype() == dtype)
        assert_equal(filtered.height(), 3)
        var sorted = (
            frame.lazy()
            .sort(["id"], descending=True)
            .collect() if lazy else frame.sort(["id"], descending=True)
        )
        assert_true(sorted.column("a").dtype() == dtype)
        _assert_ints(sorted.column("a").get(3).list(), [1, 2, 3])
        var stacked = concat([frame.copy(), frame.slice(1, 2)])
        assert_true(stacked.column("a").dtype() == dtype)
        assert_equal(stacked.height(), 6)
        assert_true(stacked.item(5, "a").is_null())
        var right = DataFrame(
            [
                Series("id", Column[Int64]([3, 1])),
                Series("k", Column[Int64]([30, 10])),
            ]
        )
        var joined = (
            frame.lazy()
            .join(right.lazy(), on=["id"])
            .sort(["id"])
            .collect() if lazy else frame.join(right, on=["id"])
            .sort(["id"])
        )
        assert_true(joined.column("a").dtype() == dtype)
        _assert_ints(joined.column("a").get(0).list(), [4, NA, 6])
        _assert_ints(joined.column("a").get(1).list(), [NA, NA, NA])
    var head = frame.head(2)
    assert_true(head.column("a").dtype() == dtype)
    assert_true(frame.column("a").equals(frame.column("a").copy()))
    assert_false(
        frame.column("a").equals(
            frame.column("a").cast(DataType.list(DataType.INT64))
        )
    )


def test_array_round_trips_through_arrow_ipc_and_parquet() raises:
    var frame = _frame()
    var dtype = DataType.array(DataType.INT64, 3)
    # A window whose first row is not the column's first, so offsets and
    # validity start mid-buffer.
    for source in [frame.copy(), frame.slice(1, 3)]:
        var array = ArrowArray()
        var schema = ArrowSchema()
        export_arrow(source, array, schema)
        var back = import_arrow(array, schema)
        assert_true(back.column("a").dtype() == dtype)
        assert_true(back.column("a").equals(source.column("a")))
    var base = getenv("COVERAGE_TEST_TMP")
    for parquet in [False, True]:
        var path = base + ("/array.parquet" if parquet else "/array.arrow")
        if parquet:
            write_parquet(frame, path)
        else:
            write_ipc(frame, path)
        var back = read_parquet(path) if parquet else read_ipc(path)
        if parquet:
            # The Parquet backend (Arrow 24) cannot write a null
            # fixed-size row between valid ones, so arrays go as lists.
            var lists = frame.column("a").cast(DataType.list(DataType.INT64))
            assert_true(back.column("a").equals(lists))
            back = back.with_columns([col("a").list().to_array(3).alias("a")])
        assert_true(back.column("a").dtype() == dtype)
        assert_true(back.column("a").equals(frame.column("a")))
        _assert_ints(back.column("a").get(1).list(), [4, NA, 6])


def _sorted_frame() raises -> DataFrame:
    """[3, 1, 2], [null, 5, 4], null, [null, null, null] as array[i64, 3]."""
    var child = Series(
        "item",
        Column[Int64](
            [3, 1, 2, 0, 5, 4, 9, 9, 9, 0, 0, 0],
            [
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                True,
                False,
                False,
                False,
            ],
        ),
    )
    var lists = Series(
        "a", ListColumn([0, 3, 6, 9, 12], child^, [UInt8(0b1011)])
    )
    return DataFrame([lists.cast(DataType.array(DataType.INT64, 3))])


def test_arr_sort_reverse_shift_keep_the_array_type() raises:
    # Expected rows from polars 2.1.0 on the same column.
    var frame = _sorted_frame()
    var dtype = DataType.array(DataType.INT64, 3)
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("a").arr().sort().alias("sort"),
                col("a")
                .arr()
                .sort(descending=True, nulls_last=True)
                .alias("desc"),
                col("a").arr().reverse().alias("rev"),
                col("a").arr().shift(1).alias("sh"),
                col("a").arr().shift(-2).alias("sh2"),
                col("a").arr().shift(5).alias("sh5"),
                col("a").arr().sort().arr().sum().alias("sum"),
            ],
            lazy,
        )
        for name in ["sort", "desc", "rev", "sh", "sh2", "sh5"]:
            assert_true(out.column(name).dtype() == dtype, name)
            assert_true(out.column(name).get(2).is_null(), name)
            _assert_ints(out.column(name).get(3).list(), [NA, NA, NA])
        _assert_ints(out.column("sort").get(0).list(), [1, 2, 3])
        _assert_ints(out.column("sort").get(1).list(), [NA, 4, 5])
        _assert_ints(out.column("desc").get(0).list(), [3, 2, 1])
        _assert_ints(out.column("desc").get(1).list(), [5, 4, NA])
        _assert_ints(out.column("rev").get(0).list(), [2, 1, 3])
        _assert_ints(out.column("rev").get(1).list(), [4, 5, NA])
        _assert_ints(out.column("sh").get(0).list(), [NA, 3, 1])
        _assert_ints(out.column("sh").get(1).list(), [NA, NA, 5])
        _assert_ints(out.column("sh2").get(0).list(), [2, NA, NA])
        _assert_ints(out.column("sh2").get(1).list(), [4, NA, NA])
        _assert_ints(out.column("sh5").get(0).list(), [NA, NA, NA])
        _assert_ints(out.column("sum"), [6, 9, NA, 0])


def test_arr_join_ignore_nulls() raises:
    # ["b", "a"], ["c", null], null, [null, null] as array[str, 2].
    var child = Series(
        "item",
        Column[String](
            ["b", "a", "c", "", "x", "y", "", ""],
            [True, True, True, False, True, True, False, False],
        ),
    )
    var strings = Series(
        "s", ListColumn([0, 2, 4, 6, 8], child^, [UInt8(0b1011)])
    )
    var frame = DataFrame(
        [
            strings.cast(DataType.array(DataType.STRING, 2)),
            strings.renamed("l"),
        ]
    )
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("s").arr().join("-").alias("skip"),
                col("s").arr().join("-", ignore_nulls=False).alias("keep"),
                col("l").list().join("-", ignore_nulls=False).alias("list"),
            ],
            lazy,
        )
        # polars 2.1.0: ['b-a', 'c', None, ''] and ['b-a', None, None,
        # None], the same for list.join.
        assert_equal(out.item(0, "skip").string(), "b-a")
        assert_equal(out.item(1, "skip").string(), "c")
        assert_true(out.item(2, "skip").is_null())
        assert_equal(out.item(3, "skip").string(), "")
        for name in ["keep", "list"]:
            assert_equal(out.item(0, name).string(), "b-a")
            assert_true(out.item(1, name).is_null())
            assert_true(out.item(2, name).is_null())
            assert_true(out.item(3, name).is_null())


def test_concat_list_takes_arrays_as_elements() raises:
    # Polars 2.1.0: an array operand is one element per row, so the result
    # is a list of arrays; a null array is a null element, while a null
    # list operand still makes the row null.
    var dtype = DataType.array(DataType.INT64, 2)
    var a = Series(
        "a",
        ListColumn(
            [0, 2, 4, 6],
            Series(
                "item",
                Column[Int64](
                    [1, 2, 3, 0, 0, 0], [True, True, True, False, False, False]
                ),
            ),
            [UInt8(0b011)],
        ),
    ).cast(dtype)
    var b = Series(
        "b",
        ListColumn(
            [0, 2, 4, 6],
            Series("item", Column[Int64]([5, 6, 0, 0, 7, 8])),
            [UInt8(0b101)],
        ),
    ).cast(dtype)
    var frame = DataFrame([a^, b^, Series("x", Column[Int64]([1, 2, 3]))])
    var nested = DataType.list(dtype)
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                concat_list([col("a"), col("b")]).alias("ab"),
                concat_list([col("a")]).alias("one"),
                concat_list([concat_list([col("b")]), col("a")]).alias("la"),
            ],
            lazy,
        )
        for name in ["ab", "one", "la"]:
            assert_true(out.column(name).dtype() == nested, name)
        var ab = out.column("ab")
        assert_equal(len(ab.get(0).list()), 2)
        _assert_ints(ab.get(0).list().get(0).list(), [1, 2])
        _assert_ints(ab.get(0).list().get(1).list(), [5, 6])
        _assert_ints(ab.get(1).list().get(0).list(), [3, NA])
        assert_true(ab.get(1).list().get(1).is_null())
        assert_true(ab.get(2).list().get(0).is_null())
        _assert_ints(ab.get(2).list().get(1).list(), [7, 8])
        var one = out.column("one")
        _assert_ints(one.get(0).list().get(0).list(), [1, 2])
        assert_equal(len(one.get(2).list()), 1)
        assert_true(one.get(2).list().get(0).is_null())
        var la = out.column("la")
        _assert_ints(la.get(0).list().get(0).list(), [5, 6])
        _assert_ints(la.get(0).list().get(1).list(), [1, 2])
        assert_true(la.get(1).list().get(0).is_null())
        _assert_ints(la.get(1).list().get(1).list(), [3, NA])
    with assert_raises(contains="common type"):
        _ = frame.select_exprs([concat_list([col("a"), col("x")])])
