"""Array (fixed-size list) is a list type whose every valid row holds the
same number of elements. It is named, parsed and compared as its own type,
casts to and from lists with a width check, keeps its type through row
operations, and round-trips through Arrow, IPC and Parquet as Arrow's
fixed_size_list. The `.arr()` namespace runs the list operations, the same
eager and lazy."""
# contract-group: types.array
from std.math import isnan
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
    array_cosine_similarity,
    array_distance,
    array_inner_product,
    as_struct,
    list_cosine_similarity,
    list_distance,
    list_inner_product,
    concat,
    export_arrow,
    import_arrow,
    null,
    read_ipc,
    read_json,
    read_ndjson,
    scan_ndjson,
    write_ndjson,
    read_parquet,
    scan_parquet,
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
        assert_true(out.column("c").equals(arrays.rename("c")))
        assert_true(out.column("t").equals(arrays.rename("t")))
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
        assert_true(out.column("list").equals(_int_lists().rename("list")))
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
        assert_true(back.column("a").dtype() == dtype)
        assert_true(back.column("a").equals(frame.column("a")))
        _assert_ints(back.column("a").get(1).list(), [4, NA, 6])
        assert_true(back.column("a").get(2).is_null())
    # A list column whose null row still spans elements.
    var lists = DataFrame([_int_lists()])
    write_parquet(lists, base + "/lists.parquet")
    var back = read_parquet(base + "/lists.parquet")
    assert_true(back.column("a").equals(lists.column("a")))


def _assert_polars_arrays(frame: DataFrame) raises:
    """The rows tests/support/parquet_oracle.py gives Polars to write."""
    var pair = DataType.array(DataType.INT64, 2)
    var a = frame.column("a")
    assert_true(a.dtype() == DataType.array(DataType.INT64, 3))
    _assert_ints(a.get(0).list(), [1, 2, 3])
    assert_true(a.get(1).is_null())
    _assert_ints(a.get(2).list(), [4, NA, 6])
    _assert_ints(a.get(3).list(), [NA, NA, NA])
    var s = frame.column("s")
    _assert_ints(s.get(0).struct_field("v").list(), [1, 2])
    assert_false(s.get(1).is_null())
    assert_true(s.get(1).struct_field("v").is_null())
    assert_true(s.get(2).is_null())
    _assert_ints(s.get(3).struct_field("v").list(), [3, NA])
    var l = frame.column("l")
    assert_true(l.dtype() == DataType.list(pair))
    var first = l.get(0).list()
    assert_equal(len(first), 2)
    _assert_ints(first.get(0).list(), [1, 2])
    assert_true(first.get(1).is_null())
    assert_true(l.get(1).is_null())
    assert_equal(len(l.get(2).list()), 0)
    _assert_ints(l.get(3).list().get(0).list(), [NA, 3])


def test_null_arrays_from_polars_round_trip_through_parquet() raises:
    var fixture = "tests/fixtures/parquet/polars-arrays.parquet"
    var frame = read_parquet(fixture)
    _assert_polars_arrays(frame)
    _assert_polars_arrays(scan_parquet(fixture).collect())
    var base = getenv("COVERAGE_TEST_TMP")
    write_parquet(frame, base + "/nested.parquet")
    _assert_polars_arrays(read_parquet(base + "/nested.parquet"))
    frame.lazy().sink_parquet(base + "/sunk.parquet")
    _assert_polars_arrays(read_parquet(base + "/sunk.parquet"))
    # One row per group, so null rows also start and end a group.
    write_parquet(frame, base + "/groups.parquet", row_group_size=1)
    _assert_polars_arrays(read_parquet(base + "/groups.parquet"))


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
            strings.rename("l"),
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


def _float_arrays(
    name: String, values: List[Float64], valid: List[Bool], dtype: DataType
) raises -> Series:
    """Rows of three values from `values`, row i null where not valid[i]."""
    var rows = len(valid)
    var offsets = List[Int64]()
    var bits = UInt8(0)
    for i in range(rows + 1):
        offsets.append(Int64(3 * i))
    for i in range(rows):
        if valid[i]:
            bits |= UInt8(1) << UInt8(i)
    var child = Series("item", Column[Float64](values.copy()))
    return Series(name, ListColumn(offsets^, child^, [bits])).cast(
        DataType.array(dtype, 3)
    )


def _close(
    value: Float64, expected: Float64, tolerance: Float64 = 1e-12
) raises:
    var gap = value - expected
    if gap < 0:
        gap = -gap
    assert_true(gap <= tolerance, String(value, " vs ", expected))


def test_arr_dot_matches_polars() raises:
    # polars 2.1.0: [6, 20, None, 0] as Int64; a null element adds nothing.
    var ones = Series(
        "b",
        ListColumn(
            [0, 3, 6, 9, 12],
            Series("item", Column[Int64]([1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1])),
        ),
    ).cast(DataType.array(DataType.INT64, 3))
    var frame = DataFrame([_frame().column("a"), ones^])
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("a").arr().dot(col("b")).alias("dot"),
                col("a")
                .arr()
                .dot(col("b").cast(DataType.array(DataType.FLOAT32, 3)))
                .alias("mixed"),
                col("a").arr().dot(col("a")).alias("self"),
            ],
            lazy,
        )
        assert_true(out.column("dot").dtype() == DataType.INT64)
        _assert_ints(out.column("dot"), [6, 20, NA, 0])
        # Int64 with Float32 elements computes in Float64, as in Polars.
        assert_true(out.column("mixed").dtype() == DataType.FLOAT64)
        assert_equal(out.item(1, "mixed").numeric[DType.float64](), 20.0)
        assert_true(out.item(2, "mixed").is_null())
        _assert_ints(out.column("self"), [14, 52, NA, 0])
        with assert_raises(contains="arr.dot needs arrays of the same width"):
            _ = _run(
                frame,
                [
                    col("a")
                    .arr()
                    .dot(
                        col("b")
                        .arr()
                        .to_list()
                        .list()
                        .head(2)
                        .list()
                        .to_array(2)
                    )
                ],
                lazy,
            )
        with assert_raises(contains="arr operations require an array"):
            _ = _run(
                frame, [col("a").arr().dot(col("b").arr().to_list())], lazy
            )


def test_array_vector_functions_match_duckdb() raises:
    # duckdb 2.0.0 array_inner_product / array_cosine_similarity /
    # array_distance on DOUBLE[3] rows.
    var a = _float_arrays(
        "a",
        [1, 2, 3, 0, 0, 0, 9, 9, 9, 3, 4, 0, -1, 0, 0],
        [True, True, False, True, True],
        DataType.FLOAT64,
    )
    var b = _float_arrays(
        "b",
        [4, 5, 6, 1, 2, 3, 1, 1, 1, 3, 4, 0, 2, 0, 0],
        [True, True, True, True, True],
        DataType.FLOAT64,
    )
    var frame = DataFrame([a^, b^])
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                array_inner_product(col("a"), col("b")).alias("dot"),
                array_cosine_similarity(col("a"), col("b")).alias("cos"),
                array_distance(col("a"), col("b")).alias("dist"),
                list_inner_product(col("a"), col("b")).alias("ldot"),
            ],
            lazy,
        )
        for name in ["dot", "cos", "dist", "ldot"]:
            assert_true(out.column(name).dtype() == DataType.FLOAT64, name)
            assert_true(out.item(2, name).is_null(), name)
        var dots: List[Float64] = [32.0, 0.0, 0.0, 25.0, -2.0]
        var coss: List[Float64] = [0.9746318461970762, 0, 0, 1.0, -1.0]
        var dists: List[Float64] = [
            5.196152422706632,
            3.7416573867739413,
            0,
            0.0,
            3.0,
        ]
        for i in [0, 1, 3, 4]:
            _close(out.item(i, "dot").numeric[DType.float64](), dots[i])
            _close(out.item(i, "ldot").numeric[DType.float64](), dots[i])
            _close(out.item(i, "dist").numeric[DType.float64](), dists[i])
            if i != 1:
                _close(out.item(i, "cos").numeric[DType.float64](), coss[i])
        # A zero vector has no direction.
        assert_true(isnan(out.item(1, "cos").numeric[DType.float64]()))
        # Float32 on both sides stays Float32; the scaled path keeps the
        # similarity of huge vectors (duckdb: inf, 1.0, 0.0).
        var big = DataFrame(
            [
                _float_arrays(
                    "x",
                    [1, 2, 3, 1e30, 1e30, 0],
                    [True, True],
                    DataType.FLOAT32,
                ),
                _float_arrays(
                    "y",
                    [4, 5, 6, 1e30, 1e30, 0],
                    [True, True],
                    DataType.FLOAT32,
                ),
            ]
        )
        var small = _run(
            big,
            [
                array_inner_product(col("x"), col("y")).alias("dot"),
                array_cosine_similarity(col("x"), col("y")).alias("cos"),
                array_distance(col("x"), col("y")).alias("dist"),
            ],
            lazy,
        )
        for name in ["dot", "cos", "dist"]:
            assert_true(small.column(name).dtype() == DataType.FLOAT32, name)
        _close(Float64(small.item(0, "dot").numeric[DType.float32]()), 32.0)
        _close(
            Float64(small.item(0, "cos").numeric[DType.float32]()),
            0.9746319055557251,
            1e-6,
        )
        _close(
            Float64(small.item(0, "dist").numeric[DType.float32]()),
            5.196152210235596,
            1e-6,
        )
        assert_true(
            Float64(small.item(1, "dot").numeric[DType.float32]()) > 1e300
        )
        _close(
            Float64(small.item(1, "cos").numeric[DType.float32]()), 1.0, 1e-6
        )
        _close(Float64(small.item(1, "dist").numeric[DType.float32]()), 0.0)


def test_vector_functions_take_a_one_row_query() raises:
    # duckdb 2.0.0: array_inner_product(a, [4,5,6]::DOUBLE[3]),
    # array_cosine_similarity and array_distance over these rows give
    # (32, 0.9746318461970762, 5.196152422706632), (0, nan,
    # 8.774964387392123), nulls, (32, 0.7293476893416829,
    # 6.164414002968976), (-4, -0.4558423058385518, 9.273618495495704).
    var a = _float_arrays(
        "a",
        [1, 2, 3, 0, 0, 0, 9, 9, 9, 3, 4, 0, -1, 0, 0],
        [True, True, False, True, True],
        DataType.FLOAT64,
    )
    var q = _float_arrays(
        "q",
        [4, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
        [True, True, True, True, True],
        DataType.FLOAT64,
    )
    var frame = DataFrame([a^, q^])
    var dots: List[Float64] = [32.0, 0.0, 0.0, 32.0, -4.0]
    var coss: List[Float64] = [
        0.9746318461970762,
        0,
        0,
        0.7293476893416829,
        -0.4558423058385518,
    ]
    var dists: List[Float64] = [
        5.196152422706632,
        8.774964387392123,
        0,
        6.164414002968976,
        9.273618495495704,
    ]
    for lazy in [False, True]:
        # The first row of q meets every row of a, from either side.
        var query = col("q").first()
        var out = _run(
            frame,
            [
                array_inner_product(col("a"), query).alias("dot"),
                array_cosine_similarity(query, col("a")).alias("cos"),
                array_distance(col("a"), query).alias("dist"),
                list_inner_product(query, col("a")).alias("ldot"),
                list_cosine_similarity(col("a"), query).alias("lcos"),
                list_distance(query, col("a")).alias("ldist"),
            ],
            lazy,
        )
        assert_equal(out.height(), 5)
        for name in ["dot", "cos", "dist", "ldot", "lcos", "ldist"]:
            assert_true(out.column(name).dtype() == DataType.FLOAT64, name)
            assert_true(out.item(2, name).is_null(), name)
        for i in [0, 1, 3, 4]:
            _close(out.item(i, "dot").numeric[DType.float64](), dots[i])
            _close(out.item(i, "ldot").numeric[DType.float64](), dots[i])
            _close(out.item(i, "dist").numeric[DType.float64](), dists[i])
            _close(out.item(i, "ldist").numeric[DType.float64](), dists[i])
            if i != 1:
                _close(out.item(i, "cos").numeric[DType.float64](), coss[i])
                _close(out.item(i, "lcos").numeric[DType.float64](), coss[i])
        assert_true(isnan(out.item(1, "cos").numeric[DType.float64]()))
        assert_true(isnan(out.item(1, "lcos").numeric[DType.float64]()))
        # A query of another length fails at the first row it meets.
        with assert_raises(
            contains="list lengths must be equal, found 3 and 2 in row 0"
        ):
            _ = _run(
                frame,
                [
                    list_distance(
                        col("a"),
                        col("q").arr().to_list().list().head(2).first(),
                    )
                ],
                lazy,
            )


def test_vector_functions_on_rows_longer_than_a_register() raises:
    # A hundred elements a row: the sums run in lanes. The expected values
    # add the same elements in Float64 one at a time; the elements are
    # positive, so the sums are well conditioned and the answers agree
    # within the float tolerance of each type (1e-5 relative for Float32,
    # 1e-9 for Float64).
    var width = 100
    var rows = 4
    var xs = List[Float64]()
    var ys = List[Float64]()
    var offsets = List[Int64]()
    for i in range(rows * width):
        xs.append(Float64((i * 37 + 11) % 101 + 1) / 8)
        ys.append(Float64((i * 53 + 7) % 89 + 1) / 16)
    for i in range(rows + 1):
        offsets.append(Int64(i * width))
    var columns = List[Series]()
    for dtype in [DataType.FLOAT32, DataType.FLOAT64]:
        var tag = "32" if dtype == DataType.FLOAT32 else "64"
        columns.append(
            Series(
                "a" + tag,
                ListColumn(
                    offsets.copy(), Series("item", Column[Float64](xs.copy()))
                ),
            ).cast(DataType.array(dtype, width))
        )
        columns.append(
            Series(
                "b" + tag,
                ListColumn(
                    offsets.copy(), Series("item", Column[Float64](ys.copy()))
                ),
            ).cast(DataType.array(dtype, width))
        )
    var frame = DataFrame(columns^)
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                array_inner_product(col("a32"), col("b32")).alias("dot32"),
                array_cosine_similarity(col("a32"), col("b32")).alias("cos32"),
                array_distance(col("a32"), col("b32")).alias("dist32"),
                list_inner_product(col("a64"), col("b64")).alias("dot64"),
                list_cosine_similarity(col("a64"), col("b64")).alias("cos64"),
                list_distance(col("a64"), col("b64")).alias("dist64"),
                array_cosine_similarity(col("a32"), col("b32").first()).alias(
                    "q32"
                ),
            ],
            lazy,
        )
        for name in ["dot32", "cos32", "dist32", "q32"]:
            assert_true(out.column(name).dtype() == DataType.FLOAT32, name)
        for name in ["dot64", "cos64", "dist64"]:
            assert_true(out.column(name).dtype() == DataType.FLOAT64, name)
        for row in range(rows):
            var dot = Float64(0)
            var xx = Float64(0)
            var yy = Float64(0)
            var gap = Float64(0)
            var query = Float64(0)
            var qq = Float64(0)
            for k in range(width):
                var x = xs[row * width + k]
                var y = ys[row * width + k]
                dot += x * y
                xx += x * x
                yy += y * y
                gap += (x - y) * (x - y)
                query += x * ys[k]
                qq += ys[k] * ys[k]
            var cos = dot / (xx * yy) ** 0.5
            var dist = gap**0.5
            _close(
                Float64(out.item(row, "dot32").numeric[DType.float32]()),
                dot,
                1e-5 * dot,
            )
            _close(
                Float64(out.item(row, "cos32").numeric[DType.float32]()),
                cos,
                1e-5,
            )
            _close(
                Float64(out.item(row, "dist32").numeric[DType.float32]()),
                dist,
                1e-5 * dist,
            )
            _close(
                Float64(out.item(row, "q32").numeric[DType.float32]()),
                query / (xx * qq) ** 0.5,
                1e-5,
            )
            _close(
                out.item(row, "dot64").numeric[DType.float64](),
                dot,
                1e-9 * dot,
            )
            _close(out.item(row, "cos64").numeric[DType.float64](), cos, 1e-9)
            _close(
                out.item(row, "dist64").numeric[DType.float64](),
                dist,
                1e-9 * dist,
            )


def test_array_vector_function_errors() raises:
    var frame = _frame()
    var floats = frame.with_columns(
        [
            col("a").cast(DataType.array(DataType.FLOAT64, 3)).alias("f"),
            col("a")
            .arr()
            .to_list()
            .list()
            .head(2)
            .list()
            .to_array(2)
            .alias("w2"),
        ]
    )
    for lazy in [False, True]:
        # Integer arrays need a cast to a float type first.
        with assert_raises(
            contains="array_inner_product: arguments must be arrays of float"
        ):
            _ = _run(frame, [array_inner_product(col("a"), col("a"))], lazy)
        with assert_raises(contains="must have the same width, found 3 and 2"):
            _ = _run(floats, [array_distance(col("f"), col("w2"))], lazy)
        with assert_raises(contains="arguments must be arrays"):
            _ = _run(
                floats,
                [array_distance(col("f"), col("f").arr().to_list())],
                lazy,
            )
        # A null element in a valid row raises (rows 1 and 3 hold one).
        with assert_raises(
            contains="array_distance: left argument can not contain nulls"
        ):
            _ = _run(floats, [array_distance(col("f"), col("f"))], lazy)


def test_list_vector_functions_match_duckdb() raises:
    # duckdb 2.0.0 list_inner_product / list_cosine_similarity /
    # list_distance on INTEGER[] rows: [1,2]·[4,6], []·[], null·[1,1],
    # [3,4]·[0,1].
    var a = Series(
        "a",
        ListColumn(
            [0, 2, 2, 3, 5],
            Series("item", Column[Int64]([1, 2, 7, 3, 4])),
            [UInt8(0b1011)],
        ),
    )
    var b = Series(
        "b",
        ListColumn(
            [0, 2, 2, 4, 6],
            Series("item", Column[Int32]([4, 6, 1, 1, 0, 1])),
        ),
    )
    var frame = DataFrame([a^, b^])
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                list_inner_product(col("a"), col("b")).alias("dot"),
                list_cosine_similarity(col("a"), col("b")).alias("cos"),
                list_distance(col("a"), col("b")).alias("dist"),
            ],
            lazy,
        )
        for name in ["dot", "cos", "dist"]:
            assert_true(out.column(name).dtype() == DataType.FLOAT64, name)
            assert_true(out.item(2, name).is_null(), name)
        _close(out.item(0, "dot").numeric[DType.float64](), 16.0)
        _close(out.item(0, "cos").numeric[DType.float64](), 0.9922778767136677)
        _close(out.item(0, "dist").numeric[DType.float64](), 5.0)
        # Empty lists: 0 for the inner product and distance, null cosine.
        _close(out.item(1, "dot").numeric[DType.float64](), 0.0)
        assert_true(out.item(1, "cos").is_null())
        _close(out.item(1, "dist").numeric[DType.float64](), 0.0)
        _close(out.item(3, "dot").numeric[DType.float64](), 4.0)
        _close(out.item(3, "cos").numeric[DType.float64](), 0.8)
        _close(out.item(3, "dist").numeric[DType.float64](), 4.242640687119285)
        with assert_raises(
            contains="list lengths must be equal, found 2 and 1"
        ):
            _ = _run(
                frame,
                [list_distance(col("a"), col("b").list().head(1))],
                lazy,
            )


def test_json_reads_an_array_schema() raises:
    # polars 2.1.0 reads the same rows with this schema as [1, 2, 3], null,
    # [4, null, 6] and {[1.5, null]}, null, {null}.
    var path = getenv("COVERAGE_TEST_TMP") + "/array.ndjson"
    with open(path, "w") as file:
        file.write(
            '{"a":[1,2,3],"s":{"v":[1.5,null]},"l":[[1,2]]}\n'
            '{"a":null,"s":null,"l":null}\n'
            '{"a":[4,null,6],"s":{"v":null},"l":[null,[3,4]]}\n'
        )
    var dtype = DataType.array(DataType.INT64, 3)
    var vector = DataType.array(DataType.FLOAT64, 2)
    var pairs = DataType.list(DataType.array(DataType.INT64, 2))
    var schema = DataType.struct(
        ["a", "s", "l"], [dtype, DataType.struct(["v"], [vector]), pairs]
    )
    for lazy in [False, True]:
        var frame = scan_ndjson(path, schema).collect() if lazy else (
            read_ndjson(path, schema)
        )
        assert_true(frame.column("a").dtype() == dtype)
        assert_true(frame.column("s").dtype().field_dtype(0) == vector)
        assert_true(frame.column("l").dtype() == pairs)
        _assert_ints(frame.column("a").get(0).list(), [1, 2, 3])
        assert_true(frame.item(1, "a").is_null())
        _assert_ints(frame.column("a").get(2).list(), [4, NA, 6])
        var v = frame.select_exprs(
            [col("s").struct().field("v").alias("v")]
        ).column("v")
        assert_true(v.dtype() == vector)
        assert_equal(v.get(0).list().get(0).numeric[DType.float64](), 1.5)
        assert_true(v.get(0).list().get(1).is_null())
        assert_true(v.get(1).is_null())
        assert_true(v.get(2).is_null())
        _assert_ints(frame.column("l").get(0).list().get(0).list(), [1, 2])
        assert_true(frame.column("l").get(2).list().get(0).is_null())
        _assert_ints(frame.column("l").get(2).list().get(1).list(), [3, 4])
        # Array functions run on what was read.
        _assert_ints(
            frame.select_exprs([col("a").arr().sum()]).column("a"),
            [6, NA, 10],
        )
    # JSON written from arrays reads back with the same schema.
    var out = getenv("COVERAGE_TEST_TMP") + "/array_out.ndjson"
    write_ndjson(_frame(), out)
    var back = read_ndjson(
        out, DataType.struct(["id", "a"], [DataType.INT64, dtype])
    )
    assert_true(back.column("a").equals(_frame().column("a")))
    # A JSON array file, and a row of another width.
    var array_path = getenv("COVERAGE_TEST_TMP") + "/array.json"
    with open(array_path, "w") as file:
        file.write('[{"a":[1,2,3]},{"a":[5,6,7]}]')
    var arrays = read_json(array_path, DataType.struct(["a"], [dtype]))
    assert_true(arrays.column("a").dtype() == dtype)
    _assert_ints(arrays.column("a").get(1).list(), [5, 6, 7])
    with open(array_path, "w") as file:
        file.write('[{"a":[1,2,3]},{"a":[5,6]}]')
    with assert_raises(contains="not all elements have the specified width 3"):
        _ = read_json(array_path, DataType.struct(["a"], [dtype]))


def _pairs(var values: List[Int64], var valid: List[Bool]) raises -> Series:
    """Int64 elements two a row, with a validity flag per element."""
    var offsets = List[Int64]()
    for row in range(len(values) // 2 + 1):
        offsets.append(Int64(2 * row))
    return Series(
        "a",
        ListColumn(
            offsets^, Series("item", Column[Int64](values^, valid)), [0b1101]
        ),
    )


def _assert_elements(
    frame: DataFrame, name: String, expected: List[Int64]
) raises:
    """Column `name`'s elements in order, a null row as one null."""
    _assert_ints(frame.select([name]).explode(name).column(name), expected)


def _arithmetic_frame() raises -> DataFrame:
    """Rows a = [1, 2], null, [3, null], [5, 6] and
    b = [1, 2], null, [3, null], [5, 0]; n = 1, 2, null, 4."""
    var width2 = DataType.array(DataType.INT64, 2)
    var valid: List[Bool] = [True, True, True, True, True, False, True, True]
    var a = _pairs([1, 2, 9, 9, 3, 0, 5, 6], valid.copy())
    var b = _pairs([1, 2, 0, 0, 3, 0, 5, 0], valid^)
    return DataFrame(
        [
            a.cast(width2).rename("a"),
            b.cast(width2).rename("b"),
            b.cast(DataType.array(DataType.INT32, 2)).rename("b32"),
            a.rename("la"),
            b.rename("lb"),
            Series("n", Column[Int64]([1, 2, 0, 4], [True, True, False, True])),
        ]
    )


def test_element_arithmetic_on_arrays_and_lists() raises:
    var frame = _arithmetic_frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("a") + col("b")).alias("sum"),
                (col("a") - col("b32")).alias("mixed"),
                (col("la") * col("lb")).alias("lists"),
                (col("a") + col("n")).alias("scalar"),
                (col("n") - col("a")).alias("left"),
                (col("a") * 2).alias("twice"),
                (col("a") - col("n").max()).alias("aggregate"),
                (col("a") / col("b")).alias("ratio"),
                (col("a") + 0.5).alias("half"),
            ],
            lazy,
        )
        var width2 = DataType.array(DataType.INT64, 2)
        for name in ["sum", "mixed", "scalar", "left", "twice", "aggregate"]:
            assert_true(out.column(name).dtype() == width2, name)
            assert_equal(out.column(name).null_count(), 1, name)
        assert_true(
            out.column("lists").dtype() == DataType.list(DataType.INT64)
        )
        for name in ["ratio", "half"]:
            assert_true(
                out.column(name).dtype() == DataType.array(DataType.FLOAT64, 2)
            )
        _assert_elements(out, "sum", [2, 4, NA, 6, NA, 10, 6])
        _assert_elements(out, "mixed", [0, 0, NA, 0, NA, 0, 6])
        _assert_elements(out, "lists", [1, 4, NA, 9, NA, 25, 0])
        _assert_elements(out, "scalar", [2, 3, NA, NA, NA, 9, 10])
        _assert_elements(out, "left", [0, -1, NA, NA, NA, -1, -2])
        _assert_elements(out, "twice", [2, 4, NA, 6, NA, 10, 12])
        _assert_elements(out, "aggregate", [-3, -2, NA, -1, NA, 1, 2])
        var half = out.column("half").cast(DataType.list(DataType.FLOAT64))
        assert_equal(
            half.list_column().row(3).get(0).numeric[DType.float64](), 5.5
        )


def test_array_and_list_equality() raises:
    var frame = _arithmetic_frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("a") == col("b")).alias("eq"),
                (col("a") != col("b")).alias("ne"),
                (col("a") == col("b32")).alias("mixed"),
                (col("la") == col("lb")).alias("lists"),
                (col("a") == col("lb")).alias("kinds"),
                col("a").eq_missing(col("b")).alias("missing"),
            ],
            lazy,
        )
        # Null elements in one position are equal; a null row gives null.
        for name in ["eq", "mixed", "lists", "kinds"]:
            _assert_ints(out.column(name).cast(DataType.INT64), [1, NA, 1, 0])
        _assert_ints(out.column("ne").cast(DataType.INT64), [0, NA, 0, 1])
        _assert_ints(out.column("missing").cast(DataType.INT64), [1, 1, 1, 0])
        var kept = frame.lazy().filter(col("a") == col("b")).collect()
        assert_equal(kept.height(), 2)
    # Structs compare field by field.
    var left = frame.pack_struct("s", ["a", "n"])
    var structs = left.with_columns(
        as_struct(
            [col("s").struct().field("a"), col("s").struct().field("n")]
        ).alias("t")
    ).select_exprs([(col("s") == col("t")).alias("eq")])
    _assert_ints(structs.column("eq").cast(DataType.INT64), [1, 1, 1, 1])


def test_array_arithmetic_type_errors() raises:
    var frame = _arithmetic_frame().with_columns(
        [
            col("a").cast(DataType.array(DataType.STRING, 2)).alias("s"),
            concat_list([col("n"), col("n"), col("n")])
            .list()
            .to_array(3)
            .alias("wide"),
        ]
    )
    with assert_raises(contains="arrays of the same width"):
        _ = frame.select_exprs([col("a") + col("wide")])
    with assert_raises(contains="two lists or two arrays"):
        _ = frame.select_exprs([col("a") + col("la")])
    with assert_raises(contains="numeric elements"):
        _ = frame.select_exprs([col("a") + col("s")])
    with assert_raises(contains="list lengths must be equal"):
        _ = frame.select_exprs(
            [col("la") + concat_list([col("n"), col("n"), col("n")])]
        )
    with assert_raises():
        _ = frame.select_exprs([col("a") < col("b")])
    with assert_raises():
        _ = frame.select_exprs([col("a") == col("n")])
