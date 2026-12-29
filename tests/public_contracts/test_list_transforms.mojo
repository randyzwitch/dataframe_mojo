"""List element transforms: unique, sort, reverse, slices, gathers,
drop_nulls, shift, diff and concatenation, eager and lazy."""
# contract-group: expr.list
from std.math import isnan, nan as std_nan, sqrt
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    col,
    concat_list,
    element,
    list,
    lit,
    null,
)
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.string import StringBuilder
from tests.support.coverage_generators import chunk_layout, offset_layout

# A null element in the integer and float fixtures.
comptime N = -999


def int_lists(
    name: String,
    rows: List[List[Int]],
    valid: List[Bool],
    dtype: DataType = DataType.INT64,
) raises -> Series:
    """A list column; N marks a null element. A null row keeps a poisoned
    payload of two elements, which no result may show."""
    var offsets: List[Int64] = [0]
    var values = List[Int64]()
    var present = List[Bool]()
    for i in range(len(rows)):
        if not valid[i]:
            values.append(77)
            values.append(78)
            present.append(True)
            present.append(True)
        else:
            for value in rows[i]:
                values.append(Int64(0) if value == N else Int64(value))
                present.append(value != N)
        offsets.append(Int64(len(values)))
    var child = Series("item", Column[Int64](values^, present)).cast(dtype)
    var flags = List[UInt8](length=(len(valid) + 7) // 8, fill=0)
    for i in range(len(valid)):
        if valid[i]:
            flags[i // 8] |= UInt8(1) << UInt8(i % 8)
    return Series(name, ListColumn(offsets^, child^, flags^))


def float_lists(
    name: String, rows: List[List[Float64]], valid: List[Bool]
) raises -> Series:
    var offsets: List[Int64] = [0]
    var values = List[Float64]()
    var present = List[Bool]()
    for i in range(len(rows)):
        if valid[i]:
            for value in rows[i]:
                values.append(0.0 if value == Float64(N) else value)
                present.append(value != Float64(N))
        offsets.append(Int64(len(values)))
    var flags = List[UInt8](length=(len(valid) + 7) // 8, fill=0)
    for i in range(len(valid)):
        if valid[i]:
            flags[i // 8] |= UInt8(1) << UInt8(i % 8)
    return Series(
        name,
        ListColumn(
            offsets^, Series("item", Column[Float64](values^, present)), flags^
        ),
    )


def str_lists(
    name: String, rows: List[List[String]], valid: List[Bool]
) raises -> Series:
    """String lists; "~" marks a null element."""
    var offsets: List[Int64] = [0]
    var builder = StringBuilder()
    var count = 0
    for i in range(len(rows)):
        if valid[i]:
            for value in rows[i]:
                if value == "~":
                    builder.append_null()
                else:
                    builder.append(value)
                count += 1
        offsets.append(Int64(count))
    var flags = List[UInt8](length=(len(valid) + 7) // 8, fill=0)
    for i in range(len(valid)):
        if valid[i]:
            flags[i // 8] |= UInt8(1) << UInt8(i % 8)
    return Series(
        name, ListColumn(offsets^, Series("item", builder^.finish()), flags^)
    )


def layout(frame: DataFrame, kind: Int) raises -> DataFrame:
    return (
        frame.copy() if kind
        == 0 else offset_layout(frame) if kind
        == 1 else chunk_layout(frame)
    )


def check(frame: DataFrame, expr: Expr, expected: Series) raises:
    """expr gives expected eagerly and lazily, on every layout."""
    for kind in range(3):
        var source = layout(frame, kind)
        var eager = source.select_exprs([expr.alias("r")]).column("r")
        var lazy = (
            source.lazy().select_exprs([expr.alias("r")]).collect().column("r")
        )
        var want = expected.rename("r")
        assert_true(eager.equals(want))
        assert_true(lazy.equals(want))
        # Small batches evaluate windows onto the shared child.
        for batch in [1, 3]:
            var batched = source.select_exprs(
                [expr.alias("r")], batch_size=batch
            ).column("r")
            assert_true(batched.equals(want))


def fixture() raises -> DataFrame:
    var valid: List[Bool] = [True, False, True, True]
    return DataFrame(
        [
            int_lists(
                "a", [[3, 1, N, 1, 2], [], [], [5]], valid, DataType.INT8
            ),
            int_lists("b", [[1], [2], [], []], [True, True, False, True]),
            Series("x", Column[Int64]([1, 0, 3, 4], [True, False, True, True])),
        ]
    )


def test_list_transforms_follow_row_validity() raises:
    var frame = fixture()
    var valid: List[Bool] = [True, False, True, True]
    var i8 = DataType.INT8
    check(
        frame,
        col("a").list().unique(maintain_order=True),
        int_lists("", [[3, 1, N, 2], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().n_unique(),
        Series("", Column[Int64]([4, 0, 0, 1], valid)),
    )
    check(
        frame,
        col("a").list().sort(),
        int_lists("", [[N, 1, 1, 2, 3], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().sort(descending=True, nulls_last=True),
        int_lists("", [[3, 2, 1, 1, N], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().reverse(),
        int_lists("", [[2, 1, N, 1, 3], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().slice(1, 2),
        int_lists("", [[1, N], [], [], []], valid, i8),
    )
    check(
        frame,
        col("a").list().slice(-2),
        int_lists("", [[1, 2], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().head(2),
        int_lists("", [[3, 1], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().tail(2),
        int_lists("", [[1, 2], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().gather([0, -1], null_on_oob=True),
        int_lists("", [[3, 2], [], [N, N], [5, 5]], valid, i8),
    )
    check(
        frame,
        col("a").list().gather_every(2, 1),
        int_lists("", [[1, 1], [], [], []], valid, i8),
    )
    check(
        frame,
        col("a").list().drop_nulls(),
        int_lists("", [[3, 1, 1, 2], [], [], [5]], valid, i8),
    )
    check(
        frame,
        col("a").list().shift(1),
        int_lists("", [[N, 3, 1, N, 1], [], [], [N]], valid, i8),
    )
    check(
        frame,
        col("a").list().shift(-2),
        int_lists("", [[N, 1, 2, N, N], [], [], [N]], valid, i8),
    )
    check(
        frame,
        col("a").list().diff(),
        int_lists("", [[N, -2, N, N, 1], [], [], [N]], valid, i8),
    )
    check(
        frame,
        col("a").list().diff(-1),
        int_lists("", [[2, N, N, -1, N], [], [], [N]], valid, i8),
    )


def test_list_concat_and_concat_list() raises:
    var frame = fixture()
    # Int8 and Int64 elements concatenate as Int64; a null list on either
    # side makes the row null.
    check(
        frame,
        col("a").list().concat(col("b")),
        int_lists(
            "", [[3, 1, N, 1, 2, 1], [], [], [5]], [True, False, False, True]
        ),
    )
    # A non-list operand adds one element, null included; a bare literal
    # has its default type, Int64.
    check(
        frame,
        concat_list([col("a"), col("x")]),
        int_lists(
            "", [[3, 1, N, 1, 2, 1], [], [3], [5, 4]], [True, False, True, True]
        ),
    )
    check(
        frame,
        col("a").list().concat(7),
        int_lists(
            "",
            [[3, 1, N, 1, 2, 7], [], [7], [5, 7]],
            [True, False, True, True],
        ),
    )
    check(
        frame,
        concat_list([col("x"), col("x")]),
        int_lists(
            "", [[1, 1], [N, N], [3, 3], [4, 4]], [True, True, True, True]
        ),
    )


def test_list_keeps_each_value_whole() raises:
    var frame = fixture()
    var every: List[Bool] = [True, True, True, True]
    # Values that are not lists come out as concat_list gives them; a null
    # value is a null element, never a null row.
    check(
        frame,
        list(col("x"), col("x")),
        int_lists("", [[1, 1], [N, N], [3, 3], [4, 4]], every),
    )
    check(
        frame,
        list(col("x"), lit(7)),
        int_lists("", [[1, 7], [N, 7], [3, 7], [4, 7]], every),
    )
    # A list value is one element, not spliced: Polars gives
    # [[[3, 1, None, 1, 2], [1]], [None, [2]], [[], None], [[5], []]] as
    # list[list[i64]], the Int8 and Int64 elements widened to Int64.
    var pairs = int_lists(
        "item",
        [[3, 1, N, 1, 2], [1], [], [2], [], [], [5], []],
        [True, True, False, True, True, False, True, True],
    )
    var by_two: List[Int64] = [0, 2, 4, 6, 8]
    check(frame, list("a", "b"), Series("", ListColumn(by_two^, pairs^)))
    # One list input still nests: [[[3, 1, None, 1, 2]], [None], [[]], [[5]]]
    # as list[list[i8]].
    var ones = int_lists(
        "item",
        [[3, 1, N, 1, 2], [], [], [5]],
        [True, False, True, True],
        DataType.INT8,
    )
    var by_one: List[Int64] = [0, 1, 2, 3, 4]
    check(frame, list([col("a")]), Series("", ListColumn(by_one^, ones^)))
    # Named after the first expression, eagerly and lazily.
    assert_equal(frame.select_exprs([list("b", "a")]).columns()[0], "b")
    assert_equal(
        frame.lazy().select_exprs([list("b", "a")]).collect().columns()[0],
        "b",
    )
    # A number and a list have no common element type.
    with assert_raises():
        _ = frame.select_exprs([list("x", "b")])


def test_list_unsigned_diff_widens() raises:
    var frame = DataFrame([int_lists("u", [[1, 5, 2]], [True], DataType.UINT8)])
    check(
        frame,
        col("u").list().diff(),
        int_lists("", [[N, 4, -3]], [True], DataType.INT16),
    )


def test_list_compare_strings_floats_and_bools() raises:
    var strings = DataFrame(
        [str_lists("s", [["b", "~", "a", "b"], [], ["x"]], [True, True, False])]
    )
    check(
        strings,
        col("s").list().unique(maintain_order=True),
        str_lists("", [["b", "~", "a"], [], []], [True, True, False]),
    )
    check(
        strings,
        col("s").list().sort(nulls_last=True),
        str_lists("", [["a", "b", "b", "~"], [], []], [True, True, False]),
    )
    var nan = std_nan[DType.float64]()
    var floats = DataFrame(
        [
            float_lists(
                "f",
                [[1.0, Float64(N), 1.0, nan, nan, -0.0, 0.0]],
                [True],
            )
        ]
    )
    var unique = floats.select_exprs(
        [col("f").list().unique(maintain_order=True).alias("u")]
    )
    # NaN equals NaN and -0.0 equals 0.0, so four values remain.
    assert_equal(len(unique.item(0, "u").list()), 4)
    var sorted = floats.select_exprs([col("f").list().sort().alias("s")])
    var row = sorted.item(0, "s").list()
    assert_true(row.get(0).is_null())
    assert_true(isnan(row.get(6).float64()))
    var bools = DataFrame(
        [
            Series(
                "b",
                ListColumn(
                    [0, 4],
                    Series(
                        "item",
                        BoolColumn(
                            [True, False, False, True],
                            [True, False, True, True],
                        ),
                    ),
                ),
            )
        ]
    )
    var result = bools.select_exprs(
        [
            col("b").list().unique(maintain_order=True).alias("u"),
            col("b").list().sort().alias("s"),
            col("b").list().n_unique().alias("n"),
        ]
    )
    assert_equal(result.item(0, "n").int64(), 3)
    var u = result.item(0, "u").list()
    assert_equal(len(u), 3)
    assert_true(u.get(0).bool())
    assert_true(u.get(1).is_null())
    var s = result.item(0, "s").list()
    assert_true(s.get(0).is_null())
    assert_true(not s.get(1).bool())
    assert_true(s.get(3).bool())


def test_list_long_rows_match_series_operations() raises:
    # One row long enough to be split across workers, beside short rows.
    var long = List[Int]()
    for i in range(50000):
        long.append(N if i % 97 == 0 else (i * 7919) % 1013)
    var frame = DataFrame(
        [int_lists("a", [long.copy(), [2, 1], [1]], [True, True, True])]
    )
    var child = frame.column("a").list_column().row(0)
    var result = frame.select_exprs(
        [
            col("a").list().sort().alias("s"),
            col("a").list().unique(maintain_order=True).alias("u"),
            col("a").list().n_unique().alias("n"),
        ]
    )
    assert_true(result.item(0, "s").list().equals(child.sort(nulls_last=False)))
    assert_true(result.item(0, "u").list().equals(child.unique(True)))
    assert_equal(result.item(0, "n").int64(), Int64(len(child.unique(True))))
    assert_equal(result.item(1, "n").int64(), 2)


def test_list_transform_errors() raises:
    var frame = fixture()
    with assert_raises(contains="out of bounds"):
        _ = frame.select_exprs([col("a").list().gather([7])])
    with assert_raises(contains="out of bounds"):
        _ = frame.lazy().select_exprs([col("a").list().gather([7])]).collect()
    with assert_raises(contains="list.sort requires a list"):
        _ = frame.select_exprs([col("x").list().sort()])
    with assert_raises(contains="positive step"):
        _ = frame.select_exprs([col("a").list().gather_every(0)])
    var strings = DataFrame([str_lists("s", [["a"]], [True])])
    with assert_raises(contains="list.diff needs"):
        _ = strings.select_exprs([col("s").list().diff()])
    with assert_raises(contains="common type"):
        _ = strings.select_exprs(
            [col("s").list().concat(col("s").list().len())]
        )


def test_list_transforms_inside_aggregation() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2, 1, 2])),
            Series("v", Column[Int64]([3, 1, 5, 3, 4])),
        ]
    )
    var result = (
        frame.group_by(["g"])
        .agg([col("v").implode().list().unique().list().sort().alias("v")])
        .sort(["g"])
    )
    assert_true(
        result.column("v").equals(
            int_lists("v", [[1, 3], [4, 5]], [True, True])
        )
    )


def floats(values: List[Float64], valid: List[Bool]) raises -> Series:
    return Series("", Column[Float64](values.copy(), valid))


def test_list_reductions() raises:
    var frame = fixture()
    var valid: List[Bool] = [True, False, True, True]
    # Rows: [3, 1, null, 1, 2], null, [], [5].
    check(
        frame,
        col("a").list().median(),
        floats([1.5, 0, 0, 5], [True, False, False, True]),
    )
    var var1 = 2.75 / 3.0
    check(
        frame,
        col("a").list().var(),
        floats([var1, 0, 0, 0], [True, False, False, False]),
    )
    check(
        frame,
        col("a").list().std(ddof=0),
        floats([sqrt(0.6875), 0, 0, 0], [True, False, False, True]),
    )
    check(
        frame,
        col("a").list().arg_min(),
        Series("", Column[UInt32]([1, 0, 0, 0], [True, False, False, True])),
    )
    check(
        frame,
        col("a").list().arg_max(),
        Series("", Column[UInt32]([0, 0, 0, 0], [True, False, False, True])),
    )
    # A bare literal takes the element type; a null item counts nulls.
    check(
        frame,
        col("a").list().count_matches(1),
        Series("", Column[UInt32]([2, 0, 0, 0], valid)),
    )
    check(
        frame,
        col("a").list().count_matches(lit(Int64(1))),
        Series("", Column[UInt32]([2, 0, 0, 0], valid)),
    )
    check(
        frame,
        col("a").list().count_matches(null(DataType.INT8)),
        Series("", Column[UInt32]([1, 0, 0, 0], valid)),
    )
    # The item may differ per row: x is 1, null, 3, 4.
    check(
        frame,
        col("a").list().contains(col("x")),
        Series("", BoolColumn([True, False, False, False], valid)),
    )
    check(
        frame,
        col("a").list().contains(5),
        Series("", BoolColumn([False, False, False, True], valid)),
    )


def test_list_matches_compare_decimals_by_value() raises:
    # e holds 3.00 and 4.25; the items are 4.250, 4.251 (scale 3), 3.0
    # (scale 1) and the integers 3 and 4.
    var widths: List[Int] = [32, 64, 128]
    var precisions: List[Int] = [9, 10, 30]
    for w in range(3):
        var frame = DataFrame(
            [
                Series("e", Column[Int128]([300, 425]))
                .with_dtype(DataType.decimal(38, 2))
                .cast(DataType.decimal(precisions[w], 2, widths[w])),
                Series("d3", Column[Int64]([4250, 4251])).with_dtype(
                    DataType.decimal(12, 3, 64)
                ),
                Series("d1", Column[Int32]([30, 31])).with_dtype(
                    DataType.decimal(5, 1, 32)
                ),
                Series("i", Column[Int64]([3, 4])),
            ]
        )
        var items = col("e").implode().list()
        var exprs: List[Expr] = [
            items.contains(3).alias("bare"),
            items.count_matches(Expr(4)).alias("bare_count"),
            items.contains(1000000000000).alias("too_wide"),
            items.contains(col("d3").first()).alias("scale3"),
            items.contains(col("d3").last()).alias("scale3_off"),
            items.count_matches(col("d1").first()).alias("scale1"),
            items.count_matches(col("i").first()).alias("integer"),
            col("i")
            .implode()
            .list()
            .contains(col("d1").first())
            .alias("integer_list"),
        ]
        for lazy in [False, True]:
            var out = (
                frame.lazy()
                .select_exprs(exprs)
                .collect() if lazy else frame.select_exprs(exprs)
            )
            assert_true(out.item(0, "bare").bool())
            assert_equal(out.item(0, "bare_count").uint32(), 0)
            assert_true(not out.item(0, "too_wide").bool())
            assert_true(out.item(0, "scale3").bool())
            assert_true(not out.item(0, "scale3_off").bool())
            assert_equal(out.item(0, "scale1").uint32(), 1)
            assert_equal(out.item(0, "integer").uint32(), 1)
            assert_true(out.item(0, "integer_list").bool())
            # A float does not compare with a decimal.
            with assert_raises(contains="element type"):
                var plan = frame.lazy().select_exprs([items.contains(lit(3.0))])
                _ = plan.collect() if lazy else frame.select_exprs(
                    [items.contains(lit(3.0))]
                )


def test_list_bool_and_string_reductions() raises:
    var bools = DataFrame(
        [
            Series(
                "b",
                ListColumn(
                    [0, 2, 2, 3, 4],
                    Series(
                        "item",
                        BoolColumn(
                            [True, False, False, False],
                            [True, False, True, True],
                        ),
                    ),
                ),
            )
        ]
    )
    # Rows: [true, null], [], [false], [false].
    check(
        bools,
        col("b").list().any(),
        Series("", BoolColumn([True, False, False, False])),
    )
    check(
        bools,
        col("b").list().all(),
        Series("", BoolColumn([True, True, False, False])),
    )
    check(
        bools,
        col("b").list().contains(False),
        Series("", BoolColumn([False, False, True, True])),
    )
    var strings = DataFrame(
        [str_lists("s", [["b", "~", "a", "a"], [], ["x"]], [True, True, False])]
    )
    check(
        strings,
        col("s").list().arg_min(),
        Series("", Column[UInt32]([2, 0, 0], [True, False, False])),
    )
    check(
        strings,
        col("s").list().count_matches("a"),
        Series("", Column[UInt32]([2, 0, 0], [True, True, False])),
    )
    check(
        strings,
        col("s").list().contains(lit("b")),
        Series("", BoolColumn([True, False, False], [True, True, False])),
    )
    var nan = std_nan[DType.float64]()
    var withnan = DataFrame(
        [float_lists("f", [[1.5, nan, Float64(N)]], [True])]
    )
    check(
        withnan,
        col("f").list().arg_max(),
        Series("", Column[UInt32]([0])),
    )


def test_list_reduction_errors() raises:
    var frame = fixture()
    with assert_raises(contains="list.any needs a Bool list"):
        _ = frame.select_exprs([col("a").list().any()])
    with assert_raises(contains="list.median needs a numeric list"):
        _ = DataFrame([str_lists("s", [["a"]], [True])]).select_exprs(
            [col("s").list().median()]
        )
    with assert_raises(contains="element type"):
        _ = frame.select_exprs([col("a").list().contains(lit("x"))])


def test_list_set_operations() raises:
    var frame = DataFrame(
        [
            int_lists(
                "a",
                [[3, 1, N, 1, 2], [], [], [5, 5], [1, 2]],
                [True, False, True, True, True],
            ),
            int_lists(
                "b",
                [[2, 4, N, 3], [1], [1], [], [2, 1]],
                [True, True, True, True, True],
            ),
        ]
    )
    var valid: List[Bool] = [True, False, True, True, True]
    check(
        frame,
        col("a").list().set_union(col("b")),
        int_lists("", [[3, 1, N, 2, 4], [], [1], [5], [1, 2]], valid),
    )
    check(
        frame,
        col("a").list().set_intersection(col("b")),
        int_lists("", [[3, N, 2], [], [], [], [1, 2]], valid),
    )
    check(
        frame,
        col("a").list().set_difference(col("b")),
        int_lists("", [[1], [], [], [5], []], valid),
    )
    check(
        frame,
        col("a").list().set_symmetric_difference(col("b")),
        int_lists("", [[1, 4], [], [1], [5], []], valid),
    )
    var strings = DataFrame(
        [
            str_lists("s", [["a", "b", "a", "~"]], [True]),
            str_lists("t", [["b", "c", "~"]], [True]),
        ]
    )
    check(
        strings,
        col("s").list().set_symmetric_difference(col("t")),
        str_lists("", [["a", "c"]], [True]),
    )
    # Rows longer than one worker's share take the encoder path.
    var long = List[Int]()
    var other = List[Int]()
    for i in range(20000):
        long.append(i % 5000)
        other.append(2500 + i % 5000)
    var big = DataFrame(
        [
            int_lists("a", [long.copy()], [True]),
            int_lists("b", [other.copy()], [True]),
        ]
    )
    var result = big.select_exprs(
        [
            col("a").list().set_intersection(col("b")).list().len().alias("i"),
            col("a").list().set_union(col("b")).list().len().alias("u"),
        ]
    )
    assert_equal(result.item(0, "i").int64(), 2500)
    assert_equal(result.item(0, "u").int64(), 7500)


def test_list_eval_filter_agg() raises:
    var frame = DataFrame(
        [int_lists("a", [[3, 1, N, 2], [], [], [5]], [True, False, True, True])]
    )
    var valid: List[Bool] = [True, False, True, True]
    var e = element()
    # Per element: one pass over the whole child.
    check(
        frame,
        col("a").list().eval(e * 2),
        int_lists("", [[6, 2, N, 4], [], [], [10]], valid),
    )
    check(
        frame,
        col("a").list().filter(e > 1),
        int_lists("", [[3, 2], [], [], [5]], valid),
    )
    check(
        frame,
        col("a").list().agg(e * 2),
        int_lists("", [[6, 2, N, 4], [], [], [10]], valid),
    )
    # Aggregations and windows run within each list; an empty list
    # aggregates nothing (sum 0, max null).
    check(
        frame,
        col("a").list().eval(e.sum()),
        int_lists("", [[6], [], [0], [5]], valid),
    )
    check(
        frame,
        col("a").list().agg(e.sum()),
        Series("", Column[Int64]([6, 0, 0, 5], valid)),
    )
    check(
        frame,
        col("a").list().agg(e.max()),
        Series("", Column[Int64]([3, 0, 0, 5], [True, False, False, True])),
    )
    check(
        frame,
        col("a").list().eval(e.cum_sum()),
        int_lists("", [[3, 4, N, 6], [], [], [5]], valid),
    )
    check(
        frame,
        col("a").list().filter(e.cast(DataType.FLOAT64) > e.mean()),
        int_lists("", [[3], [], [], []], valid),
    )
    var strings = DataFrame(
        [str_lists("s", [["Mojo", "py"], ["Rust"]], [True, True])]
    )
    check(
        strings,
        col("s").list().eval(e.str().to_lowercase()),
        str_lists("", [["mojo", "py"], ["rust"]], [True, True]),
    )
    with assert_raises(contains="Bool predicate"):
        _ = frame.select_exprs([col("a").list().filter(e + 1)])


def test_list_to_struct() raises:
    var frame = DataFrame(
        [int_lists("a", [[1, 2, 3], [], [], [4]], [True, False, True, True])]
    )
    var expr = col("a").list().to_struct(["x", "y"])
    for lazy in [False, True]:
        var result = (
            frame.lazy()
            .select_exprs([expr.alias("s")])
            .collect() if lazy else frame.select_exprs([expr.alias("s")])
        )
        var s = result.column("s")
        assert_equal(
            s.dtype(),
            DataType.struct(["x", "y"], [DataType.INT64, DataType.INT64]),
        )
        var fields = result.select_exprs(
            [
                col("s").struct().field("x").alias("x"),
                col("s").struct().field("y").alias("y"),
                col("s").is_null().alias("n"),
            ]
        )
        assert_true(
            fields.column("x").equals(
                Series(
                    "x", Column[Int64]([1, 0, 0, 4], [True, False, False, True])
                )
            )
        )
        assert_true(
            fields.column("y").equals(
                Series(
                    "y",
                    Column[Int64]([2, 0, 0, 0], [True, False, False, False]),
                )
            )
        )
        assert_true(
            fields.column("n").equals(
                Series("n", BoolColumn([False, True, False, False]))
            )
        )


def check_explode(
    frame: DataFrame, empty_as_null: Bool, keep_nulls: Bool, rows: List[Int]
) raises:
    var expr = col("a").explode(
        empty_as_null=empty_as_null, keep_nulls=keep_nulls
    )
    var values = List[Int64]()
    var valid = List[Bool]()
    for v in rows:
        values.append(Int64(0) if v == N else Int64(v))
        valid.append(v != N)
    var want = Series("a", Column[Int64](values^, valid))
    assert_true(frame.select_exprs([expr.copy()]).column("a").equals(want))
    assert_true(
        frame.lazy()
        .select_exprs([expr.copy()])
        .collect()
        .column("a")
        .equals(want)
    )
    var through_list = (
        col("a")
        .list()
        .explode(empty_as_null=empty_as_null, keep_nulls=keep_nulls)
    )
    assert_true(
        frame.select_exprs([through_list.copy()]).column("a").equals(want)
    )


def test_explode_expression() raises:
    var frame = DataFrame(
        [
            Series("k", Column[Int64]([1, 2, 3, 4])),
            int_lists("a", [[1, 2, 3], [], [], [4]], [True, False, True, True]),
        ]
    )
    # A null list gives one null row and an empty list none, by default.
    check_explode(frame, False, True, [1, 2, 3, N, 4])
    check_explode(frame, True, True, [1, 2, 3, N, N, 4])
    check_explode(frame, False, False, [1, 2, 3, 4])
    with assert_raises(contains="explode requires a list"):
        _ = frame.select_exprs([col("k").explode()])
    # Inside an aggregation each group's lists explode into that group's
    # list.
    var grouped = frame.group_by(["k"], maintain_order=True).agg(
        [col("a").explode().alias("a")]
    )
    assert_true(
        grouped.column("a").equals(
            int_lists("a", [[1, 2, 3], [N], [], [4]], [True, True, True, True])
        )
    )


def test_sequences_over_many_lists_match_a_gather() raises:
    # Enough rows for several threads, with nulls, empty lists and a window
    # that does not start at the first row.
    comptime ROWS = 20_000
    var offsets: List[Int64] = [0]
    var bits = List[UInt8](length=(ROWS + 7) // 8, fill=255)
    var values = List[Int64]()
    for row in range(ROWS):
        for k in range(row * 7 % 5):
            values.append(Int64(row * 10 + k))
        offsets.append(Int64(len(values)))
        if row % 11 == 0:
            bits[row // 8] &= ~(UInt8(1) << UInt8(row % 8))
    var lists = Series(
        "a", ListColumn(offsets^, Series("item", Column[Int64](values^)), bits^)
    ).slice(3, ROWS - 3)
    var frame = DataFrame([lists.copy()])
    var n = len(lists)
    var backwards = List[Int]()
    var valid = List[Int]()
    for row in range(n):
        backwards.append(n - 1 - row)
        if (row + 3) % 11 != 0:
            valid.append(row)
    var expected: List[Series] = [lists.take(backwards), lists.take(valid)]
    var exprs: List[Expr] = [col("a").reverse(), col("a").drop_nulls()]
    for k in range(2):
        for result in [
            frame.select_exprs([exprs[k].copy()]),
            frame.lazy().select_exprs([exprs[k].copy()]).collect(),
        ]:
            assert_true(
                result.column("a")
                .list_column()
                .equals(expected[k].list_column())
            )
