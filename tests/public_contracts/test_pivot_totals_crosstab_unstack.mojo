"""Pivot totals (`margins`), `crosstab` and `unstack` (#1687), with the
answers of pandas `pivot_table`/`crosstab` and Polars `unstack`."""
# contract-group: table.sets_reshape
from std.testing import assert_equal, assert_raises
from dataframe import Column, DataFrame, Expr, Series, col, lit
from tests.support.coverage_compare import assert_frame, assert_value


def _ints(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy()))


def _nullable_ints(
    name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](values.copy(), valid.copy()))


def _floats(name: String, values: List[Float64]) raises -> Series:
    return Series(name, Column[Float64](values.copy()))


def _nullable_floats(
    name: String, values: List[Float64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Float64](values.copy(), valid.copy()))


def _strings(name: String, values: List[String]) raises -> Series:
    return Series(name, Column[String](values.copy()))


def _nullable_strings(
    name: String, values: List[String], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[String](values.copy(), valid.copy()))


def _sales() raises -> DataFrame:
    return DataFrame(
        [
            _strings("r", ["b", "a", "b", "a", "b", "c"]),
            _ints("q", [1, 1, 2, 2, 1, 3]),
            _floats("s", [10, 20, 30, 40, 50, 60]),
        ]
    )


def test_pivot_margins_reduce_the_source_rows() raises:
    var frame = _sales()
    var t = True
    var n = False
    # pandas: pivot_table(index="r", columns="q", values="s",
    # aggfunc="mean", margins=True); rows and columns here in first
    # appearance order.
    var mean = DataFrame(
        [
            _strings("r", ["b", "a", "c", "All"]),
            _nullable_floats("1", [30, 20, 0, 80.0 / 3.0], [t, t, n, t]),
            _nullable_floats("2", [30, 40, 0, 35], [t, t, n, t]),
            _nullable_floats("3", [0, 0, 60, 60], [n, n, t, t]),
            _floats("All", [30, 30, 60, 35]),
        ]
    )
    assert_frame(
        frame.pivot(
            "q",
            index=["r"],
            values="s",
            aggregate_function="mean",
            margins=True,
        ),
        mean,
    )
    # median: the All row is 20, 35, 60, 35 (not a median of medians).
    var median = frame.pivot(
        "q", index=["r"], values="s", aggregate_function="median", margins=True
    )
    assert_equal(median.item(3, "1").float64(), 20.0)
    assert_equal(median.item(3, "All").float64(), 35.0)
    # sum, and a total row name of our own.
    var sums = frame.pivot(
        "q",
        index=["r"],
        values="s",
        aggregate_function="sum",
        margins=True,
        margins_name="total",
    )
    assert_equal(sums.columns(), ["r", "1", "2", "3", "total"])
    assert_equal(sums.item(3, "r").string(), "total")
    assert_equal(sums.item(3, "total").float64(), 210.0)
    assert_equal(sums.item(0, "total").float64(), 90.0)


def test_pivot_margins_several_values_and_index_columns() raises:
    var frame = DataFrame(
        [
            _ints("k", [1, 1, 2, 2]),
            _strings("j", ["a", "a", "b", "b"]),
            _strings("on", ["x", "y", "x", "y"]),
            _ints("v", [1, 2, 3, 4]),
            _ints("w", [5, 6, 7, 8]),
        ]
    )
    var wide = frame.pivot(
        "on",
        index=["k", "j"],
        values=["v", "w"],
        aggregate_function="max",
        margins=True,
    )
    # pandas: a total column after each values column's block; the first
    # index column becomes text to hold the total row's name.
    var expected = DataFrame(
        [
            _strings("k", ["1", "2", "All"]),
            _nullable_strings("j", ["a", "b", ""], [True, True, False]),
            _ints("v_x", [1, 3, 3]),
            _ints("v_y", [2, 4, 4]),
            _ints("v_All", [2, 4, 4]),
            _ints("w_x", [5, 7, 7]),
            _ints("w_y", [6, 8, 8]),
            _ints("w_All", [6, 8, 8]),
        ]
    )
    assert_frame(wide, expected)
    with assert_raises(contains="aggregate_function"):
        _ = frame.pivot("on", index=["k"], values="v", margins=True)
    with assert_raises(contains="collides"):
        _ = frame.pivot(
            "on",
            index=["k"],
            values="v",
            aggregate_function="sum",
            margins=True,
            margins_name="x",
        )


def _pairs() raises -> DataFrame:
    var t = True
    var n = False
    return DataFrame(
        [
            _nullable_strings(
                "a", ["x", "y", "x", "", "y", "x"], [t, t, t, n, t, t]
            ),
            _nullable_ints("b", [1, 2, 0, 1, 1, 2], [t, t, n, t, t, t]),
            _floats("v", [1, 2, 3, 4, 5, 6]),
        ]
    )


def _reduced(name: String, function: String) raises -> Expr:
    var value = col(name)
    if function == "sum":
        return value.sum()
    if function == "mean":
        return value.mean()
    if function == "min":
        return value.min()
    if function == "max":
        return value.max()
    if function == "count":
        return value.count()
    if function == "len":
        return value.len()
    if function == "first":
        return value.first()
    if function == "last":
        return value.last()
    return value.median()


def test_pivot_margins_are_each_reduction_of_the_rows() raises:
    # Every total against the same reduction of the rows it covers, grouped
    # here by index key and by `on` value: whether the totals are made from
    # the pivot's cells or from the rows, they are these (#1789). Null
    # keys, null values, a cell with no value (b, 2) and an index key and
    # `on` value that never meet (c, 1).
    var t = True
    var n = False
    var frame = DataFrame(
        [
            _nullable_strings(
                "r",
                ["b", "a", "b", "", "a", "b", "c", "", "a", "b", "c", "a"],
                [t, t, t, n, t, t, t, n, t, t, t, t],
            ),
            _nullable_ints(
                "q",
                [2, 1, 2, 1, 0, 1, 3, 3, 1, 3, 2, 0],
                [t, t, t, t, n, t, t, t, t, t, t, n],
            ),
            _nullable_floats(
                "s",
                [0, 20.5, 0, 40, 50, -60.25, 70, 80, 0, 100, 110, 120],
                [n, t, n, t, t, t, t, t, n, t, t, t],
            ),
            _nullable_ints(
                "i",
                [9, -2, 7, 4, 0, 6, 5, 8, 3, 1, 0, 2],
                [t, t, t, t, n, t, t, t, t, t, n, t],
            ),
        ]
    )
    for function in [
        "sum",
        "mean",
        "min",
        "max",
        "count",
        "len",
        "first",
        "last",
        "median",
    ]:
        var totals: List[Expr] = [
            _reduced("s", function),
            _reduced("i", function),
        ]
        var by_key = frame.group_by(["r"], maintain_order=True).agg(totals)
        var by_on = frame.group_by(["q"], maintain_order=True).agg(totals)
        var grand = frame.select_exprs(totals)
        for sorted in [False, True]:
            var plain = frame.pivot(
                "q",
                index=["r"],
                values=["s", "i"],
                aggregate_function=function,
                sort_columns=sorted,
            )
            var wide = frame.pivot(
                "q",
                index=["r"],
                values=["s", "i"],
                aggregate_function=function,
                sort_columns=sorted,
                margins=True,
            )
            var labels: List[String] = ["2", "1", "null", "3"]
            if sorted:
                labels = ["null", "1", "2", "3"]
            var names: List[String] = ["r"]
            for value in ["s", "i"]:
                for label in labels:
                    names.append(value + "_" + label)
                names.append(value + "_All")
            assert_equal(wide.columns(), names)
            assert_equal(wide.height(), by_key.height() + 1)
            var last = wide.height() - 1
            assert_equal(wide.item(last, "r").string(), "All")
            for value in ["s", "i"]:
                # The cells are the plain pivot's.
                for label in labels:
                    var name = value + "_" + label
                    for row in range(last):
                        assert_value(
                            wide.item(row, name), plain.item(row, name)
                        )
                for row in range(last):
                    assert_value(
                        wide.item(row, value + "_All"), by_key.item(row, value)
                    )
                for k in range(by_on.height()):
                    var label = String(by_on.item(k, "q"))
                    assert_value(
                        wide.item(last, value + "_" + label),
                        by_on.item(k, value),
                    )
                assert_value(
                    wide.item(last, value + "_All"), grand.item(0, value)
                )
    # No rows: the totals of nothing.
    var none = frame.head(0).pivot(
        "q", index=["r"], values="i", aggregate_function="sum", margins=True
    )
    assert_equal(none.columns(), ["r", "All"])
    assert_equal(none.height(), 1)
    assert_value(
        none.item(0, "All"),
        frame.head(0).select_exprs([col("i").sum()]).item(),
    )


def test_crosstab_counts_pairs() raises:
    var frame = _pairs()
    # pandas.crosstab(df.a, df.b): rows with a null key are left out.
    var counts = DataFrame(
        [_strings("a", ["x", "y"]), _ints("1", [1, 1]), _ints("2", [1, 1])]
    )
    assert_frame(frame.crosstab("a", "b"), counts)
    var margins = DataFrame(
        [
            _strings("a", ["x", "y", "All"]),
            _ints("1", [1, 1, 2]),
            _ints("2", [1, 1, 2]),
            _ints("All", [2, 2, 4]),
        ]
    )
    assert_frame(frame.crosstab("a", "b", margins=True), margins)
    # dropna=False keeps the null keys, last: a pair no row has counts 0.
    var t = True
    var n = False
    var with_nulls = DataFrame(
        [
            _nullable_strings("a", ["x", "y", ""], [t, t, n]),
            _ints("1", [1, 1, 1]),
            _ints("2", [1, 1, 0]),
            _ints("null", [1, 0, 0]),
        ]
    )
    assert_frame(frame.crosstab("a", "b", dropna=False), with_nulls)


def test_crosstab_normalize() raises:
    var frame = _pairs()
    # pandas.crosstab(df.a, df.b, normalize=..., margins=True)
    var by_all = DataFrame(
        [
            _strings("a", ["x", "y", "All"]),
            _floats("1", [0.25, 0.25, 0.5]),
            _floats("2", [0.25, 0.25, 0.5]),
            _floats("All", [0.5, 0.5, 1.0]),
        ]
    )
    assert_frame(
        frame.crosstab("a", "b", margins=True, normalize="all"), by_all
    )
    var by_index = DataFrame(
        [
            _strings("a", ["x", "y", "All"]),
            _floats("1", [0.5, 0.5, 0.5]),
            _floats("2", [0.5, 0.5, 0.5]),
        ]
    )
    assert_frame(
        frame.crosstab("a", "b", margins=True, normalize="index"), by_index
    )
    var by_columns = DataFrame(
        [
            _strings("a", ["x", "y"]),
            _floats("1", [0.5, 0.5]),
            _floats("2", [0.5, 0.5]),
            _floats("All", [0.5, 0.5]),
        ]
    )
    assert_frame(
        frame.crosstab("a", "b", margins=True, normalize="columns"),
        by_columns,
    )
    # Without margins: pandas.crosstab(df.a, df.b, normalize="all").
    var plain = frame.crosstab("a", "b", normalize="all")
    assert_equal(plain.columns(), ["a", "1", "2"])
    assert_equal(plain.item(0, "1").float64(), 0.25)
    with assert_raises(contains="normalize"):
        _ = frame.crosstab("a", "b", normalize="rows")


def test_crosstab_values() raises:
    var frame = _pairs()
    # pandas.crosstab(df.a, df.b, values=df.v, aggfunc="mean",
    # margins=True)
    var expected = DataFrame(
        [
            _strings("a", ["x", "y", "All"]),
            _floats("1", [1, 5, 3]),
            _floats("2", [6, 2, 4]),
            _floats("All", [3.5, 3.5, 3.5]),
        ]
    )
    assert_frame(
        frame.crosstab("a", "b", values="v", aggfunc="mean", margins=True),
        expected,
    )
    with assert_raises(contains="together"):
        _ = frame.crosstab("a", "b", values="v")


def _letters() raises -> DataFrame:
    return DataFrame(
        [
            _strings("x", ["a", "b", "c", "d", "e", "f", "g", "h"]),
            _ints("y", [0, 1, 2, 3, 4, 5, 6, 7]),
        ]
    )


def test_unstack_vertical_and_horizontal() raises:
    var frame = _letters()
    var t = True
    var n = False
    # Polars: unstack(step=3, how="vertical")
    var vertical = DataFrame(
        [
            _strings("x_0", ["a", "b", "c"]),
            _strings("x_1", ["d", "e", "f"]),
            _nullable_strings("x_2", ["g", "h", ""], [t, t, n]),
            _ints("y_0", [0, 1, 2]),
            _ints("y_1", [3, 4, 5]),
            _nullable_ints("y_2", [6, 7, 0], [t, t, n]),
        ]
    )
    assert_frame(frame.unstack(step=3), vertical)
    # Polars: unstack(step=3, how="horizontal", columns=["x", "y"],
    # fill_values=["?", 0])
    var horizontal = DataFrame(
        [
            _strings("x_0", ["a", "d", "g"]),
            _strings("x_1", ["b", "e", "h"]),
            _strings("x_2", ["c", "f", "?"]),
            _ints("y_0", [0, 3, 6]),
            _ints("y_1", [1, 4, 7]),
            _ints("y_2", [2, 5, 0]),
        ]
    )
    assert_frame(
        frame.unstack(
            step=3,
            how="horizontal",
            columns=["x", "y"],
            fill_values=[lit("?"), lit(0)],
        ),
        horizontal,
    )
    # One fill value for every column, a bare scalar.
    var filled = frame.unstack(step=3, columns=["y"], fill_values=-1)
    assert_frame(
        filled,
        DataFrame(
            [
                _ints("y_0", [0, 1, 2]),
                _ints("y_1", [3, 4, 5]),
                _ints("y_2", [6, 7, -1]),
            ]
        ),
    )
    # Ten columns are numbered with two digits.
    var narrow = frame.select(["y"]).head(8)
    assert_equal(narrow.unstack(step=1, how="vertical").columns()[0], "y_0")
    var ten = DataFrame([_ints("y", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9])])
    var wide = ten.unstack(step=1)
    assert_equal(wide.columns()[0], "y_00")
    assert_equal(wide.columns()[9], "y_09")
    assert_equal(frame.head(0).unstack(step=2).width(), 0)
    with assert_raises(contains="positive"):
        _ = frame.unstack(step=0)


def test_crosstab_values_leave_out_rows_and_columns_with_no_value() raises:
    var t = True
    var n = False
    var frame = DataFrame(
        [
            _strings("a", ["x", "y", "x", "z", "y"]),
            _ints("b", [1, 2, 1, 1, 3]),
            _nullable_floats("v", [1, 0, 3, 0, 0], [t, n, t, n, n]),
        ]
    )
    # pandas.crosstab(df.a, df.b, values=df.v, aggfunc="mean",
    # margins=True): only x and 1 have a value.
    var expected = DataFrame(
        [
            _strings("a", ["x", "All"]),
            _floats("1", [2, 2]),
            _floats("All", [2, 2]),
        ]
    )
    assert_frame(
        frame.crosstab("a", "b", values="v", aggfunc="mean", margins=True),
        expected,
    )
    # dropna=False keeps them.
    assert_equal(
        frame.crosstab(
            "a", "b", values="v", aggfunc="mean", dropna=False
        ).columns(),
        ["a", "1", "2", "3"],
    )
    # With no value at all nothing is left, the totals included (#1892):
    # pandas gives an empty table, with or without margins.
    var empty = DataFrame(
        [
            frame.column("a"),
            frame.column("b"),
            _nullable_floats("v", [0, 0, 0, 0, 0], [n, n, n, n, n]),
        ]
    )
    for margins in [False, True]:
        var none = empty.crosstab(
            "a", "b", values="v", aggfunc="mean", margins=margins
        )
        assert_equal(none.columns(), ["a"])
        assert_equal(none.height(), 0)
        var shares = empty.crosstab(
            "a",
            "b",
            values="v",
            aggfunc="min",
            margins=margins,
            normalize="all",
        )
        assert_equal(shares.columns(), ["a"])
        assert_equal(shares.height(), 0)
    # A reduction that gives 0 for no values keeps its cells and totals.
    assert_equal(
        empty.crosstab(
            "a", "b", values="v", aggfunc="sum", margins=True
        ).columns(),
        ["a", "1", "2", "3", "All"],
    )
