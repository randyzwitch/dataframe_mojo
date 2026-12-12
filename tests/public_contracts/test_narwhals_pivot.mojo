"""Narwhals pivot arguments (#1700): several `on` and `values` columns,
`separator`, and `index` or `values` left out, eager and lazy, with
Polars' answers."""
# contract-group: api.narwhals
# contract-group: table.sets_reshape
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series
from tests.support.coverage_compare import assert_frame


def _ints(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy()))


def _nullable_ints(
    name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](values.copy(), valid.copy()))


def _strings(name: String, values: List[String]) raises -> Series:
    return Series(name, Column[String](values.copy()))


def _source() raises -> DataFrame:
    return DataFrame(
        [
            _ints("i", [1, 1, 2, 2]),
            _strings("j", ["a", "a", "b", "b"]),
            _strings("on", ["x", "y", "x", "y"]),
            _strings("on2", ["p", "p", "q", "p"]),
            _ints("v", [1, 2, 3, 4]),
            _ints("w", [5, 6, 7, 8]),
        ]
    )


def test_pivot_several_values_prefix_their_names() raises:
    var frame = _source()
    # Polars: pivot("on", index="i", values=["v", "w"])
    var expected = DataFrame(
        [
            _ints("i", [1, 2]),
            _ints("v_x", [1, 3]),
            _ints("v_y", [2, 4]),
            _ints("w_x", [5, 7]),
            _ints("w_y", [6, 8]),
        ]
    )
    assert_frame(frame.pivot("on", index=["i"], values=["v", "w"]), expected)
    assert_frame(
        frame.lazy()
        .pivot(["on"], ["x", "y"], index=["i"], values=["v", "w"])
        .collect(),
        expected,
    )
    # separator="/" -> v/x, v/y, w/x, w/y
    var slashed = frame.pivot(
        "on", index=["i"], values=["v", "w"], separator="/"
    )
    assert_equal(slashed.columns(), ["i", "v/x", "v/y", "w/x", "w/y"])
    # One value column keeps the bare names.
    assert_equal(
        frame.pivot("on", index=["i"], values=["v"]).columns(),
        ["i", "x", "y"],
    )


def test_pivot_several_on_columns_name_cells_by_both() raises:
    var frame = _source()
    # Polars: pivot(["on", "on2"], index="i", values="v")
    var expected = DataFrame(
        [
            _ints("i", [1, 2]),
            _nullable_ints('{"x","p"}', [1, 0], [True, False]),
            _ints('{"y","p"}', [2, 4]),
            _nullable_ints('{"x","q"}', [0, 3], [False, True]),
        ]
    )
    assert_frame(frame.pivot(["on", "on2"], index=["i"], values="v"), expected)
    assert_frame(
        frame.lazy()
        .pivot(
            ["on", "on2"],
            ['{"x","p"}', '{"y","p"}', '{"x","q"}'],
            index=["i"],
            values=["v"],
        )
        .collect(),
        expected,
    )
    # sort_columns orders by the `on` values, numbers as numbers. Polars:
    # {"x",1} {"x",3} {"y",1} {"y",2}.
    var numbered = DataFrame(
        [
            _ints("i", [1, 1, 2, 2]),
            _strings("on", ["y", "x", "x", "y"]),
            _ints("n", [2, 1, 3, 1]),
            _ints("v", [1, 2, 3, 4]),
        ]
    )
    var sorted = DataFrame(
        [
            _ints("i", [1, 2]),
            _nullable_ints('{"x",1}', [2, 0], [True, False]),
            _nullable_ints('{"x",3}', [0, 3], [False, True]),
            _nullable_ints('{"y",1}', [0, 4], [False, True]),
            _nullable_ints('{"y",2}', [1, 0], [True, False]),
        ]
    )
    assert_frame(
        numbered.pivot(["on", "n"], index=["i"], values="v", sort_columns=True),
        sorted,
    )


def test_pivot_index_or_values_may_be_left_out() raises:
    var frame = _source()
    # Polars: pivot("on", values="v"): index is every other column.
    var by_rest = DataFrame(
        [
            _ints("i", [1, 1, 2, 2]),
            _strings("j", ["a", "a", "b", "b"]),
            _strings("on2", ["p", "p", "q", "p"]),
            _ints("w", [5, 6, 7, 8]),
            _nullable_ints("x", [1, 0, 3, 0], [True, False, True, False]),
            _nullable_ints("y", [0, 2, 0, 4], [False, True, False, True]),
        ]
    )
    assert_frame(frame.pivot("on", values="v"), by_rest)
    # Polars: select("i", "on", "v").pivot("on", index="i"): values is
    # every other column.
    var narrow = frame.select(["i", "on", "v"])
    var expected = DataFrame(
        [_ints("i", [1, 2]), _ints("x", [1, 3]), _ints("y", [2, 4])]
    )
    assert_frame(narrow.pivot("on", index=["i"]), expected)
    # Leaving out both does not compile: no overload takes neither.
    with assert_raises():
        _ = frame.pivot("on", index=["i"], values="zz")


def _mixed() raises -> DataFrame:
    return DataFrame(
        [
            _ints("i", [1, 1, 2, 2, 1, 3]),
            Series(
                "on",
                Column[String](
                    ["x", "y", "x", "", "x", "y"],
                    [True, True, True, False, True, True],
                ),
            ),
            _nullable_ints(
                "v", [1, 2, 3, 4, 5, 0], [True, True, True, True, True, False]
            ),
            Series("f", Column[Float64]([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])),
            _strings("s", ["a", "b", "c", "d", "e", "f"]),
        ]
    )


def _floats(
    name: String, values: List[Float64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Float64](values.copy(), valid.copy()))


def _texts(
    name: String, values: List[String], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[String](values.copy(), valid.copy()))


def test_pivot_several_values_of_several_types_in_one_pass() raises:
    var frame = _mixed()
    # Polars: pivot("on", index="i", values=["v", "f", "s"],
    # aggregate_function="max").
    var t = True
    var n = False
    var expected = DataFrame(
        [
            _ints("i", [1, 2, 3]),
            _nullable_ints("v_x", [5, 3, 0], [t, t, n]),
            _nullable_ints("v_y", [2, 0, 0], [t, n, n]),
            _nullable_ints("v_null", [0, 4, 0], [n, t, n]),
            _floats("f_x", [4.5, 2.5, 0], [t, t, n]),
            _floats("f_y", [1.5, 0, 5.5], [t, n, t]),
            _floats("f_null", [0, 3.5, 0], [n, t, n]),
            _texts("s_x", ["e", "c", ""], [t, t, n]),
            _texts("s_y", ["b", "", "f"], [t, n, t]),
            _texts("s_null", ["", "d", ""], [n, t, n]),
        ]
    )
    var wide = frame.pivot(
        "on", index=["i"], values=["v", "f", "s"], aggregate_function="max"
    )
    assert_frame(wide, expected)
    # One plan node groups the cells and reduces every values column.
    var plan = (
        frame.lazy()
        .pivot(
            ["on"],
            ["x", "y", "null"],
            index=["i"],
            values=["v", "f", "s"],
            aggregate_function="max",
        )
    )
    assert_frame(plan.collect(), expected)
    var text = plan.explain()
    assert_equal(text.count("PIVOT"), 1, text)
    assert_true("values v, f, s" in text, text)
    # Without an aggregate function every values column is the cell's one
    # row; a cell of two rows raises once.
    with assert_raises(contains="several rows"):
        _ = frame.pivot("on", index=["i"], values=["v", "f"])
    with assert_raises(contains="several rows"):
        _ = (
            frame.lazy()
            .pivot(["on"], ["x", "y"], index=["i"], values=["v", "f"])
            .collect()
        )
    with assert_raises(contains="listed twice"):
        _ = frame.pivot(
            "on", index=["i"], values=["v", "v"], aggregate_function="max"
        )


def test_pivot_several_values_named_up_front() raises:
    var frame = _mixed()
    # Polars: lazy().pivot("on", on_columns=["x", "z"], index="i",
    # values=["v", "f"], aggregate_function="sum"). A label no row has is
    # a block of nulls of each values column's type here (Polars fills a
    # sum's missing cells with 0).
    var t = True
    var n = False
    var expected = DataFrame(
        [
            _ints("i", [1, 2, 3]),
            _nullable_ints("v_x", [6, 3, 0], [t, t, n]),
            _nullable_ints("v_z", [0, 0, 0], [n, n, n]),
            _floats("f_x", [5.0, 2.5, 0], [t, t, n]),
            _floats("f_z", [0, 0, 0], [n, n, n]),
        ]
    )
    var plan = frame.lazy().pivot(
        ["on"],
        ["x", "z"],
        index=["i"],
        values=["v", "f"],
        aggregate_function="sum",
    )
    assert_frame(plan.collect(), expected)
    assert_equal(plan.collect_schema().names(), expected.columns())
    # A prefixed name may not collide with an index column.
    var named = frame.rename({"i": "v_x"})
    with assert_raises(contains="collides"):
        _ = named.lazy().pivot(
            ["on"], ["x"], index=["v_x"], values=["v", "f"]
        )


def test_pivot_sort_columns_puts_null_first() raises:
    # Polars: pivot("p", index="i", values="v", aggregate_function="sum",
    # sort_columns=True) -> i, null, -1, 2 (#1786).
    var frame = DataFrame(
        [
            _ints("i", [1, 1, 2]),
            _nullable_ints("p", [2, 0, -1], [True, False, True]),
            _ints("v", [1, 2, 3]),
        ]
    )
    var wide = frame.pivot(
        "p", index=["i"], values="v", aggregate_function="sum", sort_columns=True
    )
    assert_equal(wide.columns(), ["i", "null", "-1", "2"])
