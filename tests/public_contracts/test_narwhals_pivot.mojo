"""Narwhals pivot arguments (#1700): several `on` and `values` columns,
`separator`, and `index` or `values` left out, eager and lazy, with
Polars' answers."""
# contract-group: api.narwhals
# contract-group: table.sets_reshape
from std.testing import assert_equal, assert_raises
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
