"""One-hot encoding: indicator column names, order, values and options."""
# contract-group: table.sets_reshape
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series
from dataframe.storage.string import StringColumn
from tests.support.coverage_generators import chunk_layout


def mixed_frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "a",
                Column[Int64](
                    [10, 2, 0, 1, 2], [True, True, False, True, True]
                ),
            ),
            Series(
                "s",
                StringColumn(
                    ["b", "", "a", "b", "c"], [True, False, True, True, True]
                ),
            ),
            Series(
                "b",
                Column[Bool](
                    [True, False, True, True, True],
                    [True, True, False, True, True],
                ),
            ),
        ]
    )


def assert_indicator(frame: DataFrame, name: String, ones: List[Int]) raises:
    var column = frame.column(name)
    assert_equal(column.dtype(), DataType.UINT8)
    assert_equal(column.null_count(), 0)
    for row in range(frame.height()):
        var expected = UInt8(1) if row in ones else UInt8(0)
        assert_equal(column.get(row).uint8(), expected, name)


def test_to_dummies_names_values_and_order() raises:
    var frame = mixed_frame()
    for layout in range(2):
        var input = chunk_layout(frame) if layout == 1 else frame.copy()
        var actual = input.to_dummies()
        # Names in byte order within each encoded column (10 before 2),
        # columns in input order, a null value under "null".
        assert_equal(
            actual.columns(),
            [
                "a_1",
                "a_10",
                "a_2",
                "a_null",
                "s_a",
                "s_b",
                "s_c",
                "s_null",
                "b_false",
                "b_null",
                "b_true",
            ],
        )
        assert_equal(actual.height(), 5)
        assert_indicator(actual, "a_1", [3])
        assert_indicator(actual, "a_10", [0])
        assert_indicator(actual, "a_2", [1, 4])
        assert_indicator(actual, "a_null", [2])
        assert_indicator(actual, "s_a", [2])
        assert_indicator(actual, "s_b", [0, 3])
        assert_indicator(actual, "s_c", [4])
        assert_indicator(actual, "s_null", [1])
        assert_indicator(actual, "b_false", [1])
        assert_indicator(actual, "b_null", [2])
        assert_indicator(actual, "b_true", [0, 3, 4])


def test_to_dummies_options() raises:
    var frame = mixed_frame()
    # drop_first drops the first non-null value in row order (10), which
    # is not the first name.
    var first = frame.to_dummies(["a"], drop_first=True)
    assert_equal(first.columns(), ["a_1", "a_2", "a_null", "s", "b"])
    assert_indicator(first, "a_2", [1, 4])
    assert_equal(first.column("s").dtype(), DataType.STRING)
    var both = frame.to_dummies(
        "s", separator=":", drop_first=True, drop_nulls=True
    )
    assert_equal(both.columns(), ["a", "s:a", "s:c", "b"])
    assert_indicator(both, "s:c", [4])
    assert_equal(frame.to_dummies(List[String]()).columns(), frame.columns())
    var listed_twice = frame.to_dummies(["b", "b"])
    assert_equal(
        listed_twice.columns(), ["a", "s", "b_false", "b_null", "b_true"]
    )
    # A column of nulls alone keeps its null column under drop_first.
    var nulls = DataFrame(
        [Series("n", Column[Int64]([0, 0], [False, False]))]
    ).to_dummies(drop_first=True)
    assert_equal(nulls.columns(), ["n_null"])
    assert_indicator(nulls, "n_null", [0, 1])
    var series = frame.column("s").to_dummies(drop_nulls=True)
    assert_equal(series.columns(), ["s_a", "s_b", "s_c"])
    assert_indicator(series, "s_b", [0, 3])


def test_to_dummies_float_equality_and_errors() raises:
    var nan = Float64(0) / Float64(0)
    var floats = DataFrame(
        [Series("f", Column[Float64]([1.0, nan, -0.0, 0.0, nan]))]
    ).to_dummies()
    # Every NaN is one value; -0.0 equals 0.0, named as it first occurs.
    assert_equal(floats.columns(), ["f_-0.0", "f_1.0", "f_nan"])
    assert_indicator(floats, "f_-0.0", [2, 3])
    assert_indicator(floats, "f_nan", [1, 4])
    var empty = DataFrame(
        [
            Series("a", Column[Int64](List[Int64]())),
            Series("x", Column[Int64](List[Int64]())),
        ]
    ).to_dummies(["a"])
    assert_equal(empty.columns(), ["x"])
    assert_equal(empty.height(), 0)
    with assert_raises(contains="Unknown column"):
        _ = mixed_frame().to_dummies(["missing"])
    var clash = DataFrame(
        [
            Series("a", StringColumn(["x"])),
            Series("a_x", Column[Int64]([1])),
        ]
    )
    with assert_raises():
        _ = clash.to_dummies(["a"])


def test_to_dummies_matches_value_tests_on_many_rows() raises:
    # Enough rows for several workers, with chunked input: each indicator
    # equals the row's value test.
    for n in [0, 1, 9, 70000]:
        var values = List[Int64](capacity=n)
        var valid = List[Bool](capacity=n)
        for i in range(n):
            values.append(Int64((i * 7919) % 13))
            valid.append(i % 11 != 3)
        var frame = DataFrame(
            [
                Series("k", Column[Int64](values.copy(), valid.copy())),
                Series("i", Column[Int64](values.copy())),
            ]
        )
        for layout in range(2):
            var input = chunk_layout(frame) if layout == 1 else frame.copy()
            var actual = input.to_dummies(["k"], drop_first=True)
            var expected = List[String]()
            var present = List[Bool](length=13, fill=False)
            var null_seen = False
            var first = -1
            for i in range(n):
                if not valid[i]:
                    null_seen = True
                    continue
                if first < 0:
                    first = Int(values[i])
                present[Int(values[i])] = True
            for v in range(13):
                if present[v] and v != first:
                    expected.append("k_" + String(v))
            if null_seen:
                expected.append("k_null")
            var names = expected.copy()
            # Byte order of the names.
            for x in range(len(names)):
                for y in range(x + 1, len(names)):
                    if names[y] < names[x]:
                        var t = names[x]
                        names[x] = names[y]
                        names[y] = t
            names.append("i")
            assert_equal(actual.columns(), names)
            for v in range(14):
                var name = "k_null" if v == 13 else "k_" + String(v)
                if name not in expected:
                    continue
                var bits = List[UInt8](capacity=n)
                for i in range(n):
                    var hit = (not valid[i]) if v == 13 else (
                        valid[i] and Int(values[i]) == v
                    )
                    bits.append(UInt8(1) if hit else UInt8(0))
                assert_true(
                    actual.column(name).equals(
                        Series(name, Column[UInt8](bits^))
                    ),
                    name,
                )
