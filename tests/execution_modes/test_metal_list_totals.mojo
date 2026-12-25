# contract-group: execution.backends
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)


# requires: metal
def test_metal_int32_list_totals_types_empty_null_and_known_answers() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([2, 3, 5])),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([7])),
        Series("item", Column[Int32]([0, 0], [False, False])),
        Series("item", Column[Int32]([Int32.max, Int32.max, Int32.min])),
    ]
    var source = Series(
        "x",
        ListColumn.from_lists(
            rows,
            DataType.INT32,
            [True, True, False, True, True],
        ),
    )
    var frame = DataFrame([source^])
    var sum_query = frame.lazy().select(col("x").list().sum().alias("sum"))
    var mean_query = frame.lazy().select(col("x").list().mean().alias("mean"))
    assert_true(Bool(plan_list_position(sum_query)))
    assert_true(Bool(plan_list_position(mean_query)))
    var sums = execute_list_position(sum_query)[0].copy()
    var means = execute_list_position(mean_query)[0].copy()
    assert_true(sums.equals(sum_query.collect(engine="cpu")))
    assert_true(means.equals(mean_query.collect(engine="cpu")))
    assert_true(sums.column("sum").dtype() == DataType.INT64)
    assert_true(means.column("mean").dtype() == DataType.FLOAT64)
    assert_equal(sums.item(0, "sum").int64(), Int64(10))
    assert_equal(sums.item(1, "sum").int64(), Int64(0))
    assert_true(sums.item(2, "sum").is_null())
    assert_equal(sums.item(3, "sum").int64(), Int64(0))
    assert_equal(sums.item(4, "sum").int64(), Int64(2147483646))
    assert_equal(means.item(0, "mean").float64(), Float64(10) / Float64(3))
    assert_true(means.item(1, "mean").is_null())
    assert_true(means.item(2, "mean").is_null())
    assert_true(means.item(3, "mean").is_null())
    assert_equal(
        means.item(4, "mean").float64(),
        Float64(2147483646) / Float64(3),
    )
    var empty_frame = frame.slice(0, 0)
    var empty_sum = execute_list_position(
        empty_frame.lazy().select(col("x").list().sum().alias("sum"))
    )[0].copy()
    var empty_mean = execute_list_position(
        empty_frame.lazy().select(col("x").list().mean().alias("mean"))
    )[0].copy()
    assert_equal(empty_sum.height(), 0)
    assert_equal(empty_mean.height(), 0)
    assert_true(empty_sum.column("sum").dtype() == DataType.INT64)
    assert_true(empty_mean.column("mean").dtype() == DataType.FLOAT64)


# requires: metal
def test_metal_int32_array_totals_match_cpu() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([1, 2, 3])),
        Series("item", Column[Int32]([Int32.max, 2, Int32.min])),
        Series("item", Column[Int32]([7, 8, 9])),
    ]
    var arrays = Series(
        "a",
        ListColumn.from_lists(rows, DataType.INT32, [True, True, False]),
    ).cast(DataType.array(DataType.INT32, 3))
    var frame = DataFrame([arrays^])
    for expr in [
        col("a").arr().sum().alias("sum"),
        col("a").arr().mean().alias("mean"),
    ]:
        var query = frame.lazy().select(expr)
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_int32_list_totals_split_large_child_scan() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows = List[Series]()
    for _ in range(3300):
        var values = List[Int32]()
        for item in range(20):
            values.append(Int32(item))
        rows.append(Series("item", Column[Int32](values^)))
    var frame = DataFrame(
        [Series("x", ListColumn.from_lists(rows, DataType.INT32))]
    )
    var query = frame.lazy().select(col("x").list().sum().alias("sum"))
    var actual = execute_list_position(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(actual.item(0, "sum").int64(), Int64(190))
    assert_equal(actual.item(3299, "sum").int64(), Int64(190))


# requires: metal
def test_metal_int32_list_totals_maximum_bounded_child_count() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var child_values = List[Int32](length=65536, fill=Int32.max)
    var source = Series(
        "x",
        ListColumn.from_lists(
            [Series("item", Column[Int32](child_values^))],
            DataType.INT32,
        ),
    )
    var frame = DataFrame([source^])
    var sum_query = frame.lazy().select(col("x").list().sum().alias("sum"))
    var mean_query = frame.lazy().select(col("x").list().mean().alias("mean"))
    var sums = execute_list_position(sum_query)[0].copy()
    var means = execute_list_position(mean_query)[0].copy()
    assert_equal(
        sums.item(0, "sum").int64(),
        Int64(Int32.max) * Int64(65536),
    )
    assert_equal(means.item(0, "mean").float64(), Float64(Int32.max))
    assert_true(sums.equals(sum_query.collect(engine="cpu")))
    assert_true(means.equals(mean_query.collect(engine="cpu")))
