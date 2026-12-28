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


# requires: metal
def test_metal_int32_list_and_array_variance_std_exact_cancellation() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows: List[Series] = [
        Series(
            "item", Column[Int32]([Int32.max, Int32.max - 1, Int32.max - 2])
        ),
        Series("item", Column[Int32]([Int32.min, Int32.max])),
        Series("item", Column[Int32]([4, 100, 7], [True, False, True])),
        Series("item", Column[Int32]([])),
    ]
    var source = Series(
        "x",
        ListColumn.from_lists(
            rows,
            DataType.INT32,
            [True, True, True, False],
        ),
    )
    var frame = DataFrame([source^])
    for ddof in [0, 1, 2, 3]:
        for expr in [
            col("x").list().var(ddof).alias("variance"),
            col("x").list().std(ddof).alias("stddev"),
        ]:
            var query = frame.lazy().select(expr)
            assert_true(Bool(plan_list_position(query)))
            var actual = execute_list_position(query)[0].copy()
            assert_true(actual.equals(query.collect(engine="cpu")))
    var array_rows: List[Series] = [
        Series(
            "item", Column[Int32]([Int32.max, Int32.max - 1, Int32.max - 2])
        ),
        Series("item", Column[Int32]([Int32.min, Int32.max, 1])),
        Series("item", Column[Int32]([4, 100, 7], [True, False, True])),
    ]
    var arrays = Series(
        "a",
        ListColumn.from_lists(array_rows, DataType.INT32, [True, True, True]),
    ).cast(DataType.array(DataType.INT32, 3))
    var array_frame = DataFrame([arrays^])
    for expr in [
        col("a").arr().var(1).alias("variance"),
        col("a").arr().std(1).alias("stddev"),
    ]:
        var query = array_frame.lazy().select(expr)
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
    var empty = frame.clear()
    var empty_query = empty.lazy().select(col("x").list().std(1))
    assert_true(
        execute_list_position(empty_query)[0].column("x").dtype()
        == DataType.FLOAT64
    )
    assert_true(
        not plan_list_position(frame.lazy().select(col("x").list().var(-1)))
    )
    var variance_query = frame.lazy().select(
        col("x").list().var(1).alias("variance")
    )
    var variance = execute_list_position(variance_query)[0].copy()
    assert_equal(variance.item(0, "variance").float64(), 1.0)
    var std_query = frame.lazy().select(col("x").list().std(1).alias("stddev"))
    var stddev = execute_list_position(std_query)[0].copy()
    assert_equal(stddev.item(0, "stddev").float64(), 1.0)
    # Sixteen near-maximum squares overflow a single UInt64 several times.
    var values = List[Int32](length=16, fill=Int32.max)
    values[0] -= 4
    var child = Series("item", Column[Int32](values^))
    var wide = DataFrame([Series("x", ListColumn([0, 16], child^))])
    var carried = wide.lazy().select(col("x").list().var(1))
    carried._plan._device_memory_limit = 160
    assert_equal(execute_list_position(carried)[0].item(0, "x").float64(), 1.0)
