"""Direct Int32 histogram projections match CPU semantics and use Metal."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true, assert_raises
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.histogram import plan_histogram, execute_histogram
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_histogram_explicit_edges_nulls_empty_bins_and_breakpoints() raises:
    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [-3, -1, 0, 1, 2, 4, 0],
                    [True, True, True, True, True, True, False],
                ),
            )
        ]
    )
    var query = frame.lazy().select(
        col("x").hist([-1.0, 0.0, 1.0, 3.0, 5.0, 7.0], include_breakpoint=True)
    )
    assert_true(Bool(plan_histogram(query)))
    var result = execute_histogram(query)[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(result.equals(expected))
    assert_true(result.height() == 5)


# requires: metal
def test_metal_histogram_uniform_edges_match_cpu_and_alias() raises:
    _ = require_metal()
    var frame = DataFrame([Series("x", Column[Int32]([-2, -1, 0, 1, 2]))])
    var query = frame.lazy().select(
        col("x").hist(bin_count=4).alias("frequency")
    )
    assert_true(Bool(plan_histogram(query)))
    var result = execute_histogram(query)[0].copy()
    assert_true(result.equals(query.collect(engine="cpu")))
    assert_true(len(result.column("frequency")) == 4)


# requires: metal
def test_metal_histogram_plan_declines_unsupported_bin_counts() raises:
    var frame = DataFrame([Series("x", Column[Int64]([1, 2, 3]))])
    var native = DataFrame([Series("x", Column[Int32]([1, 2, 3]))])
    assert_false(
        Bool(plan_histogram(native.lazy().select(col("x").hist(bin_count=257))))
    )
    assert_false(
        Bool(plan_histogram(frame.lazy().select(col("x").hist(bin_count=2))))
    )


# requires: metal
def test_metal_histogram_checks_device_budget_before_launch() raises:
    _ = require_metal()
    var frame = DataFrame([Series("x", Column[Int32]([0, 1, 2, 3]))])
    var query = frame.lazy().select(col("x").hist(bin_count=2))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_histogram(query)


# requires: metal
def test_metal_histogram_accumulates_sliced_chunks_across_small_windows() raises:
    _ = require_metal()
    var raw = Series(
        "x",
        Column[Int32](
            [99, -2, -1, 0, 1, 2, 3, 16777216, 16777217, 99],
            [True, True, True, False, True, True, True, True, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([raw.slice(1, 4), raw.slice(5, 4)])]
    )
    var query = frame.lazy().select(
        col("x").hist([-1.75, -1.25, 0.0, 2.25, 16777216.5, 16777217.0])
    )
    query._plan._device_memory_limit = 152
    var expected = DataFrame([Series("x", Column[UInt32]([0, 1, 2, 2, 1]))])
    assert_true(execute_histogram(query, False)[0].equals(expected))
