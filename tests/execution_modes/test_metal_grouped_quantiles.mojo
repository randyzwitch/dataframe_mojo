"""Grouped Int32 median and quantile from Metal sort tickets."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.grouped_quantiles import (
    execute_grouped_quantile,
    plan_grouped_quantile,
)


def _grouped_quantile_frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "g",
                Column[Int32](
                    [2, 1, 2, 0, 1, 2, 0],
                    [True, True, True, False, True, True, False],
                ),
            ),
            Series(
                "v",
                Column[Int32](
                    [5, 0, 4, 8, 0, 7, 0],
                    [True, True, True, False, False, True, False],
                ),
            ),
        ]
    )


# requires: metal
def test_metal_grouped_median_and_quantile_keep_null_key_and_empty_value_groups() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = _grouped_quantile_frame()
    var median = frame.lazy().group_by("g", maintain_order=True).median()
    var median_plan = plan_grouped_quantile(median)
    assert_true(Bool(median_plan))
    var actual_median = execute_grouped_quantile(
        median, median_plan.value(), False
    )[0].copy()
    assert_true(actual_median.equals(median.collect(engine="cpu")))
    assert_true(actual_median.item(0, "v").float64() == 5)
    assert_true(actual_median.item(1, "v").float64() == 0)
    assert_true(actual_median.item(2, "g").is_null())
    assert_true(actual_median.item(2, "v").is_null())

    for method in ["linear", "midpoint", "nearest", "lower", "higher"]:
        var query = (
            frame.lazy()
            .group_by("g", maintain_order=True)
            .agg(col("v").quantile(0.25, method).alias("p"))
        )
        var plan = plan_grouped_quantile(query)
        assert_true(Bool(plan))
        var actual = execute_grouped_quantile(query, plan.value())[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.columns()[1] == "p")
        var expected = Float64(4.5)
        if method == "lower":
            expected = 4
        elif method == "higher" or method == "nearest":
            expected = 5
        assert_true(actual.item(0, "p").float64() == expected)


# requires: metal
def test_metal_grouped_quantile_default_order_is_first_group_occurrence() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = _grouped_quantile_frame()
    var query = frame.lazy().group_by("g").quantile(0.5)
    var plan = plan_grouped_quantile(query)
    assert_true(Bool(plan))
    var actual = execute_grouped_quantile(query, plan.value())[0].copy()
    assert_true(actual.item(0, "g").int32() == 2)
    assert_true(actual.item(1, "g").int32() == 1)
    assert_true(actual.item(2, "g").is_null())


# requires: metal
def test_metal_grouped_quantile_declines_unverified_shapes() raises:
    var frame = _grouped_quantile_frame()
    var named = (
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg(col("v").median().alias("m"))
    )
    var alias_plan = plan_grouped_quantile(named)
    assert_true(Bool(alias_plan))
    assert_true(
        execute_grouped_quantile(named, alias_plan.value())[0].equals(
            named.collect(engine="cpu")
        )
    )
    assert_false(
        Bool(
            plan_grouped_quantile(
                frame.lazy().group_by([(col("g") + 1).alias("key")]).median()
            )
        )
    )
    assert_false(
        Bool(
            plan_grouped_quantile(
                frame.lazy().group_by("g", drop_null_keys=True).median()
            )
        )
    )
    assert_false(
        Bool(
            plan_grouped_quantile(
                frame.lazy().group_by("g").agg(col("v").median().alias("g"))
            )
        )
    )
    var wide = frame.with_column(
        Series("extra", Column[Int32]([1, 2, 3, 4, 5, 6, 7]))
    )
    assert_false(
        Bool(plan_grouped_quantile(wide.lazy().group_by("g").median()))
    )
