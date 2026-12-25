"""Direct Int32 peak projections match CPU null and boundary semantics."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.peak_plan import plan_peak
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_direct_peak_masks_preserve_sliced_null_semantics() raises:
    var source = Series(
        "x",
        Column[Int32](
            [0, 2, 2, 7, 0, -2, -3, 0],
            [True, True, True, False, True, True, True, True],
        ),
    ).slice(1, 6)
    var frame = DataFrame([source^])
    var runtime = require_metal()

    var maximum = frame.lazy().select(col("x").peak_max().alias("peak"))
    assert_true(Bool(plan_peak(maximum)))
    var max_expected = frame.select_exprs([col("x").peak_max().alias("peak")])
    var max_profile = maximum.profile(accelerator=runtime)
    assert_true(max_profile[0].equals(max_expected))
    ref max_report = max_profile[1]
    var max_last = max_report.height() - 1
    assert_true(max_report.item(max_last, "result_used").bool())
    assert_true(max_report.item(max_last, "result_device").string() == "metal")
    assert_true(max_report.item(max_last, "gpu_completed_launches").int64() > 0)

    var minimum = frame.lazy().select(col("x").peak_min().alias("valley"))
    assert_true(Bool(plan_peak(minimum)))
    var min_expected = frame.select_exprs([col("x").peak_min().alias("valley")])
    var min_profile = minimum.profile(accelerator=runtime)
    assert_true(min_profile[0].equals(min_expected))
    ref min_report = min_profile[1]
    var min_last = min_report.height() - 1
    assert_true(min_report.item(min_last, "result_used").bool())
    assert_true(min_report.item(min_last, "result_device").string() == "metal")
    assert_true(min_report.item(min_last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_peak_plan_rejects_non_int32_and_partitioned_expressions() raises:
    var wide = DataFrame([Series("x", Column[Int64]([1, 3, 2]))])
    assert_false(Bool(plan_peak(wide.lazy().select(col("x").peak_max()))))
    var grouped = DataFrame(
        [
            Series("x", Column[Int32]([1, 3, 2])),
            Series("g", Column[Int32]([0, 0, 0])),
        ]
    )
    assert_false(
        Bool(plan_peak(grouped.lazy().select(col("x").peak_max().over("g"))))
    )


# requires: metal
def test_metal_peak_masks_strict_ties_nulls_and_boundaries() raises:
    from dataframe_metal.peak_reduce import execute_peak

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [9, 2, 2, 0, 0, -2, -3, 7],
                    [True, True, True, False, True, True, True, True],
                ),
            )
        ]
    ).slice(1, 6)
    var hi = frame.lazy().select(col("x").peak_max().alias("p"))
    var low = frame.lazy().select(col("x").peak_min().alias("p"))
    var maximum = DataFrame(
        [
            Series(
                "p",
                Column[Bool](
                    [False, False, False, False, False, False],
                    [True, True, False, False, True, True],
                ),
            )
        ]
    )
    var minimum = DataFrame(
        [
            Series(
                "p",
                Column[Bool](
                    [False, False, False, False, False, True],
                    [True, True, False, True, True, True],
                ),
            )
        ]
    )
    assert_true(execute_peak(hi)[0].equals(maximum))
    assert_true(execute_peak(low, False)[0].equals(minimum))
    var one = DataFrame([Series("x", Column[Int32]([5]))])
    var only = one.lazy().select(col("x").peak_max())
    assert_true(execute_peak(only)[0].item(0, "x").bool())
