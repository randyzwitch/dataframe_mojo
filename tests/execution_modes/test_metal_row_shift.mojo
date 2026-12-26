"""Ungrouped numeric shifts preserve CPU row and null semantics."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, col, lit
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.row_shift_plan import plan_row_shift
from dataframe_metal.row_shift_reduce import execute_row_shift


from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_row_shift_matches_slices_and_nulls() raises:
    var values = Series(
        "x",
        Column[Int32](
            [90, 10, 20, 30, 40, 99], [True, True, False, True, True, True]
        ),
    ).slice(1, 4)
    var scores = Series("score", Column[Float32]([8, 1, 2, 3, 7])).slice(1, 4)
    var frame = DataFrame(
        [values^, scores^, Series("i", Column[Int64]([1, 2, 3, 4]))]
    )
    for n in [1, 2, -1, -2, 7, -7]:
        var query = frame.lazy().shift(n)
        assert_true(Bool(plan_row_shift(query)))
        if n == 1:
            var routed = query.profile(accelerator=require_metal())
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        var observation = ArcPointer(DeviceObservation())
        query._plan._device_observation = observation
        for mapped in [True, False]:
            var actual = execute_row_shift(query, mapped)
            for row in range(4):
                var src = row - n
                for name in frame.columns():
                    var expected_null = (
                        src < 0 or src >= 4 or (name == "x" and src == 1)
                    )
                    assert_equal(
                        actual[0].column(name).slice(row, 1).null_count() == 1,
                        expected_null,
                    )
                    if not expected_null:
                        assert_true(
                            actual[0]
                            .column(name)
                            .slice(row, 1)
                            .equals(frame.column(name).slice(src, 1))
                        )
            assert_true(observation[].completed_launches.load() > 0)
        var lag = frame.lazy().select(col("x").shift(n).alias("lag"))
        if n == 1:
            var routed = lag.profile(accelerator=require_metal())
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        var shifted = execute_row_shift(lag)
        var all_columns = execute_row_shift(query)
        assert_true(
            shifted[0]
            .column("lag")
            .equals(all_columns[0].column("x").rename("lag"))
        )


# requires: metal
def test_metal_row_shift_rejects_fill_and_non_numeric_columns() raises:
    var numeric = DataFrame([Series("x", Column[Int32]([1, 2, 3]))])
    assert_false(
        Bool(plan_row_shift(numeric.lazy().shift(1, fill_value=lit(0))))
    )
    var mixed = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3])),
            Series("label", Column[String](["a", "b", "c"])),
        ]
    )
    assert_false(Bool(plan_row_shift(mixed.lazy().shift(-1))))
    assert_false(
        Bool(
            plan_row_shift(
                numeric.lazy().select(col("x").shift(1, ignore_nulls=True))
            )
        )
    )


# requires: metal
def test_metal_integer_diff_matches_cpu_for_offsets_nulls_and_zero_period() raises:
    from dataframe import DataType

    _ = require_metal()

    var source = DataFrame(
        [
            Series(
                "i",
                Column[Int32](
                    [99, 7, 10, 0, -4, 9], [True, True, True, False, True, True]
                ),
            ).slice(1, 5),
            Series("wide", Column[Int64]([8, 1, 5, -2, 11])),
        ]
    )
    for n in [1, 2, -1, -2, 0]:
        for name in ["i", "wide"]:
            var query = source.lazy().select(col(name).diff(n).alias("d"))
            var plan = plan_row_shift(query)
            assert_true(Bool(plan))
            var actual = execute_row_shift(query, True)[0].copy()
            var expected = query.collect(engine="cpu")
            assert_true(actual.equals(expected))
            if name == "i":
                assert_true(actual.column("d").dtype() == DataType.INT32)
            else:
                assert_true(actual.column("d").dtype() == DataType.INT64)


# requires: metal
def test_metal_integer_diff_overflow_matches_cpu_error() raises:
    var source = DataFrame(
        [
            Series("i", Column[Int32]([Int32.max, -2])),
            Series("wide", Column[Int64]([Int64.min, 1])),
        ]
    )
    var runtime = require_metal()
    for name in ["i", "wide"]:
        var q = source.lazy().select(col(name).diff(1))
        assert_true(Bool(plan_row_shift(q)))
        with assert_raises(contains="overflow"):
            _ = execute_row_shift(q, True)
        with assert_raises(contains="overflow"):
            _ = q.collect(engine="cpu")
        with assert_raises(contains="overflow"):
            _ = q.collect(accelerator=runtime)
    assert_false(
        Bool(
            plan_row_shift(
                DataFrame([Series("f", Column[Float32]([1, 2]))])
                .lazy()
                .select(col("f").diff(1))
            )
        )
    )
