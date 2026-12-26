"""Ungrouped numeric shifts preserve CPU row and null semantics."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, StringColumn, col, lit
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


# requires: metal
def test_metal_reverse_native_payloads_and_sliced_chunk_validity() raises:
    _ = require_metal()
    var first = Series(
        "x",
        Column[Int16](
            [100, -7, 0, 15, 44],
            [True, True, False, True, True],
        ),
    ).slice(1, 3)
    var second = Series(
        "x",
        Column[Int16](
            [20, 30, 40, 50, 60, 70, 80],
            [True, False, True, True, True, False, True],
        ),
    ).slice(2, 5)
    var frame = DataFrame(
        [
            Series._from_chunks([first^, second^]),
            Series("f", Column[Float32]([99, 1, 2, 3, 4, 5, 6, 7, 8])).slice(
                1, 8
            ),
            Series("u", Column[UInt64]([UInt64.max, 0, 1, 2, 3, 4, 5, 6])),
        ]
    )
    var query = frame.lazy().reverse()
    var plan = plan_row_shift(query)
    assert_true(Bool(plan))
    assert_true(plan.value().reverse)
    var expected = frame.take([7, 6, 5, 4, 3, 2, 1, 0])
    for mapped in [True, False]:
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        var actual = execute_row_shift(query, mapped)
        assert_true(actual[0].equals(expected))
        assert_equal(observed[].completed_launches.load(), Int64(3))
        # The device returns values and a validity byte for every column.
        assert_equal(observed[].download_bytes.load(), Int64(8 * (3 + 5 + 9)))
    var constrained = frame.lazy().reverse()
    constrained._plan._device_memory_limit = 85
    var bounded = ArcPointer(DeviceObservation())
    constrained._plan._device_observation = bounded
    assert_true(execute_row_shift(constrained, True)[0].equals(expected))
    assert_true(bounded[].peak_reserved_bytes.load() <= 85)
    assert_true(bounded[].completed_launches.load() > 3)
    var profiled = query.profile(accelerator=require_metal())
    ref report = profiled[1]
    var last = report.height() - 1
    assert_true(profiled[0].equals(expected))
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "gpu_completed_launches").int64() >= 3)
    var selected = frame.lazy().select(col("x").reverse().alias("backwards"))
    var projected = execute_row_shift(selected)
    assert_true(projected[0].equals(selected.collect(engine="cpu")))
    var both = frame.lazy().select_exprs(
        [
            col("u").reverse().alias("u_back"),
            col("x").reverse().alias("x_back"),
        ]
    )
    var actual = execute_row_shift(both)
    assert_true(actual[0].equals(both.collect(engine="cpu")))
    var empty = frame.clear().lazy().reverse()
    assert_true(execute_row_shift(empty)[0].equals(frame.clear()))
    assert_false(
        Bool(
            plan_row_shift(
                frame.lazy().select_exprs([col("x").reverse(), col("u")])
            )
        )
    )
    var text = DataFrame([Series("s", StringColumn(["one", "two"]))])
    assert_false(Bool(plan_row_shift(text.lazy().reverse())))
