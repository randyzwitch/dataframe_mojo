"""Combine calendar days and clock times."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_equal, assert_raises
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.date_combine import execute_date_combine, plan_date_combine

# requires: metal
def test_metal_date_combine_units_defaults_nulls_and_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "d", Column[Int64]([-1, 0, 1, 2], [True, True, False, True])
            ).with_dtype(DataType.DATE),
            Series(
                "t",
                Column[Int64](
                    [86399999999999, 123456789, 0, 0], [True, True, True, False]
                ),
            ).with_dtype(DataType.TIME),
        ]
    )
    var units: List[String] = ["ms", "us", "ns"]
    for unit in units:
        var query = frame.lazy().select(
            col("d").dt().combine(col("t"), unit).alias("stamp")
        )
        assert_true(Bool(plan_date_combine(query)))
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var actual = execute_date_combine(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("stamp").dtype() == DataType.datetime(unit))
        assert_true(obs[].completed_launches.load() > 0)
        var stamp = actual.column("stamp")
        ref ticks = stamp._data[Column[Int64]]
        assert_equal(ticks._get(0), Int64(-1))
        assert_equal(
            ticks._get(1),
            Int64(
                123 if unit == "ms" else (123456 if unit == "us" else 123456789)
            ),
        )
        assert_true(not ticks._valid(2) and not ticks._valid(3))
        var blank = frame.slice(0, 0)
        var empty = blank.lazy().select(
            col("d").dt().combine(col("t"), unit).alias("stamp")
        )
        assert_true(execute_date_combine(empty)[0].height() == 0)
        var report_run = query.profile(accelerator=runtime)
        assert_true(report_run[0].equals(actual))
        ref report = report_run[1]
        var last = report.height() - 1
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
    assert_false(
        Bool(
            plan_date_combine(
                frame.lazy().select(col("d").dt().combine(col("d")))
            )
        )
    )
    assert_false(
        Bool(
            plan_date_combine(
                frame.lazy().select(col("d").dt().combine(col("t"), "s"))
            )
        )
    )
