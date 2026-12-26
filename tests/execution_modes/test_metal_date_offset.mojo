"""Fixed date and naive timestamp offsets on Apple silicon."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.date_offset import execute_date_offset, plan_date_offset


def test_metal_date_offset_rejections() raises:
    var frame = DataFrame(
        [Series("d", Column[Int64]([0])).with_dtype(DataType.DATE)]
    )
    for interval in ["1mo", "1h", "bad"]:
        assert_true(
            not plan_date_offset(
                frame.lazy().select(col("d").dt().offset_by(interval))
            )
        )


# requires: metal
def test_metal_date_offset() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    for dtype in [
        DataType.DATE,
        DataType.datetime("ms"),
        DataType.datetime("us"),
        DataType.datetime("ns"),
    ]:
        var values = (
            Series(
                "d",
                Column[Int64]([5, -1, 0, Int64.min], [True, True, True, False]),
            )
            .with_dtype(dtype)
            .slice(1, 3)
        )
        var frame = DataFrame([values^])
        var interval = String("-2d") if dtype.is_date() else String("-3h")
        var query = frame.lazy().select(
            col("d").dt().offset_by(interval).alias("shift")
        )
        var expected = query.collect(engine="cpu")
        assert_true(execute_date_offset(query)[0].equals(expected))
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        assert_true(report.item(report.height() - 1, "result_used").bool())
        assert_true(
            report.item(report.height() - 1, "result_device").string()
            == "metal"
        )
        assert_true(
            report.item(report.height() - 1, "gpu_completed_launches").int64()
            > 0
        )
        var tiny = query.copy()
        tiny._plan._device_memory_limit = 1
        with assert_raises(contains="budget"):
            _ = execute_date_offset(tiny)
        var edge = DataFrame(
            [Series("d", Column[Int64]([Int64.max])).with_dtype(dtype)]
        )
        with assert_raises(contains="overflow"):
            _ = execute_date_offset(
                edge.lazy().select(col("d").dt().offset_by("1d"))
            )
