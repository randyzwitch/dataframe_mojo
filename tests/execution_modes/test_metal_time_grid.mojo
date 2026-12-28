"""Direct Metal daily upsampling."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_equal
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, Series, DataType
from dataframe_metal.time_grid import accepts_time_grid, execute_time_grid


# requires: metal
def test_metal_daily_grid() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("y", Column[Int32]([4, 5, 6], [True, False, True])),
            Series("t", Column[Int64]([-2, 0, 1])).with_dtype(DataType.DATE),
        ]
    )
    var query = frame.lazy().upsample("t", every="1d")
    assert_true(accepts_time_grid(query))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var actual = execute_time_grid(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(actual.height(), 4)
    assert_true(actual.item(1, "y").is_null())
    assert_true(actual.item(2, "y").is_null())
    assert_true(obs[].completed_launches.load() > 0)
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(actual))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_false(accepts_time_grid(frame.lazy().upsample("t", every="1mo")))
    var rejected: List[List[Int64]] = [[2, 1], [1, 1], [0, 65536]]
    for days in rejected:
        var other = DataFrame(
            [
                Series("t", Column[Int64](days.copy())).with_dtype(
                    DataType.DATE
                ),
                Series("y", Column[Int32]([1, 2])),
            ]
        )
        assert_false(accepts_time_grid(other.lazy().upsample("t", every="1d")))


# requires: metal
def test_metal_grouped_daily_grid() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("y", Column[Int32]([4, 5, 6, 7])),
            Series("g", Column[Int32]([9, 1, 9, 1])),
            Series("t", Column[Int64]([-2, 3, 0, 4])).with_dtype(DataType.DATE),
        ]
    )
    var query = frame.lazy().upsample(
        "t", every="1d", group_by=["g"], maintain_order=True
    )
    assert_true(accepts_time_grid(query))
    var expected = query.collect(engine="cpu")
    var actual = execute_time_grid(query)[0].copy()
    assert_true(actual.equals(expected))
    assert_equal(actual.height(), 5)
    assert_true(actual.item(1, "y").is_null())
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_false(
        accepts_time_grid(
            frame.lazy().upsample(
                "t", every="1d", group_by=["g"], maintain_order=False
            )
        )
    )
    var rejected: List[List[Int64]] = [
        [0, 0, 32768, 32767],
        [1, 0, 1, 2],
        [1, 0, 0, 2],
    ]
    for days in rejected:
        var other = DataFrame(
            [
                frame.column("y"),
                frame.column("g"),
                Series("t", Column[Int64](days.copy())).with_dtype(
                    DataType.DATE
                ),
            ]
        )
        assert_false(
            accepts_time_grid(
                other.lazy().upsample(
                    "t", every="1d", group_by=["g"], maintain_order=True
                )
            )
        )
