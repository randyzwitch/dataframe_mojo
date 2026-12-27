"""Variable repetition preserves list parents and child validity."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_equal, assert_false, assert_raises
from dataframe import DataFrame, Column, Series, DataType, ListColumn, col, lit
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.repeat_values import plan_repeat, execute_repeat


# requires: metal
def test_metal_repeat_by_nullable_counts_and_children() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [8, 1, 2, 3, 4, 5], [True, True, False, True, True, True]
                ),
            ),
            Series(
                "n",
                Column[Int32](
                    [6, 2, 3, 0, -5, 1], [True, True, True, True, False, True]
                ),
            ),
        ]
    ).slice(1, 5)
    var q = frame.lazy().select(col("x").repeat_by("n").alias("items"))
    assert_true(Bool(plan_repeat(q)))
    var actual = execute_repeat(q)[0].copy()
    var expected = DataFrame(
        [
            Series(
                "items",
                ListColumn(
                    [0, 2, 5, 5, 5, 6],
                    Series(
                        "item",
                        Column[Int32](
                            [1, 1, 0, 0, 0, 5],
                            [True, True, False, False, False, True],
                        ),
                    ),
                    [UInt8(23)],
                ),
            )
        ]
    )
    assert_true(actual.equals(expected))
    assert_true(actual.equals(q.collect(engine="cpu")))
    var profile = q.profile(accelerator=runtime)
    assert_true(profile[0].equals(expected))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_repeat_by_windows_and_rejections() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("x", Column[Int64]([-1, 42])),
            Series("n", Column[Int32]([-1, 2])),
        ]
    )
    var q = frame.lazy().select(col("x").repeat_by(lit(257)))
    q._plan._device_memory_limit = 512
    var obs = ArcPointer(DeviceObservation())
    q._plan._device_observation = obs
    var out = execute_repeat(q)[0].copy()
    var child = out.column("x").list_column().child()
    assert_equal(len(child), 514)
    assert_equal(child.get(256).int64(), Int64(-1))
    assert_equal(child.get(257).int64(), Int64(42))
    assert_true(obs[].completed_launches.load() > 1)
    assert_true(obs[].peak_reserved_bytes.load() <= 512)
    assert_true(out.equals(q.collect(engine="cpu")))
    q._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_repeat(q)
    var invalid = frame.lazy().select(col("x").repeat_by(col("n")))
    assert_false(Bool(plan_repeat(invalid)))
    assert_false(
        Bool(plan_repeat(frame.lazy().select(col("x").repeat_by(lit(600000)))))
    )
    var zero = frame.lazy().select(col("x").repeat_by(lit(0)))
    assert_equal(
        len(execute_repeat(zero)[0].column("x").list_column().child()), 0
    )
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(col("x").repeat_by("n"))
    assert_equal(execute_repeat(empty)[0].height(), 0)
