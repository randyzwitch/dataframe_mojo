# contract-group: execution.backends
from std.memory import bitcast
from std.math import isnan
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, arctan2, col
from dataframe.kernels.binary import arctan2_series
from dataframe_metal.angles import plan_angles, execute_angles


def _check_angles(frame: DataFrame, expected: DataFrame) raises:
    assert_true(
        frame.height() == expected.height()
        and frame.columns() == expected.columns()
    )
    var a = frame.column("angle").float32()
    var b = expected.column("angle").float32()
    for i in range(frame.height()):
        assert_true(a._valid(i) == b._valid(i))
        if not b._valid(i):
            continue
        var value = a._get(i)
        var ref_value = b._get(i)
        if isnan(ref_value):
            assert_true(isnan(value))
        elif ref_value == 0:
            assert_true(
                bitcast[DType.uint32](value) == bitcast[DType.uint32](ref_value)
            )
        else:
            assert_true(abs(value - ref_value) <= 4.8e-7)


# requires: metal
def test_metal_angles() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var tiny = bitcast[DType.float32](UInt32(1))
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    var frame = DataFrame(
        [
            Series(
                "y",
                Column[Float32](
                    [99, 1, 1, -1, -1, -0.0, 0, inf, tiny, nan, 2, 1, 0.2, 1.7],
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                        True,
                        True,
                        True,
                    ],
                ),
            ).slice(1, 13),
            Series(
                "x",
                Column[Float32](
                    [1, -1, 1, -1, 1, -1, inf, 1, 2, 1, 0, -2, 0.5],
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                        True,
                        True,
                    ],
                ),
            ),
        ]
    )
    var expr = arctan2(col("y"), col("x")).alias("angle")
    var query = frame.lazy().select(expr)
    assert_true(plan_angles(query))
    var reference = arctan2_series(
        frame.column("y"), frame.column("x"), DataType.FLOAT32
    )
    var expected = DataFrame([reference.rename("angle")])
    for mapped in [False, True]:
        _check_angles(execute_angles(query, mapped)[0], expected)
    var blank = frame.slice(0, 0)
    assert_true(execute_angles(blank.lazy().select(expr))[0].height() == 0)
    var routed = query.profile(accelerator=runtime)
    _check_angles(routed[0], query.collect(engine="cpu"))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_angles(query)
    var other = DataFrame([Series("x", Column[Float64]([1.0]))])
    assert_true(
        not plan_angles(other.lazy().select(arctan2(col("x"), col("x"))))
    )
