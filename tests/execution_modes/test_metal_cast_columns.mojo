"""Strict and nullable fixed-width feature casts."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataType, Series, DataFrame, col
from dataframe_metal.feature_columns import supports_features, execute_features
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_cast_columns_all_six_directions_and_slices() raises:
    from std.memory import bitcast

    _ = require_metal()
    var series = Series(
        "x",
        Column[Int64](
            [99, Int64.min, 16777217, 2147483648, Int64.max, 0],
            [True, True, True, True, True, False],
        ),
    )
    for source in [
        Series._from_chunks([series.slice(1, 2), series.slice(3, 3)]),
        Series("x", Column[Int32]([Int32.min, -1, 0, 16777217, Int32.max])),
        Series(
            "x",
            Column[Float32](
                [
                    bitcast[DType.float32](UInt32(0x7FC00000)),
                    -1.75,
                    0,
                    1.5,
                    1e30,
                ]
            ),
        ),
    ]:
        var frame = DataFrame([source.copy()])
        for dtype in [DataType.INT32, DataType.INT64, DataType.FLOAT32]:
            if source.dtype() == dtype:
                continue
            var query = frame.lazy().select(
                col("x").cast(dtype, strict=False).alias("out")
            )
            assert_true(supports_features(query))
            var actual = execute_features(query, False)
            var expected = source.cast(dtype, strict=False).rename("out")
            assert_true(actual[0].column("out").equals(expected))


# requires: metal
def test_metal_cast_columns_frame_placement_and_errors() raises:
    var device = require_metal()
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3, 4, 5])),
            Series("y", Column[Int64]([1, 2, 3, 4, Int64.max])),
        ]
    )
    var types = Dict[String, DataType]()
    types["x"] = DataType.FLOAT32
    types["y"] = DataType.INT32
    var query = frame.lazy().cast(types, strict=False)
    assert_true(supports_features(query))
    query._plan._device_memory_limit = 80
    var output = execute_features(query, False)
    assert_true(
        output[0].column("x").equals(frame.column("x").cast(DataType.FLOAT32))
    )
    assert_true(output[0].column("y").null_count() == 1)
    var strict = frame.lazy().cast(types)
    with assert_raises(contains="strict numeric cast"):
        _ = execute_features(strict, False)
    var unsupported = frame.lazy().select(col("y").cast(DataType.FLOAT64))
    assert_true(not supports_features(unsupported))
    var routed = (
        frame.lazy().cast(types, strict=False).profile(accelerator=device)
    )
    assert_true(routed[0].equals(output[0]))
    assert_true(
        routed[1].item(routed[1].height() - 1, "result_device").string()
        == "metal"
    )
