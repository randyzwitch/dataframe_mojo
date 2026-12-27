"""Strict and nullable fixed-width feature casts."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataType, Series, DataFrame, col
from dataframe_metal.feature_columns import supports_features, execute_features
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_cast_columns_all_directions_and_slices() raises:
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
        Series(
            "x",
            Column[Float64](
                [
                    bitcast[DType.float64](UInt64(0x7FF8000000000001)),
                    -2147483648.9,
                    -0.0,
                    2147483648.0,
                    1e300,
                ]
            ),
        ),
    ]:
        var frame = DataFrame([source.copy()])
        for dtype in [
            DataType.INT32,
            DataType.INT64,
            DataType.FLOAT32,
            DataType.FLOAT64,
        ]:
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
    var unsupported = frame.lazy().select(col("y").cast(DataType.UINT64))
    assert_true(not supports_features(unsupported))
    var routed = (
        frame.lazy().cast(types, strict=False).profile(accelerator=device)
    )
    assert_true(routed[0].equals(output[0]))
    assert_true(
        routed[1].item(routed[1].height() - 1, "result_device").string()
        == "metal"
    )


# requires: metal
def test_metal_binary64_feature_cast_boundaries_and_faults() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    from std.memory import bitcast
    from std.math import isnan
    from std.testing import assert_equal

    _ = require_metal()
    var device = MetalRuntime(memory_limit_bytes=120)
    var raw: List[UInt64] = [
        0,
        0x8000000000000000,
        1,
        0x3690000000000000,  # exactly halfway to the first Float32 subnormal
        0x3690000000000001,
        0x380FFFFFE0000000,
        0x3FF0000010000000,
        0x3FF0000030000000,
        0x47EFFFFFF0000000,
        0x43DFFFFFFFFFFFFF,
        0x43E0000000000000,
        0xC3E0000000000000,
        0xC3E0000000000001,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FF8123456789ABC,
    ]
    var values = List[Float64]()
    var valid = List[Bool]()
    values.append(1)
    valid.append(False)
    for value in raw:
        values.append(bitcast[DType.float64](value))
        valid.append(True)
    values.append(5)
    valid.append(False)
    var doubles = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame(
        [Series._from_chunks([doubles.slice(1, 7), doubles.slice(8, 10)])]
    )
    var x = col("x")
    var query = frame.lazy().select_exprs(
        [
            x.cast(DataType.FLOAT32).alias("f"),
            x.cast(DataType.INT32, strict=False).alias("i"),
            x.cast(DataType.INT64, strict=False).alias("l"),
        ]
    )
    query._plan._device_memory_limit = 120
    var cpu = query.collect(engine="cpu")
    for mapped in [False, True]:
        var result = execute_features(query, mapped)[0].copy()
        assert_true(result.equals(cpu))
        var got = result.column("f").float32()
        var want = cpu.column("f").float32()
        for i in range(len(raw)):
            if not isnan(want.value(i)):
                assert_equal(
                    bitcast[DType.uint32](got.value(i)),
                    bitcast[DType.uint32](want.value(i)),
                )
    var routed = query.profile(accelerator=device)
    assert_true(routed[0].equals(cpu))
    var last = routed[1].height() - 1
    assert_equal(routed[1].item(last, "result_device").string(), "metal")
    assert_true(routed[1].item(last, "gpu_completed_launches").int64() > 3)
    with assert_raises(contains="strict numeric cast"):
        _ = execute_features(frame.lazy().select(x.cast(DataType.INT64)), False)
    var ints = DataFrame(
        [
            Series(
                "x",
                Column[Int64](
                    [
                        Int64.min,
                        Int64.max,
                        -9007199254740995,
                        9007199254740993,
                        9007199254740995,
                    ]
                ),
            )
        ]
    )
    var widen = ints.lazy().with_columns(x.cast(DataType.FLOAT64).alias("d"))
    assert_true(
        execute_features(widen, False)[0].equals(widen.collect(engine="cpu"))
    )
