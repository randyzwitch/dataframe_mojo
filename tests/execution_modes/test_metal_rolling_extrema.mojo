"""Direct Metal fixed rolling extrema contract tests."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.rolling_extrema_plan import plan_rolling_extrema
from dataframe_metal.rolling_extrema_reduce import execute_rolling_extrema


# requires: metal
def test_metal_rolling_extrema_explicit_min_samples_center_and_slice() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [9, 3, 0, 8, 2, 7, 1, 0, 5],
                    [True, True, False, True, True, True, True, False, True],
                ),
            )
        ]
    )
    for sliced in [False, True]:
        var source = frame.copy() if not sliced else frame.slice(1, 7)
        for center in [False, True]:
            for maximum in [False, True]:
                var expression = (
                    col("x")
                    .rolling_max(4, 2, center=center) if maximum else col("x")
                    .rolling_min(4, 2, center=center)
                )
                var query = source.lazy().select(expression.alias("out"))
                assert_true(Bool(plan_rolling_extrema(query)))
                var expected = query.collect(engine="cpu")
                for mapped in [False, True]:
                    var actual = execute_rolling_extrema(query, mapped)
                    assert_true(actual[0].equals(expected))


# requires: metal
def test_metal_rolling_extrema_declines_weights_and_oversize_windows() raises:
    var frame = DataFrame([Series("x", Column[Int64]([1, 2, 3]))])
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(col("x").rolling_min(2147483648))
            )
        )
    )
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(
                    col("x").rolling_max(3, weights=[1.0, 1.0, 1.0])
                )
            )
        )
    )


# requires: metal
def test_metal_rolling_extrema_int64_trailing_and_empty_windows() raises:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int64](
                    [9, 2, 6, 1, 0], [False, True, True, True, False]
                ),
            )
        ]
    )
    var q = frame.lazy().select(col("x").rolling_max(2, 0).alias("r"))
    var expected = DataFrame(
        [
            Series(
                "r",
                Column[Int64]([0, 2, 6, 6, 1], [False, True, True, True, True]),
            )
        ]
    )
    assert_true(execute_rolling_extrema(q)[0].equals(expected))
    var centered = frame.lazy().select(
        col("x").rolling_min(2, center=True).alias("r")
    )
    var want = DataFrame(
        [
            Series(
                "r",
                Column[Int64](
                    [0, 0, 2, 1, 0], [False, False, True, True, False]
                ),
            )
        ]
    )
    assert_true(execute_rolling_extrema(centered, False)[0].equals(want))


def _check_rolling_extrema_dtype[
    D: DType
](var values: List[Scalar[D]], valid: List[Bool]) raises:
    var frame = DataFrame([Series("x", Column[Scalar[D]](values^, valid))])
    for maximum in [False, True]:
        var expression = (
            col("x")
            .rolling_max(3, 1, center=True) if maximum else col("x")
            .rolling_min(3, 1, center=True)
        )
        var query = frame.lazy().select(expression.alias("v"))
        var cpu = query.collect(engine="cpu")
        var gpu = execute_rolling_extrema(query, False)
        assert_true(gpu[0].equals(cpu))
        assert_true(gpu[0].column("v").dtype() == frame.column("x").dtype())
        var wide = (
            col("x")
            .rolling_max(512, 1, center=True) if maximum else col("x")
            .rolling_min(129, 1)
        )
        var longer = frame.lazy().select(wide.alias("wide"))
        assert_true(
            execute_rolling_extrema(longer)[0].equals(
                longer.collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_rolling_extrema_all_integer_widths_and_extremes() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var validity: List[Bool] = [True, True, False, True, True, True]
    _check_rolling_extrema_dtype[DType.int8](
        [Int8.min, Int8.max, 0, -1, 1, Int8.min], validity.copy()
    )
    _check_rolling_extrema_dtype[DType.int16](
        [Int16.min, Int16.max, 0, -1, 1, Int16.min], validity.copy()
    )
    _check_rolling_extrema_dtype[DType.int32](
        [Int32.min, Int32.max, 0, -1, 1, Int32.min], validity.copy()
    )
    _check_rolling_extrema_dtype[DType.int64](
        [Int64.min, Int64.max, 0, -1, 1, Int64.min], validity.copy()
    )
    _check_rolling_extrema_dtype[DType.uint8](
        [0, UInt8.max, 1, 2, 3, UInt8.max], validity.copy()
    )
    _check_rolling_extrema_dtype[DType.uint16](
        [0, UInt16.max, 1, 2, 3, UInt16.max], validity.copy()
    )
    _check_rolling_extrema_dtype[DType.uint32](
        [0, UInt32.max, 1, 2, 3, UInt32.max], validity.copy()
    )
    _check_rolling_extrema_dtype[DType.uint64](
        [0, UInt64.max, 1, 2, 3, UInt64.max], validity.copy()
    )


# requires: metal
def test_metal_rolling_extrema_wide_inputs_and_invalid_min_samples() raises:
    var wide = DataFrame([Series("x", Column[Int128]([1, 2, 3]))])
    assert_true(
        Bool(plan_rolling_extrema(wide.lazy().select(col("x").rolling_min(2))))
    )
    var frame = DataFrame([Series("x", Column[Int64]([1, 2, 3]))])
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(col("x").rolling_max(2, 3))
            )
        )
    )


# requires: metal
def test_metal_rolling_order_nullable_ties_and_median() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [88, 3, 0, 1, 1, 5, -1, 7],
                    [True, True, False, True, True, True, True, True],
                ),
            )
        ]
    ).slice(1, 6)
    var q = frame.lazy().select(col("x").rolling_median(4, 1).alias("m"))
    var want = DataFrame([Series("m", Column[Float64]([3, 3, 2, 1, 1, 1]))])
    assert_true(execute_rolling_extrema(q)[0].equals(want))
    var r = frame.lazy().select(
        col("x").rolling_rank(4, "average", min_samples=1).alias("r")
    )
    var expected = DataFrame(
        [
            Series(
                "r",
                Column[Float64](
                    [1, 0, 1, 1.5, 3, 1], [True, False, True, True, True, True]
                ),
            )
        ]
    )
    assert_true(execute_rolling_extrema(r, False)[0].equals(expected))
    var dense = frame.lazy().select(
        col("x").rolling_rank(4, "dense", min_samples=1).alias("d")
    )
    var ranks = DataFrame(
        [
            Series(
                "d",
                Column[UInt32](
                    [1, 0, 1, 1, 2, 1], [True, False, True, True, True, True]
                ),
            )
        ]
    )
    assert_true(execute_rolling_extrema(dense)[0].equals(ranks))
    var longer = frame.lazy().select(col("x").rolling_median(256))
    assert_true(Bool(plan_rolling_extrema(longer)))
    assert_true(
        execute_rolling_extrema(longer)[0].equals(longer.collect(engine="cpu"))
    )
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(col("x").rolling_rank(2, "random"))
            )
        )
    )
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(
                    col("x").rolling_median(2, weights=[1.0, 2.0])
                )
            )
        )
    )


# requires: metal
def test_metal_rolling_order_matches_cpu_interpolation_and_ranks() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Int32]()
    var valid = List[Bool]()
    for i in range(302):
        values.append(Int32((i * 13) % 11 - 6))
        valid.append(i % 7 != 1 and (i < 31 or i > 56))
    values[21] = Int32.min
    values[23] = Int32.max
    var source = DataFrame([Series("x", Column[Int32](values^, valid))]).slice(
        3, 293
    )
    for center in [False, True]:
        for interpolation in [
            "nearest",
            "lower",
            "higher",
            "midpoint",
            "linear",
            "equiprobable",
        ]:
            for q in [0.0, 0.35, 1.0]:
                var query = source.lazy().select(
                    col("x")
                    .rolling_quantile(q, interpolation, 16, 2, center=center)
                    .alias("value")
                )
                assert_true(
                    execute_rolling_extrema(query, center)[0].equals(
                        query.collect(engine="cpu")
                    )
                )
        for method in ["min", "max", "average", "dense"]:
            var query = source.lazy().select(
                col("x").rolling_rank(7, method, min_samples=0, center=center)
            )
            assert_true(
                execute_rolling_extrema(query, center)[0].equals(
                    query.collect(engine="cpu")
                )
            )
    var empty = source.slice(0, 0)
    for expression in [
        col("x").rolling_rank(2, "max"),
        col("x").rolling_median(3),
    ]:
        var query = empty.lazy().select(expression.alias("empty"))
        assert_true(
            execute_rolling_extrema(query)[0].equals(
                query.collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_rolling_order_rank_steps() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Int32]()
    for i in range(72):
        values.append(Int32(71 - i))
    var frame = DataFrame([Series("x", Column[Int32](values^))])
    var x = col("x")
    for width in [17, 32, 33, 63, 64]:
        var full = frame.lazy().select(
            x.rolling_quantile(1.0, "linear", width, 1)
        )
        var got = execute_rolling_extrema(full)[0].copy()
        for row in range(72):
            assert_true(
                got.item(row, "x").float64()
                == Float64(71 - max(0, row + 1 - width))
            )
        for expression in [
            x.rolling_median(width, 1),
            x.rolling_quantile(0.73, "higher", width, 1),
            x.rolling_rank(width, "dense", min_samples=1),
        ]:
            var query = frame.lazy().select(expression)
            assert_true(
                execute_rolling_extrema(query)[0].equals(
                    query.collect(engine="cpu")
                )
            )


# requires: metal
def test_metal_rolling_order_shared_tile_parity_and_profile() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var values = List[Int32]()
    var validity = List[Bool]()
    for i in range(529):
        values.append(Int32(i % 13 - 6))
        validity.append(i < 270 or (i > 390 and i % 7 != 0))
    values[10] = Int32.min
    values[71] = Int32.max
    values[76] = Int32.max
    var source = DataFrame(
        [Series("x", Column[Int32](values^, validity^))]
    ).slice(5, 519)
    var x = col("x")
    for center in [False, True]:
        for width in [65, 129, 255]:
            var median = source.lazy().select(
                x.rolling_median(width, 1, center=center).alias("m")
            )
            var expected = median.collect(engine="cpu")
            var direct = execute_rolling_extrema(median, center)
            assert_true(direct[0].equals(expected))
            var profile = median.profile(accelerator=runtime)
            assert_true(profile[0].equals(expected))
            ref report = profile[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        for method in ["min", "max", "average", "dense"]:
            var query = source.lazy().select(
                x.rolling_rank(233, method, min_samples=0, center=center)
            )
            assert_true(
                execute_rolling_extrema(query, center)[0].equals(
                    query.collect(engine="cpu")
                )
            )
        for method in [
            "nearest",
            "lower",
            "higher",
            "midpoint",
            "linear",
            "equiprobable",
        ]:
            for q in [0.0, 0.73, 1.0]:
                var query = source.lazy().select(
                    x.rolling_quantile(q, method, 255, 65, center=center)
                )
                assert_true(
                    execute_rolling_extrema(query, center)[0].equals(
                        query.collect(engine="cpu")
                    )
                )
    assert_true(
        Bool(plan_rolling_extrema(source.lazy().select(x.rolling_min(129))))
    )
    assert_true(
        Bool(plan_rolling_extrema(source.lazy().select(x.rolling_max(129))))
    )
    var dense = source.lazy().select(x.rolling_rank(256, "dense"))
    assert_true(Bool(plan_rolling_extrema(dense)))
    assert_true(
        execute_rolling_extrema(dense)[0].equals(dense.collect(engine="cpu"))
    )


# requires: metal
def test_metal_indexed_rolling_order_spans_words_and_blocks() raises:
    from std.testing import assert_equal, assert_raises
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var values = List[Int32]()
    var valid = List[Bool]()
    for i in range(1064):
        var value = Int32(i * 7919 % 173 - 86)
        if i % 41 == 7:
            value = Int32.max
        if i % 17 == 8:
            value = Int32.min
        values.append(value)
        valid.append(i % 5 != 0 and (i < 30 or i >= 370))
    var frame = DataFrame([Series("x", Column[Int32](values^, valid))])
    var x = col("x")
    for size in [1024, 1059]:
        var source = frame.slice(5, size)
        for center in [False, True]:
            for expr in [
                x.rolling_min(129, 2, center=center),
                x.rolling_max(2000, 2, center=center),
                x.rolling_median(256, 0, center=center),
                x.rolling_quantile(0.375, "linear", 769, 2, center=center),
                x.rolling_quantile(1.0, "nearest", 769, 2, center=center),
                x.rolling_quantile(0.0, "lower", 769, 2, center=center),
                x.rolling_quantile(0.4, "higher", 769, 2, center=center),
                x.rolling_quantile(0.7, "midpoint", 769, 2, center=center),
                x.rolling_quantile(0.85, "equiprobable", 769, 2, center=center),
                x.rolling_rank(769, "min", min_samples=2, center=center),
                x.rolling_rank(769, "max", min_samples=2, center=center),
                x.rolling_rank(769, "average", min_samples=2, center=center),
                x.rolling_rank(769, "dense", min_samples=2, center=center),
            ]:
                var query = source.lazy().select(expr.alias("y"))
                var answer = execute_rolling_extrema(query, center)
                assert_true(answer[0].equals(query.collect(engine="cpu")))
    var query = frame.lazy().select(x.rolling_median(512, 256).alias("mid"))
    var expected = query.collect(engine="cpu")
    var profile = query.profile(accelerator=runtime)
    assert_true(profile[0].equals(expected))
    var last = profile[1].height() - 1
    assert_true(profile[1].item(last, "result_used").bool())
    assert_equal(profile[1].item(last, "result_device").string(), "metal")
    assert_true(profile[1].item(last, "gpu_completed_launches").int64() > 0)
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    assert_true(execute_rolling_extrema(query, False)[0].equals(expected))
    var peak = Int(obs[].peak_reserved_bytes.load())
    assert_true(peak > 12 * frame.height())
    query._plan._device_memory_limit = peak - 1
    with assert_raises(contains="memory budget"):
        _ = execute_rolling_extrema(query, False)
    query._plan._device_memory_limit = peak
    assert_true(execute_rolling_extrema(query, False)[0].equals(expected))


# requires: metal
def test_metal_rolling_dense_rank_entry_expiry_and_memory() raises:
    from std.memory import ArcPointer
    from std.testing import assert_raises
    from dataframe.execution_observation import DeviceObservation
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    # Values recur one row before, exactly at and one row after expiry.
    # Also test a null at a would-be connection between two equal keys.
    var keys = List[Int32]()
    var valid = List[Bool]()
    for row in range(1539):
        var value = Int32(row)
        if row % 255 == 0:
            value = Int32.min
        elif row % 256 == 1:
            value = -1
        elif row % 257 == 2:
            value = -2
        elif row % 3 == 0:
            value = Int32.max
        keys.append(value)
        valid.append(row != 257 and row % 37 != 4)
    var frame = DataFrame([Series("x", Column[Int32](keys^, valid))])
    for center in [False, True]:
        for width in [256, 257, 513, 4096]:
            var query = frame.lazy().select(
                col("x").rolling_rank(
                    width, "dense", min_samples=73, center=center
                )
            )
            var expected = query.collect(engine="cpu")
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            assert_true(
                execute_rolling_extrema(query, center)[0].equals(expected)
            )
            var peak = Int(obs[].peak_reserved_bytes.load())
            assert_true(peak > 48 * frame.height())
            query._plan._device_memory_limit = peak - 1
            with assert_raises(contains="memory budget"):
                _ = execute_rolling_extrema(query, center)
            query._plan._device_memory_limit = peak
            assert_true(
                execute_rolling_extrema(query, center)[0].equals(expected)
            )


# requires: metal
def test_metal_wide_extrema_tile_carries_and_clipped_edges() raises:
    from std.testing import assert_equal, assert_raises
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var values = List[UInt64]()
    var valid = List[Bool]()
    for i in range(33544):
        var v = UInt64(i * 1181 % 2099)
        if i % 257 == 0:
            v = UInt64.max
        elif i % 89 == 0:
            v = 0
        values.append(v)
        valid.append(i % 7 != 0 and (i < 1024 or i >= 2757))
    var frame = DataFrame(
        [Series("x", Column[UInt64](values^, valid)).slice(5, 33539)]
    )
    var x = col("x")
    for center in [False, True]:
        for width in [129, 256, 257, 16384, 16385, 16641, 70000]:
            for expr in [
                x.rolling_min(width, 129, center=center),
                x.rolling_max(width, 0, center=center),
            ]:
                var query = frame.lazy().select(expr.alias("result"))
                var expected = query.collect(engine="cpu")
                var obs = ArcPointer(DeviceObservation())
                query._plan._device_observation = obs
                assert_true(
                    execute_rolling_extrema(query, center)[0].equals(expected)
                )
                assert_equal(
                    obs[].download_bytes.load(), Int64(frame.height() * 9)
                )
                assert_equal(
                    obs[].completed_launches.load(),
                    Int64(3 if width <= 16384 else 4),
                )
    var query = frame.lazy().select(x.rolling_max(16385, 256, center=True))
    var expected = query.collect(engine="cpu")
    var profile = query.profile(accelerator=runtime)
    assert_true(profile[0].equals(expected))
    var last = profile[1].height() - 1
    assert_equal(profile[1].item(last, "result_device").string(), "metal")
    assert_equal(
        profile[1].item(last, "gpu_completed_launches").int64(), Int64(4)
    )
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    assert_true(execute_rolling_extrema(query, False)[0].equals(expected))
    var peak = Int(obs[].peak_reserved_bytes.load())
    query._plan._device_memory_limit = peak - 1
    with assert_raises(contains="memory budget"):
        _ = execute_rolling_extrema(query, False)
    query._plan._device_memory_limit = peak
    assert_true(execute_rolling_extrema(query, False)[0].equals(expected))


# requires: metal
def test_metal_window_order_float_bits_ties_and_limits() raises:
    from std.memory import ArcPointer, bitcast
    from std.testing import assert_equal, assert_raises
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.handoff import region_key
    from tests.support.metal_outcomes import require_metal
    from .test_metal_double_projection import _check_binary64

    var runtime = require_metal()
    var cases: List[UInt64] = [
        0x8000000000000000,
        0,
        0x7FF8000000000001,
        0xFFF8000000001111,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x3FF0000000000000,
        0x3FF0000000000001,
        1,
        0x8000000000000001,
        0xBFF0000000000000,
    ]
    var values = List[Float64]()
    var valid = List[Bool]()
    for i in range(1059):
        values.append(bitcast[DType.float64](cases[i % len(cases)]))
        valid.append(i % 17 != 3 and (i < 110 or i > 420))
    var all_values = Series("x", Column[Float64](values^, valid))
    var fragmented = all_values.slice(3, 237).append(all_values.slice(240, 791))
    var frame = DataFrame([fragmented^])
    var x = col("x")
    for center in [False, True]:
        for method in [
            "linear",
            "nearest",
            "higher",
            "lower",
            "midpoint",
            "equiprobable",
        ]:
            var query = frame.lazy().select(
                x.rolling_quantile(
                    0.375, method, 260 if center else 6, 1, center=center
                ).alias("answer")
            )
            assert_true(Bool(plan_rolling_extrema(query)))
            var expected = query.collect(engine="cpu")
            _check_binary64(execute_rolling_extrema(query, center)[0], expected)
        for rank in ["average", "min", "max", "dense", "random"]:
            var query = frame.lazy().select(
                x.rolling_rank(
                    271 if center else 12,
                    rank,
                    seed=241,
                    min_samples=2,
                    center=center,
                ).alias("r")
            )
            var actual = execute_rolling_extrema(query, center)
            assert_true(
                actual[0].equals(query.collect(engine="cpu")),
                String("rank ", rank, " center ", center),
            )
    var median = frame.lazy().select(x.rolling_median(39, 1).alias("answer"))
    assert_true(Bool(region_key(median).find(":ordinal=")))
    var profile = median.profile(accelerator=runtime)
    _check_binary64(profile[0], median.collect(engine="cpu"))
    var last = profile[1].height() - 1
    assert_equal(profile[1].item(last, "result_device").string(), "metal")
    assert_true(profile[1].item(last, "gpu_completed_launches").int64() > 100)
    assert_equal(
        profile[1].item(last, "download_bytes").int64(),
        Int64(12 * frame.height()),
    )
    var obs = ArcPointer(DeviceObservation())
    median._plan._device_observation = obs
    median._plan._device_memory_limit = 4096
    with assert_raises(contains="budget"):
        _ = execute_rolling_extrema(median)
    assert_equal(obs[].launches.load(), Int64(0))


# requires: metal
def test_metal_window_order_native_precision_and_rank_domains() raises:
    from dataframe import DataType, BoolColumn
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var high = UInt64(1) << 62
    var wide = Int128(1) << 100
    var x = col("x")
    for input in [
        Series("x", Column[Float32]([1.25, 1.25, 0.125, -9, 2.375, 0.000001])),
        Series("x", Column[Float16]([1, 2, -1, 2, 1, 0])),
        Series("x", Column[Int8]([-128, 127, -1, 0, -128, 7])),
        Series("x", Column[UInt32]([0, UInt32.max, 0, 1, 2, 3])),
        Series("x", Column[Int64]([Int64.max, Int64.min, 2, 3, 2, 3])),
        Series(
            "x",
            Column[UInt64](
                [high + 3, high + 2, high + 1, high, high + 1, UInt64.max]
            ),
        ),
        Series(
            "x", Column[Int128]([wide + 2, -wide, wide + 1, wide, -wide, 0])
        ),
        Series("x", Column[Int128]([101, 102, -103, 104, 0, -103])).with_dtype(
            DataType.decimal(10, 2)
        ),
    ]:
        var frame = DataFrame([input.copy()])
        for expr in [
            x.rolling_quantile(0.237, "linear", 4, 1),
            x.rolling_median(3, 1),
            x.rolling_rank(5, "average", min_samples=1),
            x.rolling_rank(2, "dense", min_samples=1),
        ]:
            var q = frame.lazy().select(expr.alias("r"))
            var expected = q.collect(engine="cpu")
            var answer = execute_rolling_extrema(q)
            assert_true(
                answer[0].equals(expected),
                String(
                    input.dtype().name(),
                    " actual ",
                    answer[0],
                    " expected ",
                    expected,
                ),
            )
        var empty = frame.clear().lazy().select(x.rolling_median(5, 1))
        assert_true(
            execute_rolling_extrema(empty)[0].equals(
                empty.collect(engine="cpu")
            )
        )
    for input in [
        Series(
            "x",
            BoolColumn(
                [True, False, False, True, True, False],
                [True, True, False, True, True, True],
            ),
        ),
        Series("x", Column[Int64]([2, 1, 1, -2, 5, 2])).with_dtype(
            DataType.DATE
        ),
        Series("x", Column[Int32]([1, 2, 2, 1, 2, 1])),
    ]:
        var frame = DataFrame([input.copy()])
        for method in ["average", "dense", "random"]:
            var q = frame.lazy().select(
                x.rolling_rank(4, method, seed=3, min_samples=1)
            )
            var report = q.profile(accelerator=runtime)
            assert_true(report[0].equals(q.collect(engine="cpu")))
            assert_true(
                report[1].item(report[1].height() - 1, "result_device").string()
                == "metal"
            )


# requires: metal
def test_metal_tree_fixed_extrema_nan_ties_and_memory() raises:
    from std.memory import ArcPointer, bitcast
    from std.testing import assert_equal, assert_raises
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal
    from .test_metal_double_projection import _check_binary64

    var runtime = require_metal()
    var x = col("x")
    var values = List[Float64]()
    var valid = List[Bool]()
    for i in range(566):
        var value = Float64((i * 17) % 53 - 21)
        if i % 97 == 6:
            value = bitcast[DType.float64](UInt64(0xFFF8000000001345))
        elif i % 41 == 7:
            value = bitcast[DType.float64](UInt64(0x7FF0000000000000))
        elif i % 43 == 4:
            value = bitcast[DType.float64](UInt64(0xFFF0000000000000))
        if 36 <= i and i < 59:
            value = bitcast[DType.float64](UInt64(i % 2) << 63)
        values.append(value)
        valid.append(i % 19 != 2 and (i < 202 or i >= 272))
    var raw = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame([raw.slice(3, 103).append(raw.slice(106, 447))])
    for center in [True, False]:
        for width in [1, 2, 7, 34, 129, 257, 800]:
            for expr in [
                x.rolling_min(width, 1, center=center),
                x.rolling_max(width, 0, center=center),
            ]:
                var q = frame.lazy().select(expr.alias("answer"))
                assert_true(plan_rolling_extrema(q).value().uses_tree())
                _check_binary64(
                    execute_rolling_extrema(q, center)[0],
                    q.collect(engine="cpu"),
                )
        for expr in [
            x.rolling_min(34, 10, center=center),
            x.rolling_max(34, 10, center=center),
        ]:
            var q = frame.lazy().select(expr.alias("answer"))
            var expected = q.collect(engine="cpu")
            var report = q.profile(
                accelerator=MetalRuntime(memory_limit_bytes=4096)
            )
            _check_binary64(report[0], expected)
            var last = report[1].height() - 1
            assert_true(
                report[1].item(last, "result_device").string() == "metal"
            )
            assert_true(
                report[1].item(last, "gpu_completed_launches").int64() > 24
            )
            assert_true(
                report[1].item(last, "peak_reserved_bytes").int64() <= 4096
            )
            assert_equal(
                report[1].item(last, "download_bytes").int64(),
                Int64(4 * frame.height()),
            )
            var obs = ArcPointer(DeviceObservation())
            q._plan._device_observation = obs
            q._plan._device_memory_limit = 256
            with assert_raises(contains="budget"):
                _ = execute_rolling_extrema(q)
            assert_equal(obs[].launches.load(), Int64(0))
    var empty = frame.clear().lazy().select(x.rolling_min(2))
    assert_true(
        execute_rolling_extrema(empty)[0].equals(empty.collect(engine="cpu"))
    )
    var fallback = frame.lazy().select(
        x.rolling_min(3, weights=[1.0, 2.0, 3.0])
    )
    assert_false(Bool(plan_rolling_extrema(fallback)))


# requires: metal
def test_metal_tree_extrema_exact_wide_and_narrow_values() raises:
    from dataframe import DataType
    from tests.support.metal_outcomes import require_metal
    from std.memory import bitcast

    var runtime = require_metal()
    var high = Int128(1) << 100
    var top = UInt128(1) << 127
    var nan = bitcast[DType.float32](UInt32(0xFFC0000A))
    var x = col("x")
    for field in [
        Series("x", Column[Float16]([1, 2, -3, 1, 2])),
        Series("x", Column[Float32]([1, nan, 2, 3, -1])),
        Series("x", Column[Int128]([-high, high + 1, high, -high - 1, 0])),
        Series("x", Column[UInt128]([top + 2, top + 1, top, 0, UInt128.max])),
        Series("x", Column[Int128]([-101, 209, 208, -102, 301])).with_dtype(
            DataType.decimal(12, 2)
        ),
    ]:
        var data = DataFrame([field.copy()])
        for expr in [x.rolling_min(3, 1), x.rolling_max(2, 2, center=True)]:
            var q = data.lazy().select(expr.alias("best"))
            var profile = q.profile(accelerator=runtime)
            var expected = q.collect(engine="cpu")
            assert_true(
                profile[0].equals(expected),
                String(
                    field.dtype().name(),
                    " actual ",
                    profile[0],
                    " expected ",
                    expected,
                ),
            )
            assert_true(
                profile[1]
                .item(profile[1].height() - 1, "result_device")
                .string()
                == "metal"
            )


# requires: metal
def test_metal_short_window_order_tiles_seed_and_cutoff() raises:
    from std.memory import ArcPointer
    from std.testing import assert_equal, assert_raises
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.handoff import region_key
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var values = List[Float64]()
    var valid = List[Bool]()
    for i in range(391):
        values.append(Float64((i * 31) % 13) / 8)
        valid.append(i % 11 != 2 and (i < 121 or i > 168))
    var data = DataFrame([Series("x", Column[Float64](values^, valid))])
    var x = col("x")
    for expr in [
        x.rolling_quantile(0.731, "linear", 32, 7, center=True),
        x.rolling_rank(32, "random", seed=94, min_samples=2),
        x.rolling_rank(32, "dense", min_samples=3, center=True),
    ]:
        var query = data.lazy().select(expr.alias("answer"))
        assert_true(region_key(query).startswith("rolling_local:"))
        var expected = query.collect(engine="cpu")
        var direct = query.profile(accelerator=runtime)
        assert_true(direct[0].equals(expected))
        var end = direct[1].height() - 1
        assert_equal(
            direct[1].item(end, "gpu_completed_launches").int64(), Int64(2)
        )
        var tiled = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        assert_true(tiled[0].equals(expected))
        end = tiled[1].height() - 1
        assert_equal(tiled[1].item(end, "result_device").string(), "metal")
        assert_true(tiled[1].item(end, "gpu_completed_launches").int64() > 10)
        assert_true(tiled[1].item(end, "peak_reserved_bytes").int64() <= 4096)
        assert_equal(
            tiled[1].item(end, "download_bytes").int64(),
            Int64(12 * data.height()),
        )
    var wide = data.lazy().select(x.rolling_median(33, 1))
    assert_true(region_key(wide).startswith("rolling_index:"))
    var report = wide.profile(accelerator=runtime)
    assert_true(report[0].equals(wide.collect(engine="cpu")))
    assert_true(
        report[1].item(report[1].height() - 1, "gpu_completed_launches").int64()
        >= 100
    )
    var q = data.lazy().select(x.rolling_median(32, 1))
    var obs = ArcPointer(DeviceObservation())
    q._plan._device_observation = obs
    q._plan._device_memory_limit = 256
    with assert_raises(contains="budget"):
        _ = execute_rolling_extrema(q)
    assert_equal(obs[].launches.load(), Int64(0))
