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
            plan_rolling_extrema(frame.lazy().select(col("x").rolling_min(129)))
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
def test_metal_rolling_extrema_declines_int128_and_invalid_min_samples() raises:
    var wide = DataFrame([Series("x", Column[Int128]([1, 2, 3]))])
    assert_false(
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
    assert_false(
        Bool(
            plan_rolling_extrema(
                frame.lazy().select(col("x").rolling_median(256))
            )
        )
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
    assert_false(
        Bool(plan_rolling_extrema(source.lazy().select(x.rolling_min(129))))
    )
    assert_false(
        Bool(plan_rolling_extrema(source.lazy().select(x.rolling_max(129))))
    )
    assert_false(
        Bool(
            plan_rolling_extrema(
                source.lazy().select(x.rolling_rank(256, "dense"))
            )
        )
    )
