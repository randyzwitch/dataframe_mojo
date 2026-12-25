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
