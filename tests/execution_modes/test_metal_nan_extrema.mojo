"""Direct Float32 nan extrema with existing native extrema reductions."""
# contract-group: execution.backends
from std.memory import bitcast
from std.math import isinf, isnan
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Expr, Series, col
from dataframe_metal.extrema_plan import plan_extrema
from dataframe_metal.extrema_reduce import execute_extrema


# requires: metal
def test_metal_nan_extrema_nan_null_and_infinity_semantics() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var nan = bitcast[DType.float32](UInt32(0x7FC0_0017))
    var negative_zero = bitcast[DType.float32](UInt32(0x8000_0000))
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    [
                        nan,
                        Float32(1) / Float32(0),
                        -Float32(1) / Float32(0),
                        negative_zero,
                        0,
                        0,
                    ],
                    [True, True, True, True, True, False],
                ),
            )
        ]
    )
    var expressions: List[Expr] = [
        col("x").nan_min().alias("lo"),
        col("x").nan_max().alias("hi"),
    ]
    var query = frame.lazy().select_exprs(expressions)
    assert_true(Bool(plan_extrema(query)))
    var actual = execute_extrema(query, True)[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))
    assert_true(not actual.item(0, "lo").is_null())
    assert_true(isnan(actual.column("lo").float32().value(0)))
    assert_true(isnan(actual.column("hi").float32().value(0)))
    assert_true(actual.column("lo").dtype() == DataType.FLOAT32)
    assert_true(actual.column("hi").dtype() == DataType.FLOAT32)

    var nan_frame = DataFrame([Series("x", Column[Float32]([nan, nan]))])
    var only = nan_frame.lazy().select_exprs(expressions)
    var all_nan = execute_extrema(only, False)[0].copy()
    assert_true(isnan(all_nan.column("lo").float32().value(0)))
    assert_true(isnan(all_nan.column("hi").float32().value(0)))
    assert_true(all_nan.equals(only.collect(engine="cpu")))
    var no_nan = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    [-Float32(1) / Float32(0), Float32(1) / Float32(0)]
                ),
            )
        ]
    )
    var extrema = no_nan.lazy().select_exprs(expressions)
    var finite_result = execute_extrema(extrema, True)[0].copy()
    assert_true(isinf(finite_result.column("lo").float32().value(0)))
    assert_true(finite_result.column("lo").float32().value(0) < 0)
    assert_true(isinf(finite_result.column("hi").float32().value(0)))
    assert_true(finite_result.column("hi").float32().value(0) > 0)

    var missing = DataFrame(
        [Series("x", Column[Float32]([0, 0], [False, False]))]
    )
    var null_result = execute_extrema(
        missing.lazy().select_exprs(expressions), True
    )[0].copy()
    assert_true(null_result.item(0, "lo").is_null())
    assert_true(null_result.item(0, "hi").is_null())


# requires: metal
def test_metal_nan_extrema_signed_zero_ties_use_cpu_adjudication() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var negative_zero = bitcast[DType.float32](UInt32(0x8000_0000))
    var frame = DataFrame([Series("x", Column[Float32]([negative_zero, 0]))])
    var expressions: List[Expr] = [
        col("x").nan_min().alias("lo"),
        col("x").nan_max().alias("hi"),
    ]
    var query = frame.lazy().select_exprs(expressions)
    assert_true(Bool(plan_extrema(query)))
    with assert_raises(contains="mixed signed-zero"):
        _ = execute_extrema(query, True)
    var actual = query.collect(accelerator=require_metal())
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))
    assert_equal(
        bitcast[DType.uint32](actual.column("lo").float32().value(0)),
        bitcast[DType.uint32](expected.column("lo").float32().value(0)),
    )
    assert_equal(
        bitcast[DType.uint32](actual.column("hi").float32().value(0)),
        bitcast[DType.uint32](expected.column("hi").float32().value(0)),
    )
