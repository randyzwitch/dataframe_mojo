"""Standalone Float32 features use one source and preserve nulls."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true, assert_equal
from std.memory import ArcPointer
from dataframe import Column, DataFrame, Series, col, Expr
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.materialize_projection import (
    plan_projection,
    execute_projection,
)


# requires: metal
def test_metal_materialize_float32_projection() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var x = Series(
        "x", Column[Float32]([9, 1, -2, -3, 4], [True, True, False, True, True])
    ).slice(1, 4)
    var frame = DataFrame(
        [x.copy(), x.rename("y"), Series("d", Column[Float64]([1, 2, 3, 4]))]
    )
    for typed in [False, True]:
        var expr = col("x") * 2.0
        if typed:
            expr = expr.abs()
        var q = frame.lazy().select(expr.alias("feature"))
        var routed = q.profile(accelerator=require_metal())
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        var plan = plan_projection(q)
        assert_true(Bool(plan))
        var expected = DataFrame(
            [
                Series(
                    "feature",
                    Column[Float32](
                        [2, 0, Float32(6 if typed else -6), 8],
                        [True, False, True, True],
                    ),
                )
            ]
        )
        for mapped in [True, False]:
            var obs = ArcPointer(DeviceObservation())
            q._plan._device_observation = obs
            var actual = execute_projection(q, plan.value(), mapped)
            assert_true(actual[0].equals(expected))
            assert_true(obs[].completed_launches.load() > 0)
            assert_equal(obs[].download_bytes.load(), Int64(20))
        q._plan._device_memory_limit = 2
        with assert_raises(contains="budget"):
            _ = execute_projection(q, plan.value(), False)
    assert_true(not plan_projection(frame.lazy().select(col("x") + col("y"))))
    assert_true(not plan_projection(frame.lazy().select(col("d") * 2.0)))
    assert_true(not plan_projection(frame.lazy().select(col("x"))))


# requires: metal
def test_metal_float32_math_projection_matches_cpu_with_ieee_edges() raises:
    from std.math import isnan, isinf
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var negative_zero = bitcast[DType.float32](UInt32(0x8000_0000))
    var nan_value = bitcast[DType.float32](UInt32(0x7FC0_0017))
    var backing = Series(
        "x",
        Column[Float32](
            [
                99,
                0,
                negative_zero,
                1,
                2,
                7,
                nan_value,
                bitcast[DType.float32](UInt32(0xFF80_0000)),
                bitcast[DType.float32](UInt32(0x3F80_0001)),
                bitcast[DType.float32](UInt32(0xBF80_0001)),
                bitcast[DType.float32](UInt32(0x3F7F_FFFF)),
                bitcast[DType.float32](UInt32(0xBF7F_FFFF)),
                bitcast[DType.float32](UInt32(0x7F80_0000)),
                -1,
                99,
            ],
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
                True,
                True,
                True,
                True,
                False,
            ],
        ),
    )
    var frame = DataFrame([backing.slice(1, 14)])
    var expressions = List[Expr](
        [
            col("x").sqrt().alias("out"),
            col("x").exp().alias("out"),
            col("x").log().alias("out"),
            col("x").log(2.0).alias("out"),
            col("x").log(3.0).alias("out"),
            col("x").log(0.5).alias("out"),
            col("x").log(3.141592653589793).alias("out"),
            col("x").sin().alias("out"),
            col("x").cos().alias("out"),
            col("x").tan().alias("out"),
            col("x").arcsin().alias("out"),
            col("x").arccos().alias("out"),
            col("x").arctan().alias("out"),
            col("x").tanh().alias("out"),
            col("x").log1p().alias("out"),
            col("x").degrees().alias("out"),
            col("x").radians().alias("out"),
            col("x").log10().alias("out"),
        ]
    )
    for expression in expressions:
        var query = frame.lazy().select(expression)
        var plan = plan_projection(query)
        assert_true(Bool(plan))
        var actual = execute_projection(query, plan.value(), True)[0].column(
            "out"
        )
        var expected = query.collect(engine="cpu").column("out")
        for row in range(frame.height()):
            assert_equal(
                actual.float32().is_valid(row), expected.float32().is_valid(row)
            )
            if not expected.float32().is_valid(row):
                continue
            var got = actual.float32().value(row)
            var want = expected.float32().value(row)
            if isnan(want):
                assert_true(isnan(got))
            elif isinf(want) or want == 0:
                assert_equal(
                    bitcast[DType.uint32](got), bitcast[DType.uint32](want)
                )
            else:
                var tolerance = Float32(3e-6) * max(Float32(1), abs(want))
                assert_true(abs(got - want) <= tolerance)
    var sqrt_plan = plan_projection(frame.lazy().select(col("x").sqrt()))
    assert_true(Bool(sqrt_plan))
    var sqrt_values = execute_projection(
        frame.lazy().select(col("x").sqrt()), sqrt_plan.value(), True
    )[0].column("x")
    assert_equal(
        bitcast[DType.uint32](sqrt_values.float32().value(1)),
        UInt32(0x8000_0000),
    )
    assert_true(not plan_projection(frame.lazy().select(col("x").tan().abs())))

    assert_true(Bool(plan_projection(frame.lazy().select(col("x").log10()))))
    for base in [0.0, -2.0, 1.0, 1e100, 1e-60]:
        assert_true(
            not plan_projection(frame.lazy().select(col("x").log(base)))
        )
    var powers = DataFrame([Series("x", Column[Float32]([0.25, 1, 2, 1024]))])
    var binary_log = powers.lazy().select(col("x").log(2.0))
    var routed = binary_log.profile(accelerator=require_metal())
    assert_true(routed[0].equals(binary_log.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var ternary = powers.lazy().select(col("x").log(3.0))
    var profiled = ternary.profile(accelerator=require_metal())
    var cpu = ternary.collect(engine="cpu")
    for row in range(powers.height()):
        var got = profiled[0].column("x").float32().value(row)
        var want = cpu.column("x").float32().value(row)
        assert_true(
            abs(got - want) <= Float32(3e-6) * max(Float32(1), abs(want))
        )
    ref stats = profiled[1]
    assert_true(
        stats.item(stats.height() - 1, "result_device").string() == "metal"
    )
    var ten = DataFrame([Series("x", Column[Float32]([10]))])
    var decimal = ten.lazy().select(col("x").log10())
    assert_true(
        execute_projection(decimal, plan_projection(decimal).value(), False)[
            0
        ].equals(decimal.collect(engine="cpu"))
    )
    var large = DataFrame([Series("x", Column[Float32]([81]))])
    var overflow = large.lazy().select(col("x").exp())
    var admitted = plan_projection(overflow)
    assert_true(Bool(admitted))
    with assert_raises(contains="checked CPU"):
        _ = execute_projection(overflow, admitted.value(), False)


# requires: metal
def test_metal_dense_float32_transforms_and_checked_ranges() raises:
    from std.ffi import external_call
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var samples = List[Float32]()
    for i in range(65537):
        samples.append(Float32(i - 32768) / 4096)
    samples.append(bitcast[DType.float32](UInt32(0x8000_0000)))
    samples.append(Float32(0.0000001))
    samples.append(Float32(-0.0000001))
    var frame = DataFrame([Series("x", Column[Float32](samples.copy()))])
    var x = col("x")
    var exprs = [
        x.sin(),
        x.cos(),
        x.tanh(),
        x.log1p(),
        x.arcsin(),
        x.arccos(),
        x.arctan(),
    ]
    for op in range(len(exprs)):
        var query = frame.lazy().select(exprs[op].alias("y"))
        var plan = plan_projection(query)
        assert_true(Bool(plan))
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var actual = execute_projection(query, plan.value(), True)[0].column(
            "y"
        )
        assert_true(obs[].completed_launches.load() > 0)
        for i in range(len(samples)):
            var v = samples[i]
            var expected: Float32
            if op == 0:
                expected = external_call["sinf", Float32](v)
            elif op == 1:
                expected = external_call["cosf", Float32](v)
            elif op == 2:
                expected = external_call["tanhf", Float32](v)
            elif op == 3:
                expected = external_call["log1pf", Float32](v)
            elif op == 4:
                expected = external_call["asinf", Float32](v)
            elif op == 5:
                expected = external_call["acosf", Float32](v)
            else:
                expected = external_call["atanf", Float32](v)
            var got = actual.float32().value(i)
            if expected != expected:
                assert_true(got != got)
            elif expected == 0 or abs(expected) > Float32.max_finite:
                assert_equal(
                    bitcast[DType.uint32](got), bitcast[DType.uint32](expected)
                )
            else:
                assert_true(
                    abs(got - expected)
                    <= Float32(3e-6) * max(Float32(1), abs(expected))
                )
    var extreme = DataFrame([Series("x", Column[Float32]([9]))])
    var outside = extreme.lazy().select(x.sin())
    with assert_raises(contains="checked CPU"):
        _ = execute_projection(outside, plan_projection(outside).value(), False)
    var wide = DataFrame([Series("x", Column[Float64]([1]))])
    assert_true(not plan_projection(wide.lazy().select(x.cos())))


# requires: metal
def test_metal_tangent_checked_poles_and_inverse_subnormals() raises:
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var x = col("x")
    var tiny = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    [
                        bitcast[DType.float32](UInt32(1)),
                        bitcast[DType.float32](UInt32(0x8000_0001)),
                    ]
                ),
            )
        ]
    )
    for expr in [x.tan(), x.arcsin(), x.arccos(), x.arctan()]:
        var query = tiny.lazy().select(expr)
        var plan = plan_projection(query)
        assert_true(Bool(plan))
        with assert_raises(contains="checked CPU"):
            _ = execute_projection(query, plan.value(), False)
    for v in [
        Float32(1.5707963267948966),
        Float32(-4.71238898038469),
        Float32(8),
        Float32(9),
    ]:
        var near = DataFrame([Series("x", Column[Float32]([v]))])
        var query = near.lazy().select(x.tan())
        with assert_raises(contains="checked CPU"):
            _ = execute_projection(query, plan_projection(query).value(), False)
    var angles = List[Float32]()
    for i in range(-5120, 5121):
        angles.append(Float32(i) / 4096)
    var regular = DataFrame([Series("x", Column[Float32](angles^))])
    var tangent = regular.lazy().select(x.tan().alias("t"))
    var actual = execute_projection(
        tangent, plan_projection(tangent).value(), False
    )[0].column("t")
    var expected = tangent.collect(engine="cpu").column("t")
    for i in range(regular.height()):
        var want = expected.float32().value(i)
        var got = actual.float32().value(i)
        assert_true(
            abs(got - want) <= Float32(3e-6) * max(Float32(1), abs(want))
        )
    var wide = DataFrame([Series("x", Column[Float64]([1]))])
    assert_true(not plan_projection(wide.lazy().select(x.arctan())))


# requires: metal
def test_metal_float32_hyperbolic_projection_domains_and_edges() raises:
    from std.math import nan, inf
    from std.ffi import external_call
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Float32](
        [
            Float32(0),
            Float32(-0.0),
            Float32(0.25),
            Float32(-0.25),
            Float32(1),
            Float32(-1),
            Float32(2),
            Float32(-2),
            Float32(10),
            Float32(-10),
            Float32(90),
            Float32(-90),
            inf[DType.float32](),
            -inf[DType.float32](),
            nan[DType.float32](),
        ]
    )
    var frame = DataFrame([Series("x", Column[Float32](values.copy()))])
    var x = col("x")
    var expressions = [
        x.sinh(),
        x.cosh(),
        x.arcsinh(),
        x.arccosh(),
        x.arctanh(),
    ]
    for op in range(len(expressions)):
        var query = frame.lazy().select(expressions[op].alias("y"))
        var plan = plan_projection(query)
        assert_true(Bool(plan))
        var actual = execute_projection(query, plan.value(), True)[0].column(
            "y"
        )
        for i in range(len(values)):
            var v = values[i]
            var expected: Float32
            if op == 0:
                expected = external_call["sinhf", Float32](v)
            elif op == 1:
                expected = external_call["coshf", Float32](v)
            elif op == 2:
                expected = external_call["asinhf", Float32](v)
            elif op == 3:
                expected = external_call["acoshf", Float32](v)
            else:
                expected = external_call["atanhf", Float32](v)
            var got = actual.float32().value(i)
            if expected != expected:
                assert_true(got != got)
            elif (
                expected == 0
                or expected == inf[DType.float32]()
                or expected == -inf[DType.float32]()
            ):
                assert_equal(
                    bitcast[DType.uint32](got), bitcast[DType.uint32](expected)
                )
            else:
                assert_true(
                    abs(got - expected)
                    <= Float32(3e-6) * max(Float32(1), abs(expected))
                )


# requires: metal
def test_metal_cube_roots_across_normal_exponents_and_signed_edges() raises:
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Float32]()
    for exponent in range(1, 255):
        for mantissa in [
            0,
            1,
            0x100000,
            0x330000,
            0x400000,
            0x610000,
            0x780000,
            0x7FFFFF,
        ]:
            var bits = UInt32(exponent << 23) | UInt32(mantissa)
            values.append(bitcast[DType.float32](bits))
            values.append(bitcast[DType.float32](bits | 0x8000_0000))
    var frame = DataFrame([Series("x", Column[Float32](values^))])
    var query = frame.lazy().select(col("x").cbrt())
    var plan = plan_projection(query)
    assert_true(Bool(plan))
    var result = (
        execute_projection(query, plan.value(), False)[0].column("x").float32()
    )
    var expected = query.collect(engine="cpu").column("x").float32()
    for row in range(frame.height()):
        var want = expected.value(row)
        var got = result.value(row)
        assert_true(abs(got - want) <= Float32(6e-7) * abs(want))
    var edges = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    [
                        0.0,
                        bitcast[DType.float32](UInt32(0x8000_0000)),
                        bitcast[DType.float32](UInt32(0x7F80_0000)),
                        bitcast[DType.float32](UInt32(0xFF80_0000)),
                        8,
                    ],
                    [True, True, True, True, False],
                ),
            )
        ]
    )
    var boundary = edges.lazy().select(col("x").cbrt())
    var actual = execute_projection(
        boundary, plan_projection(boundary).value(), False
    )[0].column("x")
    assert_equal(actual.null_count(), 1)
    for i in range(4):
        assert_equal(
            bitcast[DType.uint32](actual.float32().value(i)),
            bitcast[DType.uint32](edges.column("x").float32().value(i)),
        )


# requires: metal
def test_metal_cube_roots_and_cotangent_guard_domains() raises:
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var angles = List[Float32]()
    for i in range(2049):
        var v = Float32(0.3) + Float32(i) / 2048
        angles.append(v)
        angles.append(-v)
    var frame = DataFrame([Series("x", Column[Float32](angles^))])
    var query = frame.lazy().select(col("x").cot())
    var actual = (
        execute_projection(query, plan_projection(query).value(), False)[0]
        .column("x")
        .float32()
    )
    var expected = query.collect(engine="cpu").column("x").float32()
    for row in range(frame.height()):
        var want = expected.value(row)
        assert_true(
            abs(actual.value(row) - want)
            <= Float32(3e-6) * max(Float32(1), abs(want))
        )
    var tiny = DataFrame(
        [Series("x", Column[Float32]([bitcast[DType.float32](UInt32(1))]))]
    )
    for expr in [col("x").cbrt(), col("x").cot()]:
        var unsafe_query = tiny.lazy().select(expr)
        with assert_raises(contains="checked CPU"):
            _ = execute_projection(
                unsafe_query, plan_projection(unsafe_query).value(), False
            )
    for angle in [Float32(1.57), Float32(3.14), Float32(9)]:
        var near = DataFrame([Series("x", Column[Float32]([angle]))])
        var rejected = near.lazy().select(col("x").cot())
        with assert_raises(contains="checked CPU"):
            _ = execute_projection(
                rejected, plan_projection(rejected).value(), False
            )


# requires: metal
def test_metal_log_bases_adjacent_to_one() raises:
    from std.math import isinf, isnan
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var values = List[Float32]()
    var valid = List[Bool]()
    for raw in [
        0,
        0x80000000,
        0x7F800000,
        0xFF800000,
        0x7FC00001,
        0xBF800000,
        0x00800000,
        0x7F7FFFFF,
    ]:
        values.append(bitcast[DType.float32](UInt32(raw)))
        valid.append(True)
    for i in range(-2048, 2049):
        values.append(bitcast[DType.float32](UInt32(0x3F800000 + i)))
        valid.append(i % 31 != 1)
    var frame = DataFrame([Series("x", Column[Float32](values^, valid))])
    var x = col("x")
    for base in [
        0.9375,
        0.9999999403953552,
        0.999999999,
        1.000000001,
        1.0000001192092896,
        1.0625,
    ]:
        var query = frame.lazy().select(x.log(base))
        assert_true(Bool(plan_projection(query)))
        var expected = query.collect(engine="cpu").column("x").float32()
        var result = query.profile(accelerator=runtime)
        var actual = result[0].column("x").float32()
        var last = result[1].height() - 1
        assert_equal(result[1].item(last, "result_device").string(), "metal")
        assert_true(result[1].item(last, "gpu_completed_launches").int64() > 0)
        for row in range(len(expected)):
            assert_equal(actual.is_valid(row), expected.is_valid(row))
            if not expected.is_valid(row):
                continue
            var want = expected.value(row)
            var got = actual.value(row)
            if isnan(want):
                assert_true(isnan(got))
            elif isinf(want) or want == 0:
                assert_equal(
                    bitcast[DType.uint32](got), bitcast[DType.uint32](want)
                )
            else:
                assert_true(
                    abs(got - want)
                    <= Float32(3e-6) * max(Float32(1), abs(want))
                )
    assert_true(not plan_projection(frame.lazy().select(x.log(1.0))))
    # The zero-denominator path can classify even subnormal inputs
    # without evaluating their logarithms on Metal.
    var tiny = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    [
                        bitcast[DType.float32](UInt32(1)),
                        bitcast[DType.float32](UInt32(0x007FFFFF)),
                        bitcast[DType.float32](UInt32(0x80000001)),
                    ]
                ),
            )
        ]
    )
    var rounded = tiny.lazy().select(x.log(1.000000001))
    var got = (
        execute_projection(rounded, plan_projection(rounded).value(), False)[0]
        .column("x")
        .float32()
    )
    assert_equal(bitcast[DType.uint32](got.value(0)), UInt32(0xFF800000))
    assert_equal(bitcast[DType.uint32](got.value(1)), UInt32(0xFF800000))
    assert_true(isnan(got.value(2)))
