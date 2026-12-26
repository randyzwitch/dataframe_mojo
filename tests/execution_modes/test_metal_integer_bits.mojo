"""Count integer bits at their input width and preserve nulls."""
# contract-group: execution.backends
from std.sys import size_of
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import DataFrame, Series, Column, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.integer_bits import (
    plan_bit_counts,
    execute_bit_counts,
    WIDTHS,
)


# requires: metal
def test_metal_integer_bit_counts_all_widths_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var x = col("x")
    var exprs = [
        x.bitwise_count_ones(),
        x.bitwise_count_zeros(),
        x.bitwise_leading_ones(),
        x.bitwise_leading_zeros(),
        x.bitwise_trailing_ones(),
        x.bitwise_trailing_zeros(),
    ]
    comptime for j in range(len(WIDTHS)):
        comptime D = WIDTHS[j]
        var w = UInt32(size_of[Scalar[D]]() * 8)
        var valid: List[Bool] = [True, True, True, False]
        var input = Series(
            "x",
            Column[Scalar[D]](
                [0, 0, ~Scalar[D](0), 12, 7], [True, True, True, True, False]
            ),
        ).slice(1, 4)
        var frame = DataFrame([input^])
        var zero: List[UInt32] = [0, w, 0, w, 0, w]
        var ones: List[UInt32] = [w, 0, w, 0, w, 0]
        var twelve: List[UInt32] = [2, w - 2, 0, w - 4, 0, 2]
        for i in range(len(exprs)):
            var query = frame.lazy().select(exprs[i].alias("bits"))
            if i == 0:
                var routed = query.profile(accelerator=require_metal())
                ref report = routed[1]
                var last = report.height() - 1
                assert_true(report.item(last, "result_used").bool())
                assert_true(
                    report.item(last, "result_device").string() == "metal"
                )
                assert_true(
                    report.item(last, "gpu_completed_launches").int64() > 0
                )
            var accepted = plan_bit_counts(query)
            assert_true(Bool(accepted))
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            var actual = execute_bit_counts(
                query, accepted.value(), i % 2 == 0
            )[0].copy()
            assert_equal(obs[].completed_launches.load(), Int64(1))
            var expected = Series(
                "bits", Column[UInt32]([zero[i], ones[i], twelve[i], 0], valid)
            )
            assert_true(actual.column("bits").equals(expected))
            assert_true(actual.equals(query.collect(engine="cpu")))
    var floats = DataFrame([Series("x", Column[Float32]([1]))])
    assert_true(
        not plan_bit_counts(floats.lazy().select(x.bitwise_count_ones()))
    )
    var fixed = DataFrame([Series("x", Column[Int32]([1, 2]))])
    var limited = fixed.lazy().select(x.bitwise_count_zeros())
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_bit_counts(limited, plan_bit_counts(limited).value())


# requires: metal
def test_metal_bitwise_literal_masks_shifts_and_null_slices() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe import lit

    _ = require_metal()
    var x = col("x")
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int8](
                    [42, -128, -1, 1, 7, 127, 8],
                    [True, True, True, True, False, True, True],
                ),
            )
        ]
    ).slice(1, 5)
    var valid: List[Bool] = [True, True, True, False, True]
    var queries = [
        x.shift_left(lit(1)),
        x.shift_right(lit(1)),
        x << lit(8),
        x >> lit(Int64.max),
        x & lit(Int8(15)),
        lit(Int8(3)) | x,
        x.xor(lit(Int8(7))),
        ~x,
    ]
    var expected: List[List[Int8]] = [
        [0, -2, 2, 0, -2],
        [-64, -1, 0, 0, 63],
        [0, 0, 0, 0, 0],
        [-1, -1, 0, 0, 0],
        [0, 15, 1, 0, 15],
        [-125, -1, 3, 0, 127],
        [-121, -8, 6, 0, 120],
        [127, 0, -2, 0, -128],
    ]
    for i in range(len(queries)):
        var q = frame.lazy().select(queries[i].alias("b"))
        var plan = plan_bit_counts(q)
        assert_true(Bool(plan))
        var out = execute_bit_counts(q, plan.value(), i % 2 == 0)
        var want = DataFrame(
            [Series("b", Column[Int8](expected[i].copy(), valid))]
        )
        assert_true(out[0].equals(want))
        assert_true(out[0].equals(q.collect(engine="cpu")))
    # Default Int64 masks promote even if they fit within the input width.
    var promoted = [x & lit(15), lit(3) | x, x.xor(lit(7)), x & lit(128)]
    var wide_answers: List[List[Int64]] = [
        [0, 15, 1, 0, 15],
        [-125, -1, 3, 0, 127],
        [-121, -8, 6, 0, 120],
        [128, 128, 0, 0, 0],
    ]
    for i in range(len(promoted)):
        var q = frame.lazy().select(promoted[i].alias("b"))
        var plan = plan_bit_counts(q)
        assert_true(Bool(plan))
        var out = execute_bit_counts(q, plan.value(), False)
        var want = DataFrame(
            [Series("b", Column[Int64](wide_answers[i].copy(), valid))]
        )
        assert_true(out[0].equals(want))
        assert_true(out[0].equals(q.collect(engine="cpu")))
    for rejected in [
        x << lit(-1),
        x.xor(lit(Int32(1))),
        lit(1) >> x,
    ]:
        assert_true(not plan_bit_counts(frame.lazy().select(rejected)))


# requires: metal
def test_metal_bitwise_literals_preserve_unsigned_extremes() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe import lit

    _ = require_metal()
    var x = col("x")
    var high = UInt64(1) << 63
    var values = Series("x", Column[UInt64]([0, 1, high, UInt64.max]))
    var source = DataFrame(
        [Series._from_chunks([values.slice(0, 1), values.slice(1, 3)])]
    )
    var q = source.lazy().select(x.shift_right(lit(63)).alias("b"))
    var actual = execute_bit_counts(q, plan_bit_counts(q).value())
    assert_true(
        actual[0].equals(DataFrame([Series("b", Column[UInt64]([0, 0, 1, 1]))]))
    )
    for expr in [
        x.shift_left(lit(63)),
        x >> lit(0),
        x >> lit(64),
        x ^ lit(UInt64(5)),
        lit(UInt64(3)) & x,
        ~x,
    ]:
        var query = source.lazy().select(expr.alias("b"))
        var plan = plan_bit_counts(query)
        assert_true(Bool(plan))
        var answer = execute_bit_counts(query, plan.value(), False)
        assert_true(answer[0].equals(query.collect(engine="cpu")))
    for unsupported in [x ^ lit(5), lit(3) & x]:
        var q = source.lazy().select(unsupported.alias("b"))
        assert_true(not plan_bit_counts(q))
        with assert_raises(contains="at most 64 bits"):
            _ = q.collect(engine="cpu")
    var empty = source.slice(0, 0)
    var empty_q = empty.lazy().select((x | lit(UInt64(3))).alias("b"))
    var zero = execute_bit_counts(empty_q, plan_bit_counts(empty_q).value())
    assert_true(zero[0].equals(empty_q.collect(engine="cpu")))


# requires: metal
def test_metal_bitwise_reductions_combine_nullable_chunks_and_empty() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = 70001
    var values = List[Int16]()
    var valid = List[Bool]()
    var both = Int16(-1)
    var either = Int16(0)
    var parity = Int16(0)
    for i in range(n):
        var value = Int16(i % 4093 - 101)
        var present = i % 9 != 1 and (i < 9 or i > 99)
        values.append(value)
        valid.append(present)
        if present and i >= 7:
            both &= value
            either |= value
            parity ^= value
    var x = col("x")
    var series = Series("x", Column[Int16](values^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    series.slice(7, 2),
                    series.slice(9, 91),
                    series.slice(100, n - 100),
                ]
            )
        ]
    )
    var exprs = [x.bitwise_and(), x.bitwise_or(), x.bitwise_xor()]
    var answers = [both, either, parity]
    for j in range(3):
        var expr = exprs[j].alias("r")
        var query = frame.lazy().select(expr)
        var plan = plan_bit_counts(query)
        assert_true(Bool(plan))
        var expected = DataFrame([Series("r", Column[Int16]([answers[j]]))])
        for mapped in [True, False]:
            var result = execute_bit_counts(query, plan.value(), mapped)
            assert_true(result[0].equals(expected))
        assert_true(expected.equals(query.collect(engine="cpu")))
        for size in [0, 91]:
            var none = frame.slice(2, size)
            var missing = none.lazy().select(expr)
            var result = execute_bit_counts(
                missing, plan_bit_counts(missing).value()
            )
            var want = DataFrame([Series("r", Column[Int16]([0], [False]))])
            assert_true(result[0].equals(want))
            assert_true(result[0].equals(missing.collect(engine="cpu")))
