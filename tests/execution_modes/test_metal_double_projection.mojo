"""Exact Float64 arithmetic with direct integer-backed Metal projections."""
# contract-group: execution.backends
from std.math import isnan
from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.double_projection import (
    double_projection_key,
    execute_double_projection,
    plan_double_projection,
)
from tests.support.metal_outcomes import require_metal


def _check_binary64(actual: DataFrame, expected: DataFrame) raises:
    assert_equal(actual.columns(), expected.columns())
    assert_equal(actual.height(), expected.height())
    var a = actual.column("answer").float64()
    var e = expected.column("answer").float64()
    for i in range(len(e)):
        assert_equal(a.is_valid(i), e.is_valid(i))
        if not e.is_valid(i):
            continue
        if isnan(e.value(i)):
            assert_true(isnan(a.value(i)))
        else:
            assert_equal(
                bitcast[DType.uint64](a.value(i)),
                bitcast[DType.uint64](e.value(i)),
            )


# requires: metal
def test_metal_binary64_projection_values_and_chunk_alignment() raises:
    var runtime = require_metal()
    var raw: List[UInt64] = [
        0,
        1,
        2,
        0x000FFFFFFFFFFFFF,
        0x0010000000000000,
        0x3FDFFFFFFFFFFFFF,
        0x3FE0000000000000,
        0x3FE0000000000001,
        0x3FF0000000000000,
        0x3FF8000000000000,
        0x4004000000000000,
        0x432FFFFFFFFFFFFF,
        0x4330000000000000,
        0x7FEFFFFFFFFFFFFF,
        0x7FF0000000000000,
        0x7FF800000000005A,
        0x7FF0000000000001,
    ]
    var half = len(raw)
    for i in range(half):
        raw.append(raw[i] | UInt64(0x8000000000000000))
    var av = List[Float64]()
    var bv = List[Float64]()
    var va = List[Bool]()
    var vb = List[Bool]()
    for a in raw:
        for b in raw:
            av.append(bitcast[DType.float64](a))
            bv.append(bitcast[DType.float64](b))
            va.append(True)
            vb.append(True)
    for i in range(137):
        av.append(Float64(i) * 0.125)
        bv.append(-Float64(i) * 0.25)
        va.append(i % 3 != 0)
        vb.append(i % 5 != 0)
    var a = Series("a", Column[Float64](av^, va))
    var b = Series("b", Column[Float64](bv^, vb))
    var frame = DataFrame(
        [
            Series._from_chunks([a.slice(0, 93), a.slice(93, len(a) - 93)]),
            Series._from_chunks(
                [b.slice(0, 1217), b.slice(1217, len(b) - 1217)]
            ),
        ]
    )
    var x = col("a")
    var y = col("b")
    for op in [
        x + y,
        x - y,
        y - x,
        x + x,
        x * y,
        y / x,
        x / y,
        x * x,
        x / x,
        -x,
        x.abs(),
        x.sign(),
        x.floor(),
        x.ceil(),
        x.truncate(),
        x.round(),
        x.sqrt(),
        x.abs().sqrt(),
        (x - y).abs().sqrt(),
    ]:
        var q = frame.lazy().select(op.alias("answer"))
        assert_true(plan_double_projection(q))
        var cpu = q.collect(engine="cpu")
        for mapped in [False, True]:
            _check_binary64(execute_double_projection(q, mapped)[0], cpu)
        var result = q.profile(accelerator=runtime)
        _check_binary64(result[0], cpu)
        var last = result[1].height() - 1
        assert_equal(result[1].item(last, "result_device").string(), "metal")
        assert_true(result[1].item(last, "gpu_completed_launches").int64() > 0)

    for op in [
        (x + 0.0) == y,
        (x + 0.0) != y,
        (x + 0.0) > y,
        (x + 0.0) >= y,
        (x + 0.0) < y,
        (x + 0.0) <= y,
        (x - y).abs() <= 0.5,
        (x / y) > 1.0,
        x.abs() < y.abs(),
        x.is_close(y),
        x.is_close(y, nans_equal=True),
        x.is_close(y, abs_tol=bitcast[DType.float64](UInt64(1)), rel_tol=0),
        x.is_close(
            y, abs_tol=bitcast[DType.float64](UInt64(0x7FF0000000000000))
        ),
        (x - y).is_close(x + y, abs_tol=0.5, rel_tol=0.25),
        x.abs().is_close(y.abs(), rel_tol=0.5),
    ]:
        var q = frame.lazy().select(op.alias("answer"))
        var cpu = q.collect(engine="cpu")
        assert_true(plan_double_projection(q))
        for mapped in [False, True]:
            assert_true(execute_double_projection(q, mapped)[0].equals(cpu))


# requires: metal
def test_metal_binary64_comparison_placement_and_budget() raises:
    var runtime = require_metal()
    var n = 65539
    var frame = DataFrame(
        [
            Series("x", Column[Float64](List[Float64](length=n, fill=1.5))),
            Series("y", Column[Float64](List[Float64](length=n, fill=1.375))),
        ]
    )
    var x = col("x")
    var y = col("y")
    assert_true(
        not plan_double_projection(
            frame.lazy().select(x.is_close(y, rel_tol=1.0))
        )
    )
    assert_true(
        not plan_double_projection(
            frame.lazy().select(x.is_close(y, abs_tol=-1.0))
        )
    )
    assert_true(
        double_projection_key(frame.lazy().select(x.is_close(y)))
        != double_projection_key(
            frame.lazy().select(x.is_close(y, nans_equal=True))
        )
    )
    var op = ((x - y).abs() <= 0.125).alias("near")
    var q = frame.lazy().select(op)
    var cpu = q.collect(engine="cpu")
    var result = q.profile(accelerator=runtime)
    assert_true(result[0].equals(cpu))
    assert_true(result[0].item(0, "near").bool())
    var last = result[1].height() - 1
    assert_equal(result[1].item(last, "result_device").string(), "metal")
    assert_equal(
        result[1].item(last, "gpu_completed_launches").int64(), Int64(2)
    )
    var obs = ArcPointer(DeviceObservation())
    q._plan._device_observation = obs
    # Six instructions of two words each, reserved on both sides.
    q._plan._device_memory_limit = 192 + 20 * 4096
    assert_true(execute_double_projection(q)[0].equals(cpu))
    assert_equal(obs[].completed_launches.load(), Int64(17))
    assert_equal(obs[].download_bytes.load(), Int64(n))
    assert_true(obs[].peak_reserved_bytes.load() <= 192 + 20 * 4096)
    q._plan._device_memory_limit = 192
    with assert_raises(contains="budget"):
        _ = execute_double_projection(q)
    assert_true(q.collect(accelerator=runtime).equals(cpu))
    q._plan._device_memory_limit = -1
    assert_true(execute_double_projection(q)[0].equals(cpu))
    var empty = frame.slice(0, 0).lazy().select(op)
    assert_true(
        execute_double_projection(empty)[0].equals(empty.collect(engine="cpu"))
    )
    assert_true(not plan_double_projection(frame.lazy().select(x < y)))
    assert_true(
        not plan_double_projection(frame.lazy().select((x < y) == (x > y)))
    )
    assert_true(
        double_projection_key(q)
        != double_projection_key(frame.lazy().select((x - y).abs() < 0.125))
    )


# requires: metal
def test_metal_binary64_close_tolerance_neighbors() raises:
    var runtime = require_metal()
    var below = bitcast[DType.float64](UInt64(0x3FBFFFFFFFFFFFFF))
    var above = bitcast[DType.float64](UInt64(0x3FC0000000000001))
    var frame = DataFrame(
        [
            Series("x", Column[Float64]([1.0, 0.0, -0.0, -1.0])),
            Series("y", Column[Float64]([0.875, -0.125, 0.125, -0.875])),
        ]
    )
    var x = col("x")
    var y = col("y")
    for tol in [below, 0.125, above]:
        for op in [
            x.is_close(y, abs_tol=tol, rel_tol=0),
            x.is_close(y, abs_tol=-0.0, rel_tol=tol),
        ]:
            var q = frame.lazy().select(op.alias("near"))
            var cpu = q.collect(engine="cpu")
            var result = q.profile(accelerator=runtime)
            assert_true(result[0].equals(cpu))
            assert_equal(result[0].item(0, "near").bool(), tol >= 0.125)
            var last = result[1].height() - 1
            assert_equal(
                result[1].item(last, "result_device").string(), "metal"
            )
            assert_equal(
                result[1].item(last, "download_bytes").int64(), Int64(4)
            )
            q._plan._device_memory_limit = 128
            with assert_raises(contains="budget"):
                _ = execute_double_projection(q)
            assert_true(q.collect(accelerator=runtime).equals(cpu))


# requires: metal
def test_metal_binary64_projection_memory_and_limits() raises:
    var runtime = require_metal()
    var n = 65539
    var frame = DataFrame(
        [
            Series("a", Column[Float64](List[Float64](length=n, fill=1.5))),
            Series("b", Column[Float64](List[Float64](length=n, fill=-0.125))),
        ]
    )
    var x = col("a")
    var y = col("b")
    var q = frame.lazy().select((x - y).alias("answer"))
    var want = q.collect(engine="cpu")
    var obs = ArcPointer(DeviceObservation())
    q._plan._device_observation = obs
    q._plan._device_memory_limit = 34 * 4096
    _check_binary64(execute_double_projection(q)[0], want)
    assert_equal(obs[].completed_launches.load(), Int64(17))
    assert_equal(obs[].download_bytes.load(), Int64(8 * n))
    assert_true(obs[].peak_reserved_bytes.load() <= 34 * 4096)
    q._plan._device_memory_limit = 31
    with assert_raises(contains="budget"):
        _ = execute_double_projection(q, False)
    _check_binary64(q.collect(accelerator=runtime), want)
    q._plan._device_memory_limit = -1
    _check_binary64(execute_double_projection(q)[0], want)
    var empty = frame.slice(0, 0).lazy().select((x + y).alias("answer"))
    _check_binary64(
        execute_double_projection(empty)[0], empty.collect(engine="cpu")
    )
    var plus = frame.lazy().select(x + y)
    var shared = frame.lazy().select(x + x)
    assert_true(double_projection_key(q) != double_projection_key(plus))
    assert_true(double_projection_key(shared) != double_projection_key(plus))
    for op in [
        x.round(2),
        x.sum(),
        x.log(10.0).floor(),
        x.log1p() > 0.0,
        (x + y).log(),
        x.log().abs() + 1.0,
        x.log().log1p(),
        x.abs().log() > 0.0,
        x.log() > 0,
    ]:
        assert_true(not plan_double_projection(frame.lazy().select(op)))


# requires: metal
def test_metal_binary64_product_quotient_all_exponents() raises:
    _ = require_metal()
    var left = List[Float64]()
    var right = List[Float64]()
    var tails: List[UInt64] = [0, 1, 0x0008000000000000, 0x000FFFFFFFFFFFFF]
    # Hit the bottom and top of each exponent bin. Products and quotients
    # straddle ties, subnormal boundaries and the largest finite number.
    for exponent in range(1, 2047):
        for tail in tails:
            var bits = (UInt64(exponent) << 52) | tail
            for factor in [0.5, 1.0, 2.5, 3.0, 0.75]:
                left.append(bitcast[DType.float64](bits))
                right.append(Float64(factor))
    var frame = DataFrame(
        [
            Series("x", Column[Float64](left^)),
            Series("y", Column[Float64](right^)),
        ]
    )
    var x = col("x")
    var y = col("y")
    for op in [x * y, x / y, y / x, x * x]:
        var q = frame.lazy().select(op.alias("answer"))
        _check_binary64(
            execute_double_projection(q)[0], q.collect(engine="cpu")
        )


# requires: metal
def test_metal_binary64_fused_program_placement_and_replay() raises:
    var runtime = require_metal()
    var a = Series(
        "a",
        Column[Float64](
            [9, -0.0, 0.125, -2.5, 3.75, 2.0e-300, 8.0e200, 1.0],
            [True, True, True, True, False, True, True, True],
        ),
    )
    var b = Series(
        "b",
        Column[Float64](
            [7, 0, 5, 2.5, 0, 4, 2e200, 0.125],
            [True, True, False, True, True, True, True, True],
        ),
    )
    var frame = DataFrame([a.slice(1, 7), b.slice(1, 7)])
    var x = col("a")
    var y = col("b")
    for op in [
        (x - 1.25) / 0.5,
        (x - y) / (x + y),
        (x * 2.0 + y * 0.25).abs(),
        1.0 / x,
        0.5 - x,
        (x + y).sign(),
        (x * 0.125).round(),
        x.abs().ceil(),
    ]:
        var q = frame.lazy().select(op.alias("answer"))
        assert_true(plan_double_projection(q))
        var cpu = q.collect(engine="cpu")
        var observed = ArcPointer(DeviceObservation())
        q._plan._device_observation = observed
        _check_binary64(execute_double_projection(q, False)[0], cpu)
        assert_equal(observed[].completed_launches.load(), Int64(1))
        assert_equal(observed[].download_bytes.load(), Int64(56))
        var result = q.profile(accelerator=runtime)
        _check_binary64(result[0], cpu)
        var last = result[1].height() - 1
        assert_equal(result[1].item(last, "result_device").string(), "metal")
        assert_equal(
            result[1].item(last, "gpu_completed_launches").int64(), Int64(1)
        )
        q._plan._device_memory_limit = 64
        with assert_raises(contains="budget"):
            _ = execute_double_projection(q)
        _check_binary64(q.collect(accelerator=runtime), cpu)
    var z = col("c")
    var wide = DataFrame([a.copy(), b.copy(), b.rename("c")])
    assert_true(not plan_double_projection(wide.lazy().select((x + y) / z)))
    var deep = x.copy()
    for _ in range(8):
        deep = x + deep
    assert_true(not plan_double_projection(frame.lazy().select(deep)))
    var long_expr = x.copy()
    for _ in range(31):
        long_expr = long_expr.abs()
    assert_true(not plan_double_projection(frame.lazy().select(long_expr)))
    assert_true(
        double_projection_key(frame.lazy().select(x - 0.5))
        != double_projection_key(frame.lazy().select(0.5 - x))
    )


# requires: metal
def test_metal_binary64_intermediates_round_before_addition() raises:
    _ = require_metal()
    var high = bitcast[DType.float64](UInt64(0x7FEFFFFFFFFFFFFF))
    var neg_inf = bitcast[DType.float64](UInt64(0xFFF0000000000000))
    var frame = DataFrame(
        [
            Series("a", Column[Float64]([high, high])),
            Series("b", Column[Float64]([neg_inf, -high])),
        ]
    )
    # The first product overflows before the addition. Contracting this
    # expression into a scalar multiply-add would change the first result.
    var q = frame.lazy().select(
        (col("a") * 2.0 + col("b") * 0.25).abs().alias("answer")
    )
    var cpu = q.collect(engine="cpu")
    assert_true(isnan(cpu.column("answer").float64().value(0)))
    _check_binary64(execute_double_projection(q)[0], cpu)


# requires: metal
def test_metal_binary64_packed_validity_slices_and_null_payloads() raises:
    _ = require_metal()
    var av = List[Float64]()
    var bv = List[Float64]()
    var va = List[Bool]()
    var vb = List[Bool]()
    for i in range(144):
        av.append(Float64(i + 1))
        bv.append(Float64(i + 1))
        va.append(i % 3 != 0)
        vb.append(i % 5 != 0)
    var a = Series("a", Column[Float64](av^, va))
    var b = Series("b", Column[Float64](bv^, vb))
    var x = col("a")
    var y = col("b")
    for start in range(8):
        var n = 129 + start
        var frame = DataFrame([a.slice(start, n), b.slice(7 - start, n)])
        var sum_query = frame.lazy().select((x + y).alias("value"))
        var bool_query = frame.lazy().select(
            x.is_close(y, abs_tol=8).alias("near")
        )
        var values = (
            execute_double_projection(sum_query)[0].column("value").float64()
        )
        var flags = (
            execute_double_projection(bool_query)[0].column("near").bool()
        )
        for i in range(n):
            var valid = (start + i) % 3 != 0 and (7 - start + i) % 5 != 0
            assert_equal(values.is_valid(i), valid)
            assert_equal(flags.is_valid(i), valid)
            assert_equal(flags._get(i), valid)
            assert_equal(
                values._get(i), Float64(2 * i + 9) if valid else Float64(0)
            )
    var clean = DataFrame([Series("a", Column[Float64]([1, 2, 3]))])
    var vals = (
        execute_double_projection(clean.lazy().select(x + x))[0]
        .column("a")
        .float64()
    )
    var mask = (
        execute_double_projection(clean.lazy().select(x.is_close(x)))[0]
        .column("a")
        .bool()
    )
    assert_equal(len(vals._bits[]), 0)
    assert_equal(len(mask._bits[]), 0)


# requires: metal
def test_metal_binary64_filter_order_chunks_nulls_and_empty_results() raises:
    var runtime = require_metal()
    var a = Series(
        "a",
        Column[Float64](
            [2.0, 8, 1, -0.0, 2.0, -7, -1, 0.0, -3],
            [True, False, True, True, True, True, True, True, True],
        ),
    )
    var b = Series(
        "b",
        Column[Float64](
            [9.0, 8.0, 1.125, 0, 1.75, -7, 1, 0, 3],
            [True, True, True, True, True, False, True, True, True],
        ),
    )
    var frame = DataFrame(
        [
            Series._from_chunks([a.slice(1, 3), a.slice(4, 5)]),
            Series._from_chunks([b.slice(1, 5), b.slice(6, 3)]),
            Series(
                "row",
                Column[String](
                    ["missing", "a", "b", "skip", "null", "c", "d", "e"]
                ),
            ),
        ]
    )
    var x = col("a")
    var y = col("b")
    for predicate in [
        (x - y).abs() <= 0.125,
        x.is_close(y, abs_tol=0.125),
        x.abs() == y.abs(),
        (x - y).abs() < 0.0,
    ]:
        var q = frame.lazy().filter(predicate)
        assert_true(plan_double_projection(q))
        assert_true(
            double_projection_key(q)
            != double_projection_key(frame.lazy().select(predicate))
        )
        var cpu = q.collect(engine="cpu")
        var observed = ArcPointer(DeviceObservation())
        q._plan._device_observation = observed
        assert_true(execute_double_projection(q, False)[0].equals(cpu))
        assert_equal(observed[].completed_launches.load(), Int64(3))
        assert_equal(observed[].download_bytes.load(), Int64(8))
        var result = q.profile(accelerator=runtime)
        assert_true(result[0].equals(cpu))
        var last = result[1].height() - 1
        assert_equal(result[1].item(last, "result_device").string(), "metal")
        assert_true(result[1].item(last, "gpu_completed_launches").int64() > 0)
        q._plan._device_memory_limit = 64
        with assert_raises(contains="budget"):
            _ = execute_double_projection(q)
        assert_true(q.collect(accelerator=runtime).equals(cpu))
        var empty = frame.slice(0, 0).lazy().filter(predicate)
        assert_true(
            execute_double_projection(empty)[0].equals(frame.slice(0, 0))
        )
    var near_rows = frame.lazy().filter((x - y).abs() <= 0.125)
    var rows = execute_double_projection(near_rows)[0].copy()
    assert_equal(rows.height(), 3)
    assert_equal(rows.item(0, "row").string(), "a")
    assert_equal(rows.item(1, "row").string(), "b")
    assert_equal(rows.item(2, "row").string(), "d")
    assert_true(not plan_double_projection(frame.lazy().filter(x - y)))


# requires: metal
def test_metal_binary64_classification_after_arithmetic() raises:
    var runtime = require_metal()
    var raw: List[UInt64] = [
        0,
        1,
        0x000FFFFFFFFFFFFF,
        0x0010000000000000,
        0x3FF0000000000000,
        0x7FEFFFFFFFFFFFFF,
        0x7FF0000000000000,
        0x7FF0000000000001,
        0x7FF800000000005A,
    ]
    var values = List[Float64]()
    var valid = List[Bool]()
    var rows = List[Int64]()
    for sign in [False, True]:
        for word in raw:
            rows.append(Int64(len(rows)))
            values.append(bitcast[DType.float64](word | (UInt64(sign) << 63)))
            valid.append(True)
    rows.append(Int64(len(rows)))
    values.append(0)
    valid.append(False)
    var source = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [source.slice(0, 7), source.slice(7, len(source) - 7)]
            ),
            Series("id", Column[Int64](rows^)),
        ]
    )
    var x = col("x")
    for value in [x.copy(), x / x, x * 2.0]:
        for flag in [
            value.is_nan(),
            value.is_not_nan(),
            value.is_finite(),
            value.is_infinite(),
        ]:
            var q = frame.lazy().select(flag.alias("hit"))
            assert_true(plan_double_projection(q))
            var cpu = q.collect(engine="cpu")
            assert_true(not cpu.column("hit").bool().is_valid(18))
            var result = q.profile(accelerator=runtime)
            assert_true(result[0].equals(cpu))
            var last = result[1].height() - 1
            assert_equal(
                result[1].item(last, "result_device").string(), "metal"
            )
            assert_true(
                result[1].item(last, "gpu_completed_launches").int64() > 0
            )
            var filtered = frame.lazy().filter(flag)
            var selected = execute_double_projection(filtered, False)
            assert_true(
                selected[0]
                .column("id")
                .equals(filtered.collect(engine="cpu").column("id"))
            )
            q._plan._device_memory_limit = 32
            with assert_raises(contains="budget"):
                _ = execute_double_projection(q)
            assert_true(q.collect(accelerator=runtime).equals(cpu))
    var predicates = [
        x.is_nan(),
        x.is_not_nan(),
        x.is_finite(),
        x.is_infinite(),
    ]
    var counts = [4, 14, 12, 2]
    for i in range(len(predicates)):
        var q = frame.lazy().filter(predicates[i])
        assert_equal(execute_double_projection(q)[0].height(), counts[i])


# requires: metal
def test_metal_binary64_single_input_budget_uses_copied_windows() raises:
    _ = require_metal()
    var n = 65539
    var values = List[Float64](length=n + 3, fill=2.0)
    var valid = List[Bool](length=n + 3, fill=True)
    for i in range(0, n + 3, 13):
        valid[i] = False
    var source = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame([source.slice(3, n)])
    var x = col("x")
    for op in [x.is_finite(), (x / x).is_nan(), x + x]:
        var q = frame.lazy().select(op.alias("value"))
        var expected = q.collect(engine="cpu")
        var observed = ArcPointer(DeviceObservation())
        q._plan._device_observation = observed
        q._plan._device_memory_limit = 145600
        assert_true(execute_double_projection(q)[0].equals(expected))
        assert_true(observed[].completed_launches.load() > 1)
        assert_true(observed[].peak_reserved_bytes.load() <= 145600)
    var q = frame.slice(0, 7).lazy().filter(x.is_finite())
    q._plan._device_memory_limit = 256
    assert_true(execute_double_projection(q)[0].equals(q.collect(engine="cpu")))


# requires: metal
def test_metal_binary64_square_root_rounding_and_domain() raises:
    _ = require_metal()
    var data = List[Float64]()
    for e in range(2047):
        for fraction in [
            UInt64(0),
            UInt64(1),
            UInt64(0x0007FFFFFFFFFFFF),
            UInt64(0x000FFFFFFFFFFFFE),
            UInt64(0x000FFFFFFFFFFFFF),
        ]:
            data.append(bitcast[DType.float64]((UInt64(e) << 52) | fraction))
    var source = Series("x", Column[Float64](data^))
    var frame = DataFrame([source.copy()])
    var x = col("x")
    var q = frame.lazy().select(x.sqrt().alias("answer"))
    var expected = q.collect(engine="cpu")
    q._plan._device_memory_limit = 25 * 1024
    var result = execute_double_projection(q)
    _check_binary64(result[0], expected)
    var ends = DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [
                        bitcast[DType.float64](UInt64(1)),
                        2.0,
                        bitcast[DType.float64](UInt64(0x7FEFFFFFFFFFFFFF)),
                        -0.0,
                        -1.0,
                    ]
                ),
            )
        ]
    )
    var roots = (
        execute_double_projection(ends.lazy().select(x.sqrt()))[0]
        .column("x")
        .float64()
    )
    var exact: List[UInt64] = [
        0x1E60000000000000,
        0x3FF6A09E667F3BCD,
        0x5FEFFFFFFFFFFFFF,
        0x8000000000000000,
    ]
    for i in range(len(exact)):
        assert_equal(bitcast[DType.uint64](roots.value(i)), exact[i])
    assert_true(isnan(roots.value(4)))


# requires: metal
def test_metal_binary64_norm_matches_dataframe_rounding() raises:
    _ = require_metal()
    # A scalar fused multiply-add would change the root by one ulp.
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    List[Float64](length=9, fill=1.6647456403743955e-146)
                ),
            ),
            Series(
                "y",
                Column[Float64](
                    List[Float64](length=9, fill=4.384943652799071e-154)
                ),
            ),
        ]
    )
    var x = col("x")
    var y = col("y")
    var q = frame.lazy().select((x * x + y * y).sqrt().alias("answer"))
    var cpu = q.collect(engine="cpu")
    _check_binary64(execute_double_projection(q)[0], cpu)


# requires: metal
def test_metal_binary64_log_near_one_and_all_exponents() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    from std.math import isinf

    _ = require_metal()
    var runtime = MetalRuntime(memory_limit_bytes=25600)
    var values = List[Float64]()
    var valid = List[Bool]()
    var special: List[UInt64] = [
        0,
        0x8000000000000000,
        1,
        0x000FFFFFFFFFFFFF,
        0x7FEFFFFFFFFFFFFF,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FF8000000000001,
        0xBFF0000000000000,
        0x8000000000000001,
    ]
    for bits in special:
        values.append(bitcast[DType.float64](bits))
        valid.append(True)
    for e in range(2047):
        for tail in [0, 1, 0x6A09E667F3BCC, 0x6A09E667F3BCD, 0xFFFFFFFFFFFFF]:
            values.append(
                bitcast[DType.float64]((UInt64(e) << 52) | UInt64(tail))
            )
            valid.append(e % 53 != 5)
    for offset in range(-2048, 2049):
        values.append(
            bitcast[DType.float64](UInt64(0x3FF0000000000000 + offset))
        )
        valid.append(True)
    var source = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [source.slice(0, 17), source.slice(17, len(source) - 17)]
            )
        ]
    )
    var query = frame.lazy().select(col("x").log().alias("answer"))
    var expected = query.collect(engine="cpu").column("answer").float64()
    query._plan._device_memory_limit = 25 * 1024
    var observed = query.profile(accelerator=runtime)
    var last = observed[1].height() - 1
    assert_equal(observed[1].item(last, "result_device").string(), "metal")
    assert_true(observed[1].item(last, "gpu_completed_launches").int64() > 1)
    var actual = observed[0].column("answer").float64()
    for i in range(len(expected)):
        assert_equal(actual.is_valid(i), expected.is_valid(i))
        if not expected.is_valid(i):
            continue
        var want = expected.value(i)
        var got = actual.value(i)
        if isnan(want):
            assert_true(isnan(got))
            continue
        var a = bitcast[DType.uint64](want)
        var b = bitcast[DType.uint64](got)
        if isinf(want) or want == 0:
            assert_equal(a, b)
        else:
            assert_true(max(a, b) - min(a, b) <= 2)
    assert_true(
        not plan_double_projection(frame.lazy().filter(col("x").log() > 0))
    )


# requires: metal
def test_metal_binary64_logarithm_bases_and_small_increments() raises:
    from dataframe_metal.metal import MetalRuntime
    from std.math import isinf

    _ = require_metal()
    var values = List[Float64]()
    var valid = List[Bool]()
    var special: List[UInt64] = [
        0,
        0x8000000000000000,
        1,
        0x8000000000000001,
        0x000FFFFFFFFFFFFF,
        0x7FEFFFFFFFFFFFFF,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x7FF8000000000001,
        0xBFF0000000000000,
        0xBFEFFFFFFFFFFFFF,
        0xBFF0000000000001,
    ]
    for raw in special:
        values.append(bitcast[DType.float64](raw))
        valid.append(True)
    for e in range(2047):
        for tail in [0, 1, 0x6A09E667F3BCC, 0x6A09E667F3BCD, 0xFFFFFFFFFFFFF]:
            var raw = (UInt64(e) << 52) | UInt64(tail)
            values.append(bitcast[DType.float64](raw))
            valid.append(e % 47 != 7)
            if e < 1024:
                values.append(bitcast[DType.float64](raw | (UInt64(1) << 63)))
                valid.append(e % 59 != 11)
    for offset in range(-512, 513):
        for start in [0x3FF0000000000000, 0x3CA0000000000000]:
            values.append(bitcast[DType.float64](UInt64(start + offset)))
            valid.append(True)
    var source = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [source.slice(0, 19), source.slice(19, len(source) - 19)]
            )
        ]
    )
    var x = col("x")
    var near_one = bitcast[DType.float64](UInt64(0x3FF0000000000001))
    var runtime = MetalRuntime(memory_limit_bytes=25600)
    for op in [
        x.log(2.0),
        x.log10(),
        x.log(3.0),
        x.log(0.5),
        x.log(near_one),
        x.log1p(),
        x.log(10.0).abs(),
        -x.abs().log(2.0),
        (-x).log(near_one).abs(),
        -(-x).log1p().abs(),
        (-x.abs()).log1p(),
        -x.log1p(),
        (-x).abs().log().abs(),
    ]:
        var q = frame.lazy().select(op.alias("result"))
        assert_true(plan_double_projection(q))
        var expected = q.collect(engine="cpu").column("result").float64()
        var observed = q.profile(accelerator=runtime)
        var last = observed[1].height() - 1
        assert_equal(observed[1].item(last, "result_device").string(), "metal")
        assert_true(
            observed[1].item(last, "gpu_completed_launches").int64() > 2
        )
        assert_true(
            observed[1].item(last, "peak_reserved_bytes").int64() <= 25600
        )
        var actual = observed[0].column("result").float64()
        assert_equal(len(actual), len(expected))
        for i in range(len(expected)):
            assert_equal(actual.is_valid(i), expected.is_valid(i))
            if not expected.is_valid(i):
                continue
            var want = expected.value(i)
            var got = actual.value(i)
            if isnan(want):
                assert_true(isnan(got))
                continue
            var a = bitcast[DType.uint64](want)
            var b = bitcast[DType.uint64](got)
            if isinf(want) or want == 0:
                assert_equal(a, b)
            elif max(a, b) - min(a, b) > 2:
                raise Error(
                    "Logarithm mismatch at ",
                    i,
                    " in ",
                    double_projection_key(q),
                    " expected ",
                    a,
                    " got ",
                    b,
                )


# requires: metal
def test_metal_binary64_logarithm_exact_powers_and_domains() raises:
    var runtime = require_metal()
    var binary = List[Float64]()
    for shift in range(52):
        binary.append(bitcast[DType.float64](UInt64(1) << UInt64(shift)))
    for e in range(1, 2047):
        binary.append(bitcast[DType.float64](UInt64(e) << 52))
    var x = col("x")
    var frame = DataFrame([Series("x", Column[Float64](binary^))])
    var q = frame.lazy().select(x.log(2.0))
    var powers = q.collect(accelerator=runtime).column("x").float64()
    for i in range(len(powers)):
        assert_equal(powers.value(i), Float64(i - 1074))
    var decimal = List[Float64]()
    var v = Float64(1)
    for _ in range(23):
        decimal.append(v)
        v *= 10.0
    var d = DataFrame([Series("x", Column[Float64](decimal^))])
    var decimal_query = d.lazy().select(x.log10())
    var tens = decimal_query.collect(accelerator=runtime).column("x").float64()
    for i in range(len(tens)):
        assert_equal(tens.value(i), Float64(i))
    assert_true(
        double_projection_key(q) != double_projection_key(decimal_query)
    )
    var domain = DataFrame([Series("x", Column[Float64]([0, 1, 2, -1]))])
    for base in [Float64(0), 1.0, -2.0, Float64("inf"), Float64("nan")]:
        var query = domain.lazy().select(x.log(base))
        var expected = query.collect(engine="cpu")
        var result = query.profile(accelerator=runtime)
        assert_true(result[0].equals(expected))
        assert_equal(
            result[1].item(result[1].height() - 1, "result_device").string(),
            "metal",
        )
    for expr in [x.log1p(), x.log10(), x.log(3.0)]:
        var empty = domain.slice(0, 0).lazy().select(expr)
        assert_true(
            execute_double_projection(empty)[0].equals(
                empty.collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_binary64_log_sign_masks_and_program_keys() raises:
    var runtime = require_metal()
    var values = List[Float64]()
    for i in range(1029):
        values.append(Float64(i % 3 - 1))
    var frame = DataFrame([Series("x", Column[Float64](values^))])
    var x = col("x")
    var plain = frame.lazy().select(x.log10())
    var after = frame.lazy().select(x.log10().abs())
    var before = frame.lazy().select(x.abs().log10())
    var negated = frame.lazy().select(-x.abs().log10())
    var folded = frame.lazy().select((-x).abs().log10())
    assert_true(double_projection_key(plain) != double_projection_key(after))
    assert_true(double_projection_key(before) != double_projection_key(after))
    assert_true(double_projection_key(before) != double_projection_key(negated))
    assert_equal(double_projection_key(folded), double_projection_key(before))
    for expr in [
        x.log10().abs(),
        -x.abs().log10(),
        (-x).abs().log(3.0),
        -(-x).abs().log().abs(),
        (-x.log10()).abs(),
    ]:
        var q = frame.lazy().select(expr.alias("answer"))
        var expected = q.collect(engine="cpu")
        var report = q.profile(accelerator=runtime)
        _check_binary64(report[0], expected)
        var end = report[1].height() - 1
        assert_equal(report[1].item(end, "result_device").string(), "metal")
        assert_equal(
            report[1].item(end, "gpu_completed_launches").int64(), Int64(1)
        )
        _check_binary64(execute_double_projection(q, False)[0], expected)
    var empty = frame.clear().lazy().select((-x).log1p().abs().alias("answer"))
    _check_binary64(
        execute_double_projection(empty)[0], empty.collect(engine="cpu")
    )
    for expr in [
        x.log().abs().sum(),
        x.log().abs().sqrt(),
        (x + 1.0).log1p(),
        x.log() * 2.0,
    ]:
        assert_true(not plan_double_projection(frame.lazy().select(expr)))
    var unsafe_filter = frame.lazy().filter(x.log1p().abs() > 0.0)
    assert_true(not plan_double_projection(unsafe_filter))
