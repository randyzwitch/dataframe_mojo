"""Regions the CPU executor hands to Metal: which shapes Metal accepts, and
results equal to the CPU's for the ones it runs."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from std.math import isinf
from std.memory import bitcast
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    Series,
    col,
    concat,
    lit,
)
from dataframe_metal.handoff import execute_timed, operator_key, plan_region
from dataframe_metal.metal import MetalRuntime
from dataframe_metal.multi_plan import plan_bundle, bundle_key
from dataframe_metal.arithmetic_plan import plan_arithmetic
from dataframe_metal.accelerator.gpu.arithmetic_sum import integer_binary
from dataframe.expr import ADD, SUB, MUL
from tests.support.group_strategy_reference import ScopedEnvironment
from tests.support.metal_outcomes import require_metal


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("i", Column[Int32]([1, 5, 9])),
            Series("l", Column[Int64]([1, 5, 9])),
            Series("f", Column[Float32]([1.5, 5, 9])),
            Series("d", Column[Float64]([1.5, 5, 9])),
            Series("s", Column[String](["a", "b", "c"])),
        ]
    )


def test_metal_accepts_filtered_sums_of_int32_int64_and_float32() raises:
    var frame = _frame()
    for name in ["i", "l", "f"]:
        var plain = plan_region(frame.lazy().select(col(name).sum()))
        assert_true(Bool(plain))
        assert_false(plain.value().filtered)
        var filtered = plan_region(
            frame.lazy()
            .filter(col(name) > 2)
            .filter((col(name) <= 9) & (col(name) >= 1))
            .select(col(name).sum().alias("total"))
        )
        assert_true(Bool(filtered))
        assert_equal(filtered.value().output, "total")
        assert_true(filtered.value().filtered)
    var ranged = (
        plan_region(
            frame.lazy()
            .filter((col("i") > 2) & (col("i") < 9) & (col("i") >= 3))
            .select(col("i").sum())
        )
        .value()
        .copy()
    )
    assert_equal(ranged.low, 3)
    assert_equal(ranged.high, 8)
    var floats = (
        plan_region(frame.lazy().filter(col("f") > 2.5).select(col("f").sum()))
        .value()
        .copy()
    )
    assert_equal(floats.low_float, Float32(2.5))
    assert_equal(floats.inclusive & 1, UInt32(0))
    assert_equal(floats.inclusive & 2, UInt32(2))


def test_metal_declines_float64_strings_and_other_shapes() raises:
    var frame = _frame()
    var declined: List[LazyFrame] = [
        frame.lazy().select(col("d").sum()),
        frame.lazy().filter(col("i") != 2).select(col("i").sum()),
        frame.lazy().filter(col("i") > lit(Int64(2))).select(col("i").sum()),
        frame.lazy().filter(col("i") > 2.5).select(col("i").sum()),
        frame.lazy().filter(col("f") > 0.1).select(col("f").sum()),
        frame.lazy().filter(col("s") == "a").select(col("i").sum()),
        frame.lazy().group_by("s").agg([col("i").sum()]),
    ]
    for plan in declined:
        assert_false(Bool(plan_region(plan)))


def _close(actual: DataFrame, expected: DataFrame) raises:
    assert_equal(actual.columns(), expected.columns())
    var a = actual.item(0, actual.columns()[0])
    var e = expected.item(0, expected.columns()[0])
    assert_equal(a.is_null(), e.is_null())
    if e.is_null():
        return
    assert_true(a.dtype() == e.dtype())
    if e.dtype() == DataType.FLOAT32:
        var x = Float64(a.float32())
        var y = Float64(e.float32())
        assert_true(abs(x - y) <= 1e-6 + 1e-5 * abs(y), String(x, " ", y))
    else:
        assert_true(actual.equals(expected))


def _columns(rows: Int, nulls: Bool) raises -> DataFrame:
    var ints = List[Int32](capacity=rows)
    var longs = List[Int64](capacity=rows)
    var floats = List[Float32](capacity=rows)
    var valid = List[Bool](capacity=rows)
    for row in range(rows):
        var value = (row * 7919) % 2001 - 1000
        ints.append(Int32(value))
        longs.append(Int64(value) * 4_000_000_000)
        floats.append(Float32(value) / 8)
        valid.append(not nulls or row % 11 != 3)
    return DataFrame(
        [
            Series("i", Column[Int32](ints^, valid.copy())),
            Series("l", Column[Int64](longs^, valid.copy())),
            Series("f", Column[Float32](floats^, valid^)),
        ]
    )


def _cross_columns(rows: Int, nulls: Bool) raises -> DataFrame:
    var ints = List[Int32]()
    var longs = List[Int64]()
    var floats = List[Float32]()
    var iv = List[Bool]()
    var lv = List[Bool]()
    var fv = List[Bool]()
    for row in range(rows):
        ints.append(Int32((row * 7) % 19 - 9))
        longs.append(Int64((row * 13) % 23 - 11) * 4_000_000_000)
        floats.append(Float32((row * 17) % 29 - 14) / 8)
        iv.append(not nulls or row % 11 != 3)
        lv.append(not nulls or row % 13 != 5)
        fv.append(not nulls or row % 17 != 7)
    return DataFrame(
        [
            Series("i", Column[Int32](ints^, iv)),
            Series("l", Column[Int64](longs^, lv)),
            Series("f", Column[Float32](floats^, fv)),
        ]
    )


def test_metal_accepts_cross_column_ranges_and_separates_cost_keys() raises:
    var frame = _frame()
    for value in ["i", "l", "f"]:
        for predicate in ["i", "l", "f"]:
            var plan = (
                frame.lazy().filter(col(predicate) > 2).select(col(value).sum())
            )
            var accepted = plan_region(plan)
            assert_true(Bool(accepted))
            assert_equal(accepted.value().column, value)
            assert_equal(accepted.value().filter_column, predicate)
            assert_equal(
                accepted.value().filter_dtype, frame.column(predicate).dtype()
            )
            assert_true(
                operator_key(accepted.value()).startswith(
                    "filter_sum:" if value == predicate else "cross_filter_sum:"
                )
            )
    assert_false(
        Bool(
            plan_region(
                frame.lazy()
                .filter((col("i") > 0) & (col("l") > 0))
                .select(col("f").sum())
            )
        )
    )


# requires: metal
def test_metal_cross_column_types_nulls_and_unrelated_chunk_boundaries() raises:
    var runtime = require_metal()
    for nulls in [False, True]:
        var whole = _cross_columns(13_001, nulls)
        var chunked = List[Series]()
        for name in ["i", "l", "f"]:
            var split = 19 if name == "i" else (2503 if name == "l" else 101)
            chunked.append(
                Series._from_chunks(
                    [
                        whole.column(name).slice(5, split),
                        whole.column(name).slice(5 + split, 7),
                        whole.column(name).slice(12 + split, 10003 - split - 7),
                    ]
                )
            )
        for frame in [whole.slice(5, 10003), DataFrame(chunked^)]:
            for predicate in ["i", "l", "f"]:
                for value in ["i", "l", "f"]:
                    for threshold in [0, 1_000_000_000]:
                        var plan = (
                            frame.lazy()
                            .filter(col(predicate) > threshold)
                            .select(col(value).sum(min_count=1).alias("total"))
                        )
                        assert_true(
                            "HANDOFF metal" in plan.explain(accelerator=runtime)
                        )
                        var expected = plan.collect(engine="cpu")
                        _close(plan.collect(accelerator=runtime), expected)
                        _close(execute_timed(plan)[0], expected)
                        _close(
                            execute_timed(plan, zero_copy=False)[0], expected
                        )


# requires: metal
def test_metal_handoff_sums_equal_cpu_results() raises:
    var runtime = require_metal()
    for rows in [0, 1, 255, 257, 100_003, 2_000_003]:
        for nulls in [False, True]:
            var frame = _columns(rows, nulls)
            for name in ["i", "l", "f"]:
                var plans: List[LazyFrame] = [
                    frame.lazy().select(col(name).sum()),
                    frame.lazy()
                    .filter((col(name) > -100) & (col(name) <= 700))
                    .select(col(name).sum().alias("kept")),
                    frame.lazy()
                    .filter(col(name) > 1_000_000_000)
                    .select(col(name).sum(min_count=1)),
                ]
                for plan in plans:
                    _close(
                        plan.collect(accelerator=runtime),
                        plan.collect(engine="cpu"),
                    )


# requires: metal
def test_metal_handoff_reads_sliced_and_chunked_columns() raises:
    # A slice starts inside a page, so the in-place view keeps an offset;
    # a chunked column is copied instead of wrapped.
    var runtime = require_metal()
    var whole = _columns(300_001, True)
    var parts: List[DataFrame] = [
        whole.slice(5, 200_000),
        whole.slice(1, 7),
        concat([whole.slice(0, 1000), whole.slice(5000, 100_000)]),
    ]
    for frame in parts:
        for name in ["i", "l", "f"]:
            var plan = (
                frame.lazy().filter(col(name) >= -500).select(col(name).sum())
            )
            _close(
                plan.collect(accelerator=runtime), plan.collect(engine="cpu")
            )


# requires: metal
def test_metal_chunk_batches_preserve_independent_owners_and_bitmap_offsets() raises:
    var runtime = require_metal()
    var parts = List[DataFrame]()
    # Separate allocations, mixed absent/present bitmaps and every bit offset.
    # No source chunk may be released before the batched device work completes.
    for i in range(64):
        var source = _columns(1200 + i, i % 3 != 0)
        parts.append(source.slice(i % 8 + 1, 1003 + i))
    var frame = concat(parts)
    assert_equal(frame.column("i").n_chunks(), 64)
    for name in ["i", "l", "f"]:
        var empty_bound = (
            9_000_000_000_000_000 if name == "l" else 1_000_000_000
        )
        var plans: List[LazyFrame] = [
            frame.lazy().select(col(name).sum()),
            frame.lazy()
            .filter((col(name) > -100) & (col(name) <= 700))
            .select(col(name).sum(min_count=1)),
            frame.lazy()
            .filter(col(name) > empty_bound)
            .select(col(name).sum(min_count=1)),
        ]
        for plan in plans:
            assert_true("HANDOFF metal" in plan.explain(accelerator=runtime))
            var expected = plan.collect(engine="cpu")
            _close(plan.collect(accelerator=runtime), expected)
            _close(execute_timed(plan)[0], expected)
            _close(execute_timed(plan, zero_copy=False)[0], expected)


def test_metal_bundle_shares_states_and_accepts_mixed_native_types() raises:
    var frame = _frame()
    var plan = frame.lazy().select_exprs(
        [
            col("i").sum().alias("sum_i"),
            col("i").count().alias("count_i"),
            col("l").mean().alias("mean_l"),
            col("f").mean().alias("mean_f"),
        ]
    )
    var bundle = plan_bundle(plan)
    assert_true(Bool(bundle))
    assert_equal(len(bundle.value().fields), 3)
    assert_equal(len(bundle.value().outputs), 4)
    assert_true(bundle.value().precise_float)
    assert_equal(bundle.value().fields[0].column, "f")
    assert_equal(bundle.value().fields[1].column, "i")
    assert_equal(bundle.value().fields[2].column, "l")
    assert_equal(bundle.value().outputs[0].field, 1)
    assert_equal(bundle.value().outputs[1].field, 1)
    assert_equal(bundle.value().outputs[2].field, 2)
    assert_equal(bundle.value().outputs[3].field, 0)
    assert_true(bundle_key(bundle.value()).endswith(":exact_float:typed_v1"))
    var filtered = plan_bundle(
        frame.lazy()
        .filter(col("i") > 0)
        .select_exprs([col("i").sum().alias("s"), col("i").count().alias("c")])
    )
    var plain = plan_bundle(
        frame.lazy().select_exprs(
            [col("i").sum().alias("s"), col("i").count().alias("c")]
        )
    )
    var external = plan_bundle(
        frame.lazy()
        .filter(col("l") > 0)
        .select_exprs([col("i").sum().alias("s"), col("i").count().alias("c")])
    )
    assert_false(bundle_key(plain.value()) == bundle_key(filtered.value()))
    assert_true(":filtered:external:" in bundle_key(external.value()))
    assert_true(":filtered:shared0:" in bundle_key(filtered.value()))


def _close_bundle(actual: DataFrame, expected: DataFrame) raises:
    assert_equal(actual.columns(), expected.columns())
    assert_equal(actual.height(), 1)
    for name in expected.columns():
        assert_equal(actual.column(name).dtype(), expected.column(name).dtype())
        var a = actual.item(0, name)
        var e = expected.item(0, name)
        assert_equal(a.is_null(), e.is_null())
        if e.is_null():
            continue
        if e.dtype() == DataType.FLOAT64 or e.dtype() == DataType.FLOAT32:
            var x = a.float64() if e.dtype() == DataType.FLOAT64 else Float64(
                a.float32()
            )
            var y = e.float64() if e.dtype() == DataType.FLOAT64 else Float64(
                e.float32()
            )
            if x != x or y != y:
                assert_true(x != x and y != y)
            elif isinf(x) or isinf(y):
                assert_equal(x, y)
            elif x != y:
                var tolerance = 1e-12 if e.dtype() == DataType.FLOAT64 else 1e-5
                assert_true(abs(x - y) <= tolerance + tolerance * abs(y))
        else:
            assert_true(actual.column(name).equals(expected.column(name)))


# requires: metal
def test_metal_fused_sum_count_mean_share_predicate_with_mixed_nulls() raises:
    var runtime = require_metal()
    for nulls in [False, True]:
        var base = _cross_columns(13001, nulls)
        var chunked = List[Series]()
        for name in ["i", "l", "f"]:
            var split = 19 if name == "i" else (2503 if name == "l" else 101)
            chunked.append(
                Series._from_chunks(
                    [
                        base.column(name).slice(5, split),
                        base.column(name).slice(5 + split, 10003 - split),
                    ]
                )
            )
        for frame in [base.slice(5, 10003), DataFrame(chunked^)]:
            for predicate in ["", "i", "l", "f"]:
                var query = frame.lazy()
                if predicate:
                    query = query.filter(col(predicate) > 0)
                var plan = query.select_exprs(
                    [
                        col("i").sum().alias("sum_i"),
                        col("i").count().alias("count_i"),
                        col("i").mean().alias("mean_i"),
                        col("l").sum().alias("sum_l"),
                        col("l").count().alias("count_l"),
                        col("l").mean().alias("mean_l"),
                        col("f").sum().alias("sum_f"),
                        col("f").count().alias("count_f"),
                        col("f").mean().alias("mean_f"),
                    ]
                )
                assert_true(
                    "HANDOFF metal" in plan.explain(accelerator=runtime)
                )
                var expected = plan.collect(engine="cpu")
                _close_bundle(plan.collect(accelerator=runtime), expected)
                _close_bundle(execute_timed(plan)[0], expected)
                _close_bundle(execute_timed(plan, zero_copy=False)[0], expected)


# requires: metal
def test_metal_bundle_empty_min_count_and_integer_mean_without_sum_overflow() raises:
    var runtime = require_metal()
    var frame = DataFrame([Series("i", Column[Int32]([Int32.max, Int32.max]))])
    var mean = frame.lazy().select_exprs(
        [col("i").mean().alias("m"), col("i").count().alias("c")]
    )
    _close_bundle(execute_timed(mean)[0], mean.collect(engine="cpu"))
    for empty in [frame.clear(), frame.copy()]:
        var plan = (
            empty.lazy()
            .filter(col("i") < 0)
            .select_exprs(
                [
                    col("i").sum().alias("zero"),
                    col("i").sum(min_count=1).alias("null"),
                    col("i").mean().alias("mean"),
                    col("i").count().alias("count"),
                ]
            )
        )
        _close_bundle(execute_timed(plan)[0], plan.collect(engine="cpu"))
    var overflow = frame.lazy().select_exprs(
        [col("i").sum().alias("s"), col("i").count().alias("c")]
    )
    # Two Int32.max values pass Int32: their sum is Int64 (#1876).
    _close_bundle(
        overflow.collect(accelerator=runtime), overflow.collect(engine="cpu")
    )
    assert_equal(
        overflow.collect(engine="cpu").item(0, "s").int64(),
        Int64(Int32.max) * 2,
    )


# requires: metal
def test_metal_float32_mean_preserves_range_specials_and_cpu_order_adjudication() raises:
    var runtime = require_metal()
    var maximum = Float32.max_finite
    var nan = Float32(0) / Float32(0)
    for values in [
        [maximum, maximum],
        [nan, Float32(1)],
        [Float32(1) / Float32(0), Float32(1)],
    ]:
        var frame = DataFrame(
            [Series("f", Column[Float32](List[Float32](values)))]
        )
        var plan = frame.lazy().select_exprs(
            [col("f").mean().alias("m"), col("f").count().alias("c")]
        )
        _close_bundle(execute_timed(plan)[0], plan.collect(engine="cpu"))
        var sums = frame.lazy().select_exprs(
            [col("f").sum().alias("s"), col("f").count().alias("c")]
        )
        _close_bundle(
            sums.collect(accelerator=runtime), sums.collect(engine="cpu")
        )
        with assert_raises(contains="CPU non-finite accumulation"):
            _ = execute_timed(sums)
    var wide = DataFrame([Series("f", Column[Float32]([maximum, 1, -maximum]))])
    var plan = wide.lazy().select_exprs(
        [col("f").mean().alias("m"), col("f").count().alias("c")]
    )
    _close_bundle(plan.collect(accelerator=runtime), plan.collect(engine="cpu"))
    with assert_raises(contains="CPU accumulation order"):
        _ = execute_timed(plan)
    # Subnormals retry the full exponent window without changing the result.
    var tiny = bitcast[DType.float32](UInt32(1))
    var small = DataFrame([Series("f", Column[Float32]([tiny, tiny * 2]))])
    var small_mean = small.lazy().select_exprs(
        [col("f").mean().alias("m"), col("f").count().alias("c")]
    )
    assert_equal(
        execute_timed(small_mean)[0].item(0, "m").float64(),
        Float64(tiny) * 1.5,
    )


# requires: metal
def test_metal_bundle_count_only_and_all_supported_field_arities() raises:
    var runtime = require_metal()
    var frame = _frame().with_column(Series("j", Column[Int32]([7, 11, 13])))
    var plans: List[LazyFrame] = [
        frame.lazy().select(col("f").count()),
        frame.lazy().select_exprs(
            [col("i").sum().alias("i"), col("f").sum().alias("f")]
        ),
        frame.lazy().select_exprs(
            [
                col("i").sum().alias("i"),
                col("l").mean().alias("l"),
                col("f").mean().alias("f"),
                col("j").count().alias("j"),
            ]
        ),
    ]
    for plan in plans:
        _close_bundle(execute_timed(plan)[0], plan.collect(engine="cpu"))
        _close_bundle(
            plan.collect(accelerator=runtime), plan.collect(engine="cpu")
        )
    # Every compact float-prefix specialization, with integer-first output
    # ordering and duplicate SUM/COUNT/MEAN states, must preserve CPU results.
    var typed = frame.with_column(
        Series("g", Column[Float32]([3, -2, 1], [True, False, True]))
    )
    typed = typed.with_column(Series("h", Column[Float32]([-4, 2, 8])))
    typed = typed.with_column(
        Series("k", Column[Float32]([1, 0, -1], [False, True, True]))
    )
    var integers = [String("i"), String("l"), String("j")]
    var floats = [String("f"), String("g"), String("h"), String("k")]
    for arity in range(1, 5):
        for float_count in range(1, arity + 1):
            var expressions = List[Expr]()
            var names = List[String]()
            for i in range(arity - float_count):
                names.append(integers[i].copy())
            for i in range(float_count):
                names.append(floats[i].copy())
            for name in names:
                expressions.append(col(name).mean().alias("m" + name))
                expressions.append(col(name).count().alias("c" + name))
                expressions.append(col(name).sum(min_count=3).alias("s" + name))
            var plan = typed.lazy().select_exprs(expressions)
            var expected = plan.collect(engine="cpu")
            _close_bundle(execute_timed(plan)[0], expected)
            _close_bundle(execute_timed(plan, zero_copy=False)[0], expected)
            var wide = typed.copy()
            for i in range(float_count):
                wide = wide.with_column(
                    Series(
                        floats[i],
                        Column[Float32](
                            List[Float32](length=3, fill=Float32.max_finite)
                        ),
                    )
                )
            var wide_plan = wide.lazy().select_exprs(expressions)
            _close_bundle(
                execute_timed(wide_plan)[0], wide_plan.collect(engine="cpu")
            )
    # The exact Int64 total requires cancellation across distinct chunks.
    var extremes = concat(
        [
            DataFrame([Series("l", Column[Int64]([Int64.min, 0]))]),
            DataFrame([Series("l", Column[Int64]([Int64.max, 0]))]),
        ]
    )
    var plan = extremes.lazy().select(col("l").sum())
    _close(plan.collect(accelerator=runtime), plan.collect(engine="cpu"))
    _close(execute_timed(plan)[0], plan.collect(engine="cpu"))


# requires: metal
def test_metal_handoff_overflow_raises_the_cpu_error() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [Series("i", Column[Int32](List[Int32](length=3, fill=Int32.max)))]
    )
    # An Int32 total past Int32 is an Int64 value, not an error (#1876).
    var plan = frame.lazy().select(col("i").sum())
    assert_equal(
        plan.collect(engine="cpu").item(0, "i").int64(), Int64(Int32.max) * 3
    )
    _close(plan.collect(accelerator=runtime), plan.collect(engine="cpu"))
    var extremes = DataFrame(
        [Series("l", Column[Int64]([Int64.max, Int64.min, Int64.max, -1]))]
    )
    var exact = extremes.lazy().select(col("l").sum())
    assert_true(
        exact.collect(accelerator=runtime).equals(exact.collect(engine="cpu"))
    )


# requires: metal
def test_metal_handoff_float32_nan_and_explain_and_profile() raises:
    var runtime = require_metal()
    var nan = Float32(0) / Float32(0)
    var frame = DataFrame(
        [
            Series(
                "f", Column[Float32]([1, nan, 3, 4], [True, True, True, False])
            )
        ]
    )
    for plan in [
        frame.lazy().select(col("f").sum()),
        frame.lazy().filter(col("f") > 1).select(col("f").sum()),
        frame.lazy().filter(col("f") >= 1).select(col("f").sum()),
    ]:
        var expected = plan.collect(engine="cpu")
        var actual = plan.collect(accelerator=runtime)
        var e = expected.item(0, "f").float32()
        var a = actual.item(0, "f").float32()
        assert_equal(e != e, a != a)
        if e == e:
            assert_equal(a, e)
    var summed = (
        _columns(1000, False).lazy().filter(col("i") > 0).select(col("i").sum())
    )
    assert_true("HANDOFF metal" in summed.explain(accelerator=runtime))
    var profiled = summed.profile(accelerator=runtime)
    var report = profiled[1].copy()
    var handed = False
    for row in range(report.height()):
        if report.item(row, "algorithm").string() == "handoff":
            handed = True
    assert_true(handed)
    var median = _columns(10, False).lazy().select(col("i").median())
    assert_true("HANDOFF metal" in median.explain(accelerator=runtime))
    var observed = median.profile(accelerator=runtime)
    assert_true(observed[0].equals(median.collect(engine="cpu")))
    ref detail = observed[1]
    var completed = False
    for row in range(detail.height()):
        if detail.item(row, "result_device").string() == "metal":
            assert_true(detail.item(row, "result_used").bool())
            assert_equal(
                detail.item(row, "device_status").string(), "completed"
            )
            assert_true(detail.item(row, "gpu_completed_launches").int64() > 0)
            completed = True
    assert_true(completed)
    # Keep a negative control for unsupported Float64 arithmetic.
    var declined = _frame().lazy().select(col("d").log(10.0).floor())
    assert_true("supports no node" in declined.explain(accelerator=runtime))
    assert_true(
        declined.collect(accelerator=runtime).equals(
            declined.collect(engine="cpu")
        )
    )


def _calibrate(
    path: String,
    cpu_row_ns: Float64,
    accel_row_ns: Float64,
    plan: LazyFrame,
    min_rows: Int = 1,
    max_rows: Int = 1_000_000_000,
    startup_ns: Int = 0,
    materialized_row_ns: Float64 = -1,
    materialized_family: String = "",
    accel_fixed_ns: Int = 2_000_000,
) raises:
    from dataframe.json.value import json_quote
    from dataframe_metal.calibration import (
        identity_json,
        shape_key,
        pipeline_key,
    )
    from dataframe_metal.handoff import region_key, supports

    from dataframe.devices import RETAINED_REDUCTION
    from dataframe_metal.retained_placement import (
        retained_key,
        retained_supports,
    )

    var retained = not supports(plan) and retained_supports(plan._optimized())
    var key = retained_key(plan._optimized()) if retained else shape_key(
        plan, region_key(plan)
    )
    var pipeline = String(RETAINED_REDUCTION) if retained else pipeline_key(
        plan
    )
    var cpu = String('{"fixed_ns":1000,"row_ns":') + String(cpu_row_ns) + "}"
    var text = String('{"schema_version":2,"identity":') + identity_json()
    if materialized_family:
        text += (
            ',"materialized_cpu_ranges":{'
            + json_quote(pipeline + "|" + materialized_family)
            + ':{"min_rows":'
            + String(min_rows)
            + ',"max_rows":'
            + String(max_rows)
            + "}}"
        )
    text += (
        ',"operators":{'
        + json_quote(pipeline)
        + ':{"cpu":'
        + cpu
        + '}},"regions":{'
        + json_quote(key)
        + ':{"pipeline_key":'
        + json_quote(pipeline)
        + ',"cpu":'
        + cpu
        + ',"min_rows":'
        + String(min_rows)
        + ',"max_rows":'
        + String(max_rows)
        + ',"startup_ns":'
        + String(startup_ns)
    )
    if materialized_row_ns >= 0:
        text += (
            ',"cpu_materialized":{"fixed_ns":1000,"row_ns":'
            + String(materialized_row_ns)
            + "}"
        )
    text += (
        ',"accel":{"fixed_ns":'
        + String(accel_fixed_ns)
        + ',"row_ns":'
        + String(accel_row_ns)
        + "}}}}"
    )
    with open(path, "w") as target:
        target.write(text)


def test_sustained_cost_requires_recent_consistent_warm_work() raises:
    from dataframe_metal.calibration import _SustainedCost

    var cost = _SustainedCost()
    # Neither a single spike nor repeated quotes can change placement.
    cost.observe(1_000, 100, 1)
    for now in range(2, 5):
        assert_equal(cost.estimate(100, now), 100)
        cost.observe(100, 100, now)
    assert_equal(cost.estimate(100, 5), 100)
    # Use normalized elapsed time, so different in-range input sizes can
    # contribute without charging a small call the raw cost of a large one.
    for i in range(4):
        cost.observe(200 * (i + 1), Float64(100 * (i + 1)), 5 + i)
    assert_equal(cost.estimate(200, 9), 360)
    cost.observe(10_000, 100, 6)
    assert_equal(cost.count, 0)
    var expired = 8 + _SustainedCost.LIFETIME_NS
    assert_equal(cost.estimate(100, expired), 100)
    cost.observe(200, 100, expired)
    cost.observe(200, 100, expired + _SustainedCost.LIFETIME_NS)
    assert_equal(cost.count, 1)
    cost.observe(0, 100, expired + _SustainedCost.LIFETIME_NS)
    assert_equal(cost.count, 1)


# requires: metal
def test_sustained_automatic_cost_changes_a_measured_numeric_route() raises:
    _ = require_metal()
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    var plan = (
        _columns(100_000, False)
        .lazy()
        .filter(col("i") > 0)
        .select(col("i").sum())
    )
    var expected = plan.collect(engine="cpu")
    var path = String("build/test-handoff-sustained-numeric.json")
    # The calibrated comparison favors Metal by 999 ns. Actual successful
    # scope execution always takes longer than the 1 us reference CPU time.
    _calibrate(path, 0, 0, plan, accel_fixed_ns=1)
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    assert_true(plan.collect(accelerator=MetalRuntime()).equals(expected))
    for rep in range(6):
        var result = plan.profile(engine="auto")
        assert_true(result[0].equals(expected))
        var launches = Int64(0)
        for row in range(result[1].height()):
            launches += result[1].item(row, "gpu_completed_launches").int64()
        assert_equal(launches > 0, rep < 4)
    _ = configured^


# requires: metal
def test_explaining_cold_metal_preserves_startup_for_the_first_collect() raises:
    _ = require_metal()
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    var plan = (
        _columns(100_000, False)
        .lazy()
        .filter(col("i") > 0)
        .select(col("i").sum())
    )
    var expected = plan.collect(engine="cpu")
    var path = String("build/test-handoff-cold-collect.json")
    _calibrate(path, 50.0, 0.1, plan, startup_ns=5_000_000)
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    for _ in range(4):
        assert_false("; on metal:0" in plan.explain(engine="auto"))
    for collect in range(3):
        var result = plan.profile(engine="auto")
        assert_true(result[0].equals(expected))
        var launches = Int64(0)
        for row in range(result[1].height()):
            launches += result[1].item(row, "gpu_completed_launches").int64()
        assert_equal(launches > 0, collect > 0)
    _ = configured^


# requires: metal
def test_forced_metal_warms_only_the_shape_on_the_shared_context() raises:
    _ = require_metal()
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id
    from dataframe_metal.accelerator.gpu.query_scope import (
        Scope,
        shared_service,
    )
    from dataframe_metal.metal import MetalRuntime

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    var frame = _columns(100_000, False)
    var plan = frame.lazy().filter(col("i") > 0).select(col("i").sum())
    var other = frame.lazy().select(col("i").sum())
    var expected = plan.collect(engine="cpu")
    for first_forced in [True, False]:
        var path = (
            "build/test-handoff-forced-warm-"
            + String(Int(first_forced))
            + ".json"
        )
        _calibrate(path, 50.0, 0.1, plan, startup_ns=5_000_000)
        var configured = ScopedEnvironment(
            "DATAFRAME_HANDOFF_CALIBRATION", path
        )
        if not first_forced:
            _ = other.collect(accelerator=MetalRuntime())
            assert_false("; on metal:0" in plan.explain(engine="auto"))
            # This execution must use a private context while the shared
            # context is leased. Returning the lease cannot warm this shape.
            var lease = Scope(service=shared_service())
            _ = lease.context()
            assert_true(
                plan.collect(accelerator=MetalRuntime()).equals(expected)
            )
            lease.mark_success()
            _ = lease^
            assert_false("; on metal:0" in plan.explain(engine="auto"))
        assert_true(plan.collect(accelerator=MetalRuntime()).equals(expected))
        assert_true("; on metal:0" in plan.explain(engine="auto"))
        _ = configured^


# requires: metal
def test_startup_payback_uses_the_resident_cpu_executor() raises:
    _ = require_metal()
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    var plan = (
        _columns(100_000, False)
        .lazy()
        .filter(col("i") > 0)
        .select(col("i").sum())
    )
    var expected = plan.collect(engine="cpu", streaming=False)
    var path = String("build/test-handoff-cpu-executor.json")
    _calibrate(
        path, 50.0, 0.1, plan, startup_ns=5_000_000, materialized_row_ns=30.0
    )
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    assert_false("(materialized)" in plan.explain(engine="auto", batch_size=64))
    for rep in range(7):
        # 3.001 ms CPU minus 2.01 ms Metal saves 0.991 ms per request.
        # The sixth request can recover the remaining 0.045 ms of startup.
        var shown = plan.explain(engine="auto")
        assert_equal("; on cpu (materialized)" in shown, rep < 5)
        var result = plan.profile(engine="auto")
        assert_true(result[0].equals(expected))
        var launches = Int64(0)
        var eager = False
        for row in range(result[1].height()):
            launches += result[1].item(row, "gpu_completed_launches").int64()
            if result[1].item(row, "operator").string().startswith("SELECT"):
                eager |= result[1].item(row, "executor").string() == "eager"
        assert_equal(launches > 0, rep >= 5)
        if rep < 5:
            assert_true(eager)
    _ = configured^

    # At this price streaming beats Metal, but materializing costs more.
    var explicit_path = String("build/test-handoff-explicit-cpu-executor.json")
    _calibrate(explicit_path, 10.0, 0.1, plan, materialized_row_ns=30.0)
    var explicit = ScopedEnvironment(
        "DATAFRAME_HANDOFF_CALIBRATION", explicit_path
    )
    var automatic = plan.explain(engine="auto")
    assert_true(
        "; on cpu" in automatic and "(materialized)" not in automatic, automatic
    )
    var requested = plan.explain(engine="auto", streaming=False)
    assert_true("; on metal:0" in requested, requested)
    var profiled = plan.profile(engine="auto", streaming=False)
    assert_true(profiled[0].equals(expected))
    var completed = Int64(0)
    for row in range(profiled[1].height()):
        completed += profiled[1].item(row, "gpu_completed_launches").int64()
    assert_true(completed > 0)
    _ = explicit^


# requires: metal
def test_metal_automatic_placement_follows_measured_costs() raises:
    _ = require_metal()
    var frame = _columns(100_000, False)
    var plan = frame.lazy().filter(col("i") > 0).select(col("i").sum())
    var expected = plan.collect(engine="cpu")
    # Without a calibration, engine="auto" places no node by hand-off
    # ("PLACE " lines; per-pipeline placement prints "PLACEMENT").
    var unset = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", "")
    assert_false("\nPLACE " in plan.explain(engine="auto"))
    _ = unset^
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        var path = String("build/test-handoff-development-calibration.json")
        _calibrate(path, 50.0, 0.1, plan)
        var rejected = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
        assert_true("no measured cost" in plan.explain(engine="auto"))
        assert_false("accel from" in plan.explain(engine="auto"))
        assert_true(plan.collect(engine="auto").equals(expected))
        _ = rejected^
        return
    for accel_cheaper in [True, False]:
        # Metal at 0.1 ns/row against the CPU's 50 is estimated faster from
        # about 40,000 rows; at 100 ns/row it never is. A process reads a
        # calibration once per path, so each costing has its own file.
        var path = String("build/test-handoff-calibration-") + (
            "cheap.json" if accel_cheaper else "dear.json"
        )
        _calibrate(path, 50.0, 0.1 if accel_cheaper else 100.0, plan)
        var calibrated = ScopedEnvironment(
            "DATAFRAME_HANDOFF_CALIBRATION", path
        )
        var shown = plan.explain(engine="auto")
        assert_true("PIPELINE " in shown)
        assert_true(("; on metal:0" in shown) == accel_cheaper, shown)
        var trace_path = String("build/test-handoff-pipeline-trace.jsonl")
        with open(trace_path, "w") as target:
            target.write("")
        var trace = ScopedEnvironment(
            "DATAFRAME_METAL_PLACEMENT_TRACE", trace_path
        )
        assert_true(plan.collect(engine="auto").equals(expected))
        var traced = String()
        with open(trace_path, "r") as source:
            traced = source.read()
        assert_true(('"engine":"metal"' in traced) == accel_cheaper, traced)
        var profiled = plan.profile(engine="auto")
        assert_true(profiled[0].equals(expected))
        var launched = False
        var cpu_placement = False
        for row in range(profiled[1].height()):
            var launches = profiled[1].item(row, "gpu_launches").int64()
            if launches > 0:
                launched = True
                assert_equal(
                    profiled[1].item(row, "gpu_completed_launches").int64(),
                    launches,
                )
            if (
                profiled[1].item(row, "fallback_reason").string()
                == "cost_model_prefers_cpu"
            ):
                cpu_placement = True
        assert_equal(launched, accel_cheaper)
        assert_equal(cpu_placement, not accel_cheaper)
        var plain = frame.lazy().select(col("i").sum())
        assert_false("; on metal:0" in plain.explain(engine="auto"))
        _ = trace^
        _ = calibrated^


def test_metal_arithmetic_matcher_accepts_native_pairs_and_declines_wider_work() raises:
    var frame = _frame().with_column(Series("j", Column[Int32]([3, 4, 5])))
    for expression in [
        col("i") + col("j"),
        col("i") - 2,
        2 - col("i"),
        col("f") * lit(Float32(2)),
        col("l") * col("l"),
    ]:
        var plan = (
            frame.lazy()
            .filter(col("l") > 0)
            .select(expression.sum().alias("answer"))
        )
        assert_true(Bool(plan_arithmetic(plan)))
    for expression in [
        col("i") + col("l"),
        col("d") * col("d"),
        col("i") / col("i"),
        (col("i") + 1) * 2,
        col("i") + lit(Int64(2)),
    ]:
        assert_false(
            Bool(plan_arithmetic(frame.lazy().select(expression.sum())))
        )


# requires: metal
def test_metal_arithmetic_sums_match_cpu_with_literals_nulls_and_chunks() raises:
    var runtime = require_metal()
    for nulls in [False, True]:
        var base = _cross_columns(13001, nulls)
        var columns = List[Series]()
        for name in ["i", "l", "f"]:
            var split = 19 if name == "i" else (2503 if name == "l" else 101)
            columns.append(
                Series._from_chunks(
                    [
                        base.column(name).slice(5, split),
                        base.column(name).slice(5 + split, 10003 - split),
                    ]
                )
            )
        for frame in [base.slice(5, 10003), DataFrame(columns^)]:
            for name in ["i", "l", "f"]:
                var input = frame.with_column(
                    base.column(name).slice(0, 10003).rename("other")
                )
                var expressions: List[Expr] = [
                    col(name) + col("other"),
                    col(name) - col("other"),
                    col(name) * 2,
                    2 - col(name),
                ]
                if name == "f":
                    expressions.append(col(name) * col("other"))
                else:
                    expressions.append(col(name) * 0)
                for expression in expressions:
                    for predicate in ["", "i", "l", "f"]:
                        var query = input.lazy()
                        if predicate:
                            query = query.filter(col(predicate) > 0)
                        var plan = query.select(
                            expression.sum().alias("answer")
                        )
                        assert_true(
                            "HANDOFF metal" in plan.explain(accelerator=runtime)
                        )
                        var expected = plan.collect(engine="cpu")
                        _close_bundle(execute_timed(plan)[0], expected)
                        _close_bundle(
                            execute_timed(plan, zero_copy=False)[0], expected
                        )
                        _close_bundle(
                            plan.collect(accelerator=runtime), expected
                        )


# requires: metal
def test_metal_arithmetic_checks_intermediate_overflow_before_cancelling_sum() raises:
    var runtime = require_metal()
    for dtype in [DataType.INT32, DataType.INT64]:
        var frame: DataFrame
        if dtype == DataType.INT32:
            frame = DataFrame(
                [
                    Series("a", Column[Int32]([Int32.max, Int32.max])),
                    Series("b", Column[Int32]([2, -2])),
                    Series("p", Column[Int32]([0, 0])),
                ]
            )
        else:
            frame = DataFrame(
                [
                    Series("a", Column[Int64]([Int64.max, Int64.max])),
                    Series("b", Column[Int64]([2, -2])),
                    Series("p", Column[Int32]([0, 0])),
                ]
            )
        # The first three pass their own type in one row, which raises
        # whatever the rows add up to. The last keeps every row in range
        # and only its total passes the column's type: that raises for
        # Int64, and is an Int64 value for Int32.
        var expressions: List[Expr] = [
            col("a") * col("b"),
            col("a") + col("a"),
            col("b") - col("a"),
            col("a") * 1,
        ]
        for index in range(len(expressions)):
            ref expression = expressions[index]
            var plan = frame.lazy().select(expression.sum())
            if dtype == DataType.INT32 and index == 3:
                var total = plan.collect(engine="cpu")
                assert_equal(total.item().int64(), Int64(Int32.max) * 2)
                _close_bundle(execute_timed(plan)[0], total)
                _close_bundle(plan.collect(accelerator=runtime), total)
            else:
                with assert_raises(contains="overflow"):
                    _ = plan.collect(engine="cpu")
                with assert_raises(contains="overflow"):
                    _ = execute_timed(plan)
                with assert_raises(contains="overflow"):
                    _ = plan.collect(accelerator=runtime)
            var excluded = (
                frame.lazy()
                .filter(col("p") > 0)
                .select(expression.sum(min_count=1))
            )
            _close_bundle(
                execute_timed(excluded)[0], excluded.collect(engine="cpu")
            )
    var extremes = DataFrame(
        [
            Series("a", Column[Int64]([Int64.min, Int64.min, Int64.max])),
            Series("b", Column[Int64]([1, -1, 1])),
            Series("p", Column[Int32]([1, 0, 1])),
        ]
    )
    var valid = (
        extremes.lazy().filter(col("p") > 0).select((col("a") * col("b")).sum())
    )
    assert_equal(execute_timed(valid)[0].item().int64(), Int64(-1))
    var invalid = extremes.lazy().select((col("a") * col("b")).sum())
    with assert_raises(contains="overflow"):
        _ = invalid.collect(accelerator=runtime)
    var skipped = DataFrame(
        [
            Series("a", Column[Int32]([Int32.max, Int32.min], [False, False])),
            Series("b", Column[Int32]([2, -1])),
        ]
    )
    var nulls = skipped.lazy().select((col("a") * col("b")).sum(min_count=1))
    _close_bundle(execute_timed(nulls)[0], nulls.collect(engine="cpu"))
    for frame in [skipped.copy(), skipped.clear()]:
        var empty = frame.lazy().select((col("a") * col("b")).sum())
        _close_bundle(execute_timed(empty)[0], empty.collect(engine="cpu"))
    var large_float = DataFrame(
        [Series("f", Column[Float32]([Float32.max_finite]))]
    )
    var nonfinite = large_float.lazy().select((col("f") * 2).sum())
    _close_bundle(
        nonfinite.collect(accelerator=runtime), nonfinite.collect(engine="cpu")
    )
    with assert_raises(contains="CPU non-finite accumulation"):
        _ = execute_timed(nonfinite)


def test_metal_arithmetic_overflow_flags_match_wide_integer_oracle() raises:
    var values: List[Int64] = [
        Int64.min,
        Int64.min + 1,
        -4_000_000_000,
        -3_037_000_500,
        -2,
        -1,
        0,
        1,
        2,
        3_037_000_500,
        4_000_000_000,
        Int64.max - 1,
        Int64.max,
    ]
    for a in values:
        for b in values:
            for op in [ADD, SUB, MUL]:
                var x = Int128(a)
                var y = Int128(b)
                var expected = x + y if op == ADD else (
                    x - y if op == SUB else x * y
                )
                var computed = integer_binary(a, b, UInt32(op), UInt32(1))
                var overflow = expected < Int128(
                    Int64.min
                ) or expected > Int128(Int64.max)
                assert_equal(computed[1], overflow)
                if not overflow:
                    assert_equal(computed[0], expected.cast[DType.int64]())


def test_metal_composition_shares_whole_expressions_and_preserves_outputs() raises:
    from dataframe_metal.composition_plan import (
        plan_composition,
        composition_key,
    )

    var frame = _frame()
    var value = col("f") * col("f")
    var plan = frame.lazy().select_exprs(
        [
            col("i").sum().alias("integer"),
            value.sum().alias("sum"),
            value.count().alias("count"),
            value.mean().alias("mean"),
            (col("f") + 1).sum().alias("other"),
        ]
    )
    var matched = plan_composition(plan)
    assert_true(Bool(matched))
    assert_equal(len(matched.value().fields), 3)
    assert_equal(len(matched.value().inputs), 2)
    assert_equal(matched.value().outputs[0].field, 2)
    for output in range(1, 4):
        assert_equal(matched.value().outputs[output].field, 0)
    assert_true(composition_key(matched.value()).endswith(":exact_float"))
    assert_false(Bool(plan_composition(frame.lazy().select(value.sum()))))
    assert_false(
        Bool(
            plan_composition(frame.lazy().select((col("i") + col("l")).mean()))
        )
    )


# requires: metal
def test_metal_composition_matches_cpu_for_shared_arithmetic_nulls_and_chunks() raises:
    var runtime = require_metal()
    for nulls in [False, True]:
        var base = _cross_columns(13001, nulls)
        var columns = List[Series]()
        for name in ["i", "l", "f"]:
            var split = 19 if name == "i" else (2503 if name == "l" else 101)
            columns.append(
                Series._from_chunks(
                    [
                        base.column(name).slice(5, split),
                        base.column(name).slice(5 + split, 10003 - split),
                    ]
                )
            )
        for frame in [base.slice(5, 10003), DataFrame(columns^)]:
            for name in ["i", "l", "f"]:
                var input = frame.with_column(
                    base.column(name).slice(0, 10003).rename("other")
                )
                for expression in [
                    col(name) + col("other"),
                    col(name) - col("other"),
                    col(name) * 2,
                    2 - col(name),
                ]:
                    for predicate in ["", "i", "l", "f", "other"]:
                        var query = input.lazy()
                        if predicate:
                            query = query.filter(col(predicate) > 0)
                        var plan = query.select_exprs(
                            [
                                expression.sum().alias("sum"),
                                expression.count().alias("count"),
                                expression.mean().alias("mean"),
                                col("i").count().alias("bare_count"),
                                col("f").sum().alias("bare_sum"),
                            ]
                        )
                        assert_true(
                            "HANDOFF metal" in plan.explain(accelerator=runtime)
                        )
                        var expected = plan.collect(engine="cpu")
                        _close_bundle(execute_timed(plan)[0], expected)
                        _close_bundle(
                            execute_timed(plan, zero_copy=False)[0], expected
                        )
                        _close_bundle(
                            plan.collect(accelerator=runtime), expected
                        )


# requires: metal
def test_metal_filtered_exact_product_batches_independent_chunks() raises:
    var runtime = require_metal()
    var prices = List[Series]()
    var quantities = List[Series]()
    for i in range(32):
        var source = _columns(64, i % 3 != 0).column("f")
        prices.append(source.slice(i % 8, 31))
        # Different boundaries on the two inputs, with the same total length.
        quantities.append(source.slice(7 - i % 8, 30 + 2 * (i % 2)))
    var frame = DataFrame(
        [
            Series._from_chunks(prices).rename("price"),
            Series._from_chunks(quantities).rename("qty"),
            _columns(32 * 31, True).column("i"),
        ]
    )
    var product = col("price") * col("qty")
    for threshold in [-100, 1_000_000]:
        var plan = (
            frame.lazy()
            .filter(col("i") > threshold)
            .select_exprs(
                [
                    product.sum(min_count=1).alias("total"),
                    product.count().alias("count"),
                    product.mean().alias("mean"),
                ]
            )
        )
        var observed = plan.profile(accelerator=runtime)
        assert_true(observed[0].equals(plan.collect(engine="cpu")))
        var launches = Int64(0)
        for row in range(observed[1].height()):
            launches += observed[1].item(row, "gpu_completed_launches").int64()
        assert_equal(launches, Int64(1))


# requires: metal
def test_metal_composition_uses_eight_value_inputs_and_independent_predicate() raises:
    _ = require_metal()
    var columns = List[Series]()
    for i in range(9):
        columns.append(
            Series(
                String(i),
                Column[Int32]([1, 2, 3, 4], [True, i % 2 == 0, True, True]),
            )
        )
    var frame = DataFrame(columns^).slice(1, 3)
    var expressions = List[Expr]()
    for i in range(4):
        expressions.append(
            (col(String(i * 2)) * col(String(i * 2 + 1))).sum().alias(String(i))
        )
    var plan = frame.lazy().filter(col("8") > 0).select_exprs(expressions)
    _close_bundle(execute_timed(plan)[0], plan.collect(engine="cpu"))
    _close_bundle(
        execute_timed(plan, zero_copy=False)[0], plan.collect(engine="cpu")
    )


# requires: metal
def test_metal_composition_checks_overflow_empty_and_exact_float_retry() raises:
    var runtime = require_metal()
    for wide in [False, True]:
        var frame: DataFrame
        if wide:
            frame = DataFrame(
                [
                    Series("a", Column[Int64]([Int64.max, Int64.max])),
                    Series("b", Column[Int64]([2, -2])),
                ]
            )
        else:
            frame = DataFrame(
                [
                    Series("a", Column[Int32]([Int32.max, Int32.max])),
                    Series("b", Column[Int32]([2, -2])),
                ]
            )
        var value = col("a") * col("b")
        for expression in [value.count(), value.mean()]:
            var plan = frame.lazy().select(expression)
            with assert_raises(contains="overflow"):
                _ = execute_timed(plan)
            with assert_raises(contains="overflow"):
                _ = plan.collect(accelerator=runtime)
        var mean = frame.lazy().select((col("a") * 1).mean())
        _close_bundle(execute_timed(mean)[0], mean.collect(engine="cpu"))
        var sum = frame.lazy().select_exprs(
            [(col("a") * 1).sum().alias("s"), col("b").count().alias("c")]
        )
        if wide:
            with assert_raises(contains="overflow"):
                _ = sum.collect(engine="cpu")
            with assert_raises(contains="overflow"):
                _ = execute_timed(sum)
        else:
            # Two Int32.max values add up to an Int64 value.
            var total = sum.collect(engine="cpu")
            assert_equal(total.item(0, "s").int64(), Int64(Int32.max) * 2)
            _close_bundle(execute_timed(sum)[0], total)
        var empty = (
            frame.clear()
            .lazy()
            .select_exprs(
                [
                    value.sum(min_count=1).alias("s"),
                    value.count().alias("c"),
                    value.mean().alias("m"),
                ]
            )
        )
        _close_bundle(execute_timed(empty)[0], empty.collect(engine="cpu"))
    var frame = DataFrame(
        [Series("f", Column[Float32]([Float32.max_finite, Float32.max_finite]))]
    )
    var value = col("f") * 1
    var exact = frame.lazy().select_exprs(
        [value.mean().alias("m"), value.count().alias("c")]
    )
    _close_bundle(execute_timed(exact)[0], exact.collect(engine="cpu"))
    var nonfinite = frame.lazy().select_exprs(
        [(col("f") * 2).sum().alias("s"), col("f").count().alias("c")]
    )
    with assert_raises(contains="CPU non-finite accumulation"):
        _ = execute_timed(nonfinite)
    _close_bundle(
        nonfinite.collect(accelerator=runtime), nonfinite.collect(engine="cpu")
    )


def test_late_metal_completion_preserves_the_warm_context_generation() raises:
    from dataframe_metal.calibration import _snapshot, record_warm_region

    var path = String("test-late-metal-completion")
    var key = String("region")
    var model = String('{"fixed_ns":100,"row_ns":1}')
    var profile = (
        '{"schema_version":2,"identity":{},"operators":{"pipeline:test":{"cpu":'
        + model
        + '}},"regions":{"region":{"pipeline_key":"pipeline:test",'
        + '"min_rows":1,"max_rows":100,"cpu":'
        + model
        + ',"accel":'
        + model
        + "}}}"
    )
    var initial = _snapshot(path, profile, key, "", 5)
    var base = initial[1].value().warm_generation
    var newest = base
    for offset in [2, 1, 2, 3, 2]:
        record_warm_region(path, key, base + offset)
        newest = max(newest, base + offset)
        var saved = _snapshot(path, profile, key, "", 5)
        assert_equal(saved[1].value().warm_generation, newest)
    for i in range(4):
        record_warm_region(path, key, newest, 5, 1_000, 101 + i)
    var warmed = _snapshot(path, profile, key, "", 5)
    var floor = warmed[1].value().sustained.floor_ratio
    assert_true(floor > 1)
    record_warm_region(path, key, newest - 1, 5, 1, 105)
    var delayed = _snapshot(path, profile, key, "", 5)
    assert_equal(delayed[1].value().sustained.floor_ratio, floor)
    record_warm_region(path, key, newest + 1, 5, 1, 106)
    var renewed = _snapshot(path, profile, key, "", 5)
    assert_equal(renewed[1].value().sustained.floor_ratio, 0)


def test_metal_calibration_validates_all_identity_dimensions_and_layouts() raises:
    from dataframe.json.value import JsonValue
    from dataframe_metal.calibration import (
        validate_identity,
        shape_key,
        pipeline_key,
    )
    from dataframe_metal.handoff import region_key

    var current = JsonValue(
        '{"runtime_build_id":"dataframe-mojo-metal-v2;cpu=a;metal=b","device":"M1","host":"h;thermal=0","workers":8}'
    )
    var valid = JsonValue(
        '{"schema_version":2,"identity":' + current.canonical() + "}"
    )
    assert_equal(validate_identity(valid, current), String())
    for identity in [
        '{"runtime_build_id":"changed","device":"M1","host":"h;thermal=0","workers":8}',
        '{"runtime_build_id":"dataframe-mojo-metal-v2;cpu=a;metal=b","device":"M2","host":"h;thermal=0","workers":8}',
        '{"runtime_build_id":"dataframe-mojo-metal-v2;cpu=a;metal=b","device":"M1","host":"h;thermal=1","workers":8}',
        '{"runtime_build_id":"dataframe-mojo-metal-v2;cpu=a;metal=b","device":"M1","host":"h;thermal=0","workers":4}',
    ]:
        var wrong = JsonValue(
            '{"schema_version":2,"identity":' + identity + "}"
        )
        assert_true(Bool(validate_identity(wrong, current)))
    assert_true(Bool(validate_identity(JsonValue('{"operators":{}}'), current)))
    var frame = _frame()
    var plain = frame.lazy().select(col("i").sum())
    var key = shape_key(plain, region_key(plain))
    assert_true(pipeline_key(plain).startswith("pipeline:select"))
    var nullable = (
        frame.with_column(
            Series("i", Column[Int32]([1, 5, 9], [True, False, True]))
        )
        .lazy()
        .select(col("i").sum())
    )
    assert_false(key == shape_key(nullable, region_key(nullable)))
    var chunked = (
        DataFrame(
            [
                Series._from_chunks(
                    [
                        frame.column("i").slice(0, 1),
                        frame.column("i").slice(1, 2),
                    ]
                )
            ]
        )
        .lazy()
        .select(col("i").sum())
    )
    assert_false(key == shape_key(chunked, region_key(chunked)))
    var independent = (
        DataFrame(
            [
                Series._from_chunks(
                    [
                        Series("i", Column[Int32]([1])),
                        Series("i", Column[Int32]([2, 3])),
                    ]
                )
            ]
        )
        .lazy()
        .select(col("i").sum())
    )
    assert_false(
        shape_key(chunked, region_key(chunked))
        == shape_key(independent, region_key(independent))
    )
    var different_geometry = (
        DataFrame(
            [
                Series._from_chunks(
                    [
                        frame.column("i").slice(0, 2),
                        frame.column("i").slice(2, 1),
                    ]
                )
            ]
        )
        .lazy()
        .select(col("i").sum())
    )
    assert_false(
        shape_key(chunked, region_key(chunked))
        == shape_key(different_geometry, region_key(different_geometry))
    )


# requires: metal
def test_unmeasured_layout_can_choose_cpu_executor_without_a_device_quote() raises:
    _ = require_metal()
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id
    from dataframe_metal.handoff import layout_keys, estimate

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    var i = _frame().column("i")
    var exact = DataFrame([i.copy()]).lazy().select(col("i").sum())
    var chunked = DataFrame(
        [Series._from_chunks([i.slice(0, 1), i.slice(1, 2)])]
    )
    var unseen = chunked.lazy().select(col("i").sum())
    var keys = layout_keys(exact)
    var other = layout_keys(unseen)
    assert_false(keys[0] == other[0])
    assert_equal(keys[1], other[1])
    var path = String("build/test-cpu-layout-fallback.json")
    _calibrate(path, 1, 1000, exact, 3, 3, materialized_family=keys[1])
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    assert_true("; on cpu (materialized)" in unseen.explain(engine="auto"))
    assert_equal(estimate(unseen, 3)[1], Float64(-1))
    assert_true(unseen.collect().equals(exact.collect(engine="cpu")))
    # Exact layout takes precedence, even when its CPU preference differs.
    assert_false("(materialized)" in exact.explain(engine="auto"))
    var short = (
        DataFrame([Series._from_chunks([i.slice(0, 1), i.slice(1, 1)])])
        .lazy()
        .select(col("i").sum())
    )
    assert_false("(materialized)" in short.explain(engine="auto"))
    _ = configured^


# requires: metal
def test_metal_calibration_rejects_overwritten_cached_models_and_outside_rows() raises:
    _ = require_metal()
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id
    from dataframe_metal.calibration import measured_cost, shape_key
    from dataframe_metal.handoff import region_key, estimate

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    var plan = (
        _columns(100_000, False)
        .lazy()
        .filter(col("i") > 0)
        .select(col("i").sum())
    )
    var path = String("build/test-handoff-cache-coherence.json")
    _calibrate(path, 50, 0.1, plan, 100_000, 100_000)
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    var key = shape_key(plan, region_key(plan))
    assert_true(measured_cost(key, 100_000) > 0)
    assert_equal(measured_cost(key, 0), Float64(-1))
    assert_equal(measured_cost(key, 1_000_000_001), Float64(-1))
    assert_equal(estimate(plan, 0)[1], Float64(-1))
    assert_equal(estimate(plan, 1_000_000)[1], Float64(-1))
    var outside = (
        _columns(100, False).lazy().filter(col("i") > 0).select(col("i").sum())
    )
    assert_false("; on metal:0" in outside.explain(engine="auto"))
    _calibrate(path, 0.01, 100, plan, 100_000, 100_000)
    assert_equal(measured_cost(key, 100_000), Float64(-1))
    assert_true("no measured cost" in plan.explain(engine="auto"))
    _ = configured^


# requires: metal
def test_metal_pipeline_adjudicates_changed_float_values_on_cpu() raises:
    _ = require_metal()
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id
    from dataframe.json.value import JsonValue

    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    var tiny = bitcast[DType.float32](UInt32(1))
    var frame = DataFrame([Series("f", Column[Float32]([tiny, tiny]))])
    var value = col("f") * lit(Float32(2))
    var plan = frame.lazy().select_exprs(
        [
            value.sum().alias("s"),
            value.count().alias("c"),
            value.mean().alias("m"),
        ]
    )
    var expected = plan.collect(engine="cpu")
    assert_equal(
        bitcast[DType.uint32](expected.item(0, "s").float32()), UInt32(4)
    )
    var path = String("build/test-handoff-changed-values.json")
    _calibrate(path, 50_000_000, 0.1, plan)
    var configured = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    assert_true("; on metal:0" in plan.explain(engine="auto"))
    var trace_path = String("build/test-handoff-adjudication-trace.jsonl")
    with open(trace_path, "w") as target:
        target.write("")
    var trace = ScopedEnvironment("DATAFRAME_METAL_PLACEMENT_TRACE", trace_path)
    var detailed_path = String(
        "build/test-handoff-adjudication-pipelines.jsonl"
    )
    with open(detailed_path, "w") as target:
        target.write("")
    var detailed = ScopedEnvironment("DATAFRAME_EXECUTION_TRACE", detailed_path)
    var actual = plan.collect(engine="auto")
    assert_true(actual.equals(expected))
    assert_equal(
        bitcast[DType.uint32](actual.item(0, "s").float32()), UInt32(4)
    )
    var traced = String()
    with open(trace_path, "r") as source:
        traced = source.read()
    assert_true('"engine":"cpu-adjudication"' in traced, traced)
    assert_false('"engine":"metal"' in traced, traced)
    var profiled = plan.profile(engine="auto")
    assert_true(profiled[0].equals(expected))
    var adjudicated = False
    for row in range(profiled[1].height()):
        if (
            profiled[1].item(row, "fallback_reason").string()
            != "data_fault_adjudication"
        ):
            continue
        adjudicated = True
        assert_equal(profiled[1].item(row, "result_device").string(), "cpu")
        assert_equal(
            profiled[1].item(row, "device_status").string(), "cpu_fallback"
        )
        var launches = profiled[1].item(row, "gpu_launches").int64()
        assert_true(launches > 0)
        assert_equal(
            profiled[1].item(row, "gpu_completed_launches").int64(), launches
        )
        assert_true(profiled[1].item(row, "result_used").bool())
    assert_true(adjudicated)
    var query_ids = List[Int]()
    with open(detailed_path, "r") as source:
        for line in source.read().splitlines():
            var record = JsonValue(String(line))
            var id = Int(record.get("query_id").text)
            if id not in query_ids:
                query_ids.append(id)
    # collect and profile each own one trace; their CPU retries are internal.
    assert_equal(len(query_ids), 2)
    _ = detailed^
    _ = trace^
    _ = configured^


def test_metal_calibration_corpus_checks_shared_arithmetic_mean_and_both_null_masks() raises:
    from benchmarks.metal.bench_metal_calibration import (
        _table,
        _chunks,
        _reference,
        _expressions,
    )
    from dataframe_metal.calibration_capture import _check
    from dataframe_metal.composition_plan import plan_composition

    for nulls in [False, True]:
        var example = _reference(32, nulls, 4)
        assert_equal(
            example.item(0, "count").int64(), Int64(16 if nulls else 24)
        )
        assert_equal(
            example.item(0, "sales").float32(), Float32(-1 if nulls else 2)
        )
        assert_equal(
            example.item(0, "mean").float64(), -0.0625 if nulls else 1.0 / 12
        )
        for rows in [32, 65, 127]:
            var source = _table(rows, nulls)
            for chunks in [1, 8]:
                var frame = _chunks(source, chunks)
                var plan = (
                    frame.lazy()
                    .filter(col("p") > 0)
                    .select_exprs(_expressions(4))
                )
                var matched = plan_composition(plan)
                assert_true(Bool(matched))
                assert_equal(len(matched.value().fields), 2)
                assert_true(matched.value().precise_float)
                _check(plan.collect(engine="cpu"), _reference(rows, nulls, 4))


def test_metal_calibration_check_preserves_exact_grouped_answers() raises:
    from dataframe_metal.calibration_capture import _check

    var a = List[Int64]()
    var b = List[Int64]()
    for row in range(65536):
        a.append((Int64(1) << 60) + Int64(row))
        b.append((Int64(1) << 60) + Int64(row))
    var expected = DataFrame([Series("key", Column[Int64](a^))])
    var actual = DataFrame([Series("key", Column[Int64](b^))])
    _check(actual, expected)
    _check(concat([actual.slice(0, 13), actual.slice(13, 65523)]), expected)
    var different = DataFrame(
        [Series("key", Column[Int64]([(Int64(1) << 60) + 1]))]
    )
    with assert_raises(contains="integer answer differs"):
        _check(different, expected.slice(0, 1))
    var absent = DataFrame([Series("key", Column[Int64]([0], [False]))])
    with assert_raises(contains="answer null differs"):
        _check(absent, expected.slice(0, 1))
    _check(absent, DataFrame([Series("key", Column[Int64]([99], [False]))]))
    var float_expected = DataFrame(
        [Series("f", Column[Float64]([Float64("nan"), Float64("inf"), 0, 1]))]
    )
    _check(
        DataFrame(
            [
                Series(
                    "f",
                    Column[Float64](
                        [Float64("nan"), Float64("inf"), -0.0, 1 + 1e-13]
                    ),
                )
            ]
        ),
        float_expected,
    )
    with assert_raises(contains="floating answer differs"):
        _check(
            DataFrame([Series("f", Column[Float64]([0, 0, 0, 1]))]),
            float_expected,
        )


def _typed_composition_cases() raises -> List[LazyFrame]:
    var columns = List[Series]()
    var valid = List[Bool]([True, False, True])
    for i in range(4):
        columns.append(Series("i" + String(i), Column[Int32]([1, 2, 3], valid)))
        columns.append(
            Series(
                "l" + String(i),
                Column[Int64](
                    [
                        (Int64(1) << 40) + 1,
                        (Int64(1) << 40) + 2,
                        (Int64(1) << 40) + 3,
                    ],
                    valid,
                ),
            )
        )
        columns.append(
            Series("f" + String(i), Column[Float32]([1, 2, 3], valid))
        )
    columns.append(Series("p", Column[Int32]([1, 1, 1])))
    var frame = DataFrame(columns^)
    var result = List[LazyFrame]()
    for arity in range(1, 5):
        for floats in range(arity + 1):
            for narrow in range(arity - floats + 1):
                var names = List[String]()
                for i in range(floats):
                    names.append("f" + String(i))
                for i in range(narrow):
                    names.append("i" + String(i))
                for i in range(arity - floats - narrow):
                    names.append("l" + String(i))
                for means in [False, True]:
                    var expressions = List[Expr]()
                    for i in range(arity - 1, -1, -1):
                        var name = names[i].copy()
                        var value = col(name) + 1
                        if name.startswith("l"):
                            value = col(name) + lit(Int64(1))
                        elif name.startswith("f"):
                            value = col(name) + lit(Float32(1))
                        expressions.append(value.sum().alias("s_" + name))
                        expressions.append(value.count().alias("c_" + name))
                        if means:
                            expressions.append(value.mean().alias("m_" + name))
                    result.append(
                        frame.lazy()
                        .filter(col("p") > 0)
                        .select_exprs(expressions)
                    )
    return result^


def test_composed_schema_packs_native_types_and_remaps_all_output_aliases() raises:
    from dataframe_metal.composition_plan import (
        plan_composition,
        single_float_composition,
        composition_key,
    )

    var cases = _typed_composition_cases()
    assert_equal(len(cases), 68)
    for query in cases:
        var matched = plan_composition(query)
        assert_true(Bool(matched))
        ref plan = matched.value()
        var rank = -1
        for field in plan.fields:
            var current = 0 if field.dtype == DataType.FLOAT32 else (
                1 if field.dtype == DataType.INT32 else 2
            )
            assert_true(current >= rank)
            rank = current
        ref expressions = query._plan._nodes[len(query._plan._nodes) - 1].exprs
        for i in range(len(plan.outputs)):
            assert_equal(
                plan.fields[plan.outputs[i].field].left,
                expressions[i]._nodes[0].text,
            )
        if not single_float_composition(plan):
            assert_true(
                composition_key(plan).startswith(
                    "composed_reductions:v2:typed_fields:"
                )
            )


# requires: metal
def test_composed_typed_native_fields_match_cpu_across_all_arities() raises:
    _ = require_metal()
    var runtime = MetalRuntime()
    for query in _typed_composition_cases():
        var expected = query.collect(engine="cpu")
        _close_bundle(execute_timed(query)[0], expected)
        _close_bundle(execute_timed(query, zero_copy=False)[0], expected)
        _close_bundle(query.collect(accelerator=runtime), expected)


# requires: metal
def test_composed_typed_native_float_sums_adjudicate_underflow_without_affecting_counts() raises:
    _ = require_metal()
    var runtime = MetalRuntime()
    var tiny = bitcast[DType.float32](UInt32(1))
    var frame = DataFrame(
        [
            Series("i", Column[Int32]([1, 2])),
            Series("f", Column[Float32]([tiny, tiny])),
            Series("l", Column[Int64]([3, 4])),
        ]
    )
    var query = frame.lazy().select_exprs(
        [
            (col("i") + 1).sum().alias("i"),
            col("f").sum().alias("f"),
            col("l").count().alias("n"),
        ]
    )
    with assert_raises(contains="gradual underflow"):
        _ = execute_timed(query)
    var actual = query.collect(accelerator=runtime)
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(
        bitcast[DType.uint32](actual.item(0, "f").float32()), UInt32(2)
    )
    var count = frame.lazy().select_exprs(
        [
            (col("i") + 1).sum().alias("i"),
            col("f").count().alias("f"),
            col("l").count().alias("n"),
        ]
    )
    assert_true(execute_timed(count)[0].equals(count.collect(engine="cpu")))
    var mean = frame.lazy().select_exprs(
        [
            (col("i") + 1).sum().alias("i"),
            col("f").mean().alias("f"),
            col("l").count().alias("n"),
        ]
    )
    assert_true(execute_timed(mean)[0].equals(mean.collect(engine="cpu")))


# requires: metal
def test_priced_automatic_group_budget_fallback_and_paged_retry() raises:
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id
    from dataframe_metal.calibration import _snapshot
    from dataframe_metal.handoff import layout_key
    from tests.execution_modes.test_metal_group_keys import _rare_tuple_fixture

    _ = require_metal()
    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    # The deterministic sample sees one tuple. The first dispatch discovers
    # 301 and requests the larger global table after its commands complete.
    var fixture = _rare_tuple_fixture()
    var query = (
        fixture[0]
        .lazy()
        .group_by(["a", "b"], maintain_order=True)
        .agg(
            [
                col("v").sum().alias("s"),
                col("v").count().alias("n"),
                col("v").mean().alias("avg"),
                col("v").min().alias("lo"),
                col("v").max().alias("hi"),
                col("v").len().alias("rows"),
            ]
        )
    )
    var path = String("build/test-handoff-budget-group-retry.json")
    _calibrate(path, 50_000_000, 0.1, query)
    var calibrated = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    assert_true("; on metal:0" in query.explain(engine="auto"))
    var key = layout_key(query)
    var profile = String()
    with open(path, "r") as source:
        profile = source.read()
    var before = _snapshot(path, profile, key, "", fixture[0].height())
    assert_true(Bool(before[1]))
    var previous_generation = before[1].value().warm_generation
    # 4 MiB admits the first 512-slot per-block state and rejects the
    # 131072-slot global retry. A compact paged table must then finish
    # on Metal. One byte cannot hold even a single slot.
    for budget in [1, 4 * 1024 * 1024, -1]:
        var limited = ScopedEnvironment(
            "DATAFRAME_ACCEL_MEMORY_LIMIT",
            String(budget) if budget >= 0 else String(),
        )
        assert_true(query.collect(engine="auto").equals(fixture[1]))
        var measured = query.profile(engine="auto")
        assert_true(measured[0].equals(fixture[1]))
        var reports = 0
        for r in range(measured[1].height()):
            if not measured[1].item(r, "result_used").bool():
                continue
            var reason = measured[1].item(r, "fallback_reason").string()
            var device = measured[1].item(r, "result_device").string()
            if reason != "device_memory_budget" and device != "metal":
                continue
            reports += 1
            var launches = measured[1].item(r, "gpu_launches").int64()
            assert_equal(
                measured[1].item(r, "gpu_completed_launches").int64(), launches
            )
            if budget != 1:
                assert_equal(device, "metal")
                assert_equal(
                    measured[1].item(r, "device_status").string(), "completed"
                )
                if budget < 0:
                    assert_equal(launches, 4)
                else:
                    assert_true(launches > 4)
            else:
                assert_equal(reason, "device_memory_budget")
                assert_equal(device, "cpu")
                assert_equal(
                    measured[1].item(r, "device_status").string(),
                    "cpu_fallback",
                )
                assert_equal(launches, Int64(0))
        assert_equal(reports, 1)
        # A rejected owner never launches. The successful paged retry
        # spans two contexts because the failed table releases its lease.
        # Neither is evidence of warm execution on one cached context.
        var saved = _snapshot(path, profile, key, "", fixture[0].height())
        assert_true(Bool(saved[1]))
        if budget >= 0:
            assert_equal(saved[1].value().warm_generation, previous_generation)
            assert_equal(saved[1].value().sustained.last_ns, 0)
        else:
            assert_true(saved[1].value().warm_generation > 0)
        _ = limited^
    _ = calibrated^
