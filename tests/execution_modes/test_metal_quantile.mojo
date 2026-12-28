"""One or two sorted tickets determine an exact ungrouped order statistic."""
# contract-group: execution.backends
from std.math import nan, isnan
from std.memory import ArcPointer
from std.testing import assert_true, assert_equal, assert_raises
from dataframe import Column, DataFrame, Series, DataType, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.quantile import plan_quantile, execute_quantile


# requires: metal
def test_metal_quantile_interpolates_selected_ranks() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var x = Series._from_chunks(
        [
            Series(
                "x", Column[Int64]([0, 11, 4, 2], [True, True, False, True])
            ).slice(1, 3),
            Series("x", Column[Int64]([5, 7, -1, 9])),
        ]
    )
    var frame = DataFrame([x^])
    var methods = List[String](
        ["linear", "lower", "higher", "midpoint", "nearest"]
    )
    var expected = List[Float64]([8.5, 7, 9, 8, 9])
    for i in range(len(methods)):
        var q = frame.lazy().select(
            col("x").quantile(0.75, methods[i]).alias("p")
        )
        var plan = plan_quantile(q)
        assert_true(Bool(plan))
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        var answer = execute_quantile(q, plan.value(), i % 2 == 0)[0].copy()
        assert_equal(answer.column("p").float64().value(0), expected[i])
        assert_equal(
            obs[].download_bytes.load(), Int64(8 if i == 0 or i == 3 else 4)
        )
    var med = frame.lazy().select(col("x").median())
    assert_equal(
        execute_quantile(med, plan_quantile(med).value(), True)[0]
        .copy()
        .column("x")
        .float64()
        .value(0),
        Float64(6),
    )
    med._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_quantile(med, plan_quantile(med).value(), False)
    assert_true(not plan_quantile(frame.lazy().select(col("x").quantile(1.1))))
    assert_true(
        not plan_quantile(frame.lazy().select(col("x").quantile(0.5, "bad")))
    )


# requires: metal
def test_metal_quantile_nan_endpoints_empty_and_multi_tile() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [Series("f", Column[Float32]([nan[DType.float32](), 1, 9, 1]))]
    )
    for q in [Float64(0), 0.5, 1]:
        var query = frame.lazy().select(col("f").quantile(q))
        var answer = (
            execute_quantile(query, plan_quantile(query).value(), True)[0]
            .copy()
            .column("f")
            .float32()
            .value(0)
        )
        if q == 1:
            assert_true(isnan(answer))
        else:
            assert_equal(answer, Float32(1 if q == 0 else 5))
    for size in [0, 3]:
        var missing = DataFrame([Series.full_null("x", DataType.FLOAT64, size)])
        var median = missing.lazy().select(col("x").median())
        var result = execute_quantile(
            median, plan_quantile(median).value(), True
        )[0].copy()
        assert_equal(result.column("x").null_count(), 1)
    var values = List[Int32]()
    for i in range(2051):
        values.append(Int32((i * 17) % 2051))
    var data = DataFrame([Series("x", Column[Int32](values^))])
    for q in [Float64(0), 0.125, 0.5, 0.875, 1]:
        var query = data.lazy().select(col("x").quantile(q))
        var answer = execute_quantile(
            query, plan_quantile(query).value(), False
        )[0].copy()
        assert_equal(answer.column("x").float64().value(0), q * 2050)


# requires: metal
def test_metal_quantile_all_sort_widths_and_multiple_columns() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.general_sort_plan import SORT_DTYPES
    from dataframe import Expr

    _ = require_metal()
    var columns = List[Series]()
    var exprs = List[Expr]()
    comptime for i in range(len(SORT_DTYPES)):
        comptime D = SORT_DTYPES[i]
        var name = DataType.of(D).name()
        columns.append(
            Series(
                name,
                Column[Scalar[D]](
                    [7, 3, 4, 5, 1], [True, True, False, True, True]
                ),
            )
        )
        var expr = col(name).median()
        comptime if D == DType.float32:
            expr = expr.cast(DataType.FLOAT32)
        exprs.append(expr^)
    var frame = DataFrame(columns^)
    var query = frame.lazy().select_exprs(exprs)
    var plan = plan_quantile(query)
    assert_true(Bool(plan))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var result = execute_quantile(query, plan.value(), True)[0].copy()
    assert_equal(obs[].download_bytes.load(), Int64(8 * frame.width()))
    for name in frame.columns():
        var dtype = frame.column(name).dtype()
        var expected = (
            dtype if dtype
            in [DataType.FLOAT16, DataType.FLOAT32] else DataType.FLOAT64
        )
        assert_true(result.column(name).dtype() == expected)
        assert_equal(
            result.column(name).cast(DataType.FLOAT64).float64().value(0),
            Float64(4),
        )
    assert_true(query.collect(engine="cpu").equals(result))
    var high = UInt128(1) << 80
    var wide = DataFrame(
        [Series("w", Column[UInt128]([high + 2, 1, high, high - 1, 5]))]
    )
    var q = wide.lazy().select(col("w").quantile(0.75, "nearest"))
    assert_equal(
        execute_quantile(q, plan_quantile(q).value(), False)[0]
        .item()
        .float64(),
        high.cast[DType.float64](),
    )
    var missing = DataFrame([Series.full_null("x", DataType.FLOAT16, 3)])
    var m = missing.lazy().select(col("x").median())
    var blank = execute_quantile(m, plan_quantile(m).value(), True)[0].copy()
    assert_true(blank.column("x").dtype() == DataType.FLOAT16)
    assert_equal(blank.column("x").null_count(), 1)
    assert_true(
        not plan_quantile(
            frame.lazy().select_exprs([exprs[0].copy(), exprs[0].copy()])
        )
    )


# requires: metal
def test_metal_quantile_shares_sorts_for_sparse_interleaved_ranks() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Int32]()
    for i in range(4097):
        values.append(Int32(4096 - i))
    var x = Series("x", Column[Int32](values^))
    var frame = DataFrame([x.copy(), x.rename("y")])
    var query = frame.lazy().select_exprs(
        [
            col("x").quantile(1.0).alias("high"),
            col("y").quantile(0.0).alias("other"),
            col("x").quantile(0.0).alias("low"),
            col("x").median().alias("median"),
            col("x").quantile(0.5, "higher").alias("again"),
        ]
    )
    var expected = DataFrame(
        [
            Series("high", Column[Float64]([4096])),
            Series("other", Column[Float64]([0])),
            Series("low", Column[Float64]([0])),
            Series("median", Column[Float64]([2048])),
            Series("again", Column[Float64]([2048])),
        ]
    )
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var actual = execute_quantile(query, plan_quantile(query).value(), True)[
        0
    ].copy()
    assert_true(actual.equals(expected))
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(obs[].download_bytes.load(), Int64(16))
    var tail = frame.lazy().select_exprs(
        [
            col("x").quantile(0.999, "linear").alias("a"),
            col("x").quantile(0.999, "higher").alias("b"),
        ]
    )
    var tail_obs = ArcPointer(DeviceObservation())
    tail._plan._device_observation = tail_obs
    var selected = execute_quantile(tail, plan_quantile(tail).value(), False)[
        0
    ].copy()
    assert_equal(selected.item(0, "b").float64(), Float64(4092))
    assert_true(selected.equals(tail.collect(engine="cpu")))
    assert_equal(tail_obs[].download_bytes.load(), Int64(8))


# requires: metal
def test_metal_digest_unit_centroids() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [10, 0, 80, 20, 99], [True, True, True, True, False]
                ),
            )
        ]
    )
    var query = frame.lazy().select(col("x").approx_quantile(0.25))
    var plan = plan_quantile(query)
    assert_true(Bool(plan))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var direct = execute_quantile(query, plan.value(), True)[0].copy()
    assert_true(obs[].download_bytes.load() > 0)
    assert_equal(direct.item(0, "x").int32(), Int32(5))
    var expected = query.collect(engine="cpu")
    assert_true(direct.equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var large = DataFrame(
        [Series("x", Column[Int32](List[Int32](length=65537, fill=1)))]
    )
    assert_true(
        not plan_quantile(large.lazy().select(col("x").approx_quantile(0.5)))
    )
    assert_true(
        not plan_quantile(frame.lazy().select(col("x").approx_quantile(-0.1)))
    )
    var wide = DataFrame([Series("x", Column[Int64]([1, 2]))])
    assert_true(
        not plan_quantile(wide.lazy().select(col("x").approx_quantile(0.5)))
    )


# requires: metal
def test_metal_digest_batches() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe.kernels.tdigest import TDigest
    from tests.public_contracts.test_approx_quantile import _within

    _ = require_metal()
    for size in [1, 63, 64, 799, 800, 801, 3581, 65536]:
        var entries = List[Int32]()
        var valid = List[Bool]()
        var sketch = TDigest()
        var sorted = List[Float64]()
        for i in range(size):
            var v = Int32((i * 683) % 1999 - 968)
            if i == 0:
                v = Int32.max
            elif i == 1:
                v = Int32.min
            entries.append(v)
            var keep = size <= 801 or i % 7 != 3
            valid.append(keep)
            if keep:
                sketch.add(Float64(v))
                sorted.append(Float64(v))
        sort(sorted)
        var raw = Series("x", Column[Int32](entries^, valid))
        var frame = DataFrame(
            [
                Series._from_chunks(
                    [
                        raw.slice(0, size // 2),
                        raw.slice(size // 2, size - size // 2),
                    ]
                )
            ]
        )
        var query = frame.lazy().select(
            col("x").approx_quantile(0.39).alias("p"),
            col("x").approx_quantile(0.98).alias("q"),
        )
        var plan = plan_quantile(query)
        assert_true(Bool(plan))
        var direct = execute_quantile(query, plan.value(), True)[0].copy()
        assert_equal(
            direct.item(0, "p").int32(), Int32(round(sketch.quantile(0.39)))
        )
        assert_equal(
            direct.item(0, "q").int32(), Int32(round(sketch.quantile(0.98)))
        )
        # Metal sorts the batches of a single CPU sketch and must match
        # that sketch exactly. The public CPU scheduler can merge several
        # partial sketches in a different order. Check the documented rank
        # bound for both results against the original sorted sample.
        var reference = query.collect(engine="cpu")
        for result in [direct.copy(), reference.copy()]:
            assert_true(result.columns() == List[String](["p", "q"]))
            assert_equal(result.height(), 1)
            for name in ["p", "q"]:
                assert_true(result.column(name).dtype() == DataType.INT32)
                var q = 0.39 if name == "p" else 0.98
                _within(sorted, q, Float64(result.item(0, name).int32()), name)
        if size < 64:
            assert_true(direct.equals(reference))
    var nulls = DataFrame([Series.full_null("x", DataType.INT32, 5)])
    var empty = nulls.lazy().select(col("x").approx_quantile(0.5))
    var output = execute_quantile(empty, plan_quantile(empty).value(), True)[
        0
    ].copy()
    assert_true(output.column("x").dtype() == DataType.INT32)
    assert_true(output.item(0, "x").is_null())
