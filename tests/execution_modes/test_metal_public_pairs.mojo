"""Direct lazy SELECT execution for one Int32 pair."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, StringColumn, Expr, col
from dataframe_metal.public_pairs import execute_pair_select, plan_pair_select
from dataframe.execution_observation import DeviceObservation
from std.memory import ArcPointer
from std.math import isnan


from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_public_lazy_pair_select_matches_cpu_with_nullable_filtered_pairs() raises:
    from dataframe import corr, cov

    var source = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([1, 2, 3, 4, 5], [True, True, False, True, True]),
            ),
            Series(
                "y",
                Column[Int32]([4, 3, 2, 1, 0], [True, False, True, True, True]),
            ),
        ]
    )
    var query = (
        source.lazy()
        .filter(col("x") >= 2)
        .select_exprs(
            [
                corr(col("x"), col("y")).alias("r"),
                cov(col("x"), col("y"), ddof=0).alias("c"),
            ]
        )
    )
    var routed = query.profile(accelerator=require_metal())
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var offered = plan_pair_select(query)
    assert_true(Bool(offered))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    for mapped in [True, False]:
        var actual = execute_pair_select(query, offered.value(), mapped)[
            0
        ].copy()
        assert_equal(actual.item(0, "r").float64(), Float64(-1))
        assert_equal(actual.item(0, "c").float64(), Float64(-0.25))
        assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(obs[].completed_launches.load() >= 2)
    var direct = source.lazy().select(cov(col("x"), col("y"), ddof=3))
    assert_equal(
        execute_pair_select(direct, plan_pair_select(direct).value())[0]
        .item()
        .float64(),
        Float64(0),
    )
    var empty = (
        source.lazy()
        .filter(col("y") < 0)
        .select_exprs(
            [
                corr(col("x"), col("y")).alias("r"),
                cov(col("x"), col("y")).alias("c"),
            ]
        )
    )
    var none = execute_pair_select(empty, plan_pair_select(empty).value())[
        0
    ].copy()
    assert_true(isnan(none.item(0, "r").float64()))
    assert_true(none.item(0, "c").is_null())
    query._plan._device_memory_limit = 2
    with assert_raises(contains="budget"):
        _ = execute_pair_select(query, offered.value(), False)


# requires: metal
def test_metal_public_pair_select_rejects_unmatched_or_non_int32_inputs() raises:
    from dataframe import corr

    var mismatch = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3])),
            Series("y", Column[Int32]([3, 2, 1])),
            Series("z", Column[Int32]([0, 1, 0])),
        ]
    )
    var different = mismatch.lazy().select_exprs(
        [
            corr(col("x"), col("y")).alias("a"),
            corr(col("x"), col("z")).alias("b"),
        ]
    )
    assert_true(not plan_pair_select(different))
    var floats = DataFrame(
        [
            Series("x", Column[Float32]([1, 2, 3])),
            Series("y", Column[Float32]([3, 2, 1])),
        ]
    )
    assert_true(
        not plan_pair_select(floats.lazy().select(corr(col("x"), col("y"))))
    )


def _pair_data() raises -> DataFrame:
    var x = List[Int32]()
    var y = List[Int32]()
    var labels = List[String]()
    var known = List[Bool]()
    var left = List[Bool]()
    var right = List[Bool]()
    for i in range(2066):
        x.append(Int32(i % 43 - 21))
        y.append(Int32(i % 19 - 2 * (i % 43)))
        labels.append("east" if i % 3 else "west")
        known.append(i % 11 != 0)
        left.append(i % 7 != 3)
        right.append(i % 5 != 1)
    var a = Series("x", Column[Int32](x^, left))
    var b = Series("y", Column[Int32](y^, right))
    var text = Series("region", StringColumn(labels, known))
    return DataFrame(
        [
            Series._from_chunks([a.slice(3, 15), a.slice(18, 2038)]),
            Series._from_chunks([b.slice(1, 723), b.slice(724, 1330)]),
            Series._from_chunks([text.slice(5, 259), text.slice(264, 1794)]),
        ]
    )


def _pair_outputs() -> List[Expr]:
    from dataframe import corr, cov

    var x = col("x")
    var y = col("y")
    return [
        corr(x, y).alias("r"),
        cov(x, y, ddof=0).alias("population"),
        cov(x, y).alias("sample"),
        cov(x, y, ddof=3).alias("adjusted"),
    ]


def _same_pairs(actual: DataFrame, expected: DataFrame) raises:
    for name in expected.columns():
        var a = actual.item(0, name).float64()
        var b = expected.item(0, name).float64()
        assert_true(abs(a - b) <= 1.0e-11 * max(Float64(1), abs(b)))


# requires: metal
def test_metal_windowed_pair_summaries() raises:
    from dataframe_metal.handoff import region_key
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var frame = _pair_data()
    var east = col("region").str().starts_with("e")
    var west = col("region").str().contains("^west$")
    var high = col("x") > 0
    var gap = col("region").is_null()
    for predicate in [
        east.copy(),
        gap.copy(),
        ~(west | high),
        east & high,
        (west & ~high) | (east & high),
        gap | high,
    ]:
        var query = frame.lazy().filter(predicate).select_exprs(_pair_outputs())
        assert_true(region_key(query).startswith("paired_windows:v1:"))
        var expected = query.collect(engine="cpu")
        var direct = query.profile(accelerator=runtime)
        _same_pairs(direct[0], expected)
        var last = direct[1].height() - 1
        assert_equal(direct[1].item(last, "result_device").string(), "metal")
        assert_true(direct[1].item(last, "result_used").bool())
        assert_true(direct[1].item(last, "download_bytes").int64() <= 720)
        for optimize in [False, True]:
            var bounded = query.profile(
                accelerator=MetalRuntime(memory_limit_bytes=4096),
                optimize=optimize,
            )
            assert_true(bounded[0].equals(direct[0]))
            ref report = bounded[1]
            var end = report.height() - 1
            assert_true(report.item(end, "peak_reserved_bytes").int64() <= 4096)
            assert_equal(report.item(end, "result_device").string(), "metal")
            assert_true(
                report.item(end, "gpu_completed_launches").int64()
                > direct[1].item(last, "gpu_completed_launches").int64()
            )
    var chain = (
        frame.lazy().filter(east).filter(high).select_exprs(_pair_outputs())
    )
    var result = chain.profile(accelerator=runtime)
    _same_pairs(result[0], chain.collect(engine="cpu"))
    var last = result[1].height() - 1
    assert_equal(
        result[1].item(last, "gpu_completed_launches").int64(), Int64(8)
    )
    var automatic = chain.profile(engine="auto")
    last = automatic[1].height() - 1
    assert_equal(automatic[1].item(last, "gpu_launches").int64(), Int64(0))
    for plan in [frame.lazy(), frame.lazy().filter(high)]:
        var query = plan.select_exprs(_pair_outputs())
        var limited = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=2048)
        )
        _same_pairs(limited[0], query.collect(engine="cpu"))
        var end = limited[1].height() - 1
        assert_true(limited[1].item(end, "gpu_completed_launches").int64() > 1)
        assert_true(limited[1].item(end, "peak_reserved_bytes").int64() <= 2048)


# requires: metal
def test_metal_windowed_pair_edges() raises:
    from dataframe import corr, cov
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([Int32.min, Int32.max, Int32.min, Int32.max, 42]),
            ),
            Series(
                "y",
                Column[Int32]([Int32.max, Int32.min, Int32.max, Int32.min, 0]),
            ),
            Series(
                "region", StringColumn(["a", "a", "a", "a", String("b") * 8192])
            ),
        ]
    )
    var a = col("region") == "a"
    var query = frame.lazy().filter(a).select_exprs(_pair_outputs())
    var actual = query.collect(accelerator=runtime)
    _same_pairs(actual, query.collect(engine="cpu"))
    assert_equal(actual.item(0, "r").float64(), Float64(-1))
    var self_pair = frame.lazy().filter(a).select(corr(col("x"), col("x")))
    assert_equal(
        self_pair.collect(accelerator=runtime).item().float64(), Float64(1)
    )
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 1024
    with assert_raises(contains="budget"):
        _ = execute_pair_select(query, plan_pair_select(query).value())
    assert_equal(stats[].launches.load(), Int64(0))
    for source in [frame.copy(), frame.clear()]:
        var empty = source.lazy().filter(a & ~a).select_exprs(_pair_outputs())
        var none = execute_pair_select(empty, plan_pair_select(empty).value())[
            0
        ].copy()
        assert_true(isnan(none.item(0, "r").float64()))
        assert_true(none.item(0, "sample").is_null())
    var one = frame.lazy().filter(~a).select(cov(col("x"), col("y"), ddof=3))
    assert_equal(
        one.collect(accelerator=MetalRuntime()).item().float64(), Float64(0)
    )
