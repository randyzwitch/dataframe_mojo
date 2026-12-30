"""Keep text filter flags on the device across numeric summaries."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe import Column, DataFrame, Expr, Series, StringColumn, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.handoff import region_key, supports
from dataframe_metal.metal import MetalRuntime
from dataframe_metal.text_summary import plan_text_summary, execute_text_summary
from tests.support.metal_outcomes import require_metal, same_outcome


def _input() raises -> DataFrame:
    var labels = List[String]()
    var mask = List[Bool]()
    var values = List[Int64]()
    var valid = List[Bool]()
    var weights = List[Float32]()
    var ids = List[Int32]()
    for i in range(4114):
        labels.append("é42" if i % 3 else "skip")
        mask.append(i % 17 != 0)
        values.append(Int64(i % 103 - 51) * Int64(Int64(1) << 34))
        valid.append(i % 7 != 0)
        weights.append(Float32(i % 25 - 12) / 4)
        ids.append(Int32(i % 13 - 6))
    var text = Series("s", StringColumn(labels^, mask^))
    var v = Series("v", Column[Int64](values^, valid^))
    return DataFrame(
        [
            Series._from_chunks([text.slice(3, 1739), text.slice(1742, 2364)]),
            Series._from_chunks(
                [v.slice(5, 7), v.slice(12, 2340), v.slice(2352, 1756)]
            ),
            Series("i", Column[Int32](ids^)).slice(1, 4103),
            Series("w", Column[Float32](weights^)).slice(4, 4103),
        ]
    )


def _outputs() -> List[Expr]:
    var v = col("v")
    var w = col("w")
    return [
        v.sum().alias("sum"),
        v.mean().alias("avg"),
        v.count().alias("count"),
        v.null_count().alias("missing"),
        v.len().alias("rows"),
        v.min().alias("min"),
        v.max().alias("max"),
        v.sum(min_count=4000).alias("guarded"),
        col("i").sum().alias("i_sum"),
        col("i").max().alias("i_max"),
        w.mean().alias("w_avg"),
        w.sum().alias("w_sum"),
        w.min().alias("w_min"),
    ]


# requires: metal
def test_metal_text_summary_reuses_device_flags_for_all_fields() raises:
    var runtime = require_metal()
    var frame = _input()
    var s = col("s").str()
    for predicate in [
        s.contains("^é[0-9]+$"),
        s.contains("^[éa]+"),
        s.contains("^(é[0-9]+|skip.*)$"),
        col("s") == "é42",
        ~s.starts_with("skip"),
        s.ends_with("absent"),
    ]:
        var query = frame.lazy().filter(predicate).select_exprs(_outputs())
        var plan = plan_text_summary(query)
        assert_true(Bool(plan))
        assert_true(supports(query))
        assert_true(region_key(query).startswith("text_summary:v1:"))
        var expected = query.collect(engine="cpu")
        for optimize in [False, True]:
            var profile = query.profile(accelerator=runtime, optimize=optimize)
            assert_true(profile[0].equals(expected))
            ref report = profile[1]
            var last = report.height() - 1
            assert_equal(report.item(last, "algorithm").string(), "handoff")
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "result_used").bool())
            # Two text chunks, one flag launch and three numeric fields
            # per chunk. Only 2 + 3 blocks of partials cross to the host.
            assert_equal(report.item(last, "gpu_launches").int64(), Int64(8))
            assert_equal(
                report.item(last, "gpu_completed_launches").int64(), Int64(8)
            )
            assert_equal(
                report.item(last, "download_bytes").int64(),
                Int64(5 * (64 + 64 + 160)),
            )
        var limited = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        assert_true(limited[0].equals(expected))
        var end = limited[1].height() - 1
        assert_equal(limited[1].item(end, "result_device").string(), "metal")
        assert_true(limited[1].item(end, "peak_reserved_bytes").int64() <= 4096)
        assert_true(limited[1].item(end, "gpu_completed_launches").int64() > 8)


# requires: metal
def test_metal_text_summary_preflight_and_fallback() raises:
    _ = require_metal()
    var text = Series("s", StringColumn(["a", "a", "b", String("a") * 1024]))
    var frame = DataFrame(
        [
            Series._from_chunks([text.slice(0, 2), text.slice(2, 2)]),
            Series("v", Column[Int32]([1, 2, 3, 4])),
        ]
    )
    var filtered = frame.lazy().filter(col("s").str().starts_with("a"))
    var query = filtered.select(col("v").sum())
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 512
    with assert_raises(contains="budget"):
        _ = execute_text_summary(query, plan_text_summary(query).value())
    assert_equal(stats[].launches.load(), Int64(0))
    assert_true(not plan_text_summary(filtered.select((col("v") + 1).sum())))
    assert_true(not plan_text_summary(filtered.select(col("v").median())))
    assert_true(
        not plan_text_summary(
            frame.lazy()
            .filter(col("s").str().contains("(ab|cd){40}"))
            .select(col("v").sum())
        )
    )
    var empty = (
        frame.clear().lazy().filter(col("s") == "a").select(col("v").sum())
    )
    var result = execute_text_summary(empty, plan_text_summary(empty).value())
    assert_true(result[0].equals(empty.collect(engine="cpu")))
    var overflow = (
        DataFrame(
            [
                Series("s", StringColumn(["a", "a"])),
                Series("v", Column[Int64]([Int64.max, 1])),
            ]
        )
        .lazy()
        .filter(col("s") == "a")
        .select(col("v").sum())
    )
    same_outcome(overflow)


# requires: metal
def test_metal_mixed_filter_summaries() raises:
    var runtime = require_metal()
    var frame = _input()
    var text = col("s").str().starts_with("é")
    var number = col("i") > 0
    var missing = col("v").is_null()
    var other = col("s").str().contains("^skip$")
    for condition in [
        text & number,
        ~(text | number),
        missing | (text & number),
        (text & ~missing) | (other & number),
        (~text & (col("v") >= 0)) | ~(other | number),
        col("s").is_null() | number,
        col("s").is_not_null(),
        col("s").ne_missing("é42") & ~number,
        text & ~text,
    ]:
        var query = frame.lazy().filter(condition).select_exprs(_outputs())
        assert_true(Bool(plan_text_summary(query)))
        assert_true(region_key(query).startswith("mixed_summary:v1:"))
        var expected = query.collect(engine="cpu")
        for optimize in [False, True]:
            var result = query.profile(accelerator=runtime, optimize=optimize)
            assert_true(result[0].equals(expected))
            ref report = result[1]
            var last = report.height() - 1
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "result_used").bool())
            assert_true(
                report.item(last, "gpu_completed_launches").int64() >= 4
            )
            assert_equal(
                report.item(last, "download_bytes").int64(),
                Int64(5 * (64 + 64 + 160)),
            )
    var chain = (
        frame.lazy()
        .filter(text)
        .filter(number | missing)
        .select_exprs(_outputs())
    )
    var expected = chain.collect(engine="cpu")
    var actual = chain.profile(accelerator=runtime)
    assert_true(actual[0].equals(expected))
    var last = actual[1].height() - 1
    # Per text chunk two predicates and one shared Boolean result
    # feed three reductions for all thirteen output aliases.
    assert_equal(
        actual[1].item(last, "gpu_completed_launches").int64(), Int64(12)
    )
    var limited = chain.profile(
        accelerator=MetalRuntime(memory_limit_bytes=8192)
    )
    assert_true(limited[0].equals(expected))
    last = limited[1].height() - 1
    assert_true(limited[1].item(last, "peak_reserved_bytes").int64() <= 8192)
    assert_true(limited[1].item(last, "gpu_completed_launches").int64() > 12)
    var automatic = chain.profile(engine="auto")
    assert_true(automatic[0].equals(expected))
    last = automatic[1].height() - 1
    assert_equal(automatic[1].item(last, "gpu_launches").int64(), Int64(0))
    var empty = (
        frame.clear().lazy().filter(text & number).select_exprs(_outputs())
    )
    var zero = execute_text_summary(empty, plan_text_summary(empty).value())
    assert_true(zero[0].equals(empty.collect(engine="cpu")))


# requires: metal
def test_metal_mixed_filter_summary_boundaries() raises:
    from dataframe import DataType

    var runtime = require_metal()
    var data: List[List[UInt8]] = [
        [255, 0],
        [0, 255],
        [0],
        [255],
        [0, 255],
        [255],
    ]
    var binary = Series(
        "raw",
        StringColumn.from_bytes(data, [True, True, False, True, True, False]),
    ).with_dtype(DataType.BINARY)
    var frame = DataFrame(
        [
            binary^,
            Series("x", Column[Int32]([1, 2, 3, 4, 5, 6])),
            Series("y", Column[Int64]([9, 3, 2, 8, 7, 4])),
            Series(
                "s",
                StringColumn(["a", "b", "b", "a", "a", String("b") * 16384]),
            ),
        ]
    )
    var tail = col("raw").bin().ends_with(List[UInt8]([UInt8(255)]))
    var high = col("x") > 2
    var keep = (tail & high) | col("raw").is_null()
    var query = frame.lazy().filter(keep).select(col("y").sum())
    var result = query.profile(accelerator=runtime)
    assert_true(result[0].equals(query.collect(engine="cpu")))
    assert_equal(result[0].item().int64(), Int64(21))
    assert_equal(
        result[1].item(result[1].height() - 1, "result_device").string(),
        "metal",
    )
    var over = (
        frame.lazy().filter(keep & (col("s") == "a")).select(col("y").sum())
    )
    var stats = ArcPointer(DeviceObservation())
    over._plan._device_observation = stats
    over._plan._device_memory_limit = 2048
    with assert_raises(contains="budget"):
        _ = execute_text_summary(over, plan_text_summary(over).value())
    assert_equal(stats[].launches.load(), Int64(0))
    assert_true(
        not plan_text_summary(
            frame.lazy().filter(keep).select(col("y").median())
        )
    )
    assert_true(
        not plan_text_summary(
            frame.lazy().filter(keep).select((col("x") + 1).sum())
        )
    )
    var overflow = (
        frame.with_column(
            Series("y", Column[Int64]([0, 0, Int64.max, 1, 0, 0]))
        )
        .lazy()
        .filter(keep)
        .select(col("y").sum())
    )
    same_outcome(overflow)


def _moments() -> List[Expr]:
    var v = col("v")
    var i = col("i")
    var w = col("w")
    return [
        v.var(0).alias("population"),
        w.std(1).alias("sd"),
        i.var(1).alias("sample"),
        v.std(0).alias("sigma"),
        v.var(0).alias("again"),
        w.var(1).alias("float_var"),
        i.std(3).alias("adjusted"),
        v.sum().alias("sum"),
        i.max().alias("high"),
        w.mean().alias("avg"),
        v.null_count().alias("gaps"),
        v.len().alias("n"),
        v.var(5000).alias("too_few"),
    ]


def _compare_moments(actual: DataFrame, expected: DataFrame) raises:
    for name in [
        "population",
        "sd",
        "sample",
        "sigma",
        "again",
        "float_var",
        "adjusted",
    ]:
        var a = actual.item(0, name).float64()
        var b = expected.item(0, name).float64()
        assert_true(abs(a - b) <= 1.0e-10 * max(Float64(1), abs(b)))
    assert_equal(
        actual.item(0, "population").float64(),
        actual.item(0, "again").float64(),
    )
    assert_true(actual.item(0, "too_few").is_null())
    var ordinary: List[String] = ["sum", "high", "avg", "gaps", "n"]
    assert_true(actual.select(ordinary).equals(expected.select(ordinary)))


# requires: metal
def test_metal_windowed_moments() raises:
    var runtime = require_metal()
    var frame = _input()
    var label = col("s").str().contains("^é[0-9]+$")
    var eligible = col("i") >= 0
    var gap = col("v").is_null()
    for predicate in [
        label.copy(),
        label & eligible,
        ~(label | eligible),
        (label & eligible) | gap,
        col("s").is_null(),
    ]:
        var query = frame.lazy().filter(predicate).select_exprs(_moments())
        assert_true(region_key(query).startswith("windowed_moments:v1:"))
        var expected = query.collect(engine="cpu")
        var actual = query.profile(accelerator=runtime)
        _compare_moments(actual[0], expected)
        var last = actual[1].height() - 1
        assert_equal(actual[1].item(last, "result_device").string(), "metal")
        assert_true(actual[1].item(last, "result_used").bool())
        # Five blocks for three fields. Additional aliases share those partials.
        assert_equal(
            actual[1].item(last, "download_bytes").int64(),
            Int64(5 * (128 + 128 + 308)),
        )
        for optimize in [True, False]:
            var limited = query.profile(
                accelerator=MetalRuntime(memory_limit_bytes=8192),
                optimize=optimize,
            )
            assert_true(limited[0].equals(actual[0]))
            var end = limited[1].height() - 1
            assert_equal(
                limited[1].item(end, "result_device").string(), "metal"
            )
            assert_true(
                limited[1].item(end, "peak_reserved_bytes").int64() <= 8192
            )
            assert_true(
                limited[1].item(end, "gpu_completed_launches").int64() > 12
            )
    var chain = (
        frame.lazy()
        .filter(label)
        .filter(eligible | gap)
        .select_exprs(_moments())
    )
    var direct = chain.profile(accelerator=runtime)
    _compare_moments(direct[0], chain.collect(engine="cpu"))
    var last = direct[1].height() - 1
    assert_equal(
        direct[1].item(last, "gpu_completed_launches").int64(), Int64(12)
    )
    var automatic = chain.profile(engine="auto")
    assert_true(automatic[0].equals(chain.collect(engine="cpu")))
    last = automatic[1].height() - 1
    assert_equal(automatic[1].item(last, "gpu_launches").int64(), Int64(0))
    for prefix in [frame.lazy(), frame.lazy().filter(eligible)]:
        var query = prefix.select_exprs(_moments())
        var result = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        _compare_moments(result[0], query.collect(engine="cpu"))
        var end = result[1].height() - 1
        assert_equal(result[1].item(end, "result_device").string(), "metal")
        assert_true(result[1].item(end, "peak_reserved_bytes").int64() <= 4096)
        assert_true(result[1].item(end, "gpu_completed_launches").int64() > 3)


# requires: metal
def test_metal_windowed_moment_boundaries() raises:
    from std.memory import bitcast

    var runtime = require_metal()
    var tiny = bitcast[DType.float32](UInt32(1))
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    var offset = Int64(1) << 58
    var frame = DataFrame(
        [
            Series("s", StringColumn(["a", "a", "b", "c"])),
            Series("v", Column[Int64]([offset, -offset, 11, 12])),
            Series("large", Column[Int64]([offset, offset + 256, 0, 0])),
            Series("f", Column[Float32]([tiny, -tiny, inf, 0])),
        ]
    )
    var keep = col("s") == "a"
    var filtered = frame.lazy().filter(keep)
    var outputs: List[Expr] = [
        col("f").var(0).alias("tiny"),
        col("v").var(0).alias("wide"),
        col("v").std(2).alias("null_sd"),
    ]
    var query = filtered.select_exprs(outputs)
    var actual = query.profile(accelerator=runtime)
    assert_true(actual[0].equals(query.collect(engine="cpu")))
    assert_equal(
        actual[0].item(0, "tiny").float64(), Float64(tiny) * Float64(tiny)
    )
    assert_true(actual[0].item(0, "null_sd").is_null())
    assert_equal(
        actual[1].item(actual[1].height() - 1, "result_device").string(),
        "metal",
    )
    var sensitive = filtered.select(col("large").var(0))
    var replay = sensitive.profile(accelerator=runtime)
    assert_true(replay[0].equals(sensitive.collect(engine="cpu")))
    assert_equal(
        replay[1].item(replay[1].height() - 1, "result_device").string(), "cpu"
    )
    same_outcome(frame.lazy().filter(~keep).select(col("f").var(0)))
    assert_true(not plan_text_summary(filtered.select(col("v").std(-1))))
    var key = region_key(filtered.select(col("v").var(0)))
    assert_true(key != region_key(filtered.select(col("v").var(1))))
    for source in [frame.copy(), frame.clear()]:
        var empty = source.lazy().filter(keep & ~keep).select_exprs(outputs)
        var zero = execute_text_summary(empty, plan_text_summary(empty).value())
        assert_true(zero[0].equals(empty.collect(engine="cpu")))
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 256
    with assert_raises(contains="budget"):
        _ = execute_text_summary(query, plan_text_summary(query).value())
    assert_equal(stats[].launches.load(), Int64(0))


# requires: metal
def test_metal_windowed_moment_int64_extremes() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("key", StringColumn(["a", "a"])),
            Series("v", Column[Int64]([Int64.min, Int64.max])),
        ]
    )
    var value = col("v")
    var query = (
        frame.lazy()
        .filter(col("key") == "a")
        .select_exprs(
            [
                value.sum().alias("sum"),
                value.var(0).alias("population"),
                value.var(1).alias("sample"),
                value.std(0).alias("sd"),
            ]
        )
    )
    var expected = query.collect(engine="cpu")
    # Float64 rounds Int64.max up to 2**63. The ordinary sum must
    # still use the original integers and return -1.
    var magnitude = -Float64(Int64.min)
    assert_equal(expected.item(0, "sum").int64(), Int64(-1))
    assert_equal(
        expected.item(0, "population").float64(), magnitude * magnitude
    )
    assert_equal(
        expected.item(0, "sample").float64(), 2 * magnitude * magnitude
    )
    assert_equal(expected.item(0, "sd").float64(), magnitude)
    var whole = query.profile(accelerator=runtime)
    assert_true(whole[0].equals(expected))
    var end = whole[1].height() - 1
    assert_equal(whole[1].item(end, "gpu_completed_launches").int64(), Int64(2))
    # Only one row fits. Centering independently would lose all variance.
    var limited = query.profile(
        accelerator=MetalRuntime(memory_limit_bytes=400)
    )
    assert_true(limited[0].equals(expected))
    end = limited[1].height() - 1
    assert_equal(limited[1].item(end, "result_device").string(), "metal")
    assert_true(limited[1].item(end, "result_used").bool())
    assert_equal(
        limited[1].item(end, "gpu_completed_launches").int64(), Int64(4)
    )
    assert_true(limited[1].item(end, "peak_reserved_bytes").int64() <= 400)
