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
            .filter(col("s").str().contains("(ab){40}"))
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
