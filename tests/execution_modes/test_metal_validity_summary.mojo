"""Public bitmap-only filters and reductions over mixed logical types."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from std.memory import ArcPointer
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    StringColumn,
    col,
)
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.nested import StructColumn
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.handoff import supports, region_key
from dataframe_metal.metal import MetalRuntime
from dataframe_metal.validity_summary import (
    plan_validity_summary,
    execute_validity_summary,
)
from tests.support.metal_outcomes import require_metal


def _mixed() raises -> DataFrame:
    var labels = List[String]()
    var codes = List[UInt64]()
    var known = List[Bool]()
    var valid = List[Bool]()
    for i in range(16424):
        labels.append("ok" if i % 3 else "")
        codes.append(UInt64(i))
        known.append(i % 7 != 3)
        valid.append(i % 5 != 2)
    labels[43] = String("huge") * 262144
    var s = Series("s", StringColumn(labels^, known^))
    var x = Series("x", Column[UInt64](codes^, valid^))
    return DataFrame(
        [
            Series._from_chunks(
                [s.slice(3, 11), s.slice(14, 16383), s.slice(16397, 9)]
            ),
            Series._from_chunks(
                [x.slice(7, 1), x.slice(8, 8320), x.slice(8328, 8082)]
            ),
        ]
    )


def _counts() -> List[Expr]:
    return [
        col("x").len().alias("n"),
        col("s").count().alias("known"),
        col("x").null_count().alias("gaps"),
        col("s").null_count().alias("missing"),
        col("x").count().alias("valid"),
        col("x").has_nulls().alias("any"),
        col("s").count().alias("again"),
    ]


# requires: metal
def test_metal_validity_summary_mixed_counts() raises:
    var runtime = require_metal()
    var frame = _mixed()
    var a = col("s").is_null()
    var b = col("x").is_null()
    for condition in [a | b, a & ~b, ~(a | ~b), a & ~a, (a | ~a) & (~b | b)]:
        var query = frame.lazy().filter(condition).select_exprs(_counts())
        assert_true(Bool(plan_validity_summary(query)))
        assert_true(supports(query))
        assert_true(region_key(query).startswith("validity_summary:v1"))
        var expected = query.collect(engine="cpu")
        for optimize in [False, True]:
            var actual = query.profile(accelerator=runtime, optimize=optimize)
            assert_true(actual[0].equals(expected))
            ref report = actual[1]
            var last = report.height() - 1
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "result_used").bool())
            assert_equal(
                report.item(last, "gpu_completed_launches").int64(), Int64(1)
            )
            assert_equal(report.item(last, "download_bytes").int64(), Int64(36))
            assert_true(report.item(last, "upload_bytes").int64() < 4300)
    var chain = (
        frame.lazy().filter(~(a & b)).filter(a | b).select_exprs(_counts())
    )
    var expected = chain.collect(engine="cpu")
    var limited = chain.profile(
        accelerator=MetalRuntime(memory_limit_bytes=512)
    )
    assert_true(limited[0].equals(expected))
    var last = limited[1].height() - 1
    assert_equal(limited[1].item(last, "result_device").string(), "metal")
    assert_true(limited[1].item(last, "peak_reserved_bytes").int64() <= 512)
    assert_true(limited[1].item(last, "gpu_completed_launches").int64() > 1)
    var plain = frame.lazy().select_exprs(_counts())
    assert_true(
        plain.collect(accelerator=runtime).equals(plain.collect(engine="cpu"))
    )
    var count = plain.collect(engine="cpu")
    assert_equal(count.item(0, "n").int64(), Int64(16403))
    assert_equal(count.item(0, "gaps").int64(), Int64(3281))
    assert_equal(count.item(0, "missing").int64(), Int64(2344))


# requires: metal
def test_metal_validity_summary_parent_bits_and_constants() raises:
    var runtime = require_metal()
    var valid: List[Bool] = [False, True, True, False, False, True]
    var child = Series("value", Column[Int32]([0, 1, 2, 3, 4, 5], valid))
    var list = Series(
        "items", ListColumn([0, 1, 2, 3, 4, 5, 6], child.copy(), [45])
    )
    var record = Series("record", StructColumn([child.copy()], [51]))
    var frame = DataFrame(
        [
            list^,
            record^,
            child^,
            Series(
                "b", BoolColumn([False, True, False, True, False, True], valid)
            ),
            Series("ts", Column[Int64]([0, 1, 2, 3, 4, 5], valid)).with_dtype(
                DataType.datetime("ms", "UTC")
            ),
            Series("d", Column[Int128]([1, 2, 3, 4, 5, 6], valid)).with_dtype(
                DataType.decimal(30, 3)
            ),
            Series("w", Column[Float64]([0, 1, 2, 3, 4, 5])),
            Series.full_null("missing", DataType.STRING, 6),
        ]
    )
    var counts = List[Expr]()
    for name in frame.columns():
        counts.append(col(name).count().alias(name + "_valid"))
        counts.append(col(name).null_count().alias(name + "_nulls"))
        counts.append(col(name).has_nulls().alias(name + "_has"))
    var plain = frame.lazy().select_exprs(counts)
    var all_rows = plain.collect(accelerator=runtime)
    assert_true(all_rows.equals(plain.collect(engine="cpu")))
    assert_equal(all_rows.item(0, "items_valid").int64(), Int64(4))
    assert_equal(all_rows.item(0, "record_valid").int64(), Int64(4))
    assert_equal(all_rows.item(0, "value_valid").int64(), Int64(3))
    assert_equal(all_rows.item(0, "missing_valid").int64(), Int64(0))
    for condition in [
        col("record").is_null(),
        ~col("items").is_null(),
        col("w").is_null() | col("missing").is_not_null(),
        col("ts").is_not_null() & col("d").is_not_null(),
    ]:
        var query = frame.lazy().filter(condition).select_exprs(counts)
        var actual = query.profile(accelerator=runtime)
        assert_true(actual[0].equals(query.collect(engine="cpu")))
        assert_equal(
            actual[1].item(actual[1].height() - 1, "result_device").string(),
            "metal",
        )


# requires: metal
def test_metal_validity_summary_budget_and_placement() raises:
    _ = require_metal()
    var frame = _mixed()
    var a = col("s").is_null()
    var b = col("x").is_not_null()
    var query = frame.lazy().filter(a | b).select_exprs(_counts())
    var key = region_key(query)
    assert_true(
        key != region_key(frame.lazy().filter(a & b).select_exprs(_counts()))
    )
    assert_true(
        not plan_validity_summary(
            frame.lazy()
            .filter((col("s") == "ok") & (col("s") != "other"))
            .select_exprs(_counts())
        )
    )
    assert_true(
        not plan_validity_summary(frame.lazy().filter(a).select(col("x").sum()))
    )
    assert_true(
        not plan_validity_summary(
            frame.lazy().select_exprs(
                [col("s").count().alias("x"), col("x").count()]
            )
        )
    )
    var deep = a.copy()
    for _ in range(36):
        deep = deep | b
    assert_true(
        not plan_validity_summary(
            frame.lazy().filter(deep).select_exprs(_counts())
        )
    )
    var expected = query.collect(engine="cpu")
    var automatic = query.profile(engine="auto")
    assert_true(automatic[0].equals(expected))
    var last = automatic[1].height() - 1
    assert_equal(automatic[1].item(last, "gpu_launches").int64(), Int64(0))
    with assert_raises(contains="budget"):
        _ = query.profile(accelerator=MetalRuntime(memory_limit_bytes=16))
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 16
    with assert_raises(contains="budget"):
        _ = execute_validity_summary(
            query, plan_validity_summary(query).value()
        )
    assert_equal(stats[].launches.load(), Int64(0))
    var empty = frame.clear().lazy().filter(a | b).select_exprs(_counts())
    var zero = execute_validity_summary(
        empty, plan_validity_summary(empty).value()
    )
    assert_true(zero[0].equals(empty.collect(engine="cpu")))


# requires: metal
def test_metal_text_validity_summary_counts() raises:
    var runtime = require_metal()
    var frame = _mixed()
    var a = col("s").str().starts_with("o")
    var b = col("x").is_null()
    for predicate in [
        a.copy(),
        ~(a & b),
        ~a | b,
        a | col("s").is_null(),
        col("s").ne_missing("ok"),
        col("s").str().contains("^(ok|ab)$") & ~b,
        ~(col("s").ne_missing("ok") | b),
    ]:
        var query = frame.lazy().filter(predicate).select_exprs(_counts())
        assert_true(supports(query))
        assert_true(region_key(query).startswith("text_validity:v1"))
        var expected = query.collect(engine="cpu")
        for optimize in [False, True]:
            var actual = query.profile(accelerator=runtime, optimize=optimize)
            assert_true(actual[0].equals(expected))
            ref report = actual[1]
            var last = report.height() - 1
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "result_used").bool())
            # Three distinct text chunks. Four partial blocks serve
            # all seven outputs over the unaligned validity inputs.
            assert_equal(
                report.item(last, "gpu_completed_launches").int64(), Int64(6)
            )
            assert_equal(report.item(last, "download_bytes").int64(), Int64(48))
    var chain = frame.lazy().filter(a).filter(~b).select_exprs(_counts())
    var actual = chain.profile(accelerator=runtime)
    assert_true(actual[0].equals(chain.collect(engine="cpu")))
    assert_equal(
        actual[1].item(actual[1].height() - 1, "result_device").string(),
        "metal",
    )
    # A large row in a later chunk fails preflight before any flag launch.
    var query = frame.lazy().filter(a | b).select_exprs(_counts())
    with assert_raises(contains="budget"):
        _ = query.profile(accelerator=MetalRuntime(memory_limit_bytes=8192))
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 8192
    with assert_raises(contains="budget"):
        _ = execute_validity_summary(
            query, plan_validity_summary(query).value()
        )
    assert_equal(stats[].launches.load(), Int64(0))


# requires: metal
def test_metal_binary_validity_windows() raises:
    _ = require_metal()
    var raw = List[List[UInt8]]()
    var valid = List[Bool]()
    var numbers = List[Float64]()
    var seen = List[Bool]()
    for i in range(1037):
        raw.append([UInt8(i % 256), UInt8(255 if i % 3 == 0 else 0)])
        valid.append(i % 7 != 3)
        numbers.append(Float64(i))
        seen.append(i % 5 != 0)
    var frame = DataFrame(
        [
            Series("s", StringColumn.from_bytes(raw^, valid)).with_dtype(
                DataType.BINARY
            ),
            Series("x", Column[Float64](numbers^, seen)),
        ]
    ).slice(3, 1031)
    var suffix = col("s").bin().ends_with(List[UInt8]([UInt8(255)]))
    var a = col("x").is_not_null()
    for predicate in [
        suffix.copy(),
        ~(suffix | a),
        (suffix & a) | col("s").is_null(),
    ]:
        var query = frame.lazy().filter(predicate).select_exprs(_counts())
        var expected = query.collect(engine="cpu")
        var limited = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=2048)
        )
        assert_true(limited[0].equals(expected))
        ref report = limited[1]
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 2)
        assert_true(report.item(last, "peak_reserved_bytes").int64() <= 2048)
    var empty = frame.clear().lazy().filter(suffix).select_exprs(_counts())
    var zero = execute_validity_summary(
        empty, plan_validity_summary(empty).value()
    )
    assert_true(zero[0].equals(empty.collect(engine="cpu")))
