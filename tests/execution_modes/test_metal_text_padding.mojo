"""Metal codepoint padding uses device widths and preserves row validity."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_lengths import execute_text_length, plan_text_length


# requires: metal
def test_metal_padding_unicode_slices_chunks_aliases_and_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var text = Series(
        "label",
        StringColumn(
            [
                "outside",
                "-é",
                "+🙂",
                "a",
                "",
                "ignore",
                "é",
                "é中🙂",
                "longer",
                "+",
                "-",
                "−9",
            ],
            [
                True,
                True,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                True,
                True,
            ],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 5), text.slice(6, 6)])]
    )
    var s = col("label").str()
    for expr in [
        s.pad_start(5),
        s.pad_end(5, "é"),
        s.pad_start(4, "🙂"),
        s.pad_end(4, "🙂"),
        s.pad_start(4, "0"),
        s.zfill(4),
        s.zfill(1),
    ]:
        var query = frame.lazy().select(expr.alias("padded"))
        assert_true(Bool(plan_text_length(query)))
        var expected = query.collect(engine="cpu")
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_memory_limit = 90
        query._plan._device_observation = observed
        var actual = execute_text_length(query)[0].copy()
        assert_true(actual.equals(expected))
        assert_true(observed[].completed_launches.load() > 2)
        assert_true(observed[].peak_reserved_bytes.load() <= 90)
        assert_equal(
            observed[].download_bytes.load(), Int64(frame.height() * 8)
        )
        var empty = frame.clear().lazy().select(expr.alias("padded"))
        assert_true(
            execute_text_length(empty)[0].equals(empty.collect(engine="cpu"))
        )
    var signed = frame.lazy().select(s.zfill(4).alias("zeros"))
    var routed = signed.profile(accelerator=runtime)
    assert_true(routed[0].equals(signed.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_equal(routed[0].item(0, "zeros").string(), String("-00é"))
    assert_equal(routed[0].item(1, "zeros").string(), String("+00🙂"))
    assert_equal(routed[0].item(3, "zeros").string(), String("0000"))
    assert_true(routed[0].item(4, "zeros").is_null())
    assert_equal(routed[0].item(5, "zeros").string(), String("00é"))
    assert_equal(routed[0].item(8, "zeros").string(), String("+000"))
    assert_equal(routed[0].item(10, "zeros").string(), String("00−9"))


# requires: metal
def test_metal_padding_preflight_includes_utf8_expansion() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("s", StringColumn([""])),
                    Series("s", StringColumn(["🙂"])),
                ]
            )
        ]
    )
    var query = frame.lazy().select(col("s").str().pad_end(4, "🙂"))
    # Last row requires 16 B offsets, 4 B input, 16 B descriptors and
    # staging, and up to 20 B output plus 16 B offsets and 1 B validity.
    query._plan._device_memory_limit = 72
    var rejected = ArcPointer(DeviceObservation())
    query._plan._device_observation = rejected
    with assert_raises(contains="budget"):
        _ = execute_text_length(query)
    assert_equal(rejected[].completed_launches.load(), Int64(0))
    query._plan._device_memory_limit = 73
    var actual = execute_text_length(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))


def test_metal_padding_declines_invalid_and_unbounded_forms() raises:
    var frame = DataFrame([Series("s", StringColumn(["a", "b"]))])
    var x = col("s").str()
    for expr in [
        x.pad_start(-1),
        x.pad_end(5, ""),
        x.pad_start(5, "ab"),
        x.pad_end(5, "é"),
        x.zfill(0),
        x.zfill(Int.max),
        x.to_lowercase().str().pad_start(5),
    ]:
        assert_true(not plan_text_length(frame.lazy().select(expr)))
