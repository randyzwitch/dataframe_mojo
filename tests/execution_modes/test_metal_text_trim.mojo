"""Direct UTF-8 trimming preserves nullable, chunked and sliced inputs."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_lengths import execute_text_length, plan_text_length


# requires: metal
def test_metal_trim_bounds_and_physical_windows() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var text = Series(
        "s",
        StringColumn(
            [
                "outside",
                "🙂x🙂",
                "éé!",
                "🙂🙂",
                "xéé",
                "",
                "ignored",
                " \tA\r\n",
                "\v\f",
                " x ",
                "èé",
                "é",
            ],
            [
                True,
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
            ],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 4), text.slice(5, 7)])]
    )
    var s = col("s").str()
    for expr in [
        s.strip_chars(),
        s.strip_chars_start(),
        s.strip_chars_end(),
        s.strip_chars("é🙂"),
        s.strip_chars_start("é🙂"),
        s.strip_chars_end("é🙂"),
        s.strip_chars("́"),
        s.strip_prefix("é"),
        s.strip_suffix("é"),
        s.strip_prefix("🙂x"),
        s.strip_suffix("x🙂"),
        s.strip_prefix(""),
        s.strip_suffix(""),
    ]:
        var query = frame.lazy().select(expr.alias("trimmed"))
        assert_true(Bool(plan_text_length(query)))
        var seen = ArcPointer(DeviceObservation())
        query._plan._device_observation = seen
        query._plan._device_memory_limit = 48
        var actual = execute_text_length(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.item(5, "trimmed").is_null())
        assert_equal(seen[].completed_launches.load(), Int64(frame.height()))
        assert_true(seen[].peak_reserved_bytes.load() <= 48)
        var empty = frame.clear().lazy().select(expr.alias("trimmed"))
        assert_true(
            execute_text_length(empty)[0].equals(empty.collect(engine="cpu"))
        )


# requires: metal
def test_metal_trim_preflights_later_chunks_and_declines_large_sets() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("s", StringColumn(["a"])),
                    Series("s", StringColumn(["0123456789"])),
                ]
            )
        ]
    )
    var s = col("s").str()
    var query = frame.lazy().select(s.strip_suffix("9"))
    var seen = ArcPointer(DeviceObservation())
    query._plan._device_observation = seen
    query._plan._device_memory_limit = 43
    with assert_raises(contains="budget"):
        _ = execute_text_length(query)
    assert_equal(seen[].completed_launches.load(), Int64(0))

    var large = String()
    for _ in range(129):
        large += "é"
    assert_true(not plan_text_length(frame.lazy().select(s.strip_chars(large))))
    assert_true(
        not plan_text_length(frame.lazy().select(s.strip_prefix(large)))
    )
    assert_true(
        not plan_text_length(frame.lazy().select(s.strip_suffix(large)))
    )
    assert_true(
        not plan_text_length(
            frame.lazy().select(s.strip_chars().str().strip_prefix("x"))
        )
    )
