"""Metal str.reverse preserves UTF-8 scalars, null positions and aliases."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_lengths import execute_text_length, plan_text_length


# requires: metal
def test_metal_reverse_unicode_codepoints_and_sliced_validity() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "s",
        StringColumn(
            [
                "outside",
                "aé中🙂",
                "é",
                "",
                "not set",
                "x",
                "🙂a",
                "a\x00b",
                "a👩‍🚀",
            ],
            [True, True, True, True, False, True, True, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 4), source.slice(5, 4)])]
    )
    var expression = col("s").str().reverse().alias("back")
    var query = frame.lazy().select(expression)
    assert_true(Bool(plan_text_length(query)))
    var seen = ArcPointer(DeviceObservation())
    query._plan._device_observation = seen
    # One row with twelve bytes requires two offsets and three byte spans.
    query._plan._device_memory_limit = 52
    var actual = execute_text_length(query)[0].copy()
    assert_true(seen[].completed_launches.load() > 2)
    assert_true(seen[].peak_reserved_bytes.load() <= 52)
    assert_true(actual.equals(query.collect(engine="cpu")))
    # Combining marks and the zero-width joiner move as individual scalars.
    var expected = DataFrame(
        [
            Series(
                "back",
                StringColumn(
                    ["🙂中éa", "́e", "", "", "x", "a🙂", "b\x00a", "🚀‍👩a"],
                    [True, True, True, False, True, True, True, True],
                ),
            )
        ]
    )
    assert_true(actual.equals(expected))
    var empty = frame.clear().lazy().select(expression)
    assert_true(
        execute_text_length(empty)[0].equals(empty.collect(engine="cpu"))
    )
    var fallback = frame.lazy().select(
        col("s").str().reverse().str().len_bytes()
    )
    assert_true(not plan_text_length(fallback))


# requires: metal
def test_metal_reverse_preflights_all_windows_before_launch() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("s", StringColumn(["", ""])),
                    Series("s", StringColumn(["🙂🙂🙂"])),
                ]
            )
        ]
    )
    var query = frame.lazy().select(col("s").str().reverse())
    var observed = ArcPointer(DeviceObservation())
    query._plan._device_observation = observed
    query._plan._device_memory_limit = 51
    with assert_raises(contains="budget"):
        _ = execute_text_length(query)
    assert_equal(observed[].completed_launches.load(), Int64(0))
    query._plan._device_memory_limit = 52
    var actual = execute_text_length(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
