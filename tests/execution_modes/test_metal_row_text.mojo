"""Public routes for row-dependent UTF-8 prefix, suffix and literal search."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_equal, assert_false, assert_raises
from dataframe import DataFrame, Series, StringColumn, Column, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.row_text import plan_row_text, execute_row_text


# requires: metal
def test_metal_row_text_independent_slices_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var data = Series(
        "body",
        StringColumn(
            [
                "skip",
                "αβ",
                "aba",
                "💚xy",
                "",
                "x",
                "dead",
                "dead",
                "ab",
                "aaab",
                "z",
                "\0x",
                "α",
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
                True,
            ],
        ),
    ).slice(1, 12)
    var patterns = Series(
        "part",
        StringColumn(
            [
                "skip",
                "also",
                "α",
                "a",
                "xy",
                "",
                "xx",
                "dead",
                "dead",
                "b",
                "ab",
                "",
                "\0",
                "β",
            ],
            [
                True,
                True,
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
    ).slice(2, 12)
    var frame = DataFrame(
        [
            Series._from_chunks([data.slice(0, 5), data.slice(5, 7)]),
            Series._from_chunks(
                [
                    patterns.slice(0, 2),
                    patterns.slice(2, 6),
                    patterns.slice(8, 4),
                ]
            ),
            Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])),
        ]
    )
    var body = col("body").str()
    var needle = col("part")
    for expr in [
        body.starts_with(needle),
        body.ends_with(needle),
        body.contains(needle, literal=True),
        body.starts_with(col("body")),
    ]:
        for inverted in [False, True]:
            var test = expr.not_() if inverted else expr.copy()
            for q in [
                frame.lazy().select(test.alias("hit")),
                frame.lazy().filter(test),
            ]:
                assert_true(Bool(plan_row_text(q)))
                var expected = q.collect(
                    engine="cpu", optimize=False, streaming=False
                )
                var actual, report = q.profile(accelerator=runtime)
                assert_true(actual.equals(expected))
                assert_equal(
                    report.item(report.height() - 1, "result_device").string(),
                    "metal",
                )
                var limited = q.copy()
                limited._plan._device_memory_limit = 108
                var seen = ArcPointer(DeviceObservation())
                limited._plan._device_observation = seen
                assert_true(execute_row_text(limited)[0].equals(expected))
                assert_true(seen[].completed_launches.load() > 1)
                assert_equal(seen[].download_bytes.load(), Int64(12))
                assert_true(seen[].peak_reserved_bytes.load() <= 108)
    var empty = frame.clear().lazy().select(body.ends_with(needle))
    assert_true(execute_row_text(empty)[0].equals(empty.collect(engine="cpu")))
    assert_false(
        Bool(plan_row_text(frame.lazy().select(body.contains(needle))))
    )
    assert_false(
        Bool(
            plan_row_text(
                frame.lazy().select(
                    body.starts_with(needle.str().to_lowercase())
                )
            )
        )
    )


# requires: metal
def test_metal_row_text_preflights_late_pairs() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    for width in [256, 257]:
        var word = String("é") * 128
        var pattern = word.copy()
        if width == 257:
            pattern += "x"
        var frame = DataFrame(
            [
                Series("body", StringColumn(["x", "", word.copy()])),
                Series("part", StringColumn(["x", "", pattern.copy()])),
            ]
        )
        var q = frame.lazy().select(
            col("body").str().contains(col("part"), literal=True)
        )
        if width == 257:
            assert_false(Bool(plan_row_text(q)))
            continue
        var expected = q.collect(engine="cpu")
        var observed = ArcPointer(DeviceObservation())
        q._plan._device_observation = observed
        # Four offsets, two 256-byte inputs and one flag on both sides.
        q._plan._device_memory_limit = 545
        with assert_raises(contains="budget"):
            _ = execute_row_text(q)
        assert_equal(observed[].launches.load(), Int64(0))
        q._plan._device_memory_limit = 546
        assert_true(execute_row_text(q)[0].equals(expected))
        assert_equal(observed[].completed_launches.load(), Int64(2))
