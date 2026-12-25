"""Metal literal replacement uses row-local, non-overlapping device matches."""
# contract-group: execution.backends
from std.testing import assert_true
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_multiple import (
    execute_text_multiple,
    plan_text_multiple,
)


# requires: metal
def test_metal_multiple_priority_unicode_aliases_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var raw = Series(
        "s",
        StringColumn(
            [
                "skip",
                "aaaaa",
                "aa",
                "",
                "hidden",
                "é🙂é",
                "a.a",
                "ab",
                "ba",
                "aa",
            ],
            [True, True, True, True, False, True, True, True, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([raw.slice(1, 4), raw.slice(5, 5)])]
    )
    var s = col("s").str()
    for expr in [
        s.replace_many(["aaa", "a", "aa"], ["!", "x", ""]),
        s.replace_many(["a", "aa", "aaa"], "z", leftmost=True),
        s.replace_many(["ab", "b", "é🙂", "é"], ["A", "B", "", "🙂"]),
        s.replace_many(["aa", "a", "aa"], ["x", "y", "z"], leftmost=True),
    ]:
        var query = frame.lazy().select(expr.alias("out"))
        var admitted = plan_text_multiple(query)
        assert_true(Bool(admitted))
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        var answer = execute_text_multiple(query, admitted.value())[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(answer.equals(expected))
        assert_true(answer.item(3, "out").is_null())
        assert_true(observed[].completed_launches.load() >= 2)
        var routed = (
            frame.lazy().select(expr.alias("out")).profile(accelerator=runtime)
        )
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        assert_true(report.item(report.height() - 1, "result_used").bool())
        assert_true(
            report.item(report.height() - 1, "result_device").string()
            == "metal"
        )
        assert_true(
            report.item(report.height() - 1, "gpu_completed_launches").int64()
            > 0
        )
        var blank = frame.slice(0, 0)
        var empty = blank.lazy().select(expr.alias("out"))
        assert_true(Bool(plan_text_multiple(empty)))
    for unsupported in [
        s.replace_many(["a"], "x", ascii_case_insensitive=True),
        s.replace_many([""], "x"),
        s.replace_many(["a", "b"], ["x", "y", "z"]),
    ]:
        assert_true(not plan_text_multiple(frame.lazy().select(unsupported)))
