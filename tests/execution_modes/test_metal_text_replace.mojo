"""Metal literal replacement uses row-local, non-overlapping device matches."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_replace import execute_text_replace, plan_text_replace


# requires: metal
def test_metal_literal_replacement_limits_unicode_aliases_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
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
        s.replace("aa", "X"),
        s.replace("aa", "XX", n=2),
        s.replace("aa", "X", n=0),
        s.replace("aa", "", n=-2),
        s.replace_all("aa", "a"),
        s.replace_all("a", "$1$$"),
        s.replace_all("é", "🙂a"),
        s.replace_all(".", "$1", literal=True),
        s.replace("a.", "!", literal=True, n=2),
        s.replace_all("missing", ""),
    ]:
        var query = frame.lazy().select(expr.alias("out"))
        var admitted = plan_text_replace(query)
        assert_true(Bool(admitted))
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        query._plan._device_memory_limit = 56
        var answer = execute_text_replace(query, admitted.value())[0].copy()
        assert_true(answer.equals(query.collect(engine="cpu")))
        assert_true(answer.item(3, "out").is_null())
        assert_true(observed[].completed_launches.load() > 2)
        assert_true(observed[].peak_reserved_bytes.load() <= 56)
        var empty = frame.clear().lazy().select(expr.alias("out"))
        var plan = plan_text_replace(empty)
        assert_true(Bool(plan))
        assert_true(
            execute_text_replace(empty, plan.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_literal_replacement_declines_regex_and_preflights_all_chunks() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("s", StringColumn(["a"])),
                    Series("s", StringColumn(["aaaaaaaaaa"])),
                ]
            )
        ]
    )
    var s = col("s").str()
    var large = String()
    for _ in range(129):
        large += "é"
    for unsupported in [
        s.replace("a+", "x"),
        s.replace_all(".", "$1"),
        s.replace_all("", "x", literal=True),
        s.replace_all(large, "a"),
        s.replace_all("x", large),
        s.replace_all("a", "x").str().replace_all("x", "y"),
    ]:
        assert_true(not plan_text_replace(frame.lazy().select(unsupported)))
    var query = frame.lazy().select(s.replace_all("a", "xy").alias("value"))
    var plan = plan_text_replace(query)
    assert_true(Bool(plan))
    var seen = ArcPointer(DeviceObservation())
    query._plan._device_observation = seen
    query._plan._device_memory_limit = 46
    with assert_raises(contains="budget"):
        _ = execute_text_replace(query, plan.value())
    assert_equal(seen[].completed_launches.load(), Int64(0))
    query._plan._device_memory_limit = 47
    var actual = execute_text_replace(query, plan.value())[0].copy()
    assert_equal(
        actual.item(1, "value").string(), String("xyxyxyxyxyxyxyxyxyxy")
    )
