"""UTF-8 literal matching is byte exact, including non-ASCII and nulls."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, Series, StringColumn, col
from dataframe_metal.utf8_literal_predicate import (
    plan_utf8_filter,
    execute_utf8_filter,
)


# requires: metal
def test_metal_utf8_literal_predicates_nullable_slices_and_inversion() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation

    var text = Series(
        "s",
        StringColumn(
            [
                "ignore",
                "éclair",
                "é",
                "beta",
                "café",
                "",
                "naïve",
                "élan",
                "è",
                "école",
                "xé",
                "z",
                "é",
            ],
            [
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
            ],
        ),
    )
    var parts = Series._from_chunks([text.slice(1, 7), text.slice(8, 5)])
    var frame = DataFrame([parts^])
    var expressions = [
        col("s").str().starts_with("é"),
        col("s").str().ends_with("é"),
        col("s").str().contains("é", literal=True),
        ~col("s").str().starts_with("é"),
        col("s").str().contains("", literal=True),
        col("s").str().ends_with("absent"),
    ]
    var expected = List[List[Int]]()
    expected.append([0, 1, 6, 11])
    expected.append([1, 3, 9, 11])
    expected.append([0, 1, 3, 6, 9, 11])
    expected.append([3, 4, 5, 7, 9, 10])
    expected.append([0, 1, 3, 4, 5, 6, 7, 9, 10, 11])
    expected.append(List[Int]())
    for i in range(len(expressions)):
        var q = frame.lazy().filter(expressions[i])
        var plan = plan_utf8_filter(q)
        assert_true(Bool(plan))
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        var result = execute_utf8_filter(q, plan.value())
        assert_true(obs[].completed_launches.load() > 0)
        assert_true(result[0].equals(frame.take(expected[i])))
    var regex = frame.lazy().filter(col("s").str().contains(".*"))
    assert_true(not plan_utf8_filter(regex))
    var limited = frame.lazy().filter(expressions[0])
    limited._plan._device_memory_limit = 8
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(limited, plan_utf8_filter(limited).value())

    var empty = DataFrame(
        [
            Series("s", StringColumn(["", ""])),
            Series("id", Column[Int32]([1, 2])),
        ]
    )
    var query = empty.lazy().filter(col("s").str().ends_with("")).select(["id"])
    var projected = execute_utf8_filter(query, plan_utf8_filter(query).value())
    assert_true(projected[0].equals(DataFrame([empty.column("id")])))
