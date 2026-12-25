"""UTF-8 literal matching is byte exact, including non-ASCII and nulls."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises, assert_equal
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
    var refused = ArcPointer(DeviceObservation())
    limited._plan._device_observation = refused
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(limited, plan_utf8_filter(limited).value())
    assert_equal(refused[].launches.load(), Int64(0))

    var bounded = frame.lazy().filter(expressions[2])
    bounded._plan._device_memory_limit = 64
    var bounded_observation = ArcPointer(DeviceObservation())
    bounded._plan._device_observation = bounded_observation
    var actual = execute_utf8_filter(
        bounded, plan_utf8_filter(bounded).value()
    )[0].copy()
    assert_true(actual.equals(frame.take(expected[2])))
    assert_true(actual.equals(bounded.collect(engine="cpu")))
    assert_true(bounded_observation[].completed_launches.load() > 6)
    assert_true(bounded_observation[].peak_reserved_bytes.load() <= 64)

    var small = Series("s", StringColumn(["a", "a"]))
    var wide = Series(
        "s",
        StringColumn(
            ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
        ),
    )
    var late = DataFrame([Series._from_chunks([small^, wide^])])
    var failed = late.lazy().filter(col("s").str().starts_with("a"))
    failed._plan._device_memory_limit = 64
    failed._plan._device_observation = refused
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(failed, plan_utf8_filter(failed).value())
    assert_equal(refused[].launches.load(), Int64(0))

    var empty = DataFrame(
        [
            Series("s", StringColumn(["", ""])),
            Series("id", Column[Int32]([1, 2])),
        ]
    )
    var query = empty.lazy().filter(col("s").str().ends_with("")).select(["id"])
    var projected = execute_utf8_filter(query, plan_utf8_filter(query).value())
    assert_true(projected[0].equals(DataFrame([empty.column("id")])))


# requires: metal
def test_metal_utf8_literal_boolean_output_preserves_null_positions() raises:
    from tests.support.metal_outcomes import require_metal
    from std.memory import ArcPointer
    from dataframe import BoolColumn, Expr
    from dataframe.execution_observation import DeviceObservation

    _ = require_metal()
    var chunk = Series(
        "s",
        StringColumn(
            ["skip", "éx", "", "abc", "café"], [True, True, True, False, True]
        ),
    ).slice(1, 4)
    var text = Series._from_chunks(
        [chunk.copy(), Series("s", StringColumn(["xx", "é"]))]
    )
    var frame = DataFrame([text^])
    var exprs: List[Expr] = [
        col("s").str().starts_with("é"),
        ~col("s").str().ends_with("é"),
        col("s").str().contains("é", literal=True),
        col("s").str().starts_with(""),
    ]
    var valid: List[Bool] = [True, True, False, True, True, True]
    for i in range(len(exprs)):
        var query = frame.lazy().select(exprs[i].alias("flag"))
        var plan = plan_utf8_filter(query)
        assert_true(Bool(plan))
        var expected: List[Bool] = [True, False, False, False, False, True]
        if i == 1:
            expected = [True, True, False, False, True, False]
        elif i == 2:
            expected = [True, False, False, True, False, True]
        elif i == 3:
            expected = [True, True, False, True, True, True]
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        query._plan._device_memory_limit = 64
        var actual = execute_utf8_filter(query, plan.value())[0].copy()
        assert_true(
            actual.column("flag").equals(
                Series("flag", BoolColumn(expected, valid))
            )
        )
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_equal(observed[].download_bytes.load(), Int64(24))
        assert_true(observed[].completed_launches.load() >= 3)
    assert_true(
        not plan_utf8_filter(
            frame.lazy().select(col("s").str().contains("ab.*"))
        )
    )
