"""Direct Metal handoff tests for ungrouped ordinal rank."""
# contract-group: execution.backends
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.rank_ordinal import plan_rank_ordinal, execute_rank_ordinal


# requires: metal
def test_metal_ordinal_rank_stable_nulls_and_direction() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [7, 2, 7, 4, 2, 0, 9],
                    [True, True, True, False, True, True, True],
                ),
            )
        ]
    )
    for descending in [False, True]:
        var expression = col("x").rank("ordinal", descending).alias("r")
        var query = frame.lazy().select(expression)
        assert_true(Bool(plan_rank_ordinal(query)))
        var values: List[Int64] = [4, 2, 5, 0, 3, 1, 6]
        if descending:
            values = [2, 4, 3, 0, 5, 6, 1]
        var expected = DataFrame(
            [
                Series(
                    "r",
                    Column[Int64](
                        values^, [True, True, True, False, True, True, True]
                    ),
                )
            ]
        )
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        for mapped in [False, True]:
            var actual = execute_rank_ordinal(query, mapped)
            assert_true(actual[0].equals(expected))
        assert_true(obs[].completed_launches.load() > 0)
        assert_true(query.collect(engine="cpu").equals(expected))


# requires: metal
def test_metal_ordinal_rank_declines_other_methods_and_expression_trees() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 1, 2]))])
    assert_false(Bool(plan_rank_ordinal(frame.lazy().select(col("x").rank()))))
    assert_false(
        Bool(
            plan_rank_ordinal(
                frame.lazy().select((col("x") + 1).rank("ordinal"))
            )
        )
    )
