"""Check ordered zero-based positions in original input order."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, Series, col, lit
from dataframe.row_expressions import int_range, len as row_len
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.rank_ordinal import plan_rank_ordinal, execute_rank_ordinal


# requires: metal
def test_metal_ordered_index_ties_nulls_offset_and_payload() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [9, 2, 1, 0, 1, 1, 8],
                    [True, True, True, False, True, True, True],
                ),
            ).slice(1, 5),
            Series("b", Column[Int64]([8, 4, 3, 2, 2])),
        ]
    )
    var pos = int_range(row_len()).over(order_by=["k", "b"]) + lit(Int64(-2))
    var query = frame.lazy().select_exprs([pos.alias("ix"), col("k"), col("b")])
    var expected = DataFrame(
        [
            Series("ix", Column[Int64]([2, 1, -2, -1, 0])),
            frame.column("k"),
            frame.column("b"),
        ]
    )
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    for mapped in [True, False]:
        assert_true(execute_rank_ordinal(query, mapped)[0].equals(expected))
    assert_true(obs[].completed_launches.load() > 0)
    var reverse = frame.lazy().select(
        int_range(row_len())
        .over(order_by="k", descending=True, nulls_last=True)
        .alias("rev")
    )
    assert_true(
        execute_rank_ordinal(reverse)[0].equals(
            DataFrame([Series("rev", Column[Int64]([0, 1, 4, 2, 3]))])
        )
    )
    var public_query = frame.lazy().with_row_index(
        "ix", -2, order_by=["k", "b"]
    )
    assert_true(public_query.collect(engine="cpu").equals(expected))
    var routed = public_query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_ordered_index_declines_wrong_shape_and_limits_budget() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("k", Column[Int32]([2, 1, 3]))])
    var axis = int_range(row_len())
    var pos = axis.over(order_by="k")
    assert_false(
        Bool(
            plan_rank_ordinal(frame.lazy().select(axis.over("k", order_by="k")))
        )
    )
    assert_false(
        Bool(
            plan_rank_ordinal(
                frame.lazy().select(
                    int_range(row_len(), step=2).over(order_by="k")
                )
            )
        )
    )
    assert_false(
        Bool(plan_rank_ordinal(frame.lazy().select(pos + lit(Int64.max))))
    )
    assert_false(
        Bool(
            plan_rank_ordinal(
                frame.lazy().select_exprs([pos.copy(), col("k") + 1])
            )
        )
    )
    var query = frame.lazy().select(pos)
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_rank_ordinal(query)
