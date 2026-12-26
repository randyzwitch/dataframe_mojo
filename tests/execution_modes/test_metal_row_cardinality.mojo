"""Distinct tuple counting over Metal sort tickets."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.rank_ordinal import plan_rank_ordinal, execute_rank_ordinal


# requires: metal
def test_metal_row_cardinality_counts_null_keys_without_payload() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "a",
                Column[Int32](
                    [3, 2, 3, 2, 4, 7, 0],
                    [True, True, True, True, False, False, False],
                ),
            ),
            Series("b", Column[Int64]([10, 11, 10, 12, 8, 8, 9])),
        ]
    )
    for multi in [False, True]:
        var keys: List[String] = ["a"]
        if multi:
            keys.append("b")
        var query = frame.lazy().n_unique(keys)
        assert_true(Bool(plan_rank_ordinal(query)))
        var expected = DataFrame(
            [Series("n_unique", Column[Int64]([Int64(5 if multi else 3)]))]
        )
        for mapped in [False, True]:
            assert_true(execute_rank_ordinal(query, mapped)[0].equals(expected))
        var profiled = query.profile(accelerator=runtime)
        assert_true(profiled[0].equals(query.collect(engine="cpu")))
        assert_true(profiled[0].equals(expected))
        ref report = profiled[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var empty = frame.head(0).lazy().n_unique(["a"])
    assert_true(execute_rank_ordinal(empty)[0].item(0, "n_unique").int64() == 0)
    var changed = (
        frame.lazy().select("a").unique(keep="none").select(col("a").len())
    )
    assert_false(Bool(plan_rank_ordinal(changed)))
    var nonnull = frame.lazy().select("a").unique().select(col("a").count())
    assert_false(Bool(plan_rank_ordinal(nonnull)))
    var transformed = (
        frame.lazy().select(col("a").abs()).unique().select(col("a").len())
    )
    assert_false(Bool(plan_rank_ordinal(transformed)))
