"""Stable source tickets for exact string groups."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, StringColumn
from dataframe_metal.rank_ordinal import plan_rank_ordinal, execute_rank_ordinal
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_string_unique_first_payload_and_null_class() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("id", Column[Int32]([8, 7, 6, 5, 4, 3, 2, 1])),
            Series(
                "s",
                StringColumn(
                    ["é", "", "", "é", "a", "", "é", "a"],
                    [True, False, True, True, True, False, True, True],
                ),
            ),
            Series(
                "label", StringColumn(["a", "b", "c", "d", "e", "f", "g", "h"])
            ),
        ]
    )
    var expected = frame.take([0, 1, 2, 4, 6])
    for mode in [String("any"), "first"]:
        var query = frame.lazy().unique(["s"], keep=mode, maintain_order=True)
        assert_true(query.collect(engine="cpu").equals(expected))
        var direct = execute_rank_ordinal(query)
        assert_true(direct[0].equals(expected))
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)

    var empty = frame.clear()
    var schema = empty.lazy().unique(["s"], maintain_order=True)
    assert_true(execute_rank_ordinal(schema)[0].equals(empty))
    assert_true(schema.collect(accelerator=runtime).equals(empty))
    var source = frame.lazy()
    assert_false(Bool(plan_rank_ordinal(source.unique(["s"]))))
    assert_false(
        Bool(
            plan_rank_ordinal(
                source.unique(["s"], keep="last", maintain_order=True)
            )
        )
    )
    assert_false(
        Bool(plan_rank_ordinal(source.unique(["s", "id"], maintain_order=True)))
    )
