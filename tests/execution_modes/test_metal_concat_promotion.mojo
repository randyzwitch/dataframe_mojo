"""Vertical concat with a single widening cast."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import Column, DataFrame, Series
from dataframe_metal.cast_columns import promotion_side, execute_promotion
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_concat_promotion() raises:
    var runtime = require_metal()
    var narrow = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([Int32.min, 3, Int32.max], [True, False, True]),
            )
        ]
    ).lazy()
    var wide = DataFrame([Series("x", Column[Int64]([Int64.max, -9]))]).lazy()
    assert_true(promotion_side(narrow.concat(narrow)) == -1)
    assert_true(promotion_side(wide.concat(wide)) == -1)
    for query in [narrow.concat(wide), wide.concat(narrow)]:
        var expected = query.collect(
            engine="cpu", optimize=False, streaming=False
        )
        var side = promotion_side(query)
        assert_true(side >= 0)
        var actual = execute_promotion(query, side, False)
        assert_true(actual[0].equals(expected))
        var profiled = query.profile(accelerator=runtime)
        assert_true(profiled[0].equals(expected))
        ref report = profiled[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
