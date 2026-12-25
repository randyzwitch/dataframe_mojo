"""Direct and public entropy reductions."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.entropy_plan import plan_entropy
from dataframe_metal.entropy_reduce import execute_entropy
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_entropy() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [-1, 0, 2, -5, 4, 2],
                    [True, True, True, False, True, True],
                ),
            )
        ]
    ).slice(1, 5)
    for base in [2.0, 4.0]:
        var expr = col("x").entropy(base).alias("h")
        var query = frame.lazy().select(expr)
        var direct = execute_entropy(query, False)[0].copy()
        assert_true(
            abs(direct.item(0, "h").float64() - (1.5 if base == 2.0 else 0.75))
            < 1.0e-12
        )
        var expected = query.collect(engine="cpu")
        assert_true(direct.equals(expected))
        var profile = query.profile(accelerator=runtime)
        assert_true(profile[0].equals(expected))
        ref report = profile[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_false(
        Bool(
            plan_entropy(frame.lazy().select(col("x").entropy(normalize=False)))
        )
    )
    var negative = DataFrame([Series("x", Column[Int32]([-1, 2]))])
    assert_false(Bool(plan_entropy(negative.lazy().select(col("x").entropy()))))
    assert_false(Bool(plan_entropy(frame.lazy().select(col("x").entropy(1.0)))))
    var empty = frame.slice(0, 0)
    var blank = empty.lazy().select(col("x").entropy().alias("h"))
    assert_true(execute_entropy(blank)[0].item(0, "h").float64() == 0)
    assert_true(execute_entropy(blank)[0].equals(blank.collect(engine="cpu")))
