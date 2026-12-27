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
    var negative = DataFrame([Series("x", Column[Int32]([-1, 2]))])
    assert_false(Bool(plan_entropy(negative.lazy().select(col("x").entropy()))))
    assert_false(Bool(plan_entropy(frame.lazy().select(col("x").entropy(1.0)))))
    var empty = frame.slice(0, 0)
    var blank = empty.lazy().select(col("x").entropy().alias("h"))
    assert_true(execute_entropy(blank)[0].item(0, "h").float64() == 0)
    assert_true(execute_entropy(blank)[0].equals(blank.collect(engine="cpu")))


# requires: metal
def test_metal_raw_entropy() raises:
    var runtime = require_metal()
    var data = List[Int32](length=131, fill=0)
    var valid = List[Bool](length=131, fill=True)
    data[0] = -7
    data[1] = 2
    data[64] = 4
    data[65] = -3
    valid[65] = False
    data[129] = 2
    var source = Series("x", Column[Int32](data^, valid^))
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 66), source.slice(67, 63)])]
    )
    var expr = col("x").entropy(base=2.0, normalize=False).alias("h")
    var query = frame.lazy().select(expr)
    assert_true(Bool(plan_entropy(query)))
    var expected = query.collect(engine="cpu")
    assert_true(abs(expected.item(0, "h").float64() + 12.0) < 1.0e-12)
    assert_true(execute_entropy(query, False)[0].equals(expected))
    var profile = query.profile(accelerator=runtime)
    assert_true(profile[0].equals(expected))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    for row in [0, 1, 64]:
        var single = frame.slice(row, 1).lazy().select(expr)
        assert_true(
            execute_entropy(single)[0].equals(single.collect(engine="cpu"))
        )
    var empty = frame.slice(0, 0).lazy().select(expr)
    assert_true(execute_entropy(empty)[0].equals(empty.collect(engine="cpu")))


def test_raw_entropy_declines() raises:
    var expr = col("x").entropy(normalize=False)
    var negative = DataFrame([Series("x", Column[Int32]([-1, 2]))])
    assert_false(Bool(plan_entropy(negative.lazy().select(expr))))
    var wide = DataFrame([Series("x", Column[Int64]([2, 3]))])
    assert_false(Bool(plan_entropy(wide.lazy().select(expr))))
    var frame = DataFrame([Series("x", Column[Int32]([2, 3]))])
    for base in [0.0, 1.0, -2.0]:
        var query = frame.lazy().select(col("x").entropy(base, normalize=False))
        assert_false(Bool(plan_entropy(query)))
