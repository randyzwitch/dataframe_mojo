# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import Column, DataFrame, DataType, Series, col, lit, null
from dataframe.expr import LIT_NULL
from dataframe_metal.extend_plan import plan_extend
from dataframe_metal.extend_reduce import execute_extend
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_extend() raises:
    var source = Series(
        "x", Column[Int32]([9, 1, 2, 3], [True, True, False, True])
    ).slice(1, 3)
    var frame = DataFrame([source^])
    for fill in [lit(Int64(-7)), null(DataType.INT32)]:
        var expr = col("x").extend_constant(fill, 257).alias("extended")
        var query = frame.lazy().select(expr)
        var expected = query.collect(engine="cpu")
        for mapped in [True, False]:
            var direct = execute_extend(query, mapped)
            assert_true(direct[0].equals(expected))
            assert_true(direct[0].height() == 260)
            assert_true(direct[0].item(1, "extended").is_null())
            assert_true(direct[0].item(2, "extended").int32() == 3)
            if fill._nodes[0].op == LIT_NULL:
                assert_true(direct[0].item(259, "extended").is_null())
            else:
                assert_true(direct[0].item(259, "extended").int32() == -7)
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var empty = frame.slice(0, 0)
    for n in [0, 3]:
        var expr = col("x").extend_constant(lit(Int64(4)), n).alias("y")
        var actual = execute_extend(empty.lazy().select(expr))
        assert_true(actual[0].height() == n)
        assert_true(
            actual[0].equals(empty.lazy().select(expr).collect(engine="cpu"))
        )


def test_metal_extend_declines() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 2]))])
    for expr in [
        col("x").extend_constant(lit(Int64(1)), -1),
        col("x").extend_constant(lit(Int64(1)), 1048576),
        col("x").extend_constant(col("x"), 2),
        col("x").extend_constant(lit(Int64(2147483648)), 1),
    ]:
        assert_false(Bool(plan_extend(frame.lazy().select(expr))))


# requires: metal
def test_metal_extend_text() raises:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[String](
                    ["skip", "é", "", ""], [True, True, False, True]
                ),
            )
        ]
    ).slice(1, 3)
    for fill in ["東京", ""]:
        var expr = col("x").extend_constant(fill, 257).alias("extended")
        var query = frame.lazy().select(expr)
        var expected = query.collect(engine="cpu")
        for mapped in [True, False]:
            var direct = execute_extend(query, mapped)
            assert_true(direct[0].equals(expected))
            assert_true(direct[0].item(1, "extended").is_null())
            assert_true(direct[0].item(0, "extended").string() == "é")
            assert_true(direct[0].item(2, "extended").string() == "")
            assert_true(direct[0].item(259, "extended").string() == fill)
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


def test_metal_extend_text_declines() raises:
    var frame = DataFrame([Series("x", Column[String](["a"]))])
    for expr in [
        col("x").extend_constant("a", -1),
        col("x").extend_constant("", 1048576),
        col("x").extend_constant("東京東京東京", 1000000),
        col("x").extend_constant(lit(Int64(1)), 2),
    ]:
        assert_false(Bool(plan_extend(frame.lazy().select(expr))))
