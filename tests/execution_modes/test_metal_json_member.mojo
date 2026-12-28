"""Flat JSON member extraction."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.json_member import execute_json_member, plan_json_member
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_json_member() raises:
    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ['{"x":"name", "name" : -42}', '{"name":""}', "{}", ""],
                    [True, True, True, False],
                ),
            )
        ]
    )
    var expr = col("s").str().json_path_match("$.name").alias("v")
    var query = frame.lazy().select(expr)
    var empty = frame.slice(0, 0)
    assert_true(Bool(plan_json_member(empty.lazy().select(expr))))
    var plan = plan_json_member(query)
    assert_true(Bool(plan))
    var actual = execute_json_member(query, plan.value())[0].copy()
    assert_true(actual.item(0, "v").string() == "-42")
    assert_true(actual.item(1, "v").string() == "")
    assert_true(actual.item(2, "v").is_null())
    assert_true(actual.item(3, "v").is_null())
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(
        not plan_json_member(
            frame.lazy().select(col("s").str().json_path_match("$..name"))
        )
    )
    var nested = DataFrame([Series("s", StringColumn(['{"name":[]}']))])
    assert_true(not plan_json_member(nested.lazy().select(expr)))
    for invalid in [
        String("{"),
        '{"x":1,"x":2}',
        '{"name":1.1}',
        '{"name":null}',
    ]:
        var other = DataFrame([Series("s", StringColumn([invalid.copy()]))])
        assert_true(not plan_json_member(other.lazy().select(expr)))
