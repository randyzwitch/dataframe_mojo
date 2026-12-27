"""JSON integer Metal routing and grammar boundaries."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import DataFrame, Series, StringColumn, DataType, col
from dataframe_metal.json_integer import plan_json_integer, execute_json_integer
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_json_integer() raises:
    var device = require_metal()
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["skip", "-12", "", "0", "-0", "999999999999999999"],
                    [True, True, False, True, True, True],
                ),
            ).slice(1, 5)
        ]
    )
    var expr = col("s").str().json_decode(DataType.INT64).alias("decoded")
    var query = frame.lazy().select(expr)
    var plan = plan_json_integer(query)
    assert_true(Bool(plan))
    var expected = query.collect(engine="cpu")
    assert_true(execute_json_integer(query, plan.value())[0].equals(expected))
    var routed = query.profile(accelerator=device)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(expr)
    var schema = plan_json_integer(empty)
    assert_true(Bool(schema))
    assert_true(
        execute_json_integer(empty, schema.value())[0].equals(
            empty.collect(engine="cpu")
        )
    )


def test_metal_json_integer_declines() raises:
    for token in [
        "",
        "-",
        "+1",
        "01",
        "-01",
        "1.2",
        "1e3",
        "null",
        " 1",
        "9223372036854775808",
    ]:
        var frame = DataFrame([Series("s", StringColumn([String(token)]))])
        var query = frame.lazy().select(
            col("s").str().json_decode(DataType.INT64)
        )
        assert_false(Bool(plan_json_integer(query)))
