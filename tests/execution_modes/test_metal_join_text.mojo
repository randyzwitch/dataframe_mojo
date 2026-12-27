# contract-group: execution.backends
from std.testing import assert_true
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.join_text import plan_join_text, execute_join_text


def test_metal_join_text_declines_strict_and_nested() raises:
    var frame = DataFrame([Series("s", StringColumn(["abc"]))])
    assert_true(
        not plan_join_text(frame.lazy().select(col("s").str().join(",", False)))
    )
    assert_true(
        not plan_join_text(
            frame.lazy().select(col("s").str().reverse().str().join(","))
        )
    )


# requires: metal
def test_metal_join_text_nulls_empty_and_utf8() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "s",
        StringColumn(
            ["skip", "", "é", "null", "🙂"], [True, True, True, False, True]
        ),
    ).slice(1, 4)
    var frame = DataFrame([source^])
    var query = frame.lazy().select(col("s").str().join("∷").alias("joined"))
    var expected = query.collect(engine="cpu")
    assert_true(plan_join_text(query))
    assert_true(execute_join_text(query)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(col("s").str().join(","))
    assert_true(execute_join_text(empty)[0].equals(empty.collect(engine="cpu")))
