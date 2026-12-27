"""ASCII title casing resets at row and nonletter boundaries."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_lengths import execute_text_length, plan_text_length


# requires: metal
def test_metal_titlecase() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var text = Series(
        "s",
        StringColumn(
            ["outside", "hELLO", "wORLD 1st_a-B", "", "missing", "a'BC"],
            [True, True, True, True, False, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 3), text.slice(4, 2)])]
    )
    var expr = col("s").str().to_titlecase().alias("title")
    var query = frame.lazy().select(expr)
    assert_true(Bool(plan_text_length(query)))
    var expected = query.collect(engine="cpu")
    assert_true(execute_text_length(query)[0].equals(expected))
    var empty = frame.clear().lazy().select(expr)
    assert_true(
        execute_text_length(empty)[0].equals(empty.collect(engine="cpu"))
    )
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


def test_titlecase_declines_unicode() raises:
    var frame = DataFrame([Series("s", StringColumn(["abc", "éCOLE"]))])
    var query = frame.lazy().select(col("s").str().to_titlecase())
    assert_true(not plan_text_length(query))
