"""Metal regex escape uses device bytes and preserves row validity."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_lengths import execute_text_length, plan_text_length


# requires: metal
def test_metal_escape_unicode_slices_chunks_aliases_and_placement() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var text = Series(
        "label",
        StringColumn(
            [
                "outside",
                "a.b*+()|[]{}^0&-~",
                "+🙂",
                "a",
                "",
                "ignore",
                "é",
                "é中🙂",
                "longer",
                "+",
                "-",
                "−9",
            ],
            [
                True,
                True,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                True,
                True,
            ],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 5), text.slice(6, 6)])]
    )
    var s = col("label").str()
    var expr = s.escape_regex().alias("escaped")
    var query = frame.lazy().select(expr)
    assert_true(Bool(plan_text_length(query)))
    var expected = query.collect(engine="cpu")
    assert_true(execute_text_length(query)[0].equals(expected))
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(expr)
    assert_true(
        execute_text_length(empty)[0].equals(empty.collect(engine="cpu"))
    )
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


def test_metal_escape_declines_computed_input() raises:
    var frame = DataFrame([Series("s", StringColumn(["a", "b"]))])
    var x = col("s").str()
    var expr = x.to_lowercase().str().escape_regex()
    assert_true(not plan_text_length(frame.lazy().select(expr)))
