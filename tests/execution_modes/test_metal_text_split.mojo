"""Literal delimiter positions across sliced UTF-8 buffers."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import DataFrame, Series, StringColumn, ListColumn, col
from dataframe_metal.text_split import plan_text_split, execute_text_split


def test_metal_split_rejections() raises:
    var raw = DataFrame([Series("s", StringColumn(["a,b"]))])
    var frame = raw.lazy()
    for separator in ["é", ",,", ""]:
        assert_true(
            not plan_text_split(frame.select(col("s").str().split(separator)))
        )
    assert_true(
        not plan_text_split(
            frame.select(col("s").str().split(",", literal=False))
        )
    )
    assert_true(
        not plan_text_split(
            frame.select(col("s").str().split(",", inclusive=True))
        )
    )


# requires: metal
def test_metal_split_boundaries() raises:
    from tests.support.metal_outcomes import require_metal

    var source = Series(
        "s",
        StringColumn(
            ["skip", ",é,,🙂,", "", "null", "abc", ","],
            [True, True, True, False, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 2), source.slice(3, 3)])]
    )
    var query = frame.lazy().select(col("s").str().split(",").alias("parts"))
    assert_true(Bool(plan_text_split(query)))
    var result = execute_text_split(query)[0].copy()
    var child = Series(
        "item", StringColumn(["", "é", "", "🙂", "", "", "abc", "", ""])
    )
    var expected = DataFrame(
        [Series("parts", ListColumn([0, 5, 6, 6, 7, 9], child^, [UInt8(27)]))]
    )
    assert_true(result.equals(expected))
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(col("s").str().split(",").alias("parts"))
    assert_true(execute_text_split(empty)[0].height() == 0)
    var tiny = query.copy()
    tiny._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_text_split(tiny)
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
