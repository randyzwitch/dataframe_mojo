# contract-group: execution.backends
from std.testing import assert_equal, assert_true
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_like import execute_text_like, plan_text_like


# requires: metal
def test_metal_utf8_like_matches_cpu_wildcards_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "text",
                StringColumn(
                    ["abc", "axc", "a_c", "", "a%", "xabc", "abbc"],
                    [True, True, True, True, True, True, False],
                ),
            )
        ]
    )
    for pattern in ["a_c", "%a%", "a%", "%", "_", "a%%c", ""]:
        var query = frame.lazy().select(
            col("text").str().like(pattern).alias("matched")
        )
        assert_true(Bool(plan_text_like(query)))
        var actual = execute_text_like(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
    var exact = frame.lazy().select(col("text").str().like("a_c"))
    var result = execute_text_like(exact)[0].copy()
    assert_equal(result.item(0, "text").bool(), True)
    assert_equal(result.item(1, "text").bool(), True)
    assert_equal(result.item(2, "text").bool(), True)
    assert_true(result.item(3, "text").bool() == False)
    assert_true(result.item(5, "text").bool() == False)
    assert_true(result.item(6, "text").is_null())


# requires: metal
def test_metal_utf8_like_codepoints_percent_and_budget() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_raises

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "text",
                StringColumn(
                    ["é", "a😀c", "%foo", "aé", "你好", "a%b", "aaaab", ""]
                ),
            )
        ]
    )
    for pattern in [
        "_",
        "__",
        "a_c",
        "%é",
        "你_",
        "%foo",
        "a%b",
        "%aab",
        "%_",
        "_%_",
        "%好",
        "😀",
    ]:
        var query = frame.lazy().select(
            col("text").str().like(pattern).alias("matched")
        )
        assert_true(Bool(plan_text_like(query)))
        var actual = execute_text_like(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
    var long_pattern = frame.lazy().select(col("text").str().like("x" * 129))
    assert_true(not Bool(plan_text_like(long_pattern)))
    var limited = frame.lazy().select(col("text").str().like("%a"))
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_text_like(limited)
