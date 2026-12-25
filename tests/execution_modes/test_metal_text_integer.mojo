"""Direct Metal str.to_integer matches base, null, overflow, and strict behavior."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from dataframe import StringColumn, DataFrame, Series, col
from dataframe_metal.text_integer import plan_text_integer, execute_text_integer
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_to_integer_base_sign_nulls_overflow_lenient_and_alias() raises:
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["7f", "-80", "bad", "8000000000000000", "z", "1"],
                    [True, True, True, True, True, False],
                ),
            )
        ]
    ).slice(1, 5)
    var query = frame.lazy().select(
        col("s").str().to_integer(base=16, strict=False).alias("parsed")
    )
    assert_true(Bool(plan_text_integer(query)))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(routed[0].item(0, "parsed").int64() == -128)
    assert_true(routed[0].item(1, "parsed").int64() == 2989)
    assert_true(routed[0].item(2, "parsed").is_null())
    assert_true(routed[0].item(3, "parsed").is_null())
    assert_true(routed[0].item(4, "parsed").is_null())


# requires: metal
def test_metal_to_integer_strict_reports_first_bad_value_and_count() raises:
    _ = require_metal()
    var frame = DataFrame(
        [Series("s", StringColumn(["1", "xyz", "999999999999999999999", "2"]))]
    )
    var query = frame.lazy().select(col("s").str().to_integer(base=10))
    assert_true(Bool(plan_text_integer(query)))
    query._plan._device_memory_limit = 70
    with assert_raises(
        contains="strict integer parsing failed for 2 value(s), the first: 'xyz'"
    ):
        _ = execute_text_integer(query)
    with assert_raises(
        contains="strict integer parsing failed for 2 value(s), the first: 'xyz'"
    ):
        _ = query.collect(accelerator=require_metal())


# requires: metal
def test_metal_to_integer_base_two_and_thirty_six() raises:
    _ = require_metal()
    var frame = DataFrame([Series("s", StringColumn(["-101", "Z", "z!"]))])
    var binary = frame.lazy().select(
        col("s").str().to_integer(base=2, strict=False).alias("b")
    )
    var base36 = frame.lazy().select(
        col("s").str().to_integer(base=36, strict=False).alias("n")
    )
    assert_true(
        binary.collect(accelerator=require_metal()).equals(
            binary.collect(engine="cpu")
        )
    )
    assert_true(
        base36.collect(accelerator=require_metal()).equals(
            base36.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_to_integer_int64_boundaries_and_overflow() raises:
    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    [
                        "7fffffffffffffff",
                        "-8000000000000000",
                        "8000000000000000",
                        "-8000000000000001",
                    ]
                ),
            )
        ]
    )
    var query = frame.lazy().select(
        col("s").str().to_integer(base=16, strict=False).alias("number")
    )
    var result = query.collect(accelerator=require_metal())
    assert_true(result.item(0, "number").int64() == Int64.max)
    assert_true(result.item(1, "number").int64() == Int64.min)
    assert_true(result.item(2, "number").is_null())
    assert_true(result.item(3, "number").is_null())


# requires: metal
def test_metal_to_integer_budget_and_grammar() raises:
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["+7", " 7", "7_0", "0xF", "-", "", "09", "７", "-0"]
                ),
            )
        ]
    )
    var query = frame.lazy().select(col("s").str().to_integer(strict=False))
    query._plan._device_memory_limit = 42
    var parsed = execute_text_integer(query)
    assert_true(parsed[0].equals(query.collect(engine="cpu")))
    assert_true(parsed[0].column("s").is_chunked())
    query._plan._device_memory_limit = 38
    with assert_raises(contains="budget"):
        _ = execute_text_integer(query)
