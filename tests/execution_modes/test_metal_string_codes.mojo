"""String labels to Int64 codes via bounded Metal matching."""
# contract-group: execution.backends
from std.collections import Dict
from std.testing import assert_true, assert_false, assert_raises
from dataframe import (
    DataFrame,
    DataType,
    Series,
    Column,
    StringColumn,
    col,
    lit,
)
from dataframe_metal.text_recode import plan_text_recode, execute_text_recode


# requires: metal
def test_metal_string_codes_strict_defaults_and_rejection() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var mapping = Dict[String, Int]()
    mapping["CA"] = 12345678901
    mapping["NY"] = -2
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["skip", "NY", "", "CA", "TX"],
                    [True, True, False, True, True],
                ),
            ).slice(1, 4)
        ]
    )
    var x = col("s")
    var query = frame.lazy().select(
        x.replace_strict(mapping, default=lit(Int64(-9))).alias("code")
    )
    var plan = plan_text_recode(query)
    assert_true(Bool(plan))
    var actual = execute_text_recode(query, plan.value())[0].copy()
    var expected = DataFrame(
        [Series("code", Column[Int64]([-2, -9, 12345678901, -9]))]
    )
    assert_true(actual.equals(expected))
    assert_true(expected.equals(query.collect(engine="cpu")))
    var strict = frame.lazy().select(x.replace_strict(mapping))
    var candidate = plan_text_recode(strict)
    assert_true(Bool(candidate))
    with assert_raises(contains="no value for TX"):
        _ = execute_text_recode(strict, candidate.value())
    var short = frame.slice(0, 3)
    var all_known = short.lazy().select(x.replace_strict(mapping))
    var offered = plan_text_recode(all_known)
    assert_true(Bool(offered))
    assert_true(
        execute_text_recode(all_known, offered.value())[0].equals(
            DataFrame(
                [
                    Series(
                        "s",
                        Column[Int64](
                            [-2, 0, 12345678901], [True, False, True]
                        ),
                    )
                ]
            )
        )
    )
    var other = frame.lazy().select(
        x.replace_strict(mapping, return_dtype=DataType.FLOAT64)
    )
    assert_false(Bool(plan_text_recode(other)))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_text_recode(query, plan.value())
