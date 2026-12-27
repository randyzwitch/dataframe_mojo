# contract-group: execution.backends
from std.collections import Dict
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import DataFrame, Series, StringColumn, col, null, lit
from dataframe_metal.text_recode import execute_text_recode, plan_text_recode


# requires: metal
def test_metal_string_replace_lists_dicts_aliases_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "code",
                StringColumn(
                    ["CA", "NY", "TX", "", "CA", "é"],
                    [True, True, True, True, False, True],
                ),
            )
        ]
    )
    var listed = frame.lazy().select(
        col("code")
        .replace(["CA", "NY"], ["California", "New York"])
        .alias("state")
    )
    var listed_plan = plan_text_recode(listed)
    assert_true(Bool(listed_plan))
    var result = execute_text_recode(listed, listed_plan.value())[0].copy()
    assert_true(result.equals(listed.collect(engine="cpu")))
    assert_equal(result.item(0, "state").string(), "California")
    assert_equal(result.item(1, "state").string(), "New York")
    assert_equal(result.item(2, "state").string(), "TX")
    assert_true(result.item(4, "state").is_null())
    var broadcast = frame.lazy().select(
        col("code").replace(["CA", "NY"], "State").alias("label")
    )
    var broadcast_plan = plan_text_recode(broadcast)
    assert_true(Bool(broadcast_plan))
    assert_true(
        execute_text_recode(broadcast, broadcast_plan.value())[0].equals(
            broadcast.collect(engine="cpu")
        )
    )
    var mapping = Dict[String, String]()
    mapping["TX"] = "Texas"
    mapping["é"] = "état"
    var mapped = frame.lazy().select(
        col("code").replace(mapping).alias("mapped")
    )
    var mapped_plan = plan_text_recode(mapped)
    assert_true(Bool(mapped_plan))
    assert_true(
        execute_text_recode(mapped, mapped_plan.value())[0].equals(
            mapped.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_string_replace_strict_defaults_null_keys_and_errors() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "code",
                StringColumn(["CA", "NY", "TX", ""], [True, True, True, False]),
            )
        ]
    )
    var strict_default = frame.lazy().select(
        col("code")
        .replace_strict(
            ["CA", "NY"], ["California", "New York"], default="Other"
        )
        .alias("state")
    )
    var default_plan = plan_text_recode(strict_default)
    assert_true(Bool(default_plan))
    var default_result = execute_text_recode(
        strict_default, default_plan.value()
    )[0].copy()
    assert_true(default_result.equals(strict_default.collect(engine="cpu")))
    assert_equal(default_result.item(2, "state").string(), "Other")
    assert_equal(default_result.item(3, "state").string(), "Other")
    var null_mapping = frame.lazy().select(
        col("code")
        .replace_strict(
            [null("string"), lit("CA")],
            [lit("Missing"), lit("California")],
            default=lit("Other"),
        )
        .alias("state")
    )
    var null_plan = plan_text_recode(null_mapping)
    assert_true(Bool(null_plan))
    assert_true(
        execute_text_recode(null_mapping, null_plan.value())[0].equals(
            null_mapping.collect(engine="cpu")
        )
    )
    var strict = frame.lazy().select(
        col("code").replace_strict(["CA"], ["California"]).alias("state")
    )
    var strict_plan = plan_text_recode(strict)
    assert_true(Bool(strict_plan))
    with assert_raises(
        contains="incomplete mapping specified for replace_strict"
    ):
        _ = execute_text_recode(strict, strict_plan.value())


# requires: metal
def test_metal_string_replace_budget_and_mapping_cap() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("code", StringColumn(["CA", "NY"]))])
    var query = frame.lazy().select(col("code").replace(["CA"], ["California"]))
    var query_plan = plan_text_recode(query)
    assert_true(Bool(query_plan))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_text_recode(query, query_plan.value())
    var long_value = "x" * 4097
    var large = frame.lazy().select(col("code").replace(["CA"], [long_value]))
    assert_true(not Bool(plan_text_recode(large)))

    var empty = DataFrame([Series("code", StringColumn(List[String]()))])
    var zero = empty.lazy().select(
        col("code").replace(["X"], [""]).alias("out")
    )
    var plan = plan_text_recode(zero)
    assert_true(Bool(plan))
    assert_true(
        execute_text_recode(zero, plan.value())[0].equals(
            zero.collect(engine="cpu")
        )
    )
