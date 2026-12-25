"""Bounded Metal UTF-8 fill_null copy with sliced validity."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true, assert_raises
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_fill_null import (
    execute_text_fill_null,
    plan_text_fill_null,
)
from dataframe_metal.row_shift_plan import plan_row_shift
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_utf8_literal_fill_null_sliced_bitmap_and_empty_literal() raises:
    var runtime = require_metal()
    var backing = Series(
        "s",
        StringColumn(
            ["outside", "alpha", "unused", "π", "unused2", "omega", "tail"],
            [True, True, False, True, False, False, True],
        ),
    )
    var frame = DataFrame([backing.slice(1, 5)])
    for fill in ["fallback", "λ/空", ""]:
        var query = frame.lazy().select(
            col("s").fill_null(fill).alias("filled")
        )
        var accepted = plan_text_fill_null(query)
        assert_true(Bool(accepted))
        var actual = execute_text_fill_null(query, accepted.take())[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(actual.equals(expected))
        assert_true(query.collect(accelerator=runtime).equals(expected))

    var limited = frame.lazy().select(col("s").fill_null("value"))
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_text_fill_null(
            limited, plan_text_fill_null(limited).value()
        )
    var clean = DataFrame([Series("s", StringColumn(["", "ok", "end"]))])
    var all_valid = clean.lazy().select(
        col("s").fill_null("not-used").alias("filled")
    )
    var accepted_valid = plan_text_fill_null(all_valid)
    assert_true(Bool(accepted_valid))
    assert_true(
        execute_text_fill_null(all_valid, accepted_valid.take())[0].equals(
            all_valid.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_utf8_fill_null_declines_nonliteral_and_shift_falls_back() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "s", StringColumn(["one", "", "three"], [True, False, True])
            ),
            Series("fallback", StringColumn(["a", "b", "c"])),
        ]
    )
    var dynamic_fill = frame.lazy().select(
        col("s").fill_null(col("fallback")).alias("filled")
    )
    assert_false(Bool(plan_text_fill_null(dynamic_fill)))
    assert_true(
        dynamic_fill.collect(accelerator=runtime).equals(
            dynamic_fill.collect(engine="cpu")
        )
    )

    var shifted = frame.lazy().select(
        col("s").shift(2, "pad", ignore_nulls=True).alias("shifted")
    )
    assert_false(Bool(plan_row_shift(shifted)))
    assert_true(
        shifted.collect(accelerator=runtime).equals(
            shifted.collect(engine="cpu")
        )
    )
