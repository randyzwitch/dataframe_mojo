"""Metal paging for direct Expr head, tail and slice projections."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true, assert_raises
from dataframe import Column, DataFrame, StringColumn, Series, col
from dataframe_metal.row_filter_plan import plan_row_filter
from dataframe_metal.row_filter_reduce import execute_row_filter
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_expr_head_tail_slice_pages_and_aliases() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([10, 11, 12, 13, 14, 15, 16])),
            Series("y", StringColumn(["a", "b", "c", "d", "e", "f", "g"])),
        ]
    )
    var projections = [
        col("x").head(3).alias("picked"),
        col("x").tail(2).alias("picked"),
        col("x").slice(2, 3).alias("picked"),
        col("x").slice(-3, 2).alias("picked"),
        col("x").slice(-2, 5).alias("picked"),
        col("x").slice(-10, 12).alias("picked"),
        col("x").slice(Int.min, -1).alias("picked"),
        col("x").slice(Int.min, Int.max).alias("picked"),
        col("x").slice(100, -1).alias("picked"),
        col("x").head(0).alias("picked"),
        col("x").tail(0).alias("picked"),
    ]
    for projection in projections:
        var query = frame.lazy().select(projection)
        assert_true(Bool(plan_row_filter(query, allow_page=True)))
        var actual = execute_row_filter(query)[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(actual.equals(expected))
        assert_true(query.collect(accelerator=runtime).equals(expected))

    for invalid in [
        col("x").slice(2, -2),
        col("x").head(-1),
        col("x").tail(-1),
    ]:
        var rejected = frame.lazy().select(invalid)
        assert_false(Bool(plan_row_filter(rejected, allow_page=True)))
        with assert_raises(contains="must be nonnegative"):
            _ = rejected.collect(engine="cpu")
        with assert_raises(contains="must be nonnegative"):
            _ = rejected.collect(accelerator=runtime)
    var filtered_projection = (
        frame.lazy()
        .filter(col("x") > 11)
        .select(col("x").tail(2).alias("recent"))
    )
    assert_true(Bool(plan_row_filter(filtered_projection, allow_page=True)))
    assert_true(
        execute_row_filter(filtered_projection)[0].equals(
            filtered_projection.collect(engine="cpu")
        )
    )

    # Existing frame-level paging remains on the same filtered-ticket route.
    var paged = frame.lazy().filter(col("x") >= 11).tail(3)
    assert_true(Bool(plan_row_filter(paged, allow_page=True)))
    assert_true(
        execute_row_filter(paged)[0].equals(paged.collect(engine="cpu"))
    )
    assert_true(
        paged.collect(accelerator=runtime).equals(paged.collect(engine="cpu"))
    )


# requires: metal
def test_metal_expr_sequence_projection_rejects_mixed_select() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3, 4])),
            Series("y", Column[Int32]([5, 6, 7, 8])),
        ]
    )
    var mixed = frame.lazy().select(
        col("x").head(2).alias("short"), col("y").alias("full")
    )
    assert_false(Bool(plan_row_filter(mixed, allow_page=True)))
