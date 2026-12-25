"""Direct Expr sample and shuffle use canonical row tickets on Metal."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.gather_values import (
    plan_gather_values,
    execute_gather_values,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_expr_sample_shuffle_seeded_ticket_parity() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [10, 20, 30, 40, 50, 60, 70, 80],
                    [True, False, True, True, True, False, True, True],
                ),
            ),
        ]
    )
    var frame_draw = frame.sample(n=3, seed=71).column("x").rename("draw")
    var expr_draw = (
        frame.lazy()
        .select(col("x").sample(n=3, seed=71).alias("draw"))
        .collect(engine="cpu")
        .column("draw")
    )
    assert_true(frame_draw.equals(expr_draw))
    var frame_permutation = (
        frame.sample(n=8, shuffle=True, seed=71).column("x").rename("draw")
    )
    var expr_permutation = (
        frame.lazy()
        .select(col("x").shuffle(seed=71).alias("draw"))
        .collect(engine="cpu")
        .column("draw")
    )
    assert_true(frame_permutation.equals(expr_permutation))

    var projections = [
        col("x").sample(n=3, seed=71).alias("draw"),
        col("x").sample(n=3, shuffle=True, seed=71).alias("draw"),
        col("x").sample(n=20, with_replacement=True, seed=71).alias("draw"),
        col("x").sample(fraction=0.625, shuffle=True, seed=19).alias("draw"),
        col("x").shuffle(seed=71).alias("draw"),
        col("x").sample(n=0, seed=71).alias("draw"),
    ]
    for projection in projections:
        var query = frame.lazy().select(projection)
        assert_true(Bool(plan_gather_values(query)))
        var actual = execute_gather_values(query)[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(actual.equals(expected))
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        if actual.height():
            assert_true(
                routed[1].item(routed[1].height() - 1, "result_device").string()
                == "metal"
            )
            assert_true(
                routed[1]
                .item(routed[1].height() - 1, "gpu_completed_launches")
                .int64()
                > 0
            )


# requires: metal
def test_metal_expr_sample_declines_mixed_or_computed_projection() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3, 4])),
            Series("y", Column[Int32]([5, 6, 7, 8])),
        ]
    )
    var mixed = frame.lazy().select(
        col("x").sample(n=2, seed=9).alias("sampled"),
        col("y").head(2).alias("head"),
    )
    assert_false(Bool(plan_gather_values(mixed)))
    var computed = frame.lazy().select(
        (col("x") + 1).sample(n=2, seed=9).alias("sampled")
    )
    assert_false(Bool(plan_gather_values(computed)))
    var large = frame.lazy().select(
        col("x").sample(n=65537, with_replacement=True, seed=1)
    )
    assert_false(Bool(plan_gather_values(large)))
    var unseeded = frame.lazy().select(col("x").shuffle())
    assert_false(Bool(plan_gather_values(unseeded)))
