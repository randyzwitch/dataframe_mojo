"""Frame mean fill uses a nullable integer reduction and typed replacement."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, Series, StringColumn
from dataframe_metal.handoff import execute_timed
from dataframe_metal.row_rolling_plan import plan_frame_mean


# requires: metal
def test_metal_frame_mean_mixed_payload() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    for value in [Int32(-8), Int32(8), Int32.min, Int32.max]:
        var frame = DataFrame(
            [
                Series("label", StringColumn(["one", "two", "three"])),
                Series("k", Column[Int32]([value, 42, 1], [True, False, True])),
                Series("other", Column[Int64]([5, 4, 3], [False, True, True])),
            ]
        )
        var query = frame.lazy().fill_null(strategy="mean", subset=["k"])
        var expected = query.collect(engine="cpu")
        var direct = execute_timed(query, False)
        assert_true(direct[0].equals(expected))
        var profile = query.profile(accelerator=runtime)
        assert_true(profile[0].equals(expected))
        ref stages = profile[1]
        var last = stages.height() - 1
        assert_true(stages.item(last, "result_used").bool())
        assert_equal(stages.item(last, "result_device").string(), "metal")
        assert_true(stages.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_frame_mean_empty_all_null_and_valid() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    for valid in [True, False]:
        var frame = DataFrame(
            [Series("k", Column[Int32]([1, -3], [valid, valid]))]
        )
        for source in [frame.copy(), frame.clear()]:
            var query = source.lazy().fill_null(strategy="mean", subset=["k"])
            var answer = execute_timed(query)
            assert_true(answer[0].equals(query.collect(engine="cpu")))


def test_metal_frame_mean_declines_other_strategies_and_types() raises:
    var source = DataFrame(
        [
            Series("k", Column[Int32]([1, 2])),
            Series("v", Column[Int64]([1, 2])),
        ]
    ).lazy()
    assert_false(Bool(plan_frame_mean(source.fill_null(strategy="mean"))))
    assert_false(
        Bool(plan_frame_mean(source.fill_null(strategy="mean", subset=["v"])))
    )
    assert_false(
        Bool(
            plan_frame_mean(
                source.fill_null(strategy="mean", subset=["k", "v"])
            )
        )
    )
    assert_false(
        Bool(plan_frame_mean(source.fill_null(strategy="max", subset=["k"])))
    )
