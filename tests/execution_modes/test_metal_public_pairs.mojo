"""Direct lazy SELECT execution for one Int32 pair."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.public_pairs import execute_pair_select, plan_pair_select
from dataframe.execution_observation import DeviceObservation
from std.memory import ArcPointer
from std.math import isnan


from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_public_lazy_pair_select_matches_cpu_with_nullable_filtered_pairs() raises:
    from dataframe import corr, cov

    var source = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([1, 2, 3, 4, 5], [True, True, False, True, True]),
            ),
            Series(
                "y",
                Column[Int32]([4, 3, 2, 1, 0], [True, False, True, True, True]),
            ),
        ]
    )
    var query = (
        source.lazy()
        .filter(col("x") >= 2)
        .select_exprs(
            [
                corr(col("x"), col("y")).alias("r"),
                cov(col("x"), col("y"), ddof=0).alias("c"),
            ]
        )
    )
    var routed = query.profile(accelerator=require_metal())
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var offered = plan_pair_select(query)
    assert_true(Bool(offered))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    for mapped in [True, False]:
        var actual = execute_pair_select(query, offered.value(), mapped)[
            0
        ].copy()
        assert_equal(actual.item(0, "r").float64(), Float64(-1))
        assert_equal(actual.item(0, "c").float64(), Float64(-0.25))
        assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(obs[].completed_launches.load() >= 2)
    var direct = source.lazy().select(cov(col("x"), col("y"), ddof=3))
    assert_equal(
        execute_pair_select(direct, plan_pair_select(direct).value())[0]
        .item()
        .float64(),
        Float64(0),
    )
    var empty = (
        source.lazy()
        .filter(col("y") < 0)
        .select_exprs(
            [
                corr(col("x"), col("y")).alias("r"),
                cov(col("x"), col("y")).alias("c"),
            ]
        )
    )
    var none = execute_pair_select(empty, plan_pair_select(empty).value())[
        0
    ].copy()
    assert_true(isnan(none.item(0, "r").float64()))
    assert_true(none.item(0, "c").is_null())
    query._plan._device_memory_limit = 2
    with assert_raises(contains="budget"):
        _ = execute_pair_select(query, offered.value(), False)


# requires: metal
def test_metal_public_pair_select_rejects_unmatched_or_non_int32_inputs() raises:
    from dataframe import corr

    var mismatch = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3])),
            Series("y", Column[Int32]([3, 2, 1])),
            Series("z", Column[Int32]([0, 1, 0])),
        ]
    )
    var different = mismatch.lazy().select_exprs(
        [
            corr(col("x"), col("y")).alias("a"),
            corr(col("x"), col("z")).alias("b"),
        ]
    )
    assert_true(not plan_pair_select(different))
    var floats = DataFrame(
        [
            Series("x", Column[Float32]([1, 2, 3])),
            Series("y", Column[Float32]([3, 2, 1])),
        ]
    )
    assert_true(
        not plan_pair_select(floats.lazy().select(corr(col("x"), col("y"))))
    )
