"""Seeded Metal list sampling."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_false, assert_true
from dataframe import Column, DataFrame, ListColumn, Series, col
from dataframe_metal.list_sample import plan_list_sample, execute_list_sample
from tests.support.metal_outcomes import require_metal


def _sliced_lists() raises -> DataFrame:
    var valid = List[Bool](length=17, fill=True)
    valid[4] = False
    valid[13] = False
    var child = Series(
        "item",
        Column[Int32](
            [99, 90, 91, 1, 2, 3, 88, 89, 4, 5, 6, 7, 8, 9, 10, 98, 97],
            valid,
        ),
    ).slice(1, 16)
    # Physical values 88 and 89 belong to the invalid fourth parent.
    var lists = ListColumn([0, 2, 4, 5, 7, 8, 14, 16], child^, [UInt8(0x77)])
    return DataFrame([Series("x", lists^).slice(1, 5)])


def test_metal_sample_declines() raises:
    var frame = _sliced_lists()
    var x = col("x")
    assert_false(Bool(plan_list_sample(frame.lazy().select(x.list().sample()))))
    assert_false(
        Bool(
            plan_list_sample(
                frame.lazy().select(x.list().sample(1048577, seed=1))
            )
        )
    )


# requires: metal
def test_metal_sample_parity() raises:
    var child = Series("item", Column[Int32](List[Int32]()))
    var empty = DataFrame([Series("x", ListColumn([0, 0], child^, [UInt8(1)]))])
    var invalid = empty.lazy().select(
        col("x").list().sample(2, with_replacement=True, seed=42)
    )
    with assert_raises(contains="empty population"):
        _ = execute_list_sample(invalid)
    var runtime = require_metal()
    var frame = _sliced_lists()
    for n in [0, 3]:
        var query = frame.lazy().select(
            col("x")
            .list()
            .sample(n, with_replacement=True, shuffle=True, seed=42)
            .alias("v")
        )
        assert_true(Bool(plan_list_sample(query)))
        var expected = query.collect(engine="cpu")
        assert_true(execute_list_sample(query)[0].equals(expected))
        if n:
            assert_true(query.collect(accelerator=runtime).equals(expected))
            var profile = query.profile(accelerator=runtime)
            assert_true(profile[0].equals(expected))
            ref report = profile[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
