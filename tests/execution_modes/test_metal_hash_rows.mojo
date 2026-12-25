"""Seeded hashes include nulls and preserve sliced input offsets."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import DataFrame, DataType, Series, Column, col
from dataframe_metal.hash_rows import plan_hash_rows, execute_hash_rows


def test_metal_hash_declines() raises:
    var frame = DataFrame([Series("x", Column[Int64]([1]))])
    assert_true(not Bool(plan_hash_rows(frame.lazy().select(col("x").hash()))))
    var ints = DataFrame([Series("x", Column[Int32]([1]))])
    assert_true(
        not Bool(plan_hash_rows(ints.lazy().select(col("x").abs().hash())))
    )


# requires: metal
def test_metal_hash_rows() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [9, Int32.min, -1, 0, 1, Int32.max, -1],
                    [True, True, True, False, True, True, True],
                ),
            ).slice(1, 6)
        ]
    )
    for seed in [0, 17, -1]:
        var query = frame.lazy().select(col("x").hash(seed).alias("h"))
        var plan = plan_hash_rows(query)
        assert_true(Bool(plan))
        var expected = query.collect(engine="cpu")
        var actual = execute_hash_rows(query, plan.value(), seed == 0)[0].copy()
        assert_true(actual.equals(expected))
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(col("x").hash().alias("h"))
    var result = execute_hash_rows(empty, plan_hash_rows(empty).value())[
        0
    ].copy()
    assert_true(
        result.height() == 0 and result.column("h").dtype() == DataType.UINT64
    )
