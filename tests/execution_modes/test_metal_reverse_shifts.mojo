"""Reflected scalar-left shifts over integer columns on Metal."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.reverse_shift_plan import plan_reverse_shift
from dataframe_metal.reverse_shift_reduce import execute_reverse_shift


# requires: metal
def test_metal_reflected_shifts_match_cpu_for_null_and_large_counts() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "n",
                Column[Int32](
                    [0, 1, 3, 64, 99], [True, True, True, True, False]
                ),
            )
        ]
    )
    var expressions = [
        (2 << col("n")).alias("out"),
        ((-2) >> col("n")).alias("out"),
    ]
    for expression in expressions:
        var query = frame.lazy().select(expression)
        var offered = plan_reverse_shift(query)
        assert_true(Bool(offered))
        var actual = execute_reverse_shift(query, True)[0].copy()
        var expected = query.collect(engine="cpu")
        assert_true(actual.equals(expected))
        assert_true(actual.column("out").dtype() == DataType.INT64)


# requires: metal
def test_metal_reflected_shift_rejects_negative_valid_count_like_cpu() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("n", Column[Int16]([1, -3, 2]))])
    var query = frame.lazy().select((4 << col("n")).alias("out"))
    assert_true(Bool(plan_reverse_shift(query)))
    with assert_raises(
        contains="cannot shift by a negative number of places: -3"
    ):
        _ = execute_reverse_shift(query, True)
    with assert_raises(
        contains="cannot shift by a negative number of places: -3"
    ):
        _ = query.collect(engine="cpu")


# requires: metal
def test_metal_reflected_shift_uint64_and_budget() raises:
    var frame = DataFrame([Series("n", Column[UInt64]([63, 64, UInt64.max]))])
    var query = frame.lazy().select((1 << col("n")).alias("shifted"))
    var result = execute_reverse_shift(query, False)[0].copy()
    assert_true(
        result.equals(
            DataFrame([Series("shifted", Column[Int64]([Int64.min, 0, 0]))])
        )
    )
    assert_true(result.equals(query.collect(engine="cpu")))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_reverse_shift(query, False)
