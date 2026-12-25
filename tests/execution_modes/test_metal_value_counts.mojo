"""Direct Metal Expr.value_counts over Int32 values."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.value_counts import execute_value_counts, plan_value_counts


def _value_counts_frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [2, 1, 2, 3, 1, 0, 3, 2, 9],
                    [True, True, True, True, True, True, True, True, False],
                ),
            )
        ]
    )


# requires: metal
def test_metal_value_counts_ascending_and_frequency_order_include_null() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = _value_counts_frame()
    for sorted_counts in [False, True]:
        var query = frame.lazy().select(
            col("x").value_counts(sort=sorted_counts)
        )
        var plan = plan_value_counts(query)
        assert_true(Bool(plan))
        var actual = execute_value_counts(query, plan.value(), False)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        var expected: List[Int32] = [0, 1, 2, 3]
        if sorted_counts:
            expected = [2, 1, 3, 0]
        for row in range(4):
            assert_true(
                actual.column("x").get(row).struct_field("x").int32()
                == expected[row]
            )
        assert_true(actual.column("x").get(4).struct_field("x").is_null())
        assert_true(
            actual.column("x").get(4).struct_field("count").uint32() == 1
        )


# requires: metal
def test_metal_value_counts_normalization_and_alias_names_match_cpu() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var query = (
        _value_counts_frame()
        .lazy()
        .select(
            col("x")
            .alias("label")
            .value_counts(sort=True, name="share", normalize=True)
            .alias("distribution")
        )
    )
    var plan = plan_value_counts(query)
    assert_true(Bool(plan))
    var actual = execute_value_counts(query, plan.value())[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(actual.columns() == ["distribution"])
    var first = actual.column("distribution").get(0)
    assert_true(first.struct_field("label").int32() == 2)
    assert_true(first.struct_field("share").float64() == Float64(3) / 9)
    assert_true(
        actual.column("distribution").get(4).struct_field("label").is_null()
    )


# requires: metal
def test_metal_value_counts_declines_conflicting_names_and_other_shapes() raises:
    var frame = _value_counts_frame()
    assert_false(
        Bool(
            plan_value_counts(
                frame.lazy().select(col("x").value_counts(name="x"))
            )
        )
    )
    assert_false(
        Bool(
            plan_value_counts(
                frame.lazy().select((col("x") + 1).value_counts())
            )
        )
    )
    var wide = DataFrame([Series("x", Column[Float64]([1, 2, 1]))])
    assert_false(
        Bool(plan_value_counts(wide.lazy().select(col("x").value_counts())))
    )


# requires: metal
def test_metal_value_counts_unsigned_and_empty() raises:
    var part = Series("x", Column[UInt64]([UInt64.max, 1, UInt64.max, 0]))
    var frame = DataFrame(
        [Series._from_chunks([part.slice(0, 1), part.slice(1, 3)])]
    )
    var query = frame.lazy().select(col("x").value_counts(sort=True))
    var plan = plan_value_counts(query)
    assert_true(Bool(plan))
    var result = execute_value_counts(query, plan.value())[0].copy()
    assert_true(result.item(0, "x").struct_field("x").uint64() == UInt64.max)
    assert_true(result.equals(query.collect(engine="cpu")))
    var empty = (
        frame.clear().lazy().select(col("x").value_counts(normalize=True))
    )
    var accepted = plan_value_counts(empty)
    assert_true(Bool(accepted))
    assert_true(
        execute_value_counts(empty, accepted.value())[0].equals(
            empty.collect(engine="cpu")
        )
    )
