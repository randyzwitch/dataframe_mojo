"""Admission of schema-only and materialized equijoin key storage."""
# contract-group: execution.backends

from std.testing import assert_equal, assert_false, assert_true
from dataframe import BoolColumn, Column, DataFrame, DataType, Series
from dataframe_metal.equijoin_plan import _key_supported, plan_equijoin


def _source() raises -> DataFrame:
    return DataFrame(
        [
            Series._from_chunks(
                [
                    Series("k", Column[Int32]._repeated(7, 2, False)),
                    Series("k", Column[Int32]([2, 3, 2])),
                ]
            )
        ]
    )


# requires: metal
def test_metal_equijoin_empty_key_storage() raises:
    var source = _source()
    # The metadata pass clears the scan before applying the requested slice.
    var schema = source.clear().slice(2, 3)
    var actual = source.slice(2, 3)
    assert_equal(schema.height(), 0)
    assert_equal(actual.height(), 3)
    assert_true(schema.column("k").is_constant())
    assert_false(actual.column("k").is_constant())
    assert_true(_key_supported(schema.column("k")))
    assert_true(_key_supported(actual.column("k")))
    assert_false(_key_supported(source.column("k")))

    var bits = Series("k", BoolColumn._repeated(True, 2, False))
    assert_false(_key_supported(bits))
    assert_true(_key_supported(bits.slice(0, 0)))
    assert_false(_key_supported(Series.full_null("k", DataType.DATE, 0)))


def _matches(input: DataFrame, build: DataFrame) raises -> Bool:
    var join = input.lazy().join(build.lazy(), on=["k"], how="inner")
    return Bool(plan_equijoin(join))


# requires: metal
def test_metal_equijoin_slice_schema_matches_materialized_keys() raises:
    var source = _source()
    var build = DataFrame([Series("k", Column[Int32]([2, 3]))])
    assert_true(_matches(source.clear().slice(2, 3), build.clear()))
    assert_true(_matches(source.slice(2, 3), build))
    assert_false(_matches(source, build))
