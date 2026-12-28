"""Observed categorical labels follow input order across slices and chunks."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, StringColumn, col
from dataframe.dtype import CategoricalDictionary
from dataframe_metal.seen_categories import (
    plan_seen_categories,
    execute_seen_categories,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_seen_categories_slices_chunks_and_dictionary_order() raises:
    var runtime = require_metal()
    var names = CategoricalDictionary()
    names.append("west")
    names.append("east")
    names.append("unused")
    names.append("north")
    var raw = Series(
        "k",
        Column[UInt32](
            [2, 1, 3, 1, 3, 0, 3, 2],
            [True, False, True, True, True, True, True, False],
        ),
    ).with_dtype(DataType.categorical(names^))
    var frame = DataFrame(
        [Series._from_chunks([raw.slice(1, 3), raw.slice(4, 4)])]
    )
    var query = frame.lazy().select(
        col("k").cat().get_categories().alias("observed")
    )
    var plan = plan_seen_categories(query)
    assert_true(Bool(plan))
    var expected = DataFrame(
        [Series("observed", StringColumn(["north", "east", "west"]))]
    )
    for mapped in [True, False]:
        assert_true(
            execute_seen_categories(query, plan.value(), mapped)[0].equals(
                expected
            )
        )
    assert_true(query.collect(engine="cpu").equals(expected))
    assert_true(query.collect(accelerator=runtime).equals(expected))
    query._plan._device_memory_limit = 56
    assert_true(
        execute_seen_categories(query, plan.value())[0].equals(expected)
    )
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_seen_categories(query, plan.value())


# requires: metal
def test_metal_seen_enum_ignores_unused_and_null_only_codes() raises:
    _ = require_metal()
    var dtype = DataType.enum(["red", "blue", "green"])
    var raw = Series(
        "k", Column[UInt8]([1, 2, 1, 0], [True, False, True, False])
    ).with_dtype(dtype)
    var frame = DataFrame([raw.copy()])
    var query = frame.lazy().select(col("k").cat().get_categories())
    var plan = plan_seen_categories(query)
    assert_true(Bool(plan))
    var expected = DataFrame([Series("k", StringColumn(["blue"]))])
    assert_true(
        execute_seen_categories(query, plan.value())[0].equals(expected)
    )
    assert_true(query.collect(engine="cpu").equals(expected))
    for length in [0, 1]:
        var none = DataFrame([raw.slice(1, length)])
        var empty = none.lazy().select(col("k").cat().get_categories())
        var offered = plan_seen_categories(empty)
        assert_true(Bool(offered))
        var result = execute_seen_categories(empty, offered.value())[0].copy()
        assert_true(
            result.height() == 0
            and result.column("k").dtype() == DataType.STRING
        )
        assert_true(result.equals(empty.collect(engine="cpu")))
