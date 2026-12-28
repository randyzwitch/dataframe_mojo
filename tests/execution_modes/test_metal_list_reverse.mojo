"""List and Array reverse gather Int32 children on Metal."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_equal, assert_raises
from std.memory import ArcPointer
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.list_reverse_plan import plan_list_reverse
from dataframe_metal.list_reverse_reduce import execute_list_reverse
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_reverse_preserves_slices_parent_and_child_nulls() raises:
    _ = require_metal()
    var rows = List[Series](
        [
            Series("item", Column[Int32]([99])),
            Series("item", Column[Int32]([1, 2, 3], [True, False, True])),
            Series("item", Column[Int32]([4, 5])),
            Series("item", Column[Int32]([6, 7, 8])),
            Series("item", Column[Int32]([100])),
        ]
    )
    var source = Series(
        "xs",
        ListColumn.from_lists(
            rows, DataType.INT32, [True, True, True, False, True]
        ),
    ).slice(1, 3)
    var frame = DataFrame([source^])
    var query = frame.lazy().select(col("xs").list().reverse().alias("rev"))
    assert_true(Bool(plan_list_reverse(query)))
    assert_true(
        execute_list_reverse(query)[0].equals(query.collect(engine="cpu"))
    )


# requires: metal
def test_metal_array_reverse_empty_and_unsupported_fallback() raises:
    _ = require_metal()
    var rows = List[Series](
        [
            Series("item", Column[Int32]([1, 2, 3], [True, False, True])),
            Series("item", Column[Int32]([4, 5, 6])),
            Series("item", Column[Int32]([7, 8, 9])),
        ]
    )
    var array = Series(
        "a", ListColumn.from_lists(rows, DataType.INT32, [True, True, False])
    ).cast(DataType.array(DataType.INT32, 3))
    var frame = DataFrame([array.slice(1, 2)])
    var query = frame.lazy().select(col("a").arr().reverse().alias("rev"))
    assert_true(Bool(plan_list_reverse(query)))
    assert_true(
        execute_list_reverse(query)[0].equals(query.collect(engine="cpu"))
    )

    var empty = DataFrame(
        [Series("xs", ListColumn.from_lists(List[Series](), DataType.INT32))]
    )
    var empty_query = empty.lazy().select(
        col("xs").list().reverse().alias("rev")
    )
    assert_true(Bool(plan_list_reverse(empty_query)))
    assert_true(
        execute_list_reverse(empty_query)[0].equals(
            empty_query.collect(engine="cpu")
        )
    )

    var wide = DataFrame(
        [
            Series(
                "xs",
                ListColumn.from_lists(
                    [Series("item", Column[Int64]([1, 2]))], DataType.INT64
                ),
            )
        ]
    )
    assert_false(
        Bool(plan_list_reverse(wide.lazy().select(col("xs").list().reverse())))
    )


# requires: metal
def test_metal_list_reverse_reservation_rejects_before_launch() raises:
    _ = require_metal()
    var rows = List[Series]([Series("item", Column[Int32]([1, 2, 3]))])
    var frame = DataFrame(
        [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
    )
    var query = frame.lazy().select(col("xs").list().reverse())
    var observation = ArcPointer(DeviceObservation())
    query._plan._device_observation = observation
    query._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_list_reverse(query)
    assert_equal(observation[].launches.load(), Int64(0))
