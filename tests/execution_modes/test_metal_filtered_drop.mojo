"""Only gather retained payload columns when dropping after a filter."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false
from dataframe import (
    Column,
    DataFrame,
    Series,
    StringColumn,
    ListColumn,
    DataType,
    col,
)
from dataframe_metal.row_filter_plan import plan_row_filter
from dataframe_metal.row_filter_reduce import execute_row_filter
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_filtered_drop_omits_nested_payload_and_predicate() raises:
    var items = List[Series]()
    for i in range(4):
        items.append(Series("item", Column[Int32]([Int32(i), 0])))
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([0, 1, 9, 3], [True, True, False, True])),
            Series("nested", ListColumn.from_lists(items, DataType.INT32)),
            Series("label", StringColumn(["zero", "one", "two", "three"])),
            Series("key", Column[Int64]([12, 13, 14, 15])),
        ]
    )
    var filtered = frame.lazy().filter(col("x") > 0)
    var query = filtered.drop(["x", "nested"])
    var offered = plan_row_filter(query, allow_page=True)
    assert_true(Bool(offered))
    var kept: List[String] = ["label", "key"]
    assert_true(offered.value().sources == kept)
    var expected = DataFrame(
        [
            Series("label", StringColumn(["one", "three"])),
            Series("key", Column[Int64]([13, 15])),
        ]
    )
    var actual = execute_row_filter(query)[0].copy()
    assert_true(actual.equals(expected))
    assert_false(Bool(plan_row_filter(filtered.drop(["x"]), allow_page=True)))
    assert_false(
        Bool(plan_row_filter(frame.lazy().drop(["nested"]), allow_page=True))
    )
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    assert_true(
        routed[1].item(routed[1].height() - 1, "result_device").string()
        == "metal"
    )


# requires: metal
def test_metal_filtered_drop_preserves_empty_result_schema() raises:
    var frame = DataFrame(
        [Series("x", Column[Int32]([0, 1])), Series("y", Column[Int32]([7, 8]))]
    )
    var filtered = frame.lazy().filter(col("x") > 8)
    var query = filtered.drop(["x"])
    var actual = execute_row_filter(query)[0].copy()
    assert_true(actual.height() == 0 and actual.width() == 1)
    assert_true(actual.column("y").dtype() == DataType.INT32)
    assert_false(
        Bool(plan_row_filter(filtered.drop(["x", "y"]), allow_page=True))
    )
    assert_true(
        query.collect(accelerator=require_metal()).equals(
            query.collect(engine="cpu")
        )
    )
