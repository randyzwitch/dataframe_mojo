"""Fixed-width Int32 list conversion on Metal."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_raises
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.list_reverse_plan import plan_list_reverse
from dataframe_metal.list_reverse_reduce import execute_list_reverse
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_width_slots() raises:
    var runtime = require_metal()
    var rows = List[Series]([Series("item", Column[Int32]([11]))])
    for i in range(300):
        rows.append(Series("item", Column[Int32]([Int32(i), 7], [True, False])))
    rows.append(Series("item", Column[Int32]([9])))
    rows.append(Series("item", Column[Int32]([3, 4])))
    var valid = List[Bool](length=303, fill=True)
    valid[301] = False
    var source = Series(
        "xs", ListColumn.from_lists(rows, DataType.INT32, valid)
    )
    var frame = DataFrame([source.slice(1, 302)])
    var query = frame.lazy().select(col("xs").list().to_array(2).alias("a"))
    var expected = query.collect(engine="cpu")
    assert_true(Bool(plan_list_reverse(query)))
    assert_true(execute_list_reverse(query)[0].equals(expected))
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    assert_true(
        routed[0].column("a").dtype() == DataType.array(DataType.INT32, 2)
    )
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_list_width_declines() raises:
    _ = require_metal()
    var rows = List[Series]([Series("item", Column[Int32]([1, 2]))])
    var frame = DataFrame(
        [Series("xs", ListColumn.from_lists(rows, DataType.INT32))]
    )
    assert_false(
        Bool(
            plan_list_reverse(
                frame.lazy().select(col("xs").list().to_array(1048577))
            )
        )
    )
    var mismatch = frame.lazy().select(col("xs").list().to_array(3))
    assert_false(Bool(plan_list_reverse(mismatch)))
    with assert_raises(contains="specified width"):
        _ = mismatch.collect(engine="cpu")
    assert_false(
        Bool(
            plan_list_reverse(frame.lazy().select(col("xs").list().to_array(0)))
        )
    )
    var wide = List[Series]([Series("item", Column[Int64]([1, 2]))])
    var other = DataFrame(
        [Series("xs", ListColumn.from_lists(wide, DataType.INT64))]
    )
    assert_false(
        Bool(
            plan_list_reverse(other.lazy().select(col("xs").list().to_array(2)))
        )
    )
