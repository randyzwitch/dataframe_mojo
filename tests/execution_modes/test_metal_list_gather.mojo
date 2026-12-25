"""Gather Int32 children on Metal."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_equal, assert_raises
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.list_gather_plan import plan_list_gather
from dataframe_metal.list_gather_reduce import execute_list_gather
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_gather_preserves_slices_parent_and_child_nulls() raises:
    var runtime = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([99])),
        Series("item", Column[Int32]([1, 2, 3], [True, False, True])),
        Series("item", Column[Int32]([4, 5])),
        Series("item", Column[Int32]([6, 7, 8])),
        Series("item", Column[Int32]([100])),
    ]
    var source = Series(
        "xs",
        ListColumn.from_lists(
            rows, DataType.INT32, [True, True, True, False, True]
        ),
    ).slice(1, 3)
    var frame = DataFrame([source^])
    var query = frame.lazy().select(
        col("xs").list().gather([-1, 1, 1, -9], null_on_oob=True).alias("rev")
    )
    assert_true(Bool(plan_list_gather(query)))
    var direct = execute_list_gather(query)[0].copy()
    var output = direct.column("rev")
    ref lists = output._data[ListColumn]
    var child = lists.child().int32()
    assert_equal(child._get(0), Int32(3))
    assert_true(not child._valid(1))
    assert_true(not child._valid(3))
    assert_equal(child._get(4), Int32(5))
    assert_true(not lists._valid(2))
    var expected = query.collect(engine="cpu")
    assert_true(direct.equals(expected))
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var strict = frame.lazy().select(col("xs").list().gather([3]))
    with assert_raises(contains="out of bounds"):
        _ = execute_list_gather(strict)
    assert_false(
        Bool(
            plan_list_gather(
                frame.lazy().select(
                    col("xs").list().gather(List[Int](length=1025, fill=0))
                )
            )
        )
    )
    var empty = DataFrame(
        [Series("xs", ListColumn.from_lists(List[Series](), DataType.INT32))]
    )
    var empty_query = empty.lazy().select(
        col("xs").list().gather([-1, 1, 1, -9], null_on_oob=True).alias("rev")
    )
    assert_true(Bool(plan_list_gather(empty_query)))
    assert_true(
        execute_list_gather(empty_query)[0].equals(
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
        Bool(
            plan_list_gather(
                wide.lazy().select(
                    col("xs").list().gather([-1, 1, 1, -9], null_on_oob=True)
                )
            )
        )
    )
