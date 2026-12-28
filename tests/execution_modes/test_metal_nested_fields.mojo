"""List and Array struct fields gather Int32 children on Metal."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_equal, assert_raises
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.nested_fields import plan_nested_fields
from dataframe_metal.nested_fields import execute_nested_fields
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_nested_fields_preserves_slices_parent_and_child_nulls() raises:
    var device = require_metal()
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
    var query = frame.lazy().select(
        col("xs")
        .list()
        .to_struct(["first", "second", "third", "extra"])
        .alias("rev")
    )
    var actual = execute_nested_fields(query)[0].copy()
    assert_true(actual.item(actual.height() - 1, "rev").is_null())
    var expected = query.collect(engine="cpu")
    var profile = query.profile(accelerator=device)
    assert_true(profile[0].equals(expected))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(Bool(plan_nested_fields(query)))
    assert_true(
        execute_nested_fields(query)[0].equals(query.collect(engine="cpu"))
    )


# requires: metal
def test_metal_array_fields_empty_and_unsupported_fallback() raises:
    var device = require_metal()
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
    var query = frame.lazy().select(
        col("a")
        .arr()
        .to_struct(["first", "second", "third", "extra"])
        .alias("rev")
    )
    var actual = execute_nested_fields(query)[0].copy()
    assert_true(actual.item(actual.height() - 1, "rev").is_null())
    var expected = query.collect(engine="cpu")
    var profile = query.profile(accelerator=device)
    assert_true(profile[0].equals(expected))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(Bool(plan_nested_fields(query)))
    assert_true(
        execute_nested_fields(query)[0].equals(query.collect(engine="cpu"))
    )

    var empty = DataFrame(
        [Series("xs", ListColumn.from_lists(List[Series](), DataType.INT32))]
    )
    var projected = empty.lazy().select(col("xs").list().to_struct(["x"]))
    assert_true(
        execute_nested_fields(projected)[0].equals(
            projected.collect(engine="cpu")
        )
    )
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_nested_fields(query)
    var wide = frame.lazy().select(
        col("a").arr().to_struct(List[String](length=33, fill="x"))
    )
    assert_false(Bool(plan_nested_fields(wide)))
    var other = DataFrame(
        [Series("xs", ListColumn([0, 1], Series("i", Column[Int64]([1]))))]
    )
    assert_false(
        Bool(
            plan_nested_fields(
                other.lazy().select(col("xs").list().to_struct(["x"]))
            )
        )
    )
