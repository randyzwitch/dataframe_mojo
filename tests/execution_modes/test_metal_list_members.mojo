# contract-group: execution.backends
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    ListColumn,
    Series,
    col,
    lit,
    null,
)
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)


# requires: metal
def test_metal_int32_list_contains_and_count_matches_null_semantics() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([1, 5, 5, 0], [True, True, True, False])),
        Series("item", Column[Int32]([])),
        Series("item", Column[Int32]([0, 0], [False, False])),
        Series("item", Column[Int32]([2, 3])),
        Series("item", Column[Int32]([5])),
    ]
    var source = Series(
        "x",
        ListColumn.from_lists(
            rows,
            DataType.INT32,
            [True, True, True, True, False],
        ),
    )
    var frame = DataFrame([source^])
    var contains = frame.lazy().select(
        col("x").list().contains(lit(Int32(5))).alias("contains")
    )
    var matches = frame.lazy().select(
        col("x").list().count_matches(lit(Int32(5))).alias("matches")
    )
    var contains_null = frame.lazy().select(
        col("x").list().contains(null(DataType.INT32)).alias("contains_null")
    )
    var matches_null = frame.lazy().select(
        col("x")
        .list()
        .count_matches(null(DataType.INT32))
        .alias("null_matches")
    )
    for query in [
        contains.copy(),
        matches.copy(),
        contains_null.copy(),
        matches_null.copy(),
    ]:
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
    var has = execute_list_position(contains)[0].copy()
    assert_equal(has.item(0, "contains").bool(), True)
    assert_equal(has.item(1, "contains").bool(), False)
    assert_equal(has.item(2, "contains").bool(), False)
    assert_true(has.item(4, "contains").is_null())
    var counts = execute_list_position(matches)[0].copy()
    assert_equal(counts.item(0, "matches").uint32(), UInt32(2))
    assert_equal(counts.item(1, "matches").uint32(), UInt32(0))
    assert_true(counts.item(4, "matches").is_null())
    var has_null = execute_list_position(contains_null)[0].copy()
    assert_equal(has_null.item(0, "contains_null").bool(), True)
    assert_equal(has_null.item(1, "contains_null").bool(), False)
    assert_equal(has_null.item(2, "contains_null").bool(), True)
    var null_counts = execute_list_position(matches_null)[0].copy()
    assert_equal(null_counts.item(0, "null_matches").uint32(), UInt32(1))
    assert_equal(null_counts.item(2, "null_matches").uint32(), UInt32(2))
    var empty_frame = frame.slice(0, 0)
    var empty_has = execute_list_position(
        empty_frame.lazy().select(
            col("x").list().contains(lit(Int32(5))).alias("contains")
        )
    )[0].copy()
    var empty_count = execute_list_position(
        empty_frame.lazy().select(
            col("x").list().count_matches(lit(Int32(5))).alias("matches")
        )
    )[0].copy()
    assert_equal(empty_has.height(), 0)
    assert_equal(empty_count.height(), 0)
    assert_true(empty_has.column("contains").dtype() == DataType.BOOL)
    assert_true(empty_count.column("matches").dtype() == DataType.UINT32)


# requires: metal
def test_metal_int32_array_contains_and_count_matches() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([5, 5, 1])),
        Series("item", Column[Int32]([2, 3, 4])),
        Series("item", Column[Int32]([0, 0, 0], [False, False, False])),
    ]
    var arrays = Series(
        "a",
        ListColumn.from_lists(rows, DataType.INT32, [True, True, False]),
    ).cast(DataType.array(DataType.INT32, 3))
    var frame = DataFrame([arrays^])
    var contains = frame.lazy().select(
        col("a").arr().contains(lit(Int32(5))).alias("has")
    )
    var matches = frame.lazy().select(
        col("a").arr().count_matches(lit(Int32(5))).alias("count")
    )
    assert_true(
        not plan_list_position(frame.lazy().select(col("a").arr().get(3)))
    )
    for query in [contains.copy(), matches.copy()]:
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_int32_membership_declines_nonliteral_targets() raises:
    var rows: List[Series] = [
        Series("item", Column[Int32]([1, 2])),
        Series("item", Column[Int32]([3, 4])),
    ]
    var source = Series("x", ListColumn.from_lists(rows, DataType.INT32))
    var frame = DataFrame([source^, Series("target", Column[Int32]([2, 3]))])
    var query = frame.lazy().select(col("x").list().contains(col("target")))
    assert_true(not Bool(plan_list_position(query)))
