"""Binary list concat preserves parent and element validity."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    ListColumn,
    Series,
    col,
    concat_list,
    list,
)
from dataframe_metal.list_concat import execute_list_concat, plan_list_concat
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_list_concat_slices_and_nulls() raises:
    var runtime = require_metal()
    var rows = List[Series](
        [
            Series("item", Column[Int32]([99])),
            Series("item", Column[Int32]([1, 2], [True, False])),
            Series("item", Column[Int32]([])),
            Series("item", Column[Int32]([3])),
            Series("item", Column[Int32]([4])),
        ]
    )
    var lists = ListColumn.from_lists(
        rows, DataType.INT32, [True, True, True, False, True]
    )
    var frame = DataFrame(
        [
            Series("x", lists.copy()).slice(1, 3),
            Series("y", lists^).slice(2, 3),
            Series(
                "a", Column[Int32]([99, 8, 7, 6], [True, False, True, True])
            ).slice(1, 3),
            Series("b", Column[Int32]([5, 6, 7])),
        ]
    )
    # A null list is one null child. It must not null the parent or
    # splice the other operand into a flat result.
    var nested = frame.lazy().select(list("x", "y").alias("nested"))
    var packed = execute_list_concat(nested, False)[0].copy()
    assert_true(packed.equals(nested.collect(engine="cpu")))
    var outer = packed.column("nested").list_column()
    assert_true(outer.null_count() == 0)
    var inner = outer.child().list_column()
    assert_true(len(inner) == 6 and inner.null_count() == 2)
    assert_true(inner._valid(1) and inner._start(1) == inner._end(1))
    assert_false(inner._valid(3))
    assert_false(inner._valid(4))
    assert_true(inner.child().null_count() == 1)
    assert_false(plan_list_concat(frame.lazy().select(list("x", "a"))))
    assert_false(plan_list_concat(frame.lazy().select(list("a", "x"))))
    for expr in [list("x"), list("a", "b", "a")]:
        var unsupported = frame.lazy().select(expr.alias("packed"))
        assert_false(plan_list_concat(unsupported))
        var fallback, report = unsupported.profile(accelerator=runtime)
        assert_true(fallback.equals(unsupported.collect(engine="cpu")))
        assert_true(
            report.item(report.height() - 1, "gpu_completed_launches").int64()
            == 0
        )
    var pairs = frame.lazy().select(list("a", "b"))
    var result = execute_list_concat(pairs, False)[0].copy()
    assert_true(result.equals(pairs.collect(engine="cpu")))
    assert_true(result.column("a").null_count() == 0)
    assert_true(result.column("a")._data[ListColumn].child().null_count() == 1)
    for expr in [
        col("x").list().concat(col("y")),
        concat_list([col("a"), col("b")]),
        list([col("a"), col("b")]),
        list(col("a"), col("b")),
        list("b", "a"),
        list("a", "a"),
        list("x", "y"),
        list([col("y"), col("x")]),
        list(col("x"), col("x")),
        concat_list([col("x"), col("a")]),
    ]:
        var query = frame.lazy().select(expr.alias("joined"))
        var expected = query.collect(engine="cpu")
        assert_true(plan_list_concat(query))
        assert_true(execute_list_concat(query)[0].equals(expected))
        var limited = query.copy()
        limited._plan._device_memory_limit = 1
        with assert_raises(contains="budget"):
            _ = execute_list_concat(limited)
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_list_concat_empty_and_declines() raises:
    _ = require_metal()
    var frame = DataFrame(
        [
            Series("a", Column[Int32]([])),
            Series("b", Column[Int32]([])),
            Series("wide", Column[Int64]([])),
        ]
    )
    var query = frame.lazy().select(concat_list([col("a"), col("b")]))
    var packed = frame.lazy().select(list("a", "b"))
    assert_true(
        execute_list_concat(packed)[0].equals(packed.collect(engine="cpu"))
    )
    assert_false(plan_list_concat(frame.lazy().select(list("a", "wide"))))
    var blank = execute_list_concat(query)[0].copy()
    assert_true(blank.height() == 0)
    assert_true(blank.equals(query.collect(engine="cpu")))
    assert_false(
        plan_list_concat(
            frame.lazy().select(concat_list([col("a"), col("wide")]))
        )
    )
    assert_false(
        plan_list_concat(
            frame.lazy().select(concat_list([col("a"), col("b"), col("a")]))
        )
    )

    var half = DataFrame(
        [
            Series(
                "xs", ListColumn([0, 0, 0], Series("item", Column[Int32]([])))
            ),
            Series("x", Column[Int32]([1, 2])),
        ]
    )
    for empty_lists in [half.copy(), half.clear()]:
        var duplicated = empty_lists.lazy().select(list("xs", "xs"))
        assert_true(plan_list_concat(duplicated))
        assert_true(
            execute_list_concat(duplicated)[0].equals(
                duplicated.collect(engine="cpu")
            )
        )
    for expr in [
        concat_list([col("xs"), col("x")]),
        concat_list([col("x"), col("xs")]),
    ]:
        var q = half.lazy().select(expr.alias("items"))
        var actual = execute_list_concat(q)[0].copy()
        assert_true(
            actual.column("items")
            .list_column()
            .child()
            .equals(Series("item", Column[Int32]([1, 2])))
        )
        assert_true(actual.equals(q.collect(engine="cpu")))
