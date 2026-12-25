"""Direct integer search_sorted uses Metal and preserves CPU semantics."""
# contract-group: execution.backends
from std.testing import assert_raises, assert_equal, assert_true, assert_false
from dataframe import (
    StringColumn,
    Column,
    DataFrame,
    DataType,
    Series,
    col,
    null,
    lit,
)
from dataframe_metal.search_sorted_plan import plan_search_sorted
from dataframe_metal.search_sorted_reduce import execute_search_sorted
from tests.support.metal_outcomes import require_metal


def _positions(series: Series) raises -> List[Int]:
    var wide = series.cast(DataType.INT64)
    var out = List[Int]()
    for row in range(len(wide)):
        out.append(Int(wide.get(row).int64()))
    return out^


# requires: metal
def test_metal_search_sorted_sides_nulls_slices_and_descending() raises:
    _ = require_metal()
    var sorted = Series(
        "s",
        Column[Int32](
            [55, 0, 1, 2, 2, 5, 77], [True, False, True, True, True, True, True]
        ),
    ).slice(1, 5)
    var targets = Series(
        "q", Column[Int32]([2, 0, 3, 9, 0], [True, True, True, True, False])
    )
    var frame = DataFrame([sorted^, targets^])
    for side in ["any", "left", "right"]:
        var query = frame.lazy().select(
            col("s").search_sorted(col("q"), side).alias("p")
        )
        assert_true(Bool(plan_search_sorted(query)))
        var expected = query.collect(engine="cpu")
        var actual = execute_search_sorted(query)
        assert_true(actual[0].equals(expected))
        var positions: List[Int] = [2, 1, 4, 5, 0]
        if side == "right":
            positions = [4, 1, 4, 5, 1]
        assert_equal(_positions(actual[0].column("p")), positions)
    var descending = DataFrame(
        [
            Series(
                "d",
                Column[Int64]([8, 5, 5, 1, 0], [True, True, True, True, False]),
            )
        ]
    )
    for side in ["left", "right"]:
        var query = descending.lazy().select(
            col("d")
            .search_sorted(lit(Int64(5)), side, descending=True)
            .alias("p")
        )
        assert_true(Bool(plan_search_sorted(query)))
        assert_true(
            execute_search_sorted(query)[0].equals(query.collect(engine="cpu"))
        )
        var wanted = UInt32(3 if side == "right" else 1)
        assert_equal(
            execute_search_sorted(query, False)[0].item(0, "p").uint32(), wanted
        )


# requires: metal
def test_metal_search_sorted_literal_null_empty_and_admission() raises:
    _ = require_metal()
    var empty = DataFrame([Series("x", Column[Int64](List[Int64]()))])
    for expr in [
        col("x").search_sorted(lit(Int64(4))),
        col("x").search_sorted(null(DataType.INT64), "right"),
    ]:
        var query = empty.lazy().select(expr.alias("p"))
        assert_true(Bool(plan_search_sorted(query)))
        assert_true(
            execute_search_sorted(query)[0].equals(query.collect(engine="cpu"))
        )
    var frame = DataFrame([Series("x", Column[Int64]([1, 2, 2, 8]))])
    for expr in [
        col("x").search_sorted(lit(Int64(2)), "left"),
        col("x").search_sorted(lit(Int64(2)), "right"),
    ]:
        var query = frame.lazy().select(expr.alias("p"))
        assert_true(
            execute_search_sorted(query)[0].equals(query.collect(engine="cpu"))
        )
    assert_false(
        Bool(
            plan_search_sorted(
                frame.lazy().select(col("x").search_sorted(lit(Float64(2.5))))
            )
        )
    )

    var no_null = frame.lazy().select(
        col("x").search_sorted(null(DataType.INT64), "right")
    )
    assert_equal(
        execute_search_sorted(no_null)[0].item(0, "x").uint32(), UInt32(0)
    )
    var window = frame.lazy().select(col("x").search_sorted(col("x"), "right"))
    window._plan._device_memory_limit = 80
    var wanted: List[Int] = [1, 3, 3, 4]
    assert_equal(
        _positions(execute_search_sorted(window)[0].column("x")), wanted
    )


# requires: metal
def test_metal_utf8_insertion() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["skip", "", "", "aa", "aa", "é"],
                    [True, False, True, True, True, True],
                ),
            ).slice(1, 5),
            Series(
                "q",
                StringColumn(
                    ["skip", "a", "aa", "β", "", ""],
                    [True, True, True, True, True, False],
                ),
            ).slice(1, 5),
        ]
    )
    for side in ["any", "left", "right"]:
        for expr in [
            col("s").search_sorted("aa", side),
            col("s").search_sorted(col("q"), side),
        ]:
            var query = frame.lazy().select(expr.alias("p"))
            var cpu = query.collect(engine="cpu")
            assert_true(execute_search_sorted(query)[0].equals(cpu))
            var routed = query.profile(accelerator=runtime)
            assert_true(routed[0].equals(cpu))
            ref report = routed[1]
            assert_equal(
                report.item(report.height() - 1, "result_device").string(),
                String("metal"),
            )
        var reverse = DataFrame(
            [
                Series(
                    "s",
                    StringColumn(
                        ["é", "a", "a", ""], [True, True, True, False]
                    ),
                )
            ]
        )
        var desc = reverse.lazy().select(
            col("s").search_sorted("a", side, descending=True)
        )
        assert_true(
            execute_search_sorted(desc)[0].equals(desc.collect(engine="cpu"))
        )
    var tiny = frame.lazy().select(col("s").search_sorted("aa"))
    tiny._plan._device_memory_limit = 8
    with assert_raises(contains="budget"):
        _ = execute_search_sorted(tiny)
    var blank = frame.slice(0, 0)
    var empty = blank.lazy().select(col("s").search_sorted(""))
    assert_true(
        execute_search_sorted(empty)[0].equals(empty.collect(engine="cpu"))
    )
    assert_false(
        Bool(
            plan_search_sorted(
                frame.lazy().select(col("s").search_sorted(lit(Int64(1))))
            )
        )
    )
