"""Stable row tickets and exact value sets across local string dictionaries."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, Expr, LazyFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from dataframe_metal.dictionary_selection import (
    execute_dictionary_selection,
    plan_dictionary_selection,
)
from .test_metal_dictionary_group import _coded_key


def _frame() raises -> DataFrame:
    # Nonzero bitmap offsets, different owner boundaries for each key, and
    # two local codes for β in the first owner. The second owner reverses the
    # codes for γ and β. Empty strings and nulls are separate groups.
    var a = _coded_key(
        "k",
        ["γ", "β", "β"],
        [0, 1, 0, 2, 1, 0],
        [True, True, True, True, False, True],
    )
    var b = _coded_key(
        "k",
        ["β", "γ", ""],
        [1, 0, 2, 1, 0, 0],
        [True, True, True, True, False, True],
    )
    var c = _coded_key(
        "j",
        ["x", "y"],
        [0, 0, 1, 0, 0],
        [True, True, True, True, True],
    )
    var d = _coded_key(
        "j",
        ["y", "x"],
        [0, 0, 1, 1, 0, 1, 0],
        [True, True, True, False, True, True, True],
    )
    return DataFrame(
        [
            Series._from_chunks([a.slice(1, 5), b.slice(1, 5)]),
            Series._from_chunks([c.slice(1, 4), d.slice(1, 6)]),
            Series(
                "v",
                Column[Int32](
                    [99, 4, 0, 7, 4, 3, 0, -5, 0, 3],
                    [
                        True,
                        True,
                        False,
                        True,
                        True,
                        True,
                        False,
                        True,
                        False,
                        True,
                    ],
                ),
            ),
            Series("p", Column[Int32]([0, 1, 1, 1, 1, 1, 1, 1, 1, 1])),
        ]
    )


def _verify(query: LazyFrame, expected: DataFrame) raises:
    var matched = plan_dictionary_selection(query)
    assert_true(Bool(matched))
    for mapping in matched.value().input.mappings:
        assert_true(Bool(mapping[].values))
    assert_true(query.collect(engine="cpu").equals(expected))
    comptime if METAL_TARGET:
        for wrapped in [False, True]:
            var observed = query.copy()
            var stats = ArcPointer(DeviceObservation())
            observed._plan._device_observation = stats
            var result = execute_dictionary_selection(
                observed, matched.value(), wrapped
            )
            assert_true(result[0].equals(expected))
            assert_true(stats[].completed_launches.load() > 0)
            assert_equal(
                stats[].completed_launches.load(), stats[].launches.load()
            )


def test_metal_dictionary_winner_tickets_and_distinct_in_local_domains() raises:
    var frame = _frame()
    var v = col("v")
    var ordered: List[Expr] = [
        v.first().alias("first"),
        v.last().alias("last"),
        v.arg_min().alias("min"),
        v.arg_max().alias("max"),
        v.drop_nulls().arg_min().alias("valid_min"),
    ]
    var distinct: List[Expr] = [
        v.n_unique().alias("all"),
        v.drop_nulls().n_unique().alias("valid"),
    ]
    for pair in [False, True]:
        var keys: List[String] = ["k"]
        var k: List[String] = ["γ", "β", "", ""]
        var key_valid: List[Bool] = [True, True, False, True]
        var first: List[Int32] = [4, 0, 7, 0]
        var first_valid: List[Bool] = [True, False, True, False]
        var last: List[Int32] = [-5, 3, 0, 0]
        var last_valid: List[Bool] = [True, True, False, False]
        var lo: List[UInt32] = [2, 1, 0, 0]
        var hi: List[UInt32] = [0, 1, 0, 0]
        var filtered_lo: List[UInt32] = [2, 0, 0, 0]
        var index_valid: List[Bool] = [True, True, True, False]
        var counts: List[Int64] = [2, 2, 2, 1]
        var valid_counts: List[Int64] = [2, 1, 1, 0]
        if pair:
            keys.append("j")
            k.append("β")
            key_valid.append(True)
            first.append(3)
            first_valid.append(True)
            last.append(3)
            last_valid.append(True)
            lo.append(0)
            hi.append(0)
            filtered_lo.append(0)
            index_valid.append(True)
            counts.append(1)
            valid_counts.append(1)
        var columns: List[Series] = [Series("k", Column[String](k^, key_valid))]
        if pair:
            columns.append(
                Series(
                    "j",
                    Column[String](
                        ["y", "x", "x", "", "y"],
                        [True, True, True, False, True],
                    ),
                )
            )
        var result = columns.copy()
        result.append(Series("first", Column[Int32](first^, first_valid)))
        result.append(Series("last", Column[Int32](last^, last_valid)))
        result.append(Series("min", Column[UInt32](lo^, index_valid)))
        result.append(Series("max", Column[UInt32](hi^, index_valid)))
        result.append(
            Series("valid_min", Column[UInt32](filtered_lo^, index_valid))
        )
        var grouped = (
            frame.lazy()
            .filter(col("p") > 0)
            .group_by(keys, maintain_order=True)
        )
        _verify(grouped.agg(ordered), DataFrame(result^))
        columns.append(Series("all", Column[Int64](counts^)))
        columns.append(Series("valid", Column[Int64](valid_counts^)))
        _verify(grouped.agg(distinct), DataFrame(columns^))


def test_metal_dictionary_ordered_distinct_native_values_and_string_rejections() raises:
    var frame = (
        _frame()
        .with_column(Series("i", Column[Int64]([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])))
        .with_column(
            Series("f", Column[Float32]([1, -0.0, 3, 4, 0, 1, 2, 3, 4, 1]))
        )
        .with_column(
            Series(
                "b",
                Column[Bool](
                    [
                        True,
                        True,
                        False,
                        True,
                        False,
                        True,
                        False,
                        True,
                        False,
                        True,
                    ]
                ),
            )
        )
    )
    var grouped = frame.lazy().group_by("k", maintain_order=True)
    for name in ["i", "f", "b"]:
        var v = col(name)
        var ordered = grouped.agg(
            [v.first().alias("a"), v.arg_max().alias("b")]
        )
        var distinct = grouped.agg([v.n_unique().alias("d")])
        for query in [ordered, distinct]:
            _verify(query, query.collect(engine="cpu"))
    for value in [col("k").first(), col("k").arg_min(), col("k").n_unique()]:
        assert_false(
            Bool(plan_dictionary_selection(grouped.agg(value.alias("v"))))
        )
    assert_false(
        Bool(
            plan_dictionary_selection(
                frame.lazy()
                .filter(col("k") > 1)
                .group_by("k")
                .agg(col("v").first())
            )
        )
    )
    var plain = DataFrame(
        [
            Series("key", Column[String](["a", "a"])),
            Series("v", Column[Int32]([1, 2])),
        ]
    )
    assert_false(
        Bool(
            plan_dictionary_selection(
                plain.lazy().group_by("key").agg(col("v").n_unique())
            )
        )
    )


def test_metal_dictionary_aliases_can_share_one_code_owner() raises:
    var frame = DataFrame(
        [
            _coded_key(
                "k",
                ["same", "other", "same"],
                [2, 1, 0, 2],
                [True, True, True, True],
            ),
            Series("v", Column[Int32]([1, 9, 1, 2])),
        ]
    )
    var key = Series("k", Column[String](["same", "other"]))
    var grouped = frame.lazy().group_by("k", maintain_order=True)
    _verify(
        grouped.agg(col("v").n_unique().alias("d")),
        DataFrame([key.copy(), Series("d", Column[Int64]([2, 1]))]),
    )
    _verify(
        grouped.agg(col("v").arg_max().alias("hi")),
        DataFrame([key.copy(), Series("hi", Column[UInt32]([2, 0]))]),
    )
