"""DataFrame.extend, merge_sorted and update (#1686), eager and lazy, with
Polars' answers: empty frames, nulls, chunked inputs and schema mismatches."""
# contract-group: table.frame_ops
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    col,
    concat,
)
from tests.support.coverage_compare import assert_frame


def _ints(name: String, values: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](values.copy()))


def _nullable_ints(
    name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](values.copy(), valid.copy()))


def _floats(name: String, values: List[Float64]) raises -> Series:
    return Series(name, Column[Float64](values.copy()))


def _strings(name: String, values: List[String]) raises -> Series:
    return Series(name, Column[String](values.copy()))


def _nullable_strings(
    name: String, values: List[String], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[String](values.copy(), valid.copy()))


# extend
# ===----------------------------------------------------------------------=== #


def test_extend_appends_in_place() raises:
    var frame = DataFrame([_ints("a", [1, 2]), _strings("s", ["x", "y"])])
    var kept = frame.copy()
    frame.extend(
        DataFrame(
            [
                _nullable_ints("a", [3, 0], [True, False]),
                _nullable_strings("s", ["z", ""], [True, False]),
            ]
        )
    )
    var expected = DataFrame(
        [
            _nullable_ints("a", [1, 2, 3, 0], [True, True, True, False]),
            _nullable_strings(
                "s", ["x", "y", "z", ""], [True, True, True, False]
            ),
        ]
    )
    assert_frame(frame, expected)
    assert_equal(frame.height(), 4)
    # A copy taken before is not changed.
    assert_frame(
        kept, DataFrame([_ints("a", [1, 2]), _strings("s", ["x", "y"])])
    )


def test_extend_in_a_loop_and_with_chunked_input() raises:
    var frame = DataFrame([_ints("a", List[Int64]())])
    for i in range(50):
        frame.extend(DataFrame([_ints("a", [Int64(i)])]))
    assert_equal(frame.height(), 50)
    assert_true(not frame.column("a").is_chunked())
    var chunked = concat(
        [DataFrame([_ints("a", [100])]), DataFrame([_ints("a", [101])])]
    )
    frame.extend(chunked)
    assert_equal(frame.height(), 52)
    assert_equal(frame.item(49, "a").int64(), 49)
    assert_equal(frame.item(51, "a").int64(), 101)


def test_extend_empty_frames() raises:
    var frame = DataFrame([_ints("a", [1])])
    frame.extend(DataFrame([_ints("a", List[Int64]())]))
    assert_equal(frame.height(), 1)
    var empty = DataFrame([_ints("a", List[Int64]())])
    empty.extend(DataFrame([_ints("a", [7, 8])]))
    assert_frame(empty, DataFrame([_ints("a", [7, 8])]))


def test_extend_schema_must_match() raises:
    var frame = DataFrame([_ints("a", [1]), _strings("s", ["x"])])
    with assert_raises(contains="extend: column a is"):
        frame.extend(DataFrame([_floats("a", [1.0]), _strings("s", ["x"])]))
    with assert_raises(contains="extend: schemas differ"):
        frame.extend(DataFrame([_strings("s", ["x"]), _ints("a", [1])]))
    with assert_raises(contains="extend: schemas differ"):
        frame.extend(DataFrame([_ints("a", [1])]))
    assert_equal(frame.height(), 1)


# merge_sorted
# ===----------------------------------------------------------------------=== #


def test_merge_sorted_interleaves_with_left_first_on_ties() raises:
    var left = DataFrame(
        [
            _ints("k", [1, 3, 5]),
            _nullable_strings("v", ["a", "b", ""], [True, True, False]),
        ]
    )
    var right = DataFrame(
        [
            _ints("k", [2, 3, 4]),
            _nullable_strings("v", ["x", "", "z"], [True, False, True]),
        ]
    )
    # Polars: left.merge_sorted(right, "k", maintain_order=True)
    var expected = DataFrame(
        [
            _ints("k", [1, 2, 3, 3, 4, 5]),
            _nullable_strings(
                "v",
                ["a", "x", "b", "", "z", ""],
                [True, True, True, False, True, False],
            ),
        ]
    )
    assert_frame(left.merge_sorted(right, "k"), expected)
    assert_frame(
        left.lazy().merge_sorted(right.lazy(), "k").collect(), expected
    )


def test_merge_sorted_nulls_first_and_several_keys() raises:
    var left = DataFrame([_nullable_ints("k", [0, 1, 2], [False, True, True])])
    var right = DataFrame([_nullable_ints("k", [0, 0, 3], [False, True, True])])
    # Polars: [null, null, 0, 1, 2, 3]
    var merged = left.merge_sorted(right, "k")
    assert_equal(merged.height(), 6)
    assert_true(merged.item(0, "k").is_null())
    assert_true(merged.item(1, "k").is_null())
    assert_equal(merged.item(2, "k").int64(), 0)
    assert_equal(merged.item(5, "k").int64(), 3)
    var a = DataFrame([_ints("k1", [1, 1, 3]), _ints("k2", [1, 4, 2])])
    var b = DataFrame([_ints("k1", [1, 2, 3]), _ints("k2", [2, 1, 1])])
    # Polars: merge_sorted(key=["k1", "k2"])
    var expected = DataFrame(
        [_ints("k1", [1, 1, 1, 2, 3, 3]), _ints("k2", [1, 2, 4, 1, 1, 2])]
    )
    assert_frame(a.merge_sorted(b, ["k1", "k2"]), expected)
    assert_frame(
        a.lazy().merge_sorted(b.lazy(), ["k1", "k2"]).collect(), expected
    )


def test_merge_sorted_strings_empty_and_chunked() raises:
    var left = DataFrame([_strings("s", ["b", "d"])])
    var right = concat(
        [
            DataFrame([_strings("s", ["a", "c"])]),
            DataFrame([_strings("s", ["e"])]),
        ]
    )
    assert_frame(
        left.merge_sorted(right, "s"),
        DataFrame([_strings("s", ["a", "b", "c", "d", "e"])]),
    )
    var empty = DataFrame([_strings("s", List[String]())])
    assert_frame(empty.merge_sorted(left, "s"), left)
    assert_frame(left.merge_sorted(empty, "s"), left)
    assert_equal(empty.merge_sorted(empty, "s").height(), 0)


def test_merge_sorted_unsorted_input_comes_out_sorted() raises:
    var left = DataFrame([_ints("k", [3, 1])])
    var right = DataFrame([_ints("k", [2, 0])])
    assert_frame(
        left.merge_sorted(right, "k"), DataFrame([_ints("k", [0, 1, 2, 3])])
    )


def _keyed(first: Int, rows: Int, kind: Int) raises -> DataFrame:
    """`rows` rows of a key `k` with many ties and a payload `v` that is
    unique across frames (it starts at `first`). kind 0: Int64; 1: Int64
    with nulls; 2: Float64 with nulls, NaN and both zeros."""
    var ints = List[Int64](capacity=rows)
    var floats = List[Float64](capacity=rows)
    var valid = List[Bool](capacity=rows)
    var payload = List[Int64](capacity=rows)
    var nan = Float64(0) / Float64(0)
    for i in range(rows):
        var step = (first + i) * 7919 + 13
        var value = step % 41 - 20
        ints.append(Int64(value))
        valid.append(kind == 0 or step % 11 != 0)
        if step % 13 == 0:
            floats.append(nan)
        elif value == 0:
            floats.append(-0.0 if step % 2 == 0 else 0.0)
        else:
            floats.append(Float64(value) * 0.5)
        payload.append(Int64(first + i))
    var key = Series(
        "k", Column[Float64](floats^, valid.copy())
    ) if kind == 2 else Series("k", Column[Int64](ints^, valid.copy()))
    return DataFrame([key^, _ints("v", payload)])


def _by_key_then_position(
    frame: DataFrame, descending: Bool, nulls_last: Bool
) raises -> DataFrame:
    """The stable order by `k`, by a route that reads no runs: a sort on
    the key and each row's position."""
    return (
        frame.with_row_index("position")
        .sort(
            ["k", "position"],
            descending=[descending, False],
            nulls_last=[nulls_last, False],
        )
        .drop("position")
    )


def test_merge_sorted_number_keys_match_a_sort_on_key_and_position() raises:
    """Ties keep the left rows first and each side's order, at sizes that
    one thread merges and that several do, with one side much shorter."""
    var sizes: List[Tuple[Int, Int]] = [
        (3, 4),
        (0, 5),
        (1, 30000),
        (30000, 2),
        (20000, 25000),
    ]
    for kind in range(3):
        for size in sizes:
            var left = _by_key_then_position(
                _keyed(0, size[0], kind), False, False
            )
            var right = _by_key_then_position(
                _keyed(size[0], size[1], kind), False, False
            )
            var expected = _by_key_then_position(
                concat([left.copy(), right.copy()]), False, False
            )
            assert_frame(left.merge_sorted(right, "k"), expected)
            assert_frame(
                left.lazy().merge_sorted(right.lazy(), "k").collect(), expected
            )
            assert_frame(
                left.lazy()
                .merge_sorted(right.lazy(), "k")
                .collect(optimize=False, batch_size=1000),
                expected,
            )
    # Narrow, unsigned, single-precision and wide keys.
    for dtype in [
        DataType.INT8,
        DataType.UINT64,
        DataType.FLOAT32,
        DataType.INT128,
    ]:
        var left = _by_key_then_position(_keyed(0, 9000, 0), False, False)
        var right = _by_key_then_position(_keyed(9000, 7000, 0), False, False)
        left = left.with_columns((col("k") + 20).cast(dtype))
        right = right.with_columns((col("k") + 20).cast(dtype))
        assert_frame(
            left.merge_sorted(right, "k"),
            _by_key_then_position(
                concat([left.copy(), right.copy()]), False, False
            ),
        )


def test_sort_of_two_sorted_runs_matches_a_sort_on_key_and_position() raises:
    """Any direction and null placement: a stable sort of one sorted run
    after another is their merge."""
    for kind in range(3):
        for descending in [False, True]:
            for nulls_last in [False, True]:
                for size in [(5, 6), (21000, 17000)]:
                    var first = _by_key_then_position(
                        _keyed(0, size[0], kind), descending, nulls_last
                    )
                    var second = _by_key_then_position(
                        _keyed(size[0], size[1], kind), descending, nulls_last
                    )
                    var both = concat([first.copy(), second.copy()])
                    var expected = _by_key_then_position(
                        both, descending, nulls_last
                    )
                    assert_frame(
                        both.sort(
                            "k", descending, nulls_last, maintain_order=True
                        ),
                        expected,
                    )
                    assert_frame(
                        both.lazy()
                        .sort("k", descending, nulls_last, maintain_order=True)
                        .collect(),
                        expected,
                    )


def test_sort_of_one_run_and_of_three_runs() raises:
    """Rows already in order stay as they are, and a third run takes the
    ordinary sort."""
    for kind in range(3):
        var one = _by_key_then_position(_keyed(0, 26000, kind), False, False)
        assert_frame(one.sort("k", maintain_order=True), one)
        assert_frame(one.lazy().sort("k", maintain_order=True).collect(), one)
        var three = concat(
            [
                one.copy(),
                _by_key_then_position(_keyed(26000, 9000, kind), False, False),
                _by_key_then_position(_keyed(35000, 9000, kind), False, False),
            ]
        )
        var expected = _by_key_then_position(three, False, False)
        assert_frame(three.sort("k", maintain_order=True), expected)
        assert_frame(
            three.lazy().sort("k", maintain_order=True).collect(), expected
        )
        # Rows in no order from the first row on, and frames too short to
        # hold two runs.
        var mixed = _keyed(0, 5000, kind)
        assert_frame(
            mixed.sort("k", maintain_order=True),
            _by_key_then_position(mixed, False, False),
        )
        for rows in range(3):
            var short = mixed.head(rows)
            assert_frame(
                short.sort("k", descending=True, maintain_order=True),
                _by_key_then_position(short, True, False),
            )
            assert_frame(
                short.merge_sorted(short.head(0), "k"),
                _by_key_then_position(short, False, False),
            )
        # All rows equal, and every row of the second run before the first.
        var flat = one.with_columns((col("v") * 0).alias("k"))
        assert_frame(
            flat.merge_sorted(flat, "k"), concat([flat.copy(), flat.copy()])
        )
        var raw = _keyed(0, 26000, kind)
        var later = raw.with_columns((col("v") + 100000).alias("k"))
        var earlier = raw.with_columns(col("v").alias("k"))
        assert_frame(
            later.merge_sorted(earlier, "k"),
            concat([earlier.copy(), later.copy()]),
        )


def test_merge_sorted_schema_must_match() raises:
    var left = DataFrame([_ints("k", [1]), _strings("v", ["a"])])
    with assert_raises(contains="merge_sorted: schemas differ"):
        _ = left.merge_sorted(
            DataFrame([_strings("v", ["b"]), _ints("k", [2])]), "k"
        )
    with assert_raises(contains="merge_sorted: column k is"):
        _ = left.merge_sorted(
            DataFrame([_floats("k", [1.0]), _strings("v", ["b"])]), "k"
        )
    with assert_raises(contains="key column not found"):
        _ = left.lazy().merge_sorted(left.lazy(), "missing")


def test_merge_sorted_then_sort_on_the_key_sorts_once() raises:
    var left = DataFrame([_ints("k", [1, 3])])
    var right = DataFrame([_ints("k", [2])])
    var plan = left.lazy().merge_sorted(right.lazy(), "k").sort("k")
    var text = plan.explain()
    var sorts = text.count("SORT")
    assert_equal(sorts, 1, text)
    assert_frame(plan.collect(), DataFrame([_ints("k", [1, 2, 3])]))
    # A different direction still sorts.
    var desc = (
        left.lazy().merge_sorted(right.lazy(), "k").sort("k", descending=True)
    )
    assert_equal(desc.explain().count("SORT"), 2)
    assert_frame(desc.collect(), DataFrame([_ints("k", [3, 2, 1])]))


# update
# ===----------------------------------------------------------------------=== #


def _target() raises -> DataFrame:
    return DataFrame(
        [
            _nullable_ints(
                "k", [1, 2, 3, 3, 0], [True, True, True, True, False]
            ),
            _ints("x", [10, 20, 30, 31, 50]),
            _nullable_strings(
                "y", ["a", "b", "", "d", "e"], [True, True, False, True, True]
            ),
        ]
    )


def _source() raises -> DataFrame:
    return DataFrame(
        [
            _nullable_ints(
                "k", [3, 1, 4, 0, 1], [True, True, True, False, True]
            ),
            _nullable_ints(
                "x", [0, 100, 400, 500, 101], [False, True, True, True, True]
            ),
            _nullable_strings(
                "y", ["C", "", "D", "N", "dup"], [True, False, True, True, True]
            ),
        ]
    )


def test_update_left_on_key() raises:
    # Polars: a.update(b, on="k")
    var expected = DataFrame(
        [
            _nullable_ints(
                "k", [1, 1, 2, 3, 3, 0], [True, True, True, True, True, False]
            ),
            _ints("x", [100, 101, 20, 30, 31, 50]),
            _strings("y", ["a", "dup", "b", "C", "C", "e"]),
        ]
    )
    assert_frame(_target().update(_source(), "k"), expected)
    assert_frame(
        _target().lazy().update(_source().lazy(), "k").collect(), expected
    )


def test_update_include_nulls() raises:
    # Polars: a.update(b, on="k", include_nulls=True)
    var expected = DataFrame(
        [
            _nullable_ints(
                "k", [1, 1, 2, 3, 3, 0], [True, True, True, True, True, False]
            ),
            _nullable_ints(
                "x",
                [100, 101, 20, 0, 0, 50],
                [True, True, True, False, False, True],
            ),
            _nullable_strings(
                "y",
                ["", "dup", "b", "C", "C", "e"],
                [False, True, True, True, True, True],
            ),
        ]
    )
    assert_frame(_target().update(_source(), "k", include_nulls=True), expected)


def test_update_inner_and_full() raises:
    # Polars: a.update(b, on="k", how="inner")
    var inner = DataFrame(
        [
            _ints("k", [1, 1, 3, 3]),
            _ints("x", [100, 101, 30, 31]),
            _strings("y", ["a", "dup", "C", "C"]),
        ]
    )
    assert_frame(_target().update(_source(), "k", "inner"), inner)
    # Polars: a.update(b, on="k", how="full", include_nulls=True)
    var full = DataFrame(
        [
            _nullable_ints(
                "k",
                [1, 1, 2, 3, 3, 0, 4, 0],
                [True, True, True, True, True, False, True, False],
            ),
            _nullable_ints(
                "x",
                [100, 101, 20, 0, 0, 50, 400, 500],
                [True, True, True, False, False, True, True, True],
            ),
            _nullable_strings(
                "y",
                ["", "dup", "b", "C", "C", "e", "D", "N"],
                [False, True, True, True, True, True, True, True],
            ),
        ]
    )
    assert_frame(
        _target()
        .lazy()
        .update(_source().lazy(), ["k"], "full", include_nulls=True)
        .collect(),
        full,
    )


def test_update_by_position() raises:
    # Polars: a.update(b): every shared column, the key included.
    var expected = DataFrame(
        [
            _ints("k", [3, 1, 4, 3, 1]),
            _ints("x", [10, 100, 400, 500, 101]),
            _strings("y", ["C", "b", "D", "N", "dup"]),
        ]
    )
    assert_frame(_target().update(_source()), expected)
    # Polars: a.update(b.head(2), how="inner")
    var shorter = DataFrame(
        [_ints("k", [3, 1]), _ints("x", [10, 100]), _strings("y", ["C", "b"])]
    )
    assert_frame(_target().update(_source().head(2), how="inner"), shorter)
    # Polars: a.head(2).update(b, how="full")
    var longer = _target().head(2).lazy().update(_source().lazy(), how="full")
    var got = longer.collect()
    assert_equal(got.height(), 5)
    assert_equal(got.item(0, "x").int64(), 10)
    assert_equal(got.item(4, "y").string(), "dup")


def test_update_some_columns_and_other_keys() raises:
    var other = DataFrame(
        [_ints("kk", [2]), _floats("x", [1.5]), _ints("zz", [1])]
    )
    # Polars: x is written as Float64, the type holding both; zz ignored.
    var got = _target().update(other, left_on=["k"], right_on=["kk"])
    assert_equal(got.columns(), ["k", "x", "y"])
    assert_equal(got.item(1, "x").float64(), 1.5)
    assert_equal(got.item(0, "x").float64(), 10.0)
    # Only key columns: nothing to write, every row kept.
    assert_frame(
        _target().update(DataFrame([_ints("k", [2])]), "k", "inner"), _target()
    )


def test_update_empty_frames() raises:
    var empty = _target().clear()
    assert_equal(empty.update(_source(), "k").height(), 0)
    assert_frame(_target().update(_source().clear(), "k"), _target())
    var full = empty.update(_source(), "k", "full")
    assert_equal(full.height(), 5)
    assert_true(full.item(0, "x").is_null())
    assert_equal(full.item(1, "x").int64(), 100)


def test_update_errors() raises:
    with assert_raises(contains="how must be"):
        _ = _target().update(_source(), "k", "right")
    with assert_raises(contains="right join column not found"):
        _ = _target().update(DataFrame([_ints("x", [1])]), "k")
    with assert_raises(contains="left join column not found"):
        _ = _target().update(_source(), "missing")
