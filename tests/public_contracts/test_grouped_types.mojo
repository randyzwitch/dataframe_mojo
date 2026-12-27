"""Complete typed grouped results independent of unspecified output order."""
# contract-group: reduce.grouped
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    null,
    when,
)
from tests.support.reduction_types_reference import (
    fixture_key_matches,
    typed_reduction_columns,
    reduction_validity,
    fixture_codes,
    typed_scalar_reductions,
    assert_typed_reductions,
)
from tests.support.coverage_generators import offset_layout, chunk_layout
from tests.support.coverage_compare import assert_value


def test_grouped_type_aggregation_matrix_compares_complete_unordered_rows() raises:
    var assignments: List[Int64] = [2, 1, 2, 1, 0, 0]
    var members: List[List[Int]] = [[4, 5], [1, 3], [0, 2]]
    for mode in range(3):
        var valid = reduction_validity(mode)
        for source in typed_reduction_columns(valid):
            if source.dtype().is_categorical():
                continue
            # Nullable decimal count's fast path has its own isolated fatal
            # contract below; other decimal reductions remain in this matrix.
            var include_count = not source.dtype().is_decimal()
            var raw = DataFrame(
                [Series("g", Column[Int64](assignments.copy())), source.copy()]
            )
            for layout in range(3):
                var frame = (
                    raw.copy() if layout
                    == 0 else offset_layout(raw) if layout
                    == 1 else chunk_layout(raw)
                )
                for ordered in [False, True]:
                    var actual = frame.group_by(
                        "g", maintain_order=ordered
                    ).agg(
                        typed_scalar_reductions(source.dtype(), include_count)
                    )
                    var names: List[String] = ["g"]
                    for expression in typed_scalar_reductions(
                        source.dtype(), include_count
                    ):
                        names.append(expression._name)
                    assert_equal(actual.columns(), names)
                    assert_equal(actual.height(), 3)
                    assert_true(actual.column("g").dtype() == DataType.INT64)
                    var seen = List[Bool](length=3, fill=False)
                    for output in range(actual.height()):
                        var group = Int(actual.item(output, "g").int64())
                        assert_true(group >= 0 and group < 3)
                        assert_true(
                            not seen[group],
                            "unordered multiset cannot contain duplicate aggregate rows",
                        )
                        seen[group] = True
                        if ordered:
                            assert_equal(group, 2 - output)
                        assert_typed_reductions(
                            actual,
                            output,
                            source,
                            valid,
                            members[group],
                            include_count,
                        )
                    for present in seen:
                        assert_true(present)
                    var empty = (
                        frame.clear()
                        .group_by("g", maintain_order=ordered)
                        .agg(
                            typed_scalar_reductions(
                                source.dtype(), include_count
                            )
                        )
                    )
                    assert_equal(empty.height(), 0)
                    assert_equal(empty.columns(), names)
                    for name in names:
                        assert_true(
                            empty.column(name).dtype()
                            == actual.column(name).dtype()
                        )


def test_extended_group_keys_preserve_metadata_and_complete_null_groups() raises:
    var assignments: List[Int64] = [7, 11, 13, 17, 19, 23]
    for mode in [0, 1, 2]:
        var valid = reduction_validity(mode)
        for original in typed_reduction_columns(valid):
            var codes = fixture_codes(original.dtype())
            var leaders = List[Int]()
            var members = List[List[Int]]()
            for row in range(6):
                var found = -1
                for group in range(len(leaders)):
                    var leader = leaders[group]
                    if valid[row] == valid[leader] and (
                        not valid[row] or codes[row] == codes[leader]
                    ):
                        found = group
                if found < 0:
                    leaders.append(row)
                    members.append(List[Int]())
                    found = len(leaders) - 1
                members[found].append(row)
            var source = original.rename("g")
            var raw = DataFrame(
                [source.copy(), Series("v", Column[Int64](assignments.copy()))]
            )
            for layout in range(3):
                var frame = (
                    raw.copy() if layout
                    == 0 else offset_layout(raw) if layout
                    == 1 else chunk_layout(raw)
                )
                for ordered in [False, True]:
                    var actual = frame.group_by(
                        "g", maintain_order=ordered
                    ).agg(
                        [
                            col("v").sum().alias("sum"),
                            col("v").len().alias("len"),
                        ]
                    )
                    assert_equal(actual.columns(), ["g", "sum", "len"])
                    assert_equal(actual.height(), len(leaders))
                    assert_true(actual.column("g").dtype() == source.dtype())
                    assert_true(actual.column("sum").dtype() == DataType.INT64)
                    assert_true(actual.column("len").dtype() == DataType.INT64)
                    var seen = List[Bool](length=len(leaders), fill=False)
                    for output in range(actual.height()):
                        var group = -1
                        var cell = actual.item(output, "g")
                        for candidate in range(len(leaders)):
                            var expected = source.get(leaders[candidate])
                            # Key values are literal fixture ranks; AnyValue
                            # structural equality is not used as aggregate oracle.
                            if cell.is_null() == expected.is_null():
                                if cell.is_null() or fixture_key_matches(
                                    cell,
                                    source.dtype(),
                                    codes[leaders[candidate]],
                                ):
                                    group = candidate
                        assert_true(group >= 0)
                        assert_true(not seen[group])
                        seen[group] = True
                        if ordered:
                            assert_equal(group, output)
                        assert_value(cell, source.get(leaders[group]))
                        var total = Int64(0)
                        for row in members[group]:
                            total += assignments[row]
                        assert_equal(actual.item(output, "sum").int64(), total)
                        assert_equal(
                            actual.item(output, "len").int64(),
                            Int64(len(members[group])),
                        )
                    for present in seen:
                        assert_true(present)


def test_grouped_modes_and_value_counts_return_complete_typed_child_lists() raises:
    from tests.support.reduction_types_reference import assert_distribution

    var assignments: List[Int64] = [2, 1, 2, 1, 0, 0]
    var members: List[List[Int]] = [[4, 5], [1, 3], [0, 2]]
    for mode in range(3):
        var valid = reduction_validity(mode)
        for source in typed_reduction_columns(valid):
            if source.dtype().is_categorical() or source.dtype().is_decimal():
                continue
            var raw = DataFrame(
                [Series("g", Column[Int64](assignments.copy())), source.copy()]
            )
            for layout in range(3):
                var frame = (
                    raw.copy() if layout
                    == 0 else offset_layout(raw) if layout
                    == 1 else chunk_layout(raw)
                )
                for sort in [False, True]:
                    for normalize in [False, True]:
                        var actual = frame.group_by("g").agg(
                            [
                                col("x").mode().alias("mode"),
                                col("x")
                                .value_counts(sort, normalize=normalize)
                                .alias("counts"),
                            ]
                        )
                        assert_equal(actual.columns(), ["g", "mode", "counts"])
                        assert_equal(actual.height(), 3)
                        assert_true(
                            actual.column("mode").dtype()
                            == DataType.list(source.dtype())
                        )
                        var seen = List[Bool](length=3, fill=False)
                        for row in range(3):
                            var group = Int(actual.item(row, "g").int64())
                            assert_true(group >= 0 and group < 3)
                            assert_true(not seen[group])
                            seen[group] = True
                            assert_distribution(
                                actual.item(row, "mode").list(),
                                actual.item(row, "counts").list(),
                                source,
                                valid,
                                members[group],
                                sort,
                                normalize,
                            )


def test_grouped_decimal_count_skips_null_rows_without_storage_confusion() raises:
    for width in [128, 64, 32]:
        var source = (
            Series(
                "x",
                Column[Int128](
                    [100, 999, 300, 999], [True, False, True, False]
                ),
            )
            .with_dtype(DataType.decimal(8, 2))
            .cast(DataType.decimal(8, 2, width))
        )
        var raw = DataFrame(
            [source.copy(), Series("g", Column[Int64]([0, 0, 1, 1]))]
        )
        for layout in range(3):
            var frame = (
                raw.copy() if layout
                == 0 else offset_layout(raw) if layout
                == 1 else chunk_layout(raw)
            )
            var actual = frame.group_by("g", maintain_order=True).agg(
                [col("x").count().alias("count")]
            )
            assert_equal(actual.columns(), ["g", "count"])
            assert_equal(actual.height(), 2)
            assert_true(actual.column("count").dtype() == DataType.INT64)
            for row in range(2):
                assert_equal(actual.item(row, "g").int64(), Int64(row))
                assert_equal(actual.item(row, "count").int64(), Int64(1))


def test_categorical_count_distinct_and_arg_extrema_follow_decoded_value_semantics() raises:
    var groups: List[Int64] = [2, 1, 2, 1, 0, 0]
    var members: List[List[Int]] = [[4, 5], [1, 3], [0, 2]]
    for mode in range(3):
        var valid = reduction_validity(mode)
        var source = Series(
            "x", Column[String](["c", "a", "c", "b", "a", "z"], valid.copy())
        ).cast(DataType.CATEGORICAL)
        var raw = DataFrame(
            [source.copy(), Series("g", Column[Int64](groups.copy()))]
        )
        var expressions: List[Expr] = [
            col("x").count().alias("count"),
            col("x").null_count().alias("nulls"),
            col("x").len().alias("len"),
            col("x").n_unique().alias("unique"),
            col("x").arg_min().alias("arg_min"),
            col("x").arg_max().alias("arg_max"),
        ]
        var codes: List[Int64] = [3, 1, 3, 2, 1, 9]
        for layout in range(3):
            var frame = (
                raw.copy() if layout
                == 0 else offset_layout(raw) if layout
                == 1 else chunk_layout(raw)
            )
            for grouped in [False, True]:
                var actual = frame.group_by("g", maintain_order=True).agg(
                    expressions
                ) if grouped else frame.select_exprs(expressions)
                assert_equal(actual.height(), 3 if grouped else 1)
                for output in range(actual.height()):
                    var rows: List[Int] = [0, 1, 2, 3, 4, 5]
                    if grouped:
                        var group = 2 - output
                        assert_equal(
                            actual.item(output, "g").int64(), Int64(group)
                        )
                        rows = members[group].copy()
                    var count = 0
                    var seen_codes = List[Int64]()
                    var null = False
                    var low = -1
                    var high = -1
                    for local in range(len(rows)):
                        var row = rows[local]
                        if not valid[row]:
                            null = True
                            continue
                        count += 1
                        var duplicate = False
                        for code in seen_codes:
                            duplicate = duplicate or code == codes[row]
                        if not duplicate:
                            seen_codes.append(codes[row])
                        if low < 0 or codes[row] < codes[rows[low]]:
                            low = local
                        if high < 0 or codes[row] > codes[rows[high]]:
                            high = local
                    for name in ["count", "nulls", "len", "unique"]:
                        assert_true(
                            actual.column(name).dtype() == DataType.INT64
                        )
                    assert_equal(
                        actual.item(output, "count").int64(), Int64(count)
                    )
                    assert_equal(
                        actual.item(output, "nulls").int64(),
                        Int64(len(rows) - count),
                    )
                    assert_equal(
                        actual.item(output, "len").int64(), Int64(len(rows))
                    )
                    assert_equal(
                        actual.item(output, "unique").int64(),
                        Int64(len(seen_codes) + Int(null)),
                    )
                    for high_arg in [False, True]:
                        var name = "arg_max" if high_arg else "arg_min"
                        var chosen = high if high_arg else low
                        assert_true(
                            actual.column(name).dtype() == DataType.UINT32
                        )
                        assert_equal(
                            actual.item(output, name).is_null(), chosen < 0
                        )
                        if chosen >= 0:
                            assert_equal(
                                actual.item(output, name).numeric[
                                    DType.uint32
                                ](),
                                UInt32(chosen),
                            )


def _flags(n: Int) raises -> DataFrame:
    """Seven groups of flags: true every third row, null every fifth."""
    var groups = List[Int64](capacity=n)
    var values = List[Bool](capacity=n)
    var valid = List[Bool](capacity=n)
    for i in range(n):
        groups.append(Int64(i % 7))
        values.append(i % 3 == 0)
        valid.append(i % 5 != 0)
    return DataFrame(
        [
            Series("g", Column[Int64](groups^)),
            Series("b", Column[Bool](values^, valid)),
        ]
    )


def test_bool_sums_and_means_count_true_values_in_every_route() raises:
    # Polars sums a Boolean as its UInt32 count of true values and
    # averages it as the share of true values among the valid ones (#790).
    from tests.support.group_strategy_reference import ScopedEnvironment

    for n in [0, 50, 40_000]:
        var frame = _flags(n)
        var trues = List[Int](length=7, fill=0)
        var valid = List[Int](length=7, fill=0)
        for i in range(n):
            if i % 5 != 0:
                valid[i % 7] += 1
                trues[i % 7] += Int(i % 3 == 0)
        var all_trues = 0
        var all_valid = 0
        for g in range(7):
            all_trues += trues[g]
            all_valid += valid[g]
        var reductions: List[Expr] = [
            col("b").sum().alias("sum"),
            col("b").mean().alias("mean"),
            (col("g") > 3).sum().alias("above"),
        ]
        for threads in ["1", "4"]:
            var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
            for lazy in [False, True]:
                var whole = (
                    frame.lazy()
                    .select_exprs(reductions)
                    .collect() if lazy else frame.select_exprs(reductions)
                )
                assert_true(whole.column("sum").dtype() == DataType.UINT32)
                assert_true(whole.column("mean").dtype() == DataType.FLOAT64)
                assert_equal(
                    whole.item(0, "sum").numeric[DType.uint32](),
                    UInt32(all_trues),
                )
                assert_equal(whole.item(0, "mean").is_null(), all_valid == 0)
                if all_valid:
                    assert_equal(
                        whole.item(0, "mean").float64(),
                        Float64(all_trues) / Float64(all_valid),
                    )
                var above = 0
                for i in range(n):
                    above += Int(i % 7 > 3)
                assert_equal(
                    whole.item(0, "above").numeric[DType.uint32](),
                    UInt32(above),
                )
                var grouped = (
                    frame.lazy()
                    .group_by("g", maintain_order=True)
                    .agg(reductions)
                    .collect() if lazy else frame.group_by(
                        "g", maintain_order=True
                    )
                    .agg(reductions)
                )
                assert_equal(grouped.height(), min(n, 7))
                assert_true(grouped.column("sum").dtype() == DataType.UINT32)
                for row in range(grouped.height()):
                    var g = Int(grouped.item(row, "g").int64())
                    assert_equal(g, row)
                    assert_equal(
                        grouped.item(row, "sum").numeric[DType.uint32](),
                        UInt32(trues[g]),
                    )
                    assert_equal(
                        grouped.item(row, "mean").float64(),
                        Float64(trues[g]) / Float64(valid[g]),
                    )
                var windows: List[Expr] = [
                    col("b").sum().over("g").alias("sum"),
                    col("b").mean().over("g").alias("mean"),
                ]
                var spread = (
                    frame.lazy()
                    .with_columns(windows)
                    .collect() if lazy else frame.with_columns(windows)
                )
                assert_true(spread.column("sum").dtype() == DataType.UINT32)
                for i in range(n):
                    assert_equal(
                        spread.item(i, "sum").numeric[DType.uint32](),
                        UInt32(trues[i % 7]),
                    )
                    assert_equal(
                        spread.item(i, "mean").float64(),
                        Float64(trues[i % 7]) / Float64(valid[i % 7]),
                    )
            _ = workers^


def test_all_null_bool_sums_are_zero_and_means_are_null() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2])),
            Series(
                "b", Column[Bool]([True, False, True], [False, False, True])
            ),
        ]
    )
    var grouped = frame.group_by("g", maintain_order=True).agg(
        [
            col("b").sum().alias("sum"),
            col("b").sum(min_count=1).alias("sum1"),
            col("b").mean().alias("mean"),
        ]
    )
    assert_equal(grouped.item(0, "sum").numeric[DType.uint32](), UInt32(0))
    assert_true(grouped.item(0, "sum1").is_null())
    assert_true(grouped.item(0, "mean").is_null())
    assert_equal(grouped.item(1, "sum").numeric[DType.uint32](), UInt32(1))
    assert_equal(grouped.item(1, "mean").float64(), 1.0)


def _coded(n: Int) raises -> DataFrame:
    """Int8 keys and values with a categorical, its first `n` of six rows."""
    var keys: List[Int8] = [1, 1, 2, 2, 2, 3]
    var values: List[Int8] = [0, 1, 2, 5, 2, 4]
    var small: List[UInt8] = [3, 0, 7, 1, 2, 9]
    var labels: List[String] = ["red", "green", "blue", "black", "zzz", ""]
    var valid: List[Bool] = [True, True, True, True, True, False]
    var frame = DataFrame(
        [
            Series("k", Column[Int8](keys^)),
            Series("x", Column[Int8](values^)),
            Series("u", Column[UInt8](small^)),
            Series("c", Column[String](labels^, valid)).cast(
                DataType.CATEGORICAL
            ),
        ]
    )
    return frame.slice(0, n)


def test_grouped_reductions_over_promoted_operands_bind_their_own_nodes() raises:
    # Binding casts mixed operands (an enum's UInt32 code against Int8) to
    # a common type, which adds nodes before the reduction; the grouped
    # plan must find the reduction in the bound expression (#1616).
    # Expected answers are Polars 2.0's with the codes cast to UInt32 (Polars
    # stores a small enum's codes as UInt8, #1623).
    from tests.support.group_strategy_reference import ScopedEnvironment

    var labels: List[String] = ["red", "green", "blue", "", "ünï", "black"]
    var code = (
        col("c")
        .cast(DataType.STRING)
        .cast(DataType.enum(labels), strict=False)
        .cat()
        .physical()
    )
    var chosen = when(code == col("x")).then(col("x")).otherwise(null("int8"))
    var reductions: List[Expr] = [
        chosen.var(0).alias("v"),
        chosen.sum().alias("s"),
        chosen.mean().alias("m"),
        (code + col("x")).max().alias("mx"),
        (col("u") + col("x")).sum().alias("ux"),
    ]
    for n in [0, 6]:
        var frame = _coded(n)
        for threads in ["1", "8"]:
            var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
            for lazy in [False, True]:
                var grouped = (
                    frame.lazy()
                    .group_by("k")
                    .agg(reductions)
                    .collect() if lazy else frame.group_by("k")
                    .agg(reductions)
                ).sort("k")
                assert_equal(grouped.height(), 3 if n > 0 else 0)
                assert_true(grouped.column("k").dtype() == DataType.INT8)
                assert_true(grouped.column("v").dtype() == DataType.FLOAT64)
                assert_true(grouped.column("s").dtype() == DataType.INT64)
                assert_true(grouped.column("m").dtype() == DataType.FLOAT64)
                assert_true(grouped.column("mx").dtype() == DataType.INT64)
                assert_true(grouped.column("ux").dtype() == DataType.INT64)
                if n == 0:
                    continue
                assert_equal(grouped.item(0, "v").float64(), 0.25)
                assert_equal(grouped.item(1, "v").float64(), 2.25)
                assert_true(grouped.item(2, "v").is_null())
                assert_equal(grouped.item(0, "s").numeric[DType.int64](), 1)
                assert_equal(grouped.item(1, "s").numeric[DType.int64](), 7)
                assert_equal(grouped.item(2, "s").numeric[DType.int64](), 0)
                assert_equal(grouped.item(0, "m").float64(), 0.5)
                assert_equal(grouped.item(1, "m").float64(), 3.5)
                assert_true(grouped.item(2, "m").is_null())
                assert_equal(grouped.item(0, "mx").numeric[DType.int64](), 2)
                assert_equal(grouped.item(1, "mx").numeric[DType.int64](), 10)
                assert_true(grouped.item(2, "mx").is_null())
                assert_equal(grouped.item(0, "ux").numeric[DType.int64](), 4)
                assert_equal(grouped.item(1, "ux").numeric[DType.int64](), 19)
                assert_equal(grouped.item(2, "ux").numeric[DType.int64](), 13)
            _ = workers^


def _wide_sums[D: DType]() raises:
    """Sums of a 32-bit column whose totals pass its own range, by every
    route: Int64 values, read from the 32-bit column as it is stored."""
    var big = Scalar[D].max
    var most = big.cast[DType.int64]()
    var raw = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 0, 1, 2])),
            Series(
                "x",
                Column[Scalar[D]](
                    [big, 2, big, 5, 9], [True, True, True, True, False]
                ),
            ),
        ]
    )
    var reductions: List[Expr] = [
        col("x").sum().alias("s"),
        col("x").sum(min_count=1).alias("s1"),
        col("x").filter(col("x") > 2).sum().alias("f"),
        (col("x").sum() + 1).alias("p"),
        col("x").mean().alias("m"),
        col("x").min().alias("lo"),
        col("x").max().alias("hi"),
    ]
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 2])),
            Series("s", Column[Int64]([2 * most, 7, 0])),
            Series("s1", Column[Int64]([2 * most, 7, 0], [True, True, False])),
            Series("f", Column[Int64]([2 * most, 5, 0])),
            Series("p", Column[Int64]([2 * most + 1, 8, 1])),
            Series(
                "m",
                Column[Float64]([Float64(most), 3.5, 0], [True, True, False]),
            ),
            Series("lo", Column[Scalar[D]]([big, 2, 0], [True, True, False])),
            Series("hi", Column[Scalar[D]]([big, 5, 0], [True, True, False])),
        ]
    )
    var whole = DataFrame(
        [
            Series("s", Column[Int64]([2 * most + 7])),
            Series("s1", Column[Int64]([2 * most + 7])),
            Series("f", Column[Int64]([2 * most + 5])),
            Series("p", Column[Int64]([2 * most + 8])),
            Series("m", Column[Float64]([(2 * Float64(most) + 7) / 4])),
            Series("lo", Column[Scalar[D]]([2])),
            Series("hi", Column[Scalar[D]]([big])),
        ]
    )
    for layout in range(3):
        var frame = (
            raw.copy() if layout
            == 0 else offset_layout(raw) if layout
            == 1 else chunk_layout(raw)
        )
        assert_true(frame.select_exprs(reductions).equals(whole))
        assert_true(
            frame.group_by("g", maintain_order=True)
            .agg(reductions)
            .equals(expected)
        )
        assert_true(
            frame.group_by("g").agg(reductions).sort("g").equals(expected)
        )
        for optimize in [False, True]:
            assert_true(
                frame.lazy()
                .select_exprs(reductions)
                .collect(engine="cpu", optimize=optimize)
                .equals(whole)
            )
            assert_true(
                frame.lazy()
                .group_by("g", maintain_order=True)
                .agg(reductions)
                .collect(engine="cpu", optimize=optimize, batch_size=1)
                .equals(expected)
            )
        # A group's total on each of its rows.
        var spread = frame.select(col("x").sum().over("g").alias("o"))
        assert_true(
            spread.equals(
                DataFrame(
                    [
                        Series(
                            "o",
                            Column[Int64]([2 * most, 7, 2 * most, 7, 0]),
                        )
                    ]
                )
            )
        )
        # No rows: the same types.
        var none = frame.filter(col("g") > 9)
        assert_true(none.group_by("g").agg(reductions).equals(expected.head(0)))
        assert_true(
            none.lazy()
            .group_by("g")
            .agg(reductions)
            .collect()
            .equals(expected.head(0))
        )
        assert_true(
            none.select(col("x").sum().alias("s")).column("s").dtype()
            == DataType.INT64
        )
    assert_equal(raw.column("x").sum().int64(), 2 * most + 7)


def test_sums_of_32_bit_integers_are_int64_and_int64_sums_still_raise() raises:
    # A 32-bit total passes its own range with ordinary data, so `sum`
    # widens it as it does 8- and 16-bit totals (#1876).
    _wide_sums[DType.int32]()
    _wide_sums[DType.uint32]()
    var wide = DataFrame(
        [
            Series("g", Column[Int64]([0, 0])),
            Series("x", Column[Int64]([Int64.max, 1])),
        ]
    )
    with assert_raises(contains="sum overflow"):
        _ = wide.select(col("x").sum())
    with assert_raises(contains="sum overflow"):
        _ = wide.group_by("g").agg(col("x").sum())
    with assert_raises(contains="sum overflow"):
        _ = wide.lazy().group_by("g").agg(col("x").sum()).collect()
