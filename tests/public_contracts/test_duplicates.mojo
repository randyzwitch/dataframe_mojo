"""Distinct row membership and multiplicity follow scalar key equality."""
# contract-group: table.sets_reshape
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Expr, Series, StringColumn, col
from tests.support.reference_model import (
    generated_model,
    reference_groups,
    ReferenceRow,
    ReferenceTable,
)
from tests.support.reference_relations import distinct_indices, nonnull_indices
from tests.support.coverage_generators import frame_from_model, chunk_layout
from tests.support.coverage_compare import assert_model, assert_model_unordered
from tests.support.group_strategy_reference import ScopedEnvironment


def assert_distinct_contract(
    frame: DataFrame, model: ReferenceTable, subset: List[String]
) raises:
    var keys = model.names.copy() if not subset else subset.copy()
    var groups = reference_groups(model, keys)
    assert_equal(frame.n_unique(subset), len(groups))
    var duplicated = frame.is_duplicated(subset)
    var unique = frame.is_unique(subset)
    assert_equal(duplicated.name(), "is_duplicated")
    assert_equal(unique.name(), "is_unique")
    assert_equal(len(duplicated), len(model.rows))
    assert_equal(len(unique), len(model.rows))
    for group in groups:
        for row in group:
            assert_equal(duplicated.get(row).bool(), len(group) > 1)
            assert_equal(unique.get(row).bool(), len(group) == 1)
    for keep in ["any", "first", "last", "none"]:
        var indices = distinct_indices(model, subset, keep)
        assert_model(
            frame.unique(subset, keep=keep, maintain_order=True),
            model.take(indices),
        )
        assert_model_unordered(
            frame.unique(subset, keep=keep, maintain_order=False),
            model.take(indices),
        )
        # Every route runs the same plan: unoptimized, and planned
        # under a filter that keeps every row.
        for optimize in [False, True]:
            assert_model(
                frame.lazy()
                .filter(col("i").is_null() | col("i").is_not_null())
                .unique(subset, keep=keep, maintain_order=True)
                .collect(optimize=optimize),
                model.take(indices),
            )


def test_distinct_keep_policies_and_duplicate_flags_match_scalar_groups() raises:
    var subsets: List[List[String]] = [
        [],
        ["i"],
        ["s"],
        ["b"],
        ["f"],
        ["s", "b"],
    ]
    for n in [0, 1, 9, 65]:
        for mode in range(3):
            var model = generated_model(n, 3, mode)
            if n > 1:
                # Repeated complete rows challenge multiplicity, not just keys.
                model.rows.append(model.rows[0].copy())
                model.rows.append(model.rows[0].copy())
            for layout in range(3):
                var frame = frame_from_model(model, 7 if layout == 1 else 0)
                if layout == 2:
                    frame = chunk_layout(frame)
                for subset in subsets:
                    assert_distinct_contract(frame, model, subset)
                var null_subsets: List[List[String]] = [[], ["i"], ["s", "b"]]
                for subset in null_subsets:
                    assert_model(
                        frame.drop_nulls(subset),
                        model.take(nonnull_indices(model, subset)),
                    )


def test_distinct_float_equality_and_invalid_subsets() raises:
    var rows = List[ReferenceRow]()
    var values: List[Float64] = [
        -0.0,
        0.0,
        Float64(0) / Float64(0),
        Float64(0) / Float64(0),
        8,
        9,
    ]
    for index in range(len(values)):
        rows.append(
            ReferenceRow(
                Int64(index),
                values[index],
                String(index),
                False,
                True,
                index < 4,
                True,
                True,
            )
        )
    var model = ReferenceTable(["i", "f", "s", "b"], rows^)
    var frame = frame_from_model(model, 7)
    assert_distinct_contract(frame, model, ["f"])
    for source in [frame.copy(), frame.clear()]:
        var invalid_subsets: List[List[String]] = [["missing"], ["i", "i"]]
        for subset in invalid_subsets:
            with assert_raises():
                _ = source.unique(subset)
            with assert_raises():
                _ = source.is_duplicated(subset)
            with assert_raises():
                _ = source.is_unique(subset)
        with assert_raises():
            _ = source.unique(keep="invalid")
    with assert_raises():
        _ = frame.select(List[String]()).unique()


def _wide(columns: Int, strings: Bool) raises -> DataFrame:
    """Eight rows of `columns` key columns and a value. Rows 0 to 3 hold the
    same values but for one column: row 1 is null in the last column, row 2 in
    the first, and row 3 is row 0 again. Rows 4 to 7 repeat them."""
    var out = List[Series](capacity=columns + 1)
    for c in range(columns):
        var valid = List[Bool](length=8, fill=True)
        for r in range(8):
            if (r % 4 == 1 and c == columns - 1) or (r % 4 == 2 and c == 0):
                valid[r] = False
        var name = "k" + String(c)
        if strings:
            # Longer than a view holds inline in every third column.
            var text = String(c) + (" of a longer text" if c % 3 == 0 else "")
            out.append(
                Series(
                    name, StringColumn(List[String](length=8, fill=text), valid)
                )
            )
        elif c % 2 == 0:
            # A null holds the same stored value as the rows that are 0.
            out.append(
                Series(
                    name, Column[Int64](List[Int64](length=8, fill=0), valid)
                )
            )
        else:
            var zeros = List[Float64](length=8, fill=0.0)
            out.append(Series(name, Column[Float64](zeros^, valid)))
    out.append(Series("v", Column[Int64]([1, 2, 4, 8, 16, 32, 64, 128])))
    return DataFrame(out^)


def test_keys_of_any_number_of_columns() raises:
    """A key's null bits are kept for every column, past the 64 one word
    holds, so rows that differ only by a null in a late column stay apart."""
    for threads in ["1", "8"]:
        var workers = ScopedEnvironment("DATAFRAME_THREADS", threads)
        for columns in [33, 63, 64, 65, 128, 129, 200]:
            for strings in [False, True]:
                var what = String(columns) + (" strings" if strings else "")
                var frame = _wide(columns, strings)
                var names = List[String]()
                for c in range(columns):
                    names.append("k" + String(c))
                var keys = frame.select(names)
                assert_equal(keys.n_unique(), 3, what)
                var aggregates: List[Expr] = [
                    col("v").sum().alias("total"),
                    col("v").n_unique().alias("values"),
                ]
                for lazy in [False, True]:
                    var distinct = (
                        keys.lazy()
                        .unique(maintain_order=True)
                        .collect() if lazy else keys.unique(maintain_order=True)
                    )
                    assert_equal(distinct.height(), 3, what)
                    assert_true(distinct.equals(keys.head(3)), what)
                    var grouped = (
                        frame.lazy()
                        .group_by(names, maintain_order=True)
                        .agg(aggregates)
                        .collect() if lazy else frame.group_by(
                            names, maintain_order=True
                        )
                        .agg(aggregates)
                    )
                    assert_true(
                        grouped.select(names).equals(keys.head(3)), what
                    )
                    var totals: List[Int64] = [153, 34, 68]
                    var values: List[Int64] = [4, 2, 2]
                    for g in range(3):
                        assert_equal(
                            grouped.item(g, "total").int64(), totals[g], what
                        )
                        assert_equal(
                            Int64(grouped.item(g, "values").int64()),
                            values[g],
                            what,
                        )
        _ = workers^
