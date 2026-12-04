"""Group membership and aggregate associations use scalar key equality."""
# contract-group: reduce.grouped
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, Expr, Series, col, lit
from tests.support.reference_model import (
    generated_model,
    reference_groups,
    ReferenceRow,
    ReferenceTable,
)
from tests.support.coverage_generators import frame_from_model, chunk_layout
from tests.support.coverage_compare import (
    assert_frame,
    assert_reference_cell,
    reference_dtype,
)
from tests.support.reduction_contract import (
    integer_reductions,
    assert_integer_reductions,
)


def test_grouped_integer_statistics_match_scalar_row_groups() raises:
    var key_sets: List[List[String]] = [["s"], ["b"], ["f"], ["s", "b"]]
    for n in [0, 1, 9, 65]:
        for mode in range(3):
            var model = generated_model(n, 3, mode)
            for layout in range(3):
                var frame = frame_from_model(model, 7 if layout == 1 else 0)
                if layout == 2:
                    frame = chunk_layout(frame)
                for keys in key_sets:
                    var groups = reference_groups(model, keys)
                    var actual = frame.group_by(keys, maintain_order=True).agg(
                        integer_reductions()
                    )
                    var names = keys.copy()
                    names.extend(
                        [
                            String("sum"),
                            String("count"),
                            String("len"),
                            String("min"),
                            String("max"),
                            String("mean"),
                            String("var"),
                            String("std"),
                            String("median"),
                            String("first"),
                            String("last"),
                            String("distinct"),
                        ]
                    )
                    assert_equal(actual.columns(), names)
                    assert_equal(actual.height(), len(groups))
                    for key in keys:
                        assert_true(
                            actual.column(key).dtype() == reference_dtype(key)
                        )
                    for group in range(len(groups)):
                        for key in keys:
                            assert_reference_cell(
                                actual.item(group, key),
                                model.rows[groups[group][0]],
                                key,
                            )
                        assert_integer_reductions(
                            actual, group, model.take(groups[group])
                        )


def test_group_float_specials_and_invalid_key_sets() raises:
    var rows = List[ReferenceRow]()
    var values: List[Float64] = [
        -0.0,
        0.0,
        Float64(0) / Float64(0),
        Float64(0) / Float64(0),
        0.0,
    ]
    for index in range(len(values)):
        rows.append(
            ReferenceRow(
                Int64(index),
                values[index],
                String(index),
                False,
                True,
                index != 4,
                True,
                True,
            )
        )
    var model = ReferenceTable(["i", "f", "s", "b"], rows^)
    var frame = frame_from_model(model, 1)
    var groups = reference_groups(model, ["f"])
    assert_equal(len(groups), 3)
    var actual = frame.group_by("f", maintain_order=True).agg(
        integer_reductions()
    )
    assert_equal(actual.height(), len(groups))
    for group in range(len(groups)):
        assert_reference_cell(
            actual.item(group, "f"), model.rows[groups[group][0]], "f"
        )
        assert_integer_reductions(actual, group, model.take(groups[group]))
    # The lazy plan shows the first row's key too, optimized or not.
    for optimize in [True, False]:
        var planned = (
            frame.lazy()
            .group_by("f", maintain_order=True)
            .agg(integer_reductions())
            .collect(optimize=optimize)
        )
        assert_frame(planned, actual)
    var invalid_keys: List[List[String]] = [[], ["missing"], ["s", "s"]]
    for keys in invalid_keys:
        with assert_raises():
            _ = frame.group_by(keys).agg(integer_reductions())


def _zero_signs(column: Series) raises -> List[String]:
    """Each value as text, which tells -0.0 from 0.0."""
    var out = List[String]()
    for r in range(len(column)):
        out.append(String(column[r]))
    return out^


def test_float_keys_keep_their_first_rows_value() raises:
    # Enough rows for several workers; each group's first row decides.
    var keys = List[Float64]()
    var x = List[Int64]()
    for r in range(200_000):
        var zero = -0.0 if (r == 0 or r % 3 == 0) else 0.0
        keys.append(zero if r % 2 == 0 else 1.5)
        x.append(Int64(r))
    var frame = DataFrame(
        [Series("f", Column[Float64](keys^)), Series("x", Column[Int64](x^))]
    )
    var expected: List[String] = ["-0.0", "1.5"]
    var aggregates: List[Expr] = [col("x").sum()]
    for ordered in [True, False]:
        var eager = frame.group_by("f", maintain_order=ordered).agg(aggregates)
        var planned = (
            frame.lazy()
            .group_by("f", maintain_order=ordered)
            .agg(aggregates)
            .collect()
        )
        assert_equal(planned.columns(), ["f", "x"])
        assert_equal(_zero_signs(eager.sort("f").column("f")), expected)
        assert_equal(_zero_signs(planned.sort("f").column("f")), expected)
    # A filter above the groups, which the table's finish runs.
    var kept = (
        frame.lazy()
        .group_by("f")
        .agg(aggregates)
        .filter(col("x") > lit(Int64(0)))
        .filter(col("f") < lit(1.0))
        .collect()
    )
    assert_equal(_zero_signs(kept.column("f")), ["-0.0"])
    # Distinct counts alone make their groups from the distinct tables.
    var distinct = frame.lazy().group_by("f").agg(col("x").n_unique()).collect()
    assert_equal(_zero_signs(distinct.sort("f").column("f")), expected)
    # A rollup's coarser sets come from its finest set's groups.
    var rolled = (
        frame.with_columns((col("x") % 7).alias("g"))
        .lazy()
        .group_by_rollup(["f", "g"])
        .agg([col("x").sum()])
        .collect()
        .filter(col("g").is_null() & col("f").is_not_null())
        .sort("f")
    )
    assert_equal(_zero_signs(rolled.column("f")), expected)
