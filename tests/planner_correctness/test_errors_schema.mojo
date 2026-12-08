"""Binding is schema-dependent; execution errors retain their query boundary."""
# contract-group: planner.row_rewrites
# contract-group: planner.errors_schema
from std.os import getenv
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    CsvField,
    CsvSchema,
    DataFrame,
    DataType,
    LazyFrame,
    Schema,
    Series,
    col,
    lit,
    scan_csv,
    when,
)
from tests.support.coverage_compare import assert_frame
from tests.support.coverage_generators import offset_layout, chunk_layout


def _error(
    plan: LazyFrame, schema_only: Bool, optimize: Bool, fragment: String
) raises:
    var failed = False
    try:
        if schema_only:
            _ = plan.collect_schema()
        else:
            _ = plan.collect(optimize=optimize, streaming=False, engine="cpu")
    except error:
        if fragment not in String(error):
            raise error
        failed = True
    assert_true(failed, "query must reject the specified invalid contract")


def test_explicit_csv_schema_probes_never_decode_invalid_data_values() raises:
    var path = getenv("COVERAGE_TEST_TMP") + "/schema-with-invalid-data.csv"
    with open(path, "w") as file:
        file.write(
            "i,s,b\nnot-an-integer,not-an-integer,true\n9223372036854775808,17,false\n"
        )
    var schema = CsvSchema(
        [CsvField.int64("i"), CsvField.string("s"), CsvField.bool("b")]
    )
    var source = scan_csv(path, schema)
    var plan = source.select_exprs(
        [
            (col("i") + 1).alias("increment"),
            col("s").cast(DataType.INT64).alias("parsed"),
            when(col("b")).then(col("i")).otherwise(0).alias("chosen"),
        ]
    )
    assert_equal(
        plan.collect_schema(),
        Schema({"increment": "int64", "parsed": "int64", "chosen": "int64"}),
    )
    assert_equal(
        source.group_by("b", maintain_order=True)
        .agg(col("i").sum().alias("total"))
        .collect_schema(),
        Schema({"b": "bool", "total": "int64"}),
    )
    for optimize in [False, True]:
        _error(plan, False, optimize, "i")
    # A schema query still validates field dependencies, rather than silently
    # accepting an invalid plan because its scan produces no rows.
    _error(source.select(col("missing")), True, True, "missing")


def test_binding_errors_are_identical_for_empty_and_populated_plans() raises:
    var source = DataFrame(
        [
            Series("i", Column[Int64]([1, 2])),
            Series("s", Column[String](["1", "2"])),
            Series("b", Column[Bool]([True, False])),
        ]
    )
    for empty in [False, True]:
        var frame = source.clear() if empty else source.copy()
        var plans: List[LazyFrame] = [
            frame.lazy().select(col("missing")),
            frame.lazy().filter(col("missing") > 0),
            frame.lazy().group_by("missing").agg(col("i").sum()),
            frame.lazy().join(
                frame.lazy(), left_on=["missing"], right_on=["i"]
            ),
            frame.lazy().select(
                when(lit(False)).then(col("missing")).otherwise(col("i"))
            ),
        ]
        for plan in plans:
            _error(plan, True, True, "missing")
            for optimize in [False, True]:
                _error(plan, False, optimize, "missing")
        var typed: List[LazyFrame] = [
            frame.lazy().select(col("i") & lit(True)),
            frame.lazy().filter(col("i")),
            frame.lazy().select(when(col("i")).then(1).otherwise(2)),
            frame.lazy().select_exprs(
                [col("i").alias("same"), col("s").alias("same")]
            ),
            frame.lazy().join(frame.lazy(), left_on=["i"], right_on=["s"]),
        ]
        for plan in typed:
            with assert_raises():
                _ = plan.collect_schema()
            for optimize in [False, True]:
                with assert_raises():
                    _ = plan.collect(
                        optimize=optimize, streaming=False, engine="cpu"
                    )


def test_optimizer_preserves_conditional_selected_rows_and_null_poison() raises:
    var source = DataFrame(
        [
            Series(
                "i",
                Column[Int64](
                    [Int64.max, 1, -1, Int64.max], [True, True, True, False]
                ),
            )
        ]
    )
    var expected = DataFrame([Series("v", Column[Int64]([Int64.max, 2, 0]))])
    for layout in range(3):
        var frame = (
            source.copy() if layout
            == 0 else offset_layout(source) if layout
            == 1 else chunk_layout(source)
        )
        var safe = (
            frame.lazy()
            .select(
                when(col("i") == lit(Int64.max))
                .then(col("i"))
                .otherwise(col("i") + 1)
                .alias("v")
            )
            .filter(col("v") >= 0)
        )
        for optimize in [False, True]:
            assert_frame(
                safe.collect(optimize=optimize, streaming=False, engine="cpu"),
                expected,
            )
            var bad = frame.lazy().select(
                when(col("i") == lit(Int64.max))
                .then(col("i") + 1)
                .otherwise(col("i"))
                .alias("v")
            )
            assert_equal(bad.collect_schema(), Schema({"v": "int64"}))
            _error(bad, False, optimize, "overflow")


def test_late_cast_errors_are_preserved_across_materialization_boundaries() raises:
    var source = DataFrame(
        [
            Series("i", Column[Int64]([3, 1, 2, 4])),
            Series("s", Column[String](["3", "1", "2", "invalid-last-row"])),
        ]
    )
    for layout in range(3):
        var frame = (
            source.copy() if layout
            == 0 else offset_layout(source) if layout
            == 1 else chunk_layout(source)
        )
        var parsed = frame.lazy().with_columns(
            col("s").cast(DataType.INT64).alias("parsed")
        )
        var plans: List[LazyFrame] = [
            parsed.sort("i").select(["parsed"]),
            parsed.unique(["parsed"]).select(["parsed"]),
            parsed.group_by("i").agg(col("parsed").sum()),
        ]
        for plan in plans:
            _ = plan.collect_schema()
            for optimize in [False, True]:
                _error(plan, False, optimize, "invalid-last-row")


def test_filter_pushdown_preserves_preceding_arithmetic_errors() raises:
    var source = DataFrame([Series("i", Column[Int64]([1, Int64.max]))])
    var plan = (
        source.lazy()
        .with_columns((col("i") + 1).alias("increment"))
        .filter(col("i") < lit(Int64.max))
    )
    _error(plan, False, False, "overflow")
    var rejected = False
    try:
        _ = plan.collect(optimize=True, streaming=False, engine="cpu")
    except error:
        if "overflow" not in String(error):
            raise error
        rejected = True
    assert_true(
        rejected, "optimizer must preserve an overflow before a later filter"
    )


def test_relational_schema_preserves_key_coalescing_suffixes_and_reduction_types() raises:
    var left = DataFrame(
        [
            Series("left_key", Column[Int64]([1, 2])),
            Series("value", Column[Int32]([3, 4])),
        ]
    )
    var right = DataFrame(
        [
            Series("right_key", Column[Int64]([1, 3])),
            Series("value", Column[String](["x", "y"])),
        ]
    )
    for how in ["inner", "left", "right", "full"]:
        for coalesce in [False, True]:
            var plan = left.lazy().join(
                right.lazy(),
                left_on=["left_key"],
                right_on=["right_key"],
                how=how,
                coalesce=coalesce,
            )
            var expected: Schema = {
                "left_key": "int64",
                "value": "int32",
                "value_right": "string",
            }
            if not coalesce:
                expected = {
                    "left_key": "int64",
                    "value": "int32",
                    "right_key": "int64",
                    "value_right": "string",
                }
            elif how == "right":
                # A coalesced right join keeps the right key.
                expected = {
                    "value": "int32",
                    "right_key": "int64",
                    "value_right": "string",
                }
            assert_equal(plan.collect_schema(), expected)
            var actual = plan.collect(streaming=False, engine="cpu")
            assert_equal(actual.width(), len(expected))
            assert_equal(
                left.clear()
                .lazy()
                .join(
                    right.clear().lazy(),
                    left_on=["left_key"],
                    right_on=["right_key"],
                    how=how,
                    coalesce=coalesce,
                )
                .collect_schema(),
                expected,
            )
    var grouped = (
        left.lazy()
        .group_by("left_key", maintain_order=True)
        .agg(
            [
                col("value").sum().alias("sum"),
                col("value").mean().alias("mean"),
                col("value").count().alias("count"),
            ]
        )
    )
    assert_equal(
        grouped.collect_schema(),
        Schema(
            {
                "left_key": "int64",
                "sum": "int32",
                "mean": "float64",
                "count": "int64",
            }
        ),
    )


def test_row_elimination_preserves_checked_projection_errors() raises:
    var source = DataFrame(
        [
            Series("i", Column[Int64]([1, Int64.max])),
            Series("s", Column[String](["1", "invalid"])),
        ]
    )
    for layout in range(3):
        var frame = (
            source.copy() if layout
            == 0 else offset_layout(source) if layout
            == 1 else chunk_layout(source)
        )
        for expression in [
            (col("i") + 1).alias("v"),
            col("s").cast(DataType.INT64).alias("v"),
        ]:
            var computed = frame.lazy().with_columns(expression)
            var plans: List[LazyFrame] = [
                computed.filter(col("i") == 1),
                computed.filter(lit(False)),
                computed.head(1),
                computed.select(["i"]),
            ]
            for plan in plans:
                for optimize in [False, True]:
                    with assert_raises():
                        _ = plan.collect(
                            optimize=optimize, streaming=False, engine="cpu"
                        )


def test_partial_filter_keeps_the_rows_selected_by_an_earlier_filter() raises:
    var source = DataFrame(
        [
            Series("i", Column[Int64]([1, Int64.max])),
        ]
    )
    var plan = (
        source.lazy()
        .filter(col("i") < lit(Int64.max))
        .filter((col("i") + 1) == 2)
    )
    for optimize in [False, True]:
        assert_frame(
            plan.collect(optimize=optimize, streaming=False, engine="cpu"),
            source.head(1),
        )


def test_splitting_predicates_preserves_errors_in_each_conjunct() raises:
    var source = DataFrame([Series("i", Column[Int64]([1, Int64.max]))])
    for predicate in [
        ((col("i") + 1) == 2) & (col("i") < lit(Int64.max)),
        (col("i") < lit(Int64.max)) & ((col("i") + 1) == 2),
    ]:
        for optimize in [False, True]:
            _error(source.lazy().filter(predicate), False, optimize, "overflow")


def test_key_filter_preserves_aggregate_overflow_in_a_discarded_group() raises:
    var source = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 1])),
            Series("i", Column[Int64]([1, Int64.max, Int64.max])),
        ]
    )
    var plan = (
        source.lazy().group_by("g").agg(col("i").sum()).filter(col("g") == 0)
    )
    for optimize in [False, True]:
        _error(plan, False, optimize, "overflow")


def _filter_below(plan: LazyFrame, step: String) raises -> Bool:
    """Whether the optimized plan filters rows before `step`: no FILTER
    line printed above the step's line (the filter sits under it, or in
    the scan)."""
    var text = plan.explain()
    var at = text.find(step).or_else(-1)
    assert_true(at >= 0, "the plan must hold " + step)
    var filtered = text.find("FILTER").or_else(-1)
    return filtered < 0 or filtered > at


def test_key_filter_moves_below_aggregates_that_cannot_raise_for_their_types() raises:
    """Float arithmetic, float sums and means, and casts into a type holding
    every source value never raise, so dropping a group before
    aggregating it suppresses no error: the key filter moves below the
    aggregate. An integer sum of the same shape stays above it."""
    var source = DataFrame(
        [
            Series("g", Column[Int64]([0, 1, 1])),
            Series("x", Column[Float64]([1.5, 1.0e308, 1.0e308])),
            Series("i", Column[Int32]([1, 2, 3])),
        ]
    )
    var total = (
        (col("x") * 2.0 - col("i").cast(DataType.FLOAT64)).sum().alias("total")
    )
    var plan = (
        source.lazy()
        .group_by("g")
        .agg([total^, col("x").mean().alias("mean")])
        .filter(col("g") == 0)
    )
    assert_true(_filter_below(plan, "GROUP_BY"))
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([0])),
            Series("total", Column[Float64]([2.0])),
            Series("mean", Column[Float64]([1.5])),
        ]
    )
    for optimize in [False, True]:
        assert_frame(
            plan.collect(optimize=optimize, streaming=False, engine="cpu"),
            expected,
        )
    var counted = (
        source.lazy()
        .group_by("g")
        .agg((col("i") * 2).sum().alias("total"))
        .filter(col("g") == 0)
    )
    assert_true(not _filter_below(counted, "GROUP_BY"))


def test_key_filter_moves_below_standard_deviations_and_variances() raises:
    """A standard deviation or variance keeps its running moments in
    floats for integer and float inputs alike, so it never raises:
    the key filter moves below the aggregate and the kept group's values
    stay the same."""
    var source = DataFrame(
        [
            Series("g", Column[Int64]([0, 0, 0, 1, 1])),
            Series("x", Column[Float64]([1.0, 3.0, 5.0, 1.0e308, -1.0e308])),
            Series("i", Column[Int32]([1, 3, 5, Int32.max, Int32.min])),
        ]
    )
    var plan = (
        source.lazy()
        .group_by("g")
        .agg([col("x").std().alias("sd"), col("i").var().alias("v")])
        .filter(col("g") == 0)
    )
    assert_true(_filter_below(plan, "GROUP_BY"))
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([0])),
            Series("sd", Column[Float64]([2.0])),
            Series("v", Column[Float64]([4.0])),
        ]
    )
    for optimize in [False, True]:
        for streaming in [False, True]:
            assert_frame(
                plan.collect(
                    optimize=optimize, streaming=streaming, engine="cpu"
                ),
                expected,
            )


def test_typed_filters_move_but_raising_casts_stay_in_place() raises:
    """A strict cast from Float64 to Float64 is total and the filter using
    it moves below the projection; a strict cast from text to Int64 can
    fail on a row the filter would remove, so that filter stays above."""
    var source = DataFrame(
        [
            Series("x", Column[Float64]([1.0, -2.0])),
            Series("s", Column[String](["1", "invalid"])),
        ]
    )
    var computed = source.lazy().with_columns(
        [
            (col("x") * 3.0).alias("y"),
            col("s").cast(DataType.INT64).alias("n"),
        ]
    )
    var kept = computed.filter(col("x").cast(DataType.FLOAT64) > 0.0)
    for optimize in [False, True]:
        _error(kept, False, optimize, "")
    var floats = (
        source.lazy()
        .with_columns((col("x") * 3.0).alias("y"))
        .filter(col("x").cast(DataType.FLOAT64) > 0.0)
    )
    assert_true(_filter_below(floats, "WITH_COLUMNS"))
    for optimize in [False, True]:
        assert_equal(
            floats.collect(
                optimize=optimize, streaming=False, engine="cpu"
            ).height(),
            1,
        )
