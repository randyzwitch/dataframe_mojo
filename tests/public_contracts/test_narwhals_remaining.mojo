"""Narwhals names, last part (#1700): str.to_time, the struct namespace,
Series.is_close, column helpers and the Arrow aliases, eager and lazy,
with Polars' answers."""
# contract-group: api.narwhals
# contract-group: expr.nested
# contract-group: expr.temporal
# contract-group: io.arrow
from std.utils.numerics import nan
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import (
    ArrowArray,
    ArrowSchema,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    as_struct,
    col,
    from_arrow,
    generate_temporary_column_name,
    is_ordered_categorical,
    lit,
)
from tests.support.coverage_compare import assert_frame


def _both(frame: DataFrame, exprs: List[Expr], expected: DataFrame) raises:
    assert_frame(frame.select_exprs(exprs), expected)
    assert_frame(frame.lazy().select_exprs(exprs).collect(), expected)


def _times(
    name: String, nanos: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](nanos.copy(), valid.copy())).with_dtype(DataType.TIME)


def test_str_to_time_infers_iso_or_reads_format() raises:
    var frame = DataFrame(
        [
            Series(
                "s",
                Column[String](
                    ["10:20:30", "01:02:03.5", ""], [True, True, False]
                ),
            ),
            Series("m", Column[String](["10:20", "01:02", "23:59"])),
            Series("h", Column[String](["10h20", "01h02", "00h00"])),
        ]
    )
    # Polars: str.to_time() -> 10:20:30, 01:02:03.500, null; "10:20" ->
    # 10:20:00; to_time("%Hh%M") -> 10:20:00, 01:02:00, 00:00:00.
    var second = Int64(1_000_000_000)
    var expected = DataFrame(
        [
            _times(
                "s",
                [37230 * second, 3723 * second + second // 2, 0],
                [True, True, False],
            ),
            _times(
                "m",
                [37200 * second, 3720 * second, 86340 * second],
                [True, True, True],
            ),
            _times("h", [37200 * second, 3720 * second, 0], [True, True, True]),
        ]
    )
    _both(
        frame,
        [
            col("s").str().to_time(),
            col("m").str().to_time(),
            col("h").str().to_time("%Hh%M"),
        ],
        expected,
    )
    assert_frame(
        DataFrame([frame.column("h").str().to_time("%Hh%M")]),
        DataFrame([expected.column("h")]),
    )
    with assert_raises():
        _ = frame.select_exprs([col("h").str().to_time()])


def test_struct_namespace_reads_one_field() raises:
    var frame = DataFrame(
        [
            Series("a", Column[Int64]([1, 0, 3], [True, False, True])),
            Series("s", Column[String](["x", "y", ""], [True, True, False])),
        ]
    ).select_exprs([as_struct([col("a"), col("s")]).alias("r")])
    # Polars: pl.col("r").struct.field("s") -> "x", "y", null, named "s".
    var expected = DataFrame(
        [Series("s", Column[String](["x", "y", ""], [True, True, False]))]
    )
    _both(frame, [col("r").struct().field("s")], expected)
    assert_frame(
        DataFrame([frame.column("r").struct().field("s")]), expected
    )
    var a = frame.column("r").struct().field("a")
    assert_equal(a.name(), "a")
    assert_equal(a.dtype(), DataType.INT64)
    assert_equal(a.null_count(), 1)
    with assert_raises():
        _ = frame.select_exprs([col("r").struct().field("missing")])


def test_series_is_close_pairs_rows_or_takes_a_number() raises:
    var missing = nan[DType.float64]()
    var a = Series(
        "a", Column[Float64]([1.0, 2.0, missing, 0.0], [True, True, True, False])
    )
    var b = Series("b", Column[Float64]([1.0000000001, 2.1, missing, 1.0]))
    # Polars: a.is_close(b) -> [T, F, F, null]; nans_equal -> [T, F, T,
    # null]; rel_tol=0.1 -> [T, T, F, null]; a.is_close(2.0, abs_tol=0.2)
    # -> [F, T, F, null].
    var valid: List[Bool] = [True, True, True, False]
    assert_frame(
        DataFrame([a.is_close(b)]),
        DataFrame(
            [Series("a", Column[Bool]([True, False, False, False], valid))]
        ),
    )
    assert_frame(
        DataFrame([a.is_close(b, nans_equal=True)]),
        DataFrame(
            [Series("a", Column[Bool]([True, False, True, False], valid))]
        ),
    )
    assert_frame(
        DataFrame([a.is_close(b, rel_tol=0.1)]),
        DataFrame(
            [Series("a", Column[Bool]([True, True, False, False], valid))]
        ),
    )
    assert_frame(
        DataFrame([a.is_close(2.0, abs_tol=0.2)]),
        DataFrame(
            [Series("a", Column[Bool]([False, True, False, False], valid))]
        ),
    )
    with assert_raises():
        _ = a.is_close(b.slice(0, 2))


def test_generate_temporary_column_name_avoids_given_names() raises:
    var columns: List[String] = ["a", "b"]
    var name = generate_temporary_column_name(8, columns)
    assert_true(name.startswith("nw"))
    assert_equal(name.byte_length(), 2 + 14)
    assert_false(name in columns)
    var other = generate_temporary_column_name(4, columns, prefix="tmp_")
    assert_true(other.startswith("tmp_"))
    assert_equal(other.byte_length(), 4 + 6)
    # One byte or fewer leaves only the prefix, which is taken.
    var taken: List[String] = ["nw"]
    with assert_raises():
        _ = generate_temporary_column_name(1, taken)


def test_is_ordered_categorical_is_true_for_enums_only() raises:
    var labels = Series("s", Column[String](["b", "a", "b"]))
    assert_true(
        is_ordered_categorical(labels.cast(DataType.enum(["b", "a"])))
    )
    assert_false(is_ordered_categorical(labels.cast(DataType.CATEGORICAL)))
    assert_false(is_ordered_categorical(labels))
    assert_false(
        is_ordered_categorical(Series("i", Column[Int64]([1, 2, 3])))
    )


def test_arrow_aliases_round_trip_frames_and_series() raises:
    var frame = DataFrame(
        [
            Series("a", Column[Int64]([1, 0, 3], [True, False, True])),
            Series("s", Column[String](["x", "y", "z"])),
        ]
    )
    var array = ArrowArray()
    var schema = ArrowSchema()
    frame.to_arrow(array, schema)
    assert_frame(from_arrow(array, schema), frame)
    var array2 = ArrowArray()
    var schema2 = ArrowSchema()
    frame.to_arrow(array2, schema2)
    assert_frame(DataFrame.from_arrow(array2, schema2, copy=False), frame)
    var series_array = ArrowArray()
    var series_schema = ArrowSchema()
    frame.column("s").to_arrow(series_array, series_schema)
    var back = Series.from_arrow("t", series_array, series_schema)
    assert_equal(back.name(), "t")
    assert_frame(
        DataFrame([back^]), DataFrame([frame.column("s").rename("t")])
    )
