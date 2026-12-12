"""The struct namespace (rename_fields, with_fields, unnest, field(names),
json_encode), str.to_decimal, list.item and list.sample (#1690), eager and
lazy, with Polars' answers."""
# contract-group: expr.nested
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    StructColumn,
    col,
    field,
    lit,
)
from tests.support.coverage_compare import assert_frame


def _both(frame: DataFrame, exprs: List[Expr], expected: DataFrame) raises:
    assert_frame(frame.select_exprs(exprs), expected)
    assert_frame(frame.lazy().select_exprs(exprs).collect(), expected)


def _ints(
    name: String, values: List[Int64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Int64](values.copy(), valid.copy()))


def _texts(
    name: String, values: List[String], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[String](values.copy(), valid.copy()))


def _record_frame() raises -> DataFrame:
    """s: {a: 1, b: "x"}, null, {a: null, b: "z"}; c: 10, 20, 30."""
    var a = _ints("a", [1, 0, 0], [True, True, False])
    var b = _texts("b", ["x", "y", "z"], [True, True, True])
    # Rows 0 and 2 valid.
    var bits: List[UInt8] = [5]
    return DataFrame(
        [
            Series("s", StructColumn([a^, b^], bits^)),
            Series("c", Column[Int64]([10, 20, 30])),
        ]
    )


def test_rename_fields_keeps_values_and_nulls() raises:
    var frame = _record_frame()
    var renamed = frame.select_exprs(
        [col("s").struct().rename_fields(["x", "y"])]
    )
    assert_true(
        renamed.column("s").dtype()
        == DataType.struct(["x", "y"], [DataType.INT64, DataType.STRING])
    )
    # Polars: [{'x': 1, 'y': 'x'}, None, {'x': None, 'y': 'z'}].
    _both(
        frame,
        [col("s").struct().rename_fields(["x", "y"]).struct().unnest()],
        DataFrame(
            [
                _ints("x", [1, 0, 0], [True, False, False]),
                _texts("y", ["x", "", "z"], [True, False, True]),
            ]
        ),
    )
    var series = frame.column("s").struct().rename_fields(["p", "q"])
    assert_equal(series.name(), "s")
    assert_equal(series.dtype().field_names(), ["p", "q"])
    # Polars raises: a different number of fields (1 vs 2).
    with assert_raises(contains="one name per field"):
        _ = frame.select_exprs([col("s").struct().rename_fields(["x"])])


def test_with_fields_adds_and_replaces_fields() raises:
    var frame = _record_frame()
    var changed = (
        col("s")
        .struct()
        .with_fields(
            [
                (field("a") * 2).alias("a"),
                (field("a") + col("c")).alias("d"),
                lit(1).alias("b"),
            ]
        )
    )
    # Polars: [{'a': 2, 'b': 1, 'd': 11}, None, {'a': None, 'b': 1,
    # 'd': None}] (lit(1) is Int32 there, Int64 here).
    _both(
        frame,
        [changed.struct().unnest()],
        DataFrame(
            [
                _ints("a", [2, 0, 0], [True, False, False]),
                _ints("b", [1, 0, 1], [True, False, True]),
                _ints("d", [11, 0, 0], [True, False, False]),
            ]
        ),
    )
    var out = frame.select_exprs([changed.copy()])
    assert_equal(out.columns(), ["s"])
    assert_equal(out.column("s").null_count(), 1)
    # Polars: DuplicateError for two new fields of one name.
    with assert_raises(contains="given twice"):
        _ = frame.select_exprs(
            [
                col("s")
                .struct()
                .with_fields([field("a").alias("q"), field("b").alias("q")])
            ]
        )
    with assert_raises(contains="with_fields"):
        _ = frame.select_exprs([field("a")])
    var series = (
        frame.column("s").struct().with_fields([(field("a") + 1).alias("e")])
    )
    assert_equal(series.dtype().field_names(), ["a", "b", "e"])
    assert_equal(series.struct().field("e").item(0).int64(), Int64(2))


def test_unnest_expands_to_one_output_per_field() raises:
    var frame = _record_frame()
    # Polars: select(s.struct.unnest(), c) -> a [1, null, null],
    # b ["x", null, "z"], c [10, 20, 30].
    var expected = DataFrame(
        [
            _ints("a", [1, 0, 0], [True, False, False]),
            _texts("b", ["x", "", "z"], [True, False, True]),
            Series("c", Column[Int64]([10, 20, 30])),
        ]
    )
    _both(frame, [col("s").struct().unnest(), col("c")], expected)
    assert_frame(
        frame.with_columns(col("s").struct().unnest())
        .drop("s")
        .select("a", "b", "c"),
        expected,
    )
    # Several named fields come in the struct's order (Polars:
    # field(["b", "a"]) -> a, b); name operations apply.
    _both(
        frame,
        [col("s").struct().field(["b", "a"])],
        DataFrame(
            [
                _ints("a", [1, 0, 0], [True, False, False]),
                _texts("b", ["x", "", "z"], [True, False, True]),
            ]
        ),
    )
    _both(
        frame,
        [col("s").struct().unnest().name().suffix("_x")],
        DataFrame(
            [
                _ints("a_x", [1, 0, 0], [True, False, False]),
                _texts("b_x", ["x", "", "z"], [True, False, True]),
            ]
        ),
    )
    with assert_raises(contains="no field named"):
        _ = frame.select_exprs([col("s").struct().field(["a", "zz"])])
    # Later operations apply to every field; a lazy filter can read them.
    var numbers = DataFrame(
        [
            Series(
                "s",
                StructColumn(
                    [
                        Series("a", Column[Int64]([1, 2])),
                        Series("b", Column[Int64]([3, 4])),
                    ]
                ),
            )
        ]
    )
    # Polars: s.struct.unnest() * 2 -> a [2, 4], b [6, 8].
    _both(
        numbers,
        [col("s").struct().unnest() * 2],
        DataFrame(
            [
                Series("a", Column[Int64]([2, 4])),
                Series("b", Column[Int64]([6, 8])),
            ]
        ),
    )
    assert_frame(
        numbers.lazy()
        .select_exprs([col("s").struct().unnest()])
        .filter(col("a") > 1)
        .collect(),
        DataFrame(
            [Series("a", Column[Int64]([2])), Series("b", Column[Int64]([4]))]
        ),
    )
    var unnested = frame.column("s").struct().unnest()
    assert_equal(unnested.columns(), ["a", "b"])
    assert_equal(unnested.column("b").null_count(), 1)


def test_json_encode_nested_null_and_empty_structs() raises:
    var frame = _record_frame()
    # Polars: ['{"a":1,"b":"x"}', 'null', '{"a":null,"b":"z"}'].
    _both(
        frame,
        [col("s").struct().json_encode()],
        DataFrame(
            [
                Series(
                    "s",
                    Column[String](
                        ['{"a":1,"b":"x"}', "null", '{"a":null,"b":"z"}']
                    ),
                )
            ]
        ),
    )
    var first_only: List[UInt8] = [1]
    var inner = Series(
        "n",
        StructColumn([Series("q", Column[Bool]([True, False]))], first_only^),
    )
    var nested = DataFrame(
        [
            Series(
                "s",
                StructColumn(
                    [Series("a", Column[Float64]([1.5, 2.0])), inner^]
                ),
            )
        ]
    )
    # Polars: '{"a":1.5,"n":{"q":true}}', '{"a":2.0,"n":null}'.
    _both(
        nested,
        [col("s").struct().json_encode()],
        DataFrame(
            [
                Series(
                    "s",
                    Column[String](
                        ['{"a":1.5,"n":{"q":true}}', '{"a":2.0,"n":null}']
                    ),
                )
            ]
        ),
    )
    assert_equal(
        nested.column("s").struct().json_encode().item(1).string(),
        '{"a":2.0,"n":null}',
    )
    var no_fields = List[Series]()
    var one_valid: List[UInt8] = [1]
    var empty = DataFrame(
        [Series("e", StructColumn(no_fields^, one_valid^, 2))]
    )
    assert_frame(
        empty.select_exprs([col("e").struct().json_encode()]),
        DataFrame([Series("e", Column[String](["{}", "null"]))]),
    )
    assert_equal(
        empty.select_exprs([col("e").struct().rename_fields([])])
        .column("e")
        .null_count(),
        1,
    )
    with assert_raises(contains="struct expression"):
        _ = frame.select_exprs([col("c").struct().json_encode()])


def _decimals(
    name: String, raw: List[Int128], valid: List[Bool], scale: Int
) raises -> Series:
    return Series(name, Column[Int128](raw.copy(), valid.copy())).with_dtype(
        DataType.decimal(38, scale)
    )


def test_str_to_decimal_parses_or_nulls_and_raises_on_overflow() raises:
    var frame = DataFrame(
        [
            _texts(
                "s",
                ["40.12", "1.236", "abc", "", "1e2", "-.5", "2.125", " 3"],
                [True, True, True, False, True, True, True, True],
            )
        ]
    )
    # Polars str.to_decimal(scale=2): 40.12, 1.24, null, null, 100.00,
    # -0.50, 2.12 (half to even), null; Decimal(38, 2).
    _both(
        frame,
        [col("s").str().to_decimal(scale=2)],
        DataFrame(
            [
                _decimals(
                    "s",
                    [4012, 124, 0, 0, 10000, -50, 212, 0],
                    [True, True, False, False, True, True, True, False],
                    2,
                )
            ]
        ),
    )
    var series = frame.column("s").str().to_decimal(scale=0)
    assert_true(series.dtype() == DataType.decimal(38, 0))
    assert_equal(series.null_count(), 3)
    # A number past 38 digits raises with its text (Polars gives null).
    var big = DataFrame([_texts("s", ["1", "1e36"], [True, True])])
    with assert_raises(contains="'1e36'"):
        _ = big.select_exprs([col("s").str().to_decimal(scale=2)])
    with assert_raises(contains="scale"):
        _ = frame.select_exprs([col("s").str().to_decimal(scale=39)])


def _lists() raises -> DataFrame:
    """l: [1], [null], null, [2, 3], []."""
    var child = Series(
        "item", Column[Int64]([1, 0, 2, 3], [True, False, True, True])
    )
    var offsets: List[Int64] = [0, 1, 2, 2, 4, 4]
    # Every row but row 2 valid.
    var bits: List[UInt8] = [27]
    return DataFrame([Series("l", ListColumn(offsets^, child^, bits^))])


def test_list_item_takes_the_one_element() raises:
    var frame = _lists()
    var single = frame.head(3)
    # Polars: [[1], [None], None].list.item() -> [1, None, None].
    _both(
        single,
        [col("l").list().item()],
        DataFrame([_ints("l", [1, 0, 0], [True, False, False])]),
    )
    # Polars raises for [2, 3] ("expected a single value, got 2").
    with assert_raises(contains="found 2"):
        _ = frame.select_exprs([col("l").list().item()])
    var empty = frame.slice(4, 1)
    with assert_raises(contains="allow_empty"):
        _ = empty.select_exprs([col("l").list().item()])
    # Polars: item(allow_empty=True) of [] -> None.
    _both(
        empty,
        [col("l").list().item(allow_empty=True)],
        DataFrame([_ints("l", [0], [False])]),
    )
    assert_equal(single.column("l").list().item().item(0).int64(), Int64(1))


def test_list_sample_draws_from_each_list() raises:
    var child = Series("item", Column[Int64]([1, 2, 3, 4, 5, 6]))
    var offsets: List[Int64] = [0, 3, 5, 5, 6]
    var bits: List[UInt8] = [11]
    var frame = DataFrame([Series("l", ListColumn(offsets^, child^, bits^))])
    # The whole list, in order, without shuffling.
    _both(
        frame,
        [col("l").list().sample(fraction=1.0)],
        frame.copy(),
    )
    var seeded = col("l").list().sample(1, seed=7)
    var first = frame.select_exprs([seeded.copy()])
    var again = frame.lazy().select_exprs([seeded.copy()]).collect()
    assert_frame(first, again)
    var lengths = first.select_exprs([col("l").list().len()])
    assert_frame(
        lengths,
        DataFrame([_ints("l", [1, 1, 0, 1], [True, True, False, True])]),
    )
    # Every drawn element comes from its own row.
    var drawn = first.column("l")
    var value = drawn.item(0).list().get(0).int64()
    assert_true(value >= 1 and value <= 3)
    value = drawn.item(1).list().get(0).int64()
    assert_true(value == 4 or value == 5)
    assert_equal(drawn.item(3).list().get(0).int64(), Int64(6))
    var replaced = frame.select_exprs(
        [col("l").list().sample(5, with_replacement=True, seed=1).list().len()]
    )
    assert_equal(replaced.item(0, "l").int64(), Int64(5))
    # Polars raises: a larger sample than the population without
    # replacement.
    with assert_raises(contains="larger sample"):
        _ = frame.select_exprs([col("l").list().sample(3)])
    with assert_raises(contains="not both"):
        _ = frame.select_exprs([col("l").list().sample(1, fraction=0.5)])
    var series = frame.column("l").list().sample(fraction=1.0, shuffle=True)
    assert_frame(
        DataFrame([series.copy()]).select_exprs([col("l").list().sort()]),
        frame.select_exprs([col("l").list().sort()]),
    )
