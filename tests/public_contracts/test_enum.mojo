"""Enum is a categorical whose categories are fixed when the type is made:
values sort in the declared order, a value outside the categories raises,
and the cat() namespace reads codes and labels, eager and lazy."""
# contract-group: types.enum
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    concat,
    lit,
)


def _sizes() raises -> DataType:
    return DataType.enum(["S", "M", "L", "XL"])


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series(
                "size",
                Column[String](["M", "S", "XL", "M", "L"]),
            ),
            Series("v", Column[Int64]([1, 2, 3, 4, 5])),
        ]
    ).with_columns([col("size").cast(_sizes())])


def _run(frame: DataFrame, exprs: List[Expr], lazy: Bool) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


def test_enum_dtype_identity() raises:
    var sizes = _sizes()
    assert_true(sizes.is_enum())
    assert_true(sizes.is_categorical())
    assert_equal(sizes.name(), 'enum["S","M","L","XL"]')
    assert_equal(sizes.short_name(), "enum")
    assert_true(DataType.parse(sizes.name()) == sizes)
    assert_true(sizes == DataType.enum(["S", "M", "L", "XL"]))
    assert_true(sizes != DataType.enum(["XL", "L", "M", "S"]))
    assert_true(not DataType.CATEGORICAL.is_enum())
    var categories = sizes.categories()
    assert_equal(len(categories), 4)
    assert_equal(categories[3], "XL")
    with assert_raises(contains="unique"):
        _ = DataType.enum(["a", "a"])
    assert_true(DataType.list(sizes).inner() == sizes)


def test_enum_cast_rejects_values_outside_the_categories() raises:
    var frame = DataFrame([Series("s", Column[String](["S", "Q", "M"]))])
    for lazy in [False, True]:
        with assert_raises(contains="categories"):
            _ = _run(frame, [col("s").cast(_sizes())], lazy)
        var loose = _run(frame, [col("s").cast(_sizes(), strict=False)], lazy)
        assert_true(loose.column("s").dtype() == _sizes())
        assert_equal(loose.item(0, "s").string(), "S")
        assert_true(loose.item(1, "s").is_null())
        assert_equal(loose.item(2, "s").string(), "M")


def test_enum_sorts_in_declared_order() raises:
    var frame = _frame()
    assert_true(frame.column("size").dtype() == _sizes())
    for lazy in [False, True]:
        var sorted = (
            frame.lazy().sort("size").collect() if lazy else frame.sort("size")
        )
        var expected: List[String] = ["S", "M", "M", "L", "XL"]
        for i in range(5):
            assert_equal(sorted.item(i, "size").string(), expected[i])
        var down = (
            frame.lazy()
            .sort("size", descending=True)
            .collect() if lazy else frame.sort("size", descending=True)
        )
        assert_equal(down.item(0, "size").string(), "XL")
        # Inside an expression an enum is read as its labels, so ordering
        # them is refused until expressions carry enum codes; the codes
        # order as declared.
        with assert_raises(contains="enum"):
            _ = _run(frame, [col("size").min()], lazy)
        var codes = _run(
            frame, [col("size").cat().physical().max().alias("hi")], lazy
        )
        assert_equal(codes.item(0, "hi").uint32(), 3)


def test_enum_groups_joins_and_concat() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var grouped = (
            frame.lazy()
            .group_by("size")
            .agg(col("v").sum())
            .sort("size")
            .collect() if lazy else frame.group_by("size")
            .agg(col("v").sum())
            .sort("size")
        )
        assert_true(grouped.column("size").dtype() == _sizes())
        assert_equal(grouped.height(), 4)
        assert_equal(grouped.item(0, "size").string(), "S")
        assert_equal(grouped.item(1, "v").int64(), 5)
    var more = DataFrame(
        [Series("size", Column[String](["XL", "S"]))]
    ).with_columns([col("size").cast(_sizes())])
    var stacked = concat([frame.select(["size"]), more.copy()])
    assert_true(stacked.column("size").dtype() == _sizes())
    assert_equal(stacked.height(), 7)
    var other = DataFrame([Series("size", Column[String](["S"]))]).with_columns(
        [col("size").cast(DataType.enum(["S", "M"]))]
    )
    with assert_raises(contains="different categories"):
        _ = concat([frame.select(["size"]), other.copy()])
    var joined = frame.join(more, on="size")
    assert_equal(joined.height(), 2)


def test_enum_and_categorical_casts() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("size").cast(DataType.STRING).alias("text"),
                col("size").cast(DataType.CATEGORICAL).alias("cat"),
            ],
            lazy,
        )
        assert_true(out.column("text").dtype() == DataType.STRING)
        assert_equal(out.item(2, "text").string(), "XL")
        assert_true(out.column("cat").dtype().is_categorical())
        assert_true(not out.column("cat").dtype().is_enum())


def test_cat_namespace() raises:
    var frame = _frame().with_columns(
        [
            col("size")
            .cast(DataType.STRING)
            .cast(DataType.CATEGORICAL)
            .alias("c")
        ]
    )
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("size").cat().physical().alias("codes"),
                col("size").cat().len_bytes().alias("bytes"),
                col("size").cat().len_chars().alias("chars"),
                col("size").cat().starts_with("X").alias("x"),
                col("size").cat().ends_with("L").alias("l"),
                col("size").cat().slice(0, 1).alias("first"),
                col("c").cat().physical().alias("cat_codes"),
            ],
            lazy,
        )
        assert_true(out.column("codes").dtype() == DataType.UINT32)
        assert_equal(out.item(0, "codes").uint32(), 1)
        assert_equal(out.item(2, "codes").uint32(), 3)
        assert_equal(out.item(2, "bytes").int64(), 2)
        assert_equal(out.item(2, "chars").int64(), 2)
        assert_true(out.item(2, "x").bool())
        assert_true(not out.item(0, "x").bool())
        assert_true(out.item(4, "l").bool())
        assert_equal(out.item(2, "first").string(), "X")
        assert_true(out.column("cat_codes").dtype() == DataType.UINT32)
        with assert_raises(contains="categorical"):
            _ = _run(frame, [col("v").cat().physical()], lazy)


def test_enum_ordered_comparisons_raise_until_supported() raises:
    var frame = _frame()
    for lazy in [False, True]:
        with assert_raises(contains="enum"):
            _ = _run(frame, [(col("size") < lit("L")).alias("x")], lazy)
        var equal = _run(frame, [(col("size") == lit("M")).alias("m")], lazy)
        assert_true(equal.item(0, "m").bool())
        assert_true(not equal.item(1, "m").bool())


def test_cat_namespace_on_computed_enums() raises:
    # An enum made inside the expression, not read from a column.
    var frame = DataFrame([Series("s", Column[String](["XL", "Q", "S"]))])
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("s")
                .cast(_sizes(), strict=False)
                .cat()
                .physical()
                .alias("codes"),
                col("s")
                .cast(_sizes(), strict=False)
                .cat()
                .len_chars()
                .alias("chars"),
                col("s")
                .cast(_sizes(), strict=False)
                .cat()
                .starts_with("X")
                .alias("x"),
            ],
            lazy,
        )
        assert_equal(out.item(0, "codes").uint32(), 3)
        assert_true(out.item(1, "codes").is_null())
        assert_equal(out.item(2, "codes").uint32(), 0)
        assert_equal(out.item(0, "chars").int64(), 2)
        assert_true(out.item(1, "chars").is_null())
        assert_true(out.item(0, "x").bool())
