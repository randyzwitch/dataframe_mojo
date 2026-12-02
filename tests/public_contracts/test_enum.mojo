"""Enum is a categorical whose categories are fixed when the type is made:
values sort in the declared order, a value outside the categories raises,
and the cat() namespace reads codes and labels, eager and lazy."""
# contract-group: types.enum
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    ArrowArray,
    ArrowSchema,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    concat,
    export_arrow_series,
    import_arrow_series,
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
        assert_equal(codes.item(0, "hi").uint8(), 3)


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
        assert_true(out.column("codes").dtype() == DataType.UINT8)
        assert_equal(out.item(0, "codes").uint8(), 1)
        assert_equal(out.item(2, "codes").uint8(), 3)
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
        assert_true(out.column("codes").dtype() == DataType.UINT8)
        assert_equal(out.item(0, "codes").uint8(), 3)
        assert_true(out.item(1, "codes").is_null())
        assert_equal(out.item(2, "codes").uint8(), 0)
        assert_equal(out.item(0, "chars").int64(), 2)
        assert_true(out.item(1, "chars").is_null())
        assert_true(out.item(0, "x").bool())


def _int(frame: DataFrame, row: Int, name: String) raises -> Int64:
    """A code or sum at any integer width, read as Int64."""
    return frame.column(name).cast(DataType.INT64).get(row).int64()


def _numbered(count: Int) raises -> DataType:
    var labels = List[String](capacity=count)
    for i in range(count):
        labels.append(String(i))
    return DataType.enum(labels)


def test_enum_code_width_follows_category_count() raises:
    # Polars 2 (`to_physical()`) and DuckDB (`enum_code`) give the same
    # widths: UInt8 below 256 categories, UInt16 below 65,536, else UInt32.
    var counts: List[Int] = [1, 255, 256, 257, 65535, 65536]
    var widths: List[DataType] = [
        DataType.UINT8,
        DataType.UINT8,
        DataType.UINT16,
        DataType.UINT16,
        DataType.UINT16,
        DataType.UINT32,
    ]
    for k in range(len(counts)):
        var dtype = _numbered(counts[k])
        assert_true(dtype.code_type() == widths[k])
        var last = String(counts[k] - 1)
        var labels = DataFrame([Series("s", Column[String](["0", last]))])
        for lazy in [False, True]:
            var out = _run(
                labels,
                [col("s").cast(dtype).cat().physical().alias("p")],
                lazy,
            )
            assert_true(out.column("p").dtype() == widths[k])
            assert_equal(_int(out, 0, "p"), 0)
            assert_equal(_int(out, 1, "p"), Int64(counts[k] - 1))
            # A column stored as the enum reads the same way.
            var stored = labels.with_columns([col("s").cast(dtype)])
            var read = _run(
                stored, [col("s").cat().physical().alias("p")], lazy
            )
            assert_true(read.column("p").dtype() == widths[k])
            assert_equal(_int(read, 1, "p"), Int64(counts[k] - 1))
    # A categorical's dictionary can grow, so its codes stay UInt32.
    assert_true(DataType.CATEGORICAL.code_type() == DataType.UINT32)


def test_enum_codes_in_arithmetic() raises:
    # Polars 2 answers: p + i8 = [-1, 2, 5, 4, 7] and p + u8 = [2, 3, 6, 4,
    # 8]. Polars types p + u8 as UInt8 and p + i8 as Int16; here a mix of
    # signs computes in Int64, as DuckDB does for UTINYINT + TINYINT.
    var frame = _frame().hstack(
        [
            Series("i", Column[Int8]([-2, 2, 2, 3, 5])),
            Series("u", Column[UInt8]([1, 3, 3, 3, 6])),
        ]
    )
    var signed: List[Int64] = [-1, 2, 5, 4, 7]
    var unsigned: List[Int64] = [2, 3, 6, 4, 8]
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                (col("size").cat().physical() + col("i")).alias("si"),
                (col("size").cat().physical() + col("u")).alias("su"),
            ],
            lazy,
        )
        assert_true(out.column("si").dtype() == DataType.INT64)
        assert_true(out.column("su").dtype() == DataType.UINT8)
        for r in range(5):
            assert_equal(_int(out, r, "si"), signed[r])
            assert_equal(_int(out, r, "su"), unsigned[r])


def test_enum_arrow_round_trip_keeps_labels_and_codes() raises:
    var frame = _frame()
    var array = ArrowArray()
    var schema = ArrowSchema()
    export_arrow_series(frame.column("size"), array, schema)
    var back = import_arrow_series(array, schema)
    # Arrow has no enum marker, so the import is a categorical with the
    # same dictionary and codes (Polars' from_arrow also gives Categorical).
    assert_true(back.dtype().is_categorical())
    assert_true(not back.dtype().is_enum())
    var imported = DataFrame([back.copy()])
    for lazy in [False, True]:
        var out = _run(
            imported,
            [
                col("size").alias("label"),
                col("size").cat().physical().alias("cat_codes"),
                col("size").cast(_sizes()).cat().physical().alias("codes"),
            ],
            lazy,
        )
        assert_true(out.column("cat_codes").dtype() == DataType.UINT32)
        assert_true(out.column("codes").dtype() == DataType.UINT8)
        var labels: List[String] = ["M", "S", "XL", "M", "L"]
        var codes: List[Int64] = [1, 0, 3, 1, 2]
        for r in range(5):
            assert_equal(out.item(r, "label").string(), labels[r])
            assert_equal(_int(out, r, "codes"), codes[r])
            assert_equal(_int(out, r, "cat_codes"), codes[r])
