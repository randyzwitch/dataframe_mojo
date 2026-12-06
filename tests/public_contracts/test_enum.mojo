"""Enum is a categorical whose categories are fixed when the type is made:
values sort in the declared order, a value outside the categories raises,
and the cat() namespace reads codes and labels, eager and lazy."""
# contract-group: types.enum
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import Pointer
from std.os import getenv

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
    element,
    export_arrow_series,
    import_arrow_series,
    lit,
    max_horizontal,
    min_horizontal,
    scan_parquet,
    when,
    write_parquet,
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
        # Extrema follow the declared order too, and stay the enum.
        var low = _run(frame, [col("size").min()], lazy)
        assert_true(low.column("size").dtype() == _sizes())
        assert_equal(low.item(0, "size").string(), "S")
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


def test_enum_equality_reads_labels() raises:
    var frame = _frame()
    for lazy in [False, True]:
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


def _format_of(schema: ArrowSchema) -> String:
    """The first byte of a schema's format string."""
    var at = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=schema.format)
    return chr(Int(at[]))


def _counted(count: Int) -> Column[Int64]:
    var values = List[Int64](capacity=count)
    for i in range(count):
        values.append(Int64(i))
    return Column[Int64](values^)


def _values(frame: DataFrame, name: String) raises -> String:
    """A column's values joined by spaces, "-" for null."""
    var out = List[String]()
    for r in range(frame.height()):
        var value = frame.item(r, name)
        if value.is_null():
            out.append("-")
        else:
            out.append(String(value))
    return String(" ").join(out)


def _ordered() raises -> DataFrame:
    """Two enum columns with nulls, the rows in two chunks."""
    var mask: List[Bool] = [True, True, False, True, True, True]
    var other: List[Bool] = [True, True, True, False, True, True]
    var frame = DataFrame(
        [
            Series("s", Column[String](["M", "XL", "S", "S", "L", "M"], mask)),
            Series("t", Column[String](["L", "L", "M", "S", "S", "M"], other)),
            Series("text", Column[String](["L", "S", "M", "S", "S", "S"])),
            Series("small", Column[String](["S", "S", "M", "S", "M", "S"])),
            Series("g", Column[Int64]([1, 1, 1, 2, 2, 2])),
            Series("v", Column[Int64]([1, 2, 3, 4, 5, 6])),
        ]
    ).with_columns(
        [
            col("s").cast(_sizes()),
            col("t").cast(_sizes()),
            col("small").cast(DataType.enum(["S", "M"])),
        ]
    )
    return concat([frame.slice(0, 2), frame.slice(2, 4)])


def _check(frame: DataFrame, e: Expr, expected: String, dtype: DataType) raises:
    for lazy in [False, True]:
        var out = _run(frame, [e.alias("x")], lazy)
        assert_equal(_values(out, "x"), expected)
        assert_true(out.column("x").dtype() == dtype)
    var plain = (
        frame.lazy().select_exprs([e.alias("x")]).collect(optimize=False)
    )
    assert_equal(_values(plain, "x"), expected)


def test_enum_ordered_comparisons() raises:
    var f = _ordered()
    var s = col("s")
    var flag = DataType.BOOL
    _check(f, s < "L", "true false - true false true", flag)
    _check(f, lit("L") < s, "false true - false false false", flag)
    _check(f, s >= col("t"), "false true - - true true", flag)
    _check(f, s < col("text"), "true false - false false false", flag)
    _check(
        f,
        s.is_between(lit("M"), lit("L")),
        "true false - false true true",
        flag,
    )
    _check(f, s.shift(1) < s, "- true - - true false", flag)
    _check(f, s < s.max(), "true false - true true true", flag)
    _check(f, s == s.max(), "false true - false false false", flag)
    _check(f, s == "Q", "false false - false false false", flag)
    for lazy in [False, True]:
        with assert_raises(contains="categories"):
            _ = _run(f, [s < "Q"], lazy)
        with assert_raises(contains="different categories"):
            _ = _run(f, [s < col("small")], lazy)
        with assert_raises(contains="cannot order"):
            _ = _run(f, [s < col("v")], lazy)
        var kept = (
            f.lazy().filter(s >= "L").collect() if lazy else f.filter(s >= "L")
        )
        assert_equal(_values(kept, "v"), "2 5")


def test_enum_extrema_keep_the_enum() raises:
    var f = _ordered()
    var s = col("s")
    var e = _sizes()
    _check(f, s.min(), "S", e)
    _check(f, s.max(), "XL", e)
    _check(f, s.max().over("g"), "XL XL XL L L L", e)
    _check(f, s.cum_max(), "M XL - XL XL XL", e)
    _check(f, s.cum_min(), "M M - S S S", e)
    _check(f, max_horizontal([s.copy(), col("t")]), "L XL M S L M", e)
    _check(f, min_horizontal([s.copy(), col("t")]), "M L M S S M", e)
    _check(f, s.top_k(2), "XL L", e)
    _check(f, s.bottom_k(2), "S M", e)
    _check(f, s.sort(), "- S M M L XL", e)
    _check(f, s.filter(col("v") > 3).max(), "L", e)
    _check(f, s.fill_null("S").max(), "XL", e)
    _check(
        f,
        when(col("v") > 2).then(s.copy()).otherwise(col("t")).max(),
        "L",
        e,
    )
    _check(f, col("text").cast(e).max(), "L", e)


def test_enum_ranks_and_sort_keys() raises:
    var f = _ordered()
    var s = col("s")
    for lazy in [False, True]:
        var out = _run(
            f,
            [s.arg_max().alias("hi"), s.arg_min().alias("lo")],
            lazy,
        )
        assert_equal(_int(out, 0, "hi"), 1)
        assert_equal(_int(out, 0, "lo"), 3)
        var ranks = _run(f, [s.rank("min").alias("r")], lazy)
        assert_equal(_values(ranks, "r"), "2 5 - 1 4 2")
        var by = _run(f, [col("v").sort_by("s")], lazy)
        assert_equal(_values(by, "v"), "3 4 1 6 5 2")
        var two = _run(f, [col("v").sort_by(["s", "g"])], lazy)
        assert_equal(_values(two, "v"), "3 4 1 6 5 2")
        var best = _run(f, [col("v").max_by("s")], lazy)
        assert_equal(_values(best, "v"), "2")


def test_enum_order_in_groups() raises:
    var f = _ordered()
    var s = col("s")
    var aggs: List[Expr] = [
        s.max().alias("hi"),
        s.min().alias("lo"),
        s.arg_max().alias("at"),
        (s < "L").sum().alias("below"),
        s.max().eq("XL").alias("xl"),
    ]
    for lazy in [False, True]:
        var out = (
            f.lazy()
            .group_by("g", maintain_order=True)
            .agg(aggs)
            .collect() if lazy else f.group_by("g", maintain_order=True)
            .agg(aggs)
        )
        assert_true(out.column("hi").dtype() == _sizes())
        assert_equal(_values(out, "hi"), "XL L")
        assert_equal(_values(out, "lo"), "M S")
        assert_equal(_values(out, "at"), "1 1")
        assert_equal(_values(out, "below"), "1 2")
        assert_equal(_values(out, "xl"), "true false")


def test_enum_order_at_every_code_width() raises:
    # As text, "9" is the largest label and "10" comes before "2".
    for count in [200, 300, 70000]:
        var dtype = _numbered(count)
        var last = String(count - 1)
        var f = DataFrame(
            [Series("s", Column[String](["9", last, "10", "2"]))]
        ).with_columns([col("s").cast(dtype)])
        _check(f, col("s").max(), last, dtype)
        _check(f, col("s").min(), "2", dtype)
        _check(f, col("s") < "10", "true false false true", DataType.BOOL)
        _check(
            f, col("s").cum_max(), "9 " + last + " " + last + " " + last, dtype
        )


def test_enum_filter_over_a_parquet_scan() raises:
    # The file's statistics order the labels as text, where "S" is the
    # largest of S, M and L.
    var path = getenv("COVERAGE_TEST_TMP") + "/enum-order.parquet"
    var strings = DataFrame(
        [
            Series("s", Column[String](["S", "M", "L", "M"])),
            Series("v", Column[Int64]([1, 2, 3, 4])),
        ]
    )
    write_parquet(strings, path)
    var typed = scan_parquet(path).with_columns([col("s").cast(_sizes())])
    for optimize in [False, True]:
        var above = typed.filter(col("s") > "S").collect(optimize=optimize)
        assert_equal(_values(above, "v"), "2 3 4")
        var below = typed.filter(col("s") < "L").collect(optimize=optimize)
        assert_equal(_values(below, "v"), "1 2 4")
        var top = typed.select(col("s").max()).collect(optimize=optimize)
        assert_equal(_values(top, "s"), "L")


def test_enum_order_in_pivots_and_lists() raises:
    # Polars 2.1 gives every answer here.
    var e = _sizes()
    var f = _ordered()
    for lazy in [False, True]:
        for function in ["max", "min"]:
            var wide = (
                f.lazy()
                .pivot(
                    "g",
                    on_columns=["1", "2"],
                    index=["small"],
                    values="s",
                    aggregate_function=function,
                )
                .collect() if lazy else f.pivot(
                    "g",
                    index=["small"],
                    values="s",
                    aggregate_function=function,
                )
            )
            assert_true(wide.column("1").dtype() == e)
            var largest = function == "max"
            assert_equal(_values(wide, "1"), "XL -" if largest else "M -")
            assert_equal(_values(wide, "2"), "M L" if largest else "S L")
    var lists = f.group_by("g", maintain_order=True).agg(
        [col("s").cast(DataType.STRING).implode().alias("l")]
    )
    lists = lists.with_columns([col("l").cast(DataType.list(e))])
    var l = col("l").list()
    _check(lists, l.max(), "XL L", e)
    _check(lists, l.min(), "M S", e)
    _check(lists, l.agg(element().max()), "XL L", e)
    _check(lists, l.eval(element().min()).list().get(0), "M S", e)
    _check(
        lists, l.eval(element() < "L").list().get(0), "true true", DataType.BOOL
    )
    _check(lists, l.get(0) < "L", "true true", DataType.BOOL)
    _check(f, col("s").implode().list().max(), "XL", e)
    _check(f, col("s").implode().list().min(), "S", e)
    # Lists of strings order alphabetically.
    _check(
        lists,
        col("l").cast(DataType.list(DataType.STRING)).list().min(),
        "M L",
        DataType.STRING,
    )


def test_enum_codes_are_stored_narrow() raises:
    var frame = _ordered()
    assert_true(frame.column("s").dtype().physical() == DataType.UINT8)
    var array = ArrowArray()
    var schema = ArrowSchema()
    export_arrow_series(frame.column("s").rechunk(), array, schema)
    # Arrow's format for an index of 8 unsigned bits.
    assert_equal(_format_of(schema), "C")
    var back = import_arrow_series(array, schema)
    assert_equal(_values(DataFrame([back.copy()]), "s"), "M XL - S L M")
    # Codes of two bytes group, sort, join, filter and compare as labels do.
    var labels = List[String]()
    var rows = List[String]()
    for i in range(300):
        labels.append("v" + String(299 - i))
        rows.append("v" + String((i * 7) % 300))
    var wide = DataType.enum(labels)
    var f = DataFrame(
        [Series("e", Column[String](rows^)), Series("i", _counted(300))]
    ).with_columns([col("e").cast(wide)])
    assert_true(f.column("e").dtype().physical() == DataType.UINT16)
    for lazy in [False, True]:
        var sorted = f.lazy().sort("e").collect() if lazy else f.sort("e")
        assert_equal(sorted.item(0, "e").string(), "v299")
        assert_equal(sorted.item(299, "e").string(), "v0")
        var kept = _run(f, [(col("e") == "v7").sum().alias("n")], lazy)
        assert_equal(_int(kept, 0, "n"), 1)
    var both = f.join(f.select_exprs([col("e"), col("i").alias("j")]), on="e")
    assert_equal(both.height(), 300)
    assert_equal(f.group_by("e").agg(col("i").sum()).height(), 300)


def test_enum_meets_a_categorical_of_the_same_values() raises:
    # The same labels in the same order, stored at two widths.
    var text = DataFrame(
        [
            Series("k", Column[String](["S", "M", "L", "XL", "M"])),
            Series("v", Column[Int64]([1, 2, 3, 4, 5])),
        ]
    )
    var cat = text.with_columns([col("k").cast(DataType.CATEGORICAL)])
    var sized = text.with_columns([col("k").cast(_sizes())])
    for lazy in [False, True]:
        var joined = (
            sized.lazy()
            .join(cat.lazy(), on="k")
            .collect() if lazy else sized.join(cat, on="k")
        )
        assert_equal(joined.height(), 7)
        var same = (
            cat.lazy()
            .join(sized.lazy(), on="k")
            .collect() if lazy else cat.join(sized, on="k")
        )
        assert_equal(same.height(), 7)
    var moved = sized.column("k").cast(DataType.CATEGORICAL)
    assert_true(moved.dtype().physical() == DataType.UINT32)
    assert_equal(moved.get(3).string(), "XL")
    var turned = sized.column("k").cast(DataType.enum(["XL", "L", "M", "S"]))
    assert_equal(turned.get(0).string(), "S")


def test_enum_file_round_trips() raises:
    var frame = _ordered().select(["s", "v"])
    var path = getenv("COVERAGE_TEST_TMP") + "/enum-narrow.parquet"
    write_parquet(frame, path)
    var back = scan_parquet(path).collect()
    assert_equal(_values(back, "s"), "M XL - S L M")


def test_implode_keeps_the_enum() raises:
    # Polars 2.1 gives every answer here: an imploded enum or categorical
    # column is a list of it, grouped or not, and explodes back to it.
    var e = _sizes()
    var f = _ordered()
    var lists = DataType.list(e)
    for lazy in [False, True]:
        var whole = _run(f, [col("s").implode()], lazy)
        assert_true(whole.column("s").dtype() == lists)
        var back = whole.explode("s")
        assert_true(back.column("s").dtype() == e)
        assert_equal(_values(back, "s"), "M XL - S L M")
        var grouped = (
            f.lazy()
            .group_by("g", maintain_order=True)
            .agg([col("s").implode(), col("text").implode()])
            .collect() if lazy else f.group_by("g", maintain_order=True)
            .agg([col("s").implode(), col("text").implode()])
        )
        assert_true(grouped.column("s").dtype() == lists)
        assert_equal(_values(grouped.explode("s"), "s"), "M XL - S L M")
        # The same column read as its labels elsewhere in the query.
        var both = _run(
            f,
            [
                col("s").implode(),
                col("s").str().len_chars().sum().alias("n"),
            ],
            lazy,
        )
        assert_true(both.column("s").dtype() == lists)
        assert_equal(_values(both, "n"), "6")
        var empty = _run(f.filter(col("v") > 10), [col("s").implode()], lazy)
        assert_true(empty.column("s").dtype() == lists)
    var cat = f.with_columns([col("text").cast(DataType.CATEGORICAL)])
    var grouped = cat.group_by("g", maintain_order=True).agg(
        [col("text").implode()]
    )
    assert_true(
        grouped.column("text").dtype() == DataType.list(DataType.CATEGORICAL)
    )
    assert_equal(_values(grouped.explode("text"), "text"), "L S M S S S")
