"""The bin() namespace reads Binary values as raw bytes: predicates, sizes,
slices, single bytes and hex/base64 text, the same eager and lazy."""
# contract-group: types.bin
# contract-group: expr.text_binary
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Expr, Series, col


def _frame() raises -> DataFrame:
    var words = DataFrame(
        [
            Series(
                "b",
                Column[String](
                    ["hello", "", "x", "abab"], [True, True, False, True]
                ),
            )
        ]
    )
    return words.with_columns([col("b").cast(DataType.BINARY)])


def _run(frame: DataFrame, exprs: List[Expr], lazy: Bool) raises -> DataFrame:
    if lazy:
        return frame.lazy().select_exprs(exprs).collect()
    return frame.select_exprs(exprs)


def _bytes(frame: DataFrame, row: Int, name: String) raises -> List[UInt8]:
    return frame.item(row, name).bytes()


def test_bin_predicates_and_size() raises:
    var frame = _frame()
    var ll: List[UInt8] = [108, 108]
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("b").bin().contains(ll).alias("has_ll"),
                col("b").bin().contains("ba").alias("has_ba"),
                col("b").bin().starts_with("he").alias("starts"),
                col("b").bin().ends_with("ab").alias("ends"),
                col("b").bin().size().alias("size"),
                col("b").bin().size("kb").alias("kb"),
            ],
            lazy,
        )
        assert_true(out.item(0, "has_ll").bool())
        assert_true(not out.item(3, "has_ll").bool())
        assert_true(out.item(3, "has_ba").bool())
        assert_true(out.item(2, "has_ba").is_null())
        assert_true(out.item(0, "starts").bool())
        assert_true(not out.item(1, "starts").bool())
        assert_true(out.item(3, "ends").bool())
        assert_true(out.column("size").dtype() == DataType.UINT32)
        assert_equal(out.item(0, "size").uint32(), 5)
        assert_equal(out.item(1, "size").uint32(), 0)
        assert_true(out.item(2, "size").is_null())
        assert_true(out.column("kb").dtype() == DataType.FLOAT64)
        assert_equal(out.item(0, "kb").float64(), 5.0 / 1024.0)
        with assert_raises(contains="unit"):
            _ = _run(frame, [col("b").bin().size("bits")], lazy)
        with assert_raises(contains="binary"):
            _ = _run(frame, [col("b").cast(DataType.STRING).bin().size()], lazy)


def test_bin_slices_and_bytes() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("b").bin().slice(1, 2).alias("mid"),
                col("b").bin().slice(-2).alias("end"),
                col("b").bin().head(2).alias("head"),
                col("b").bin().tail(3).alias("tail"),
                col("b").bin().get(1, null_on_oob=True).alias("second"),
                col("b").bin().get(-1, null_on_oob=True).alias("last"),
            ],
            lazy,
        )
        assert_true(out.column("mid").dtype() == DataType.BINARY)
        var mid: List[UInt8] = [101, 108]
        assert_equal(_bytes(out, 0, "mid"), mid)
        var tail2: List[UInt8] = [108, 111]
        assert_equal(_bytes(out, 0, "end"), tail2)
        var head: List[UInt8] = [104, 101]
        assert_equal(_bytes(out, 0, "head"), head)
        var tail3: List[UInt8] = [98, 97, 98]
        assert_equal(_bytes(out, 3, "tail"), tail3)
        assert_equal(len(_bytes(out, 1, "mid")), 0)
        assert_true(out.column("second").dtype() == DataType.UINT8)
        assert_equal(out.item(0, "second").uint8(), 101)
        assert_true(out.item(1, "second").is_null())
        assert_equal(out.item(3, "last").uint8(), 98)
        with assert_raises(contains="out of bounds"):
            _ = _run(frame, [col("b").bin().get(10)], lazy)


def test_bin_slice_window_starting_before_the_value_keeps_its_end() raises:
    # A window that starts before the value is clipped there, not shifted:
    # slice(-2, 1) of "b" covers [-1, 0) and is empty.
    var frame = DataFrame(
        [Series("s", Column[String](["", "b", "abc", "abcde"]))]
    ).with_columns([col("s").cast(DataType.BINARY)])
    var offsets: List[Int] = [-2, -5, -5, -5, -1, 1, 7, -7, -3]
    var lengths: List[Int] = [1, 2, 4, -1, 5, -1, 1, 9, 0]
    var expected: List[List[String]] = [
        ["", "", "b", "d"],
        ["", "", "", "ab"],
        ["", "", "ab", "abcd"],
        ["", "b", "abc", "abcde"],
        ["", "b", "c", "e"],
        ["", "", "bc", "bcde"],
        ["", "", "", ""],
        ["", "b", "abc", "abcde"],
        ["", "", "", ""],
    ]
    for lazy in [False, True]:
        for k in range(len(offsets)):
            var out = _run(
                frame,
                [col("s").bin().slice(offsets[k], lengths[k]).alias("x")],
                lazy,
            )
            for row in range(4):
                var want = List[UInt8](expected[k][row].as_bytes())
                assert_equal(_bytes(out, row, "x"), want)


def test_bin_encode_and_decode() raises:
    var frame = _frame()
    for lazy in [False, True]:
        var out = _run(
            frame,
            [
                col("b").bin().encode("hex").alias("hex"),
                col("b").bin().encode("base64").alias("b64"),
                col("b")
                .bin()
                .encode("hex")
                .cast(DataType.BINARY)
                .bin()
                .decode("hex")
                .alias("round"),
            ],
            lazy,
        )
        assert_true(out.column("hex").dtype() == DataType.STRING)
        assert_equal(out.item(0, "hex").string(), "68656c6c6f")
        assert_equal(out.item(1, "hex").string(), "")
        assert_true(out.item(2, "hex").is_null())
        assert_equal(out.item(0, "b64").string(), "aGVsbG8=")
        var hello: List[UInt8] = [104, 101, 108, 108, 111]
        assert_equal(_bytes(out, 0, "round"), hello)
        with assert_raises(contains="encoding"):
            _ = _run(frame, [col("b").bin().decode("hex")], lazy)
        var loose = _run(
            frame, [col("b").bin().decode("hex", strict=False)], lazy
        )
        assert_true(loose.item(0, "b").is_null())
        assert_equal(len(_bytes(loose, 1, "b")), 0)
        with assert_raises(contains="encoding"):
            _ = _run(frame, [col("b").bin().encode("utf8")], lazy)
