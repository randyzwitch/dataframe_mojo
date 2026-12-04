"""Remaining decimal conversions preserve values, masks, errors and cold caches."""
# contract-group: types.cast
# contract-group: expr.chunk_windows
# contract-group: expr.decimal_conversions
from std.memory import ArcPointer
from std.utils.numerics import inf, nan
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    BoolColumn,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    StringColumn,
    col,
    lit,
    when,
)
from dataframe.decimal import pow10
from dataframe.kernels.cast import cast_series
from tests.support.coverage_compare import assert_frame


def _pieces(input: Series) raises -> Series:
    var parts = List[Series]()
    parts.append(input.slice(0, 0))
    var at = 0
    for size in [1, 2, 0, 3, len(input)]:
        var count = min(size, len(input) - at)
        parts.append(input.slice(at, count))
        at += count
    assert_equal(at, len(input))
    return Series._from_chunks(parts)


def _numbers[
    D: DType
](values: List[Scalar[D]], valid: List[Bool]) raises -> Series:
    var raw = List[Scalar[D]](length=13, fill=Scalar[D](0))
    raw.extend(values.copy())
    var flags = List[Bool](length=13, fill=True)
    flags.extend(valid.copy())
    comptime if D == DType.bool:
        var bits = List[Bool]()
        for value in raw:
            bits.append(Bool(value))
        var parent = Series("x", BoolColumn(bits, flags.copy()))
        return _pieces(parent.slice(13, len(values)))
    else:
        var parent = Series("x", Column[Scalar[D]](raw^, flags.copy()))
        return _pieces(parent.slice(13, len(values)))


def _texts(values: List[String], valid: List[Bool]) raises -> Series:
    var raw = List[String](length=13, fill="prefix")
    raw.extend(values.copy())
    var flags = List[Bool](length=13, fill=True)
    flags.extend(valid.copy())
    var parent = Series("x", StringColumn(raw.copy(), flags.copy()))
    return _pieces(parent.slice(13, len(values)))


def _decimal_typed[
    D: DType
](raw: List[Int128], valid: List[Bool], dtype: DataType) raises -> Series:
    var values = List[Scalar[D]]()
    for value in raw:
        values.append(value.cast[D]())
    return _numbers[D](values, valid).with_dtype(dtype)


def _decimal(
    width: Int, precision: Int, scale: Int, raw: List[Int128], valid: List[Bool]
) raises -> Series:
    var dtype = DataType.decimal(precision, scale, width)
    if width == 32:
        return _decimal_typed[DType.int32](raw, valid, dtype)
    if width == 64:
        return _decimal_typed[DType.int64](raw, valid, dtype)
    return _decimal_typed[DType.int128](raw, valid, dtype)


def _check_decimal(
    actual: Series, dtype: DataType, raw: List[Int128], valid: List[Bool]
) raises:
    assert_equal(actual.name(), "x")
    assert_true(actual.dtype() == dtype)
    assert_equal(len(actual), len(raw))
    assert_true(not Bool(actual._field_metadata))
    var flat = actual.rechunk()
    for row in range(len(raw)):
        assert_equal(flat._decimal_valid(row), valid[row])
        # Generic decimal destinations initialize ignored/invalid rows to0.
        assert_equal(flat._decimal_raw(row), raw[row])


def _error(input: Series, target: DataType, mask: List[Bool]) raises -> String:
    try:
        _ = cast_series(input, target, True, 37, mask)
    except error:
        return String(error)
    raise Error("Expected a strict cast rejection")


def _decimal_name(width: Int, precision: Int, scale: Int) -> String:
    return (
        ("decimal[" if width == 128 else "decimal" + String(width) + "[")
        + String(precision)
        + ","
        + String(scale)
        + "]"
    )


def test_decimal_rescale_all_width_pairs_ties_growth_and_precision() raises:
    var raw: List[Int128] = [
        1245,
        1255,
        -1245,
        -1255,
        995,
        1005,
        999995,
        7777777,
        7777,
    ]
    var valid: List[Bool] = [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
    ]
    for source_width in [32, 64, 128]:
        for target_width in [32, 64, 128]:
            var source = _decimal(source_width, 7, 3, raw, valid)
            var target = DataType.decimal(6, 2, target_width)
            _check_decimal(
                source.cast(target),
                target,
                [124, 126, -124, -126, 100, 100, 100000, 0, 778],
                valid,
            )
            assert_equal(
                source._chunked.value()[].cache[].state.load(), Int64(0)
            )
            var grown = DataType.decimal(8, 4, target_width)
            _check_decimal(
                source.cast(grown),
                grown,
                [12450, 12550, -12450, -12550, 9950, 10050, 9999950, 0, 77770],
                valid,
            )
            assert_equal(
                source._chunked.value()[].cache[].state.load(), Int64(0)
            )
        var tight = DataType.decimal(5, 2, source_width)
        _check_decimal(
            _decimal(source_width, 7, 3, raw, valid).cast(tight, strict=False),
            tight,
            [124, 126, -124, -126, 100, 100, 0, 0, 778],
            [True, True, True, True, True, True, False, False, True],
        )
        assert_equal(
            _error(_decimal(source_width, 7, 3, raw, valid), tight, []),
            "cast from "
            + _decimal_name(source_width, 7, 3)
            + " to "
            + _decimal_name(source_width, 5, 2)
            + " failed at row 43 for value '999.995': value exceeds decimal precision 5",
        )


def test_integer_boolean_and_uint64_sources_keep_decimal_exactness() raises:
    for width in [32, 64, 128]:
        var target = DataType.decimal(7, 2, width)
        var integers = _numbers[DType.int64](
            [0, 7, -3, 42, 99], [True, True, False, True, True]
        )
        _check_decimal(
            integers.cast(target),
            target,
            [0, 700, 0, 4200, 9900],
            [True, True, False, True, True],
        )
        assert_equal(integers._chunked.value()[].cache[].state.load(), Int64(0))
        var booleans = _numbers[DType.bool](
            [False, True, True, False, True],
            [True, True, False, True, True],
        )
        _check_decimal(
            booleans.cast(target),
            target,
            [0, 100, 0, 0, 100],
            [True, True, False, True, True],
        )
        assert_equal(booleans._chunked.value()[].cache[].state.load(), Int64(0))
        var whole = DataType.decimal(9, 0, width)
        _check_decimal(
            _numbers[DType.uint64]([0, 9007199, 3], [True, True, False]).cast(
                whole
            ),
            whole,
            [0, 9007199, 0],
            [True, True, False],
        )
    var large: List[UInt64] = [UInt64(9007199254740993), UInt64.max, UInt64(7)]
    var wide = DataType.decimal(20, 0, 128)
    var result = _numbers[DType.uint64](large, [True, True, False]).cast(wide)
    _check_decimal(
        result,
        wide,
        [Int128(9007199254740993), UInt64.max.cast[DType.int128](), 0],
        [True, True, False],
    )
    assert_frame(
        DataFrame([result.cast(DataType.UINT64)]),
        DataFrame(
            [Series("x", Column[UInt64](large.copy(), [True, True, False]))]
        ),
    )


def test_float_sources_round_and_string_sources_keep_text_parser_rules() raises:
    for width in [32, 64, 128]:
        var target = DataType.decimal(6, 2, width)
        var valid: List[Bool] = [True, True, True, False, True]
        var wants: List[Int128] = [125, -250, 125, 0, 0]
        var accepted: List[Bool] = [True, True, True, False, True]
        var floats = _numbers[DType.float32](
            [1.25, -2.5, 0.125, 7.0, 0.0], valid
        )
        # Floats and text both round to the scale (0.125 is a tie and goes
        # to even, 0.12; "1.250" is exactly 1.25).
        var float_wants: List[Int128] = [125, -250, 12, 0, 0]
        var float_accepted: List[Bool] = [True, True, True, False, True]
        _check_decimal(
            floats.cast(target, strict=False),
            target,
            float_wants,
            float_accepted,
        )
        assert_equal(floats._chunked.value()[].cache[].state.load(), Int64(0))
        _check_decimal(
            _numbers[DType.float64]([1.25, -2.5, 0.125, 7.0, 0.0], valid).cast(
                target, strict=False
            ),
            target,
            float_wants,
            float_accepted,
        )
        var text = _texts(["+1.25", "-2.50", "1.250", "bad", "0"], valid)
        _check_decimal(
            text.cast(target, strict=False),
            target,
            wants,
            accepted,
        )
        assert_equal(text._chunked.value()[].cache[].state.load(), Int64(0))
        assert_equal(
            _error(
                _texts(["+1.25", "-2.50", "1.2.5", "bad", "0"], valid),
                target,
                [],
            ),
            "cast from string to "
            + _decimal_name(width, 6, 2)
            + " failed at row 39 for value '1.2.5': invalid decimal value"
            " '1.2.5'",
        )


def test_decimal_integer_boolean_float32_and_string_destinations() raises:
    for width in [32, 64, 128]:
        var source = _decimal(
            width,
            7,
            1,
            [5, 15, 25, -5, -15, -25, 19, 12345, 1275],
            [True, True, True, True, True, True, True, False, True],
        )
        assert_frame(
            DataFrame([source.cast(DataType.INT64)]),
            DataFrame(
                [
                    Series(
                        "x",
                        Column[Int64](
                            [0, 2, 2, 0, -2, -2, 2, 0, 128],
                            [
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                False,
                                True,
                            ],
                        ),
                    )
                ]
            ),
        )
        assert_frame(
            DataFrame([source.cast(DataType.INT8, strict=False)]),
            DataFrame(
                [
                    Series(
                        "x",
                        Column[Int8](
                            [0, 2, 2, 0, -2, -2, 2, 0, 0],
                            [
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                False,
                                False,
                            ],
                        ),
                    )
                ]
            ),
        )
        assert_frame(
            DataFrame([source.cast(DataType.UINT64, strict=False)]),
            DataFrame(
                [
                    Series(
                        "x",
                        Column[UInt64](
                            [0, 2, 2, 0, 0, 0, 2, 0, 128],
                            [
                                True,
                                True,
                                True,
                                True,
                                False,
                                False,
                                True,
                                False,
                                True,
                            ],
                        ),
                    )
                ]
            ),
        )
        assert_frame(
            DataFrame([source.cast(DataType.BOOL)]),
            DataFrame(
                [
                    Series(
                        "x",
                        BoolColumn(
                            [
                                False,
                                True,
                                True,
                                False,
                                True,
                                True,
                                True,
                                False,
                                True,
                            ],
                            [
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                False,
                                True,
                            ],
                        ),
                    )
                ]
            ),
        )
        var floats = source.cast(DataType.FLOAT32)
        assert_frame(
            DataFrame([floats.copy()]),
            DataFrame(
                [
                    Series(
                        "x",
                        Column[Float32](
                            [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 1.9, 0.0, 127.5],
                            [
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                False,
                                True,
                            ],
                        ),
                    )
                ]
            ),
        )
        var flat = floats.rechunk()
        assert_equal(flat._data[Column[Float32]]._get(7), Float32(0))
        var strings = source.cast(DataType.STRING)
        assert_frame(
            DataFrame([strings.copy()]),
            DataFrame(
                [
                    Series(
                        "x",
                        StringColumn(
                            [
                                "0.5",
                                "1.5",
                                "2.5",
                                "-0.5",
                                "-1.5",
                                "-2.5",
                                "1.9",
                                "",
                                "127.5",
                            ],
                            [
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                True,
                                False,
                                True,
                            ],
                        ),
                    )
                ]
            ),
        )
        assert_equal(strings.rechunk()._data[StringColumn]._byte_length(7), 0)
        assert_equal(
            _error(source, DataType.INT8, []),
            "cast from "
            + _decimal_name(width, 7, 1)
            + " to int8 failed at row 45 for value '127.5': out of int8 range",
        )


def test_decimal_conversion_masks_and_first_global_observed_error() raises:
    for width in [32, 64, 128]:
        var source = _texts(
            ["1.25", "bad", "2.50", "3.00", "bad", "4.00", "bad"],
            [True, True, True, False, True, True, False],
        )
        var target = DataType.decimal(6, 2, width)
        _check_decimal(
            cast_series(
                source,
                target,
                True,
                37,
                [True, False, True, True, False, True, True],
            ),
            target,
            [125, 0, 250, 0, 0, 400, 0],
            [True, False, True, False, False, True, False],
        )
        _check_decimal(
            cast_series(
                source,
                target,
                True,
                37,
                [False, False, False, False, False, False, False],
            ),
            target,
            [0, 0, 0, 0, 0, 0, 0],
            [False, False, False, False, False, False, False],
        )
        for size in [0, 1, 6, 8]:
            assert_equal(
                _error(source, target, List[Bool](length=size, fill=False)),
                "cast from string to "
                + _decimal_name(width, 6, 2)
                + " failed at row 38 for value 'bad': invalid decimal value 'bad'",
            )
        assert_equal(
            _error(source, target, [True, False, True, True, True, True, True]),
            "cast from string to "
            + _decimal_name(width, 6, 2)
            + " failed at row 41 for value 'bad': invalid decimal value 'bad'",
        )


def _owned_result(width: Int, warm: Bool, text: Bool) raises -> Series:
    var source = _decimal(
        width,
        7,
        2,
        [150, 250, 7777777, -250, 350],
        [True, True, False, True, True],
    )
    var metadata: List[UInt8] = [1, 0, 0, 0, 1, 0, 0, 0, 107, 1, 0, 0, 0, 118]
    source._field_metadata = ArcPointer(metadata^)
    if warm:
        var prepared = source.rechunk()
        _ = prepared^
    var result = source.cast(
        DataType.STRING if text else DataType.decimal(7, 1, width)
    )
    assert_true(not Bool(result._field_metadata))
    if warm:
        assert_equal(source._chunked.value()[].cache[].state.load(), Int64(2))
    else:
        assert_equal(source._chunked.value()[].cache[].state.load(), Int64(0))
    return result^


def test_decimal_conversion_owns_outputs_and_keeps_ready_and_physical_fallbacks() raises:
    for width in [32, 64, 128]:
        for warm in [False, True]:
            var result = _owned_result(width, warm, False)
            var noise = List[Int64](length=4096, fill=999999)
            assert_equal(noise[0], Int64(999999))
            _check_decimal(
                result,
                DataType.decimal(7, 1, width),
                [15, 25, 0, -25, 35],
                [True, True, False, True, True],
            )
            var text = _owned_result(width, warm, True)
            assert_frame(
                DataFrame([text.copy()]),
                DataFrame(
                    [
                        Series(
                            "x",
                            StringColumn(
                                ["1.50", "2.50", "", "-2.50", "3.50"],
                                [True, True, False, True, True],
                            ),
                        )
                    ]
                ),
            )
        var source = _decimal(width, 7, 2, [150, 250, 350], [True, True, True])
        var cached = _decimal(width, 7, 2, [350, -450], [False, True]).rechunk()
        source._chunked.value()[].cache[].merged = cached._data.copy()
        source._chunked.value()[].cache[].state.store(2)
        assert_frame(
            DataFrame([source.cast(DataType.INT64)]),
            DataFrame([Series("x", Column[Int64]([0, -4], [False, True]))]),
        )
        assert_equal(source._chunked.value()[].cache[].state.load(), Int64(2))
    var physical = Series("x", Column[Int64]([150, 250, -250]))
    var tagged = Series("x", physical._data.copy(), DataType.decimal(5, 2, 32))
    assert_frame(
        DataFrame([_pieces(tagged).cast(DataType.INT64)]),
        DataFrame([Series("x", Column[Int64]([2, 2, -2]))]),
    )


def test_decimal_conversion_public_conditions_suppress_only_unobserved_rows() raises:
    for width in [32, 64, 128]:
        for batch in [1, 3, 64]:
            var target = DataType.decimal(6, 2, width)
            var text = DataFrame(
                [
                    _texts(
                        ["1.25", "bad", "2.50", "bad"], [True, True, True, True]
                    ),
                    Series(
                        "take",
                        BoolColumn(
                            [True, True, True, False], [True, False, True, True]
                        ),
                    ),
                ]
            )
            var parsed = (
                text.lazy()
                .select(
                    when(col("take"))
                    .then(col("x").cast(target))
                    .otherwise(lit("0.00").cast(target))
                    .alias("x")
                )
                .collect(engine="cpu", batch_size=batch)
            )
            _check_decimal(
                parsed.column("x"),
                target,
                [125, 0, 250, 0],
                [True, True, True, True],
            )
            var numbers = DataFrame(
                [
                    _decimal(
                        width,
                        5,
                        1,
                        [15, 1275, -25, 1285],
                        [True, True, True, True],
                    ),
                    Series(
                        "take",
                        BoolColumn(
                            [True, True, True, False], [True, False, True, True]
                        ),
                    ),
                ]
            )
            var narrow = (
                numbers.lazy()
                .select(
                    when(col("take"))
                    .then(col("x").cast(DataType.INT8))
                    .otherwise(lit(Int8(0)))
                    .alias("x")
                )
                .collect(engine="cpu", batch_size=batch)
            )
            assert_frame(
                narrow, DataFrame([Series("x", Column[Int8]([2, 0, -2, 0]))])
            )


def test_decimal_conversion_empty_scalar_identity_and_float64_control() raises:
    for width in [32, 64, 128]:
        var target = DataType.decimal(6, 2, width)
        _check_decimal(_texts([], []).cast(target), target, [], [])
        _check_decimal(
            _texts(["-1.25"], [True]).cast(target), target, [-125], [True]
        )
        var scalar = _decimal(width, 6, 2, [125], [False])
        var identity = scalar.cast(scalar.dtype())
        assert_true(identity.dtype() == scalar.dtype())
        assert_equal(identity.rechunk()._decimal_raw(0), Int128(125))
        assert_true(not identity.rechunk()._decimal_valid(0))
        var source = _decimal(width, 6, 1, [15, 25, 7777], [True, False, True])
        var special = cast_series(
            source, DataType.FLOAT64, False, 37, [False, False, False]
        )
        var flat = special.rechunk()
        assert_equal(flat._data[Column[Float64]]._get(1), Float64(2.5))
        assert_frame(
            DataFrame([special.copy()]),
            DataFrame(
                [
                    Series(
                        "x",
                        Column[Float64]([1.5, 2.5, 777.7], [True, False, True]),
                    )
                ]
            ),
        )


def _integer_decimal_bitmap_result[
    W: DType
](
    actual: Series, target: DataType, expected: List[Int128], valid: List[Bool]
) raises:
    assert_equal(actual.dtype(), target)
    assert_equal(actual.name(), "x")
    var flat = actual.rechunk()
    ref column = flat._data[Column[Scalar[W]]]
    assert_equal(column._offset, 0)
    assert_equal(len(column), len(expected))
    var all_valid = True
    for row in range(len(valid)):
        all_valid = all_valid and valid[row]
        assert_equal(column._valid(row), valid[row])
        assert_equal(column._get(row).cast[DType.int128](), expected[row])
    if all_valid:
        assert_equal(len(column._bits[]), 0)
    else:
        assert_equal(len(column._bits[]), (len(valid) + 7) // 8)
        for byte in range(len(column._bits[])):
            var wanted = UInt8(0)
            for bit in range(8):
                var row = byte * 8 + bit
                if row < len(valid) and valid[row]:
                    wanted |= UInt8(1) << UInt8(bit)
            assert_equal(column._bits[][byte], wanted)


def _integer_decimal_bitmap_source[
    S: DType
](n: Int, prefix: Int, first_cut: Int, pattern: Int) raises -> Series:
    var raw = List[Scalar[S]](length=prefix, fill=Scalar[S](0))
    var valid = List[Bool](length=prefix, fill=True)
    for row in range(n):
        var present = (
            pattern < 2 or pattern == 4 or (pattern == 2 and row % 3 != 1)
        )
        var value = row % (10 if pattern < 2 else 11)
        raw.append(Scalar[S](value) if present else Scalar[S].max)
        valid.append(present)
    var parent = Series(
        "x", Column[Scalar[S]](raw.copy())
    ) if pattern == 0 else Series(
        "x", Column[Scalar[S]](raw.copy(), valid.copy())
    )
    var visible = parent.slice(prefix, n)
    var parts = List[Series]()
    parts.append(visible.slice(0, 0))
    var at = min(first_cut, n)
    parts.append(visible.slice(0, at))
    var second = min(3, n - at)
    parts.append(visible.slice(at, second))
    at += second
    parts.append(visible.slice(at, n - at))
    parts.append(visible.slice(n, 0))
    return Series._from_chunks(parts)


def _integer_decimal_bitmap_cases[S: DType](source_name: String) raises:
    for n in [0, 1, 7, 8, 9, 63, 64, 65]:
        for layout in range(8):
            for pattern in range(4):
                var source = _integer_decimal_bitmap_source[S](
                    n, layout, layout + 1, pattern
                )
                var expected = List[Int128]()
                var valid = List[Bool]()
                for row in range(n):
                    var present = (
                        pattern < 2
                        or pattern == 4
                        or (pattern == 2 and row % 3 != 1)
                    )
                    var value = row % (10 if pattern < 2 else 11)
                    var accepted = present and value < 10
                    valid.append(accepted)
                    expected.append(Int128(value * 10) if accepted else 0)
                for width in [32, 64, 128]:
                    var target = DataType.decimal(2, 1, width)
                    var result = source.cast(target, strict=False)
                    if width == 32:
                        _integer_decimal_bitmap_result[DType.int32](
                            result, target, expected, valid
                        )
                    elif width == 64:
                        _integer_decimal_bitmap_result[DType.int64](
                            result, target, expected, valid
                        )
                    else:
                        _integer_decimal_bitmap_result[DType.int128](
                            result, target, expected, valid
                        )
                    if source._chunked:
                        assert_equal(
                            source._chunked.value()[].cache[].state.load(),
                            Int64(0),
                        )
    # Row10 is in a later physical chunk; preserve caller offset37 and
    # original integer spelling rather than the scaled value100.
    var strict_source = _integer_decimal_bitmap_source[S](11, 7, 3, 4)
    for width in [32, 64, 128]:
        assert_equal(
            _error(strict_source, DataType.decimal(2, 1, width), []),
            "cast from "
            + source_name
            + " to "
            + _decimal_name(width, 2, 1)
            + " failed at row 47 for value '10': value exceeds decimal precision 2",
        )
        assert_equal(
            strict_source._chunked.value()[].cache[].state.load(), Int64(0)
        )


def test_integer_decimal_byte_groups_preserve_raw_bits_and_tail_padding() raises:
    _integer_decimal_bitmap_cases[DType.int8]("int8")
    _integer_decimal_bitmap_cases[DType.int16]("int16")
    _integer_decimal_bitmap_cases[DType.int32]("int32")
    _integer_decimal_bitmap_cases[DType.int64]("int64")
    _integer_decimal_bitmap_cases[DType.uint8]("uint8")
    _integer_decimal_bitmap_cases[DType.uint16]("uint16")
    _integer_decimal_bitmap_cases[DType.uint32]("uint32")
    _integer_decimal_bitmap_cases[DType.uint64]("uint64")


# Float-to-decimal answers at decimal[38,s] for s = 0..38, one list per source
# value (null where the result needs more than 38 digits). Checked against
# DuckDB 2.0 (`CAST(x::DOUBLE AS DECIMAL(38,s))::VARCHAR`) and Polars 2.0:
# every cell matches Polars; DuckDB rounds exact ties away from zero, so it
# differs on the three exact ties in these lists (0.333251953125 at scale 11,
# 1000.5 at scale 0 and -123456.7890625 at scale 6), where this cast rounds
# half to even like scale-reducing decimal casts. Narrower precisions keep the same
# digits and become null once they reach 10**precision.
comptime _NULL = Int128.min


def _FLOAT16_GRID() -> List[List[Int128]]:
    return [
        # -2.69921875
        [
            -3,
            -27,
            -270,
            -2699,
            -26992,
            -269922,
            -2699219,
            -26992188,
            -269921875,
            -2699218750,
            -26992187500,
            -269921875000,
            -2699218750000,
            -26992187500000,
            -269921875000000,
            -2699218750000000,
            -26992187500000000,
            -269921875000000000,
            -2699218750000000000,
            -26992187500000002048,
            -269921874999999987712,
            -2699218749999999877120,
            -26992187500000001916928,
            -269921874999999977226240,
            -2699218749999999839371264,
            -26992187500000003762421760,
            -269921875000000011854413824,
            -2699218749999999843666231296,
            -26992187499999998436662312960,
            -269921874999999975570530107392,
            -2699218750000000107549021962240,
            -26992187499999997697790499094528,
            -269921875000000013006702009909248,
            -2699218749999999841836643947380736,
            -26992187499999998418366439473807360,
            -269921874999999993407036431592849408,
            -2699218750000000007857340610766700544,
            -26992187499999998897981785390255702016,
            _NULL,
        ],
        # 0.333251953125
        [
            0,
            3,
            33,
            333,
            3333,
            33325,
            333252,
            3332520,
            33325195,
            333251953,
            3332519531,
            33325195312,
            333251953125,
            3332519531250,
            33325195312500,
            333251953125000,
            3332519531250000,
            33325195312500000,
            333251953125000000,
            3332519531249999872,
            33325195312499998720,
            333251953125000019968,
            3332519531250000068608,
            33325195312499995443200,
            333251953124999987986432,
            3332519531250000416735232,
            33325195312499999872385024,
            333251953125000015903719424,
            3332519531249999609281380352,
            33325195312499998291837059072,
            333251953124999974122277568512,
            3332519531249999881960264040448,
            33325195312500001071402454089728,
            333251953125000010714024540897280,
            3332519531249999530679493105549312,
            33325195312500001071402454089728000,
            333251953124999992267280467187728384,
            3332519531250000070246757261553696768,
            33325195312499998341284331180714360832,
        ],
        # 1000.5
        [
            1000,
            10005,
            100050,
            1000500,
            10005000,
            100050000,
            1000500000,
            10005000000,
            100050000000,
            1000500000000,
            10005000000000,
            100050000000000,
            1000500000000000,
            10005000000000000,
            100050000000000000,
            1000500000000000000,
            10005000000000000000,
            100050000000000000000,
            1000500000000000000000,
            10005000000000000786432,
            100049999999999999475712,
            1000499999999999994757120,
            10004999999999999410700288,
            100049999999999998401970176,
            1000499999999999915300225024,
            10005000000000001077147598848,
            100050000000000001975382966272,
            1000499999999999949385085485056,
            10005000000000000056800808271872,
            100049999999999989309009014292480,
            1000500000000000001176481199816704,
            10004999999999999435304059694743552,
            100050000000000001270569624588517376,
            1000500000000000012705696245885173760,
            10004999999999998946465341741440434176,
            _NULL,
            _NULL,
            _NULL,
            _NULL,
        ],
    ]


def _FLOAT32_GRID() -> List[List[Int128]]:
    return [
        # 0.2857142984867096
        [
            0,
            3,
            29,
            286,
            2857,
            28571,
            285714,
            2857143,
            28571430,
            285714298,
            2857142985,
            28571429849,
            285714298487,
            2857142984867,
            28571429848671,
            285714298486710,
            2857142984867096,
            28571429848670960,
            285714298486709600,
            2857142984867096064,
            28571429848670957568,
            285714298486709583872,
            2857142984867096035328,
            28571429848670955110400,
            285714298486709584658432,
            2857142984867095980802048,
            28571429848670961955504128,
            285714298486709593785237504,
            2857142984867096006571851776,
            28571429848670956767183634432,
            285714298486709611652301455360,
            2857142984867095835048037842944,
            28571429848670962854080005799936,
            285714298486709565490405274812416,
            2857142984867095582846458710196224,
            28571429848670958134307596315656192,
            285714298486709618236564110575665152,
            2857142984867095813430759631565619200,
            28571429848670960495490837750478798848,
        ],
        # -0.10000000149011612
        [
            0,
            -1,
            -10,
            -100,
            -1000,
            -10000,
            -100000,
            -1000000,
            -10000000,
            -100000001,
            -1000000015,
            -10000000149,
            -100000001490,
            -1000000014901,
            -10000000149012,
            -100000001490116,
            -1000000014901161,
            -10000000149011612,
            -100000001490116112,
            -1000000014901161216,
            -10000000149011611648,
            -100000001490116116480,
            -1000000014901161230336,
            -10000000149011610730496,
            -100000001490116111499264,
            -1000000014901161249210368,
            -10000000149011612760539136,
            -100000001490116127605391360,
            -1000000014901161172974698496,
            -10000000149011612004624891904,
            -100000001490116115648202407936,
            -1000000014901161156482024079360,
            -10000000149011612690720147636224,
            -100000001490116120151802035306496,
            -1000000014901161201518020353064960,
            -10000000149011611726949827378937856,
            -100000001490116121881184292216766464,
            -1000000014901161108131378479910354944,
            -10000000149011611671609595157809201152,
        ],
        # -123456.7890625
        [
            -123457,
            -1234568,
            -12345679,
            -123456789,
            -1234567891,
            -12345678906,
            -123456789062,
            -1234567890625,
            -12345678906250,
            -123456789062500,
            -1234567890625000,
            -12345678906250000,
            -123456789062500000,
            -1234567890624999936,
            -12345678906250000384,
            -123456789062500007936,
            -1234567890625000112128,
            -12345678906249999024128,
            -123456789062499998629888,
            -1234567890625000019853312,
            -12345678906249999124791296,
            -123456789062500004132814848,
            -1234567890625000041328148480,
            -12345678906249999313769857024,
            -123456789062499997535745081344,
            -1234567890625000080910567079936,
            -12345678906250000527630694088704,
            -123456789062500005276306940887040,
            -1234567890624999944676678351978496,
            -12345678906249998870306031216361472,
            -123456789062499997926432349018390528,
            -1234567890624999905477347195345698816,
            -12345678906250001711104618567632420864,
            _NULL,
            _NULL,
            _NULL,
            _NULL,
            _NULL,
            _NULL,
        ],
    ]


def _FLOAT64_GRID() -> List[List[Int128]]:
    return [
        # 0.2857142857142857
        [
            0,
            3,
            29,
            286,
            2857,
            28571,
            285714,
            2857143,
            28571429,
            285714286,
            2857142857,
            28571428571,
            285714285714,
            2857142857143,
            28571428571429,
            285714285714286,
            2857142857142857,
            28571428571428568,
            285714285714285696,
            2857142857142857216,
            28571428571428569088,
            285714285714285690880,
            2857142857142856843264,
            28571428571428568432640,
            285714285714285709492224,
            2857142857142857094922240,
            28571428571428570949222400,
            285714285714285718082158592,
            2857142857142856631065772032,
            28571428571428565211146092544,
            285714285714285704888019058688,
            2857142857142857119248934764544,
            28571428571428572318389254488064,
            285714285714285678147896271175680,
            2857142857142857069709338863468544,
            28571428571428567238328874814144512,
            285714285714285700053404858705772544,
            2857142857142856926747072292219518976,
            28571428571428568086879102204783886336,
        ],
        # 0.1
        [
            0,
            1,
            10,
            100,
            1000,
            10000,
            100000,
            1000000,
            10000000,
            100000000,
            1000000000,
            10000000000,
            100000000000,
            1000000000000,
            10000000000000,
            100000000000000,
            1000000000000000,
            10000000000000000,
            100000000000000000,
            1000000000000000000,
            10000000000000000000,
            100000000000000000000,
            1000000000000000000000,
            10000000000000000000000,
            100000000000000008388608,
            1000000000000000117440512,
            10000000000000000905969664,
            100000000000000004764729344,
            1000000000000000013287555072,
            9999999999999999583119736832,
            100000000000000009025336901632,
            1000000000000000019884624838656,
            10000000000000000761796201807872,
            100000000000000005366162204393472,
            999999999999999945575230987042816,
            10000000000000000608673814477275136,
            100000000000000015310110181627527168,
            1000000000000000042420637374017961984,
            10000000000000000719354278919532445696,
        ],
        # -1234.5678
        [
            -1235,
            -12346,
            -123457,
            -1234568,
            -12345678,
            -123456780,
            -1234567800,
            -12345678000,
            -123456780000,
            -1234567800000,
            -12345678000000,
            -123456780000000,
            -1234567800000000,
            -12345678000000000,
            -123456780000000000,
            -1234567800000000000,
            -12345678000000000000,
            -123456780000000000000,
            -1234567800000000032768,
            -12345678000000000327680,
            -123456780000000003276800,
            -1234567800000000099876864,
            -12345678000000000461897728,
            -123456779999999987439108096,
            -1234567800000000011830034432,
            -12345678000000000942934065152,
            -123456780000000005031294140416,
            -1234567799999999979944197226496,
            -12345677999999999236492018843648,
            -123456779999999987861320561065984,
            -1234567800000000094785987724443648,
            -12345678000000000083168748789301248,
            -123456780000000005443373506320400384,
            -1234567800000000017540246915784900608,
            -12345677999999999880254563978496180224,
            _NULL,
            _NULL,
            _NULL,
            _NULL,
        ],
    ]


def _float_series[
    D: DType
](values: List[Float64], valid: List[Bool], chunked: Bool) raises -> Series:
    var typed = List[Scalar[D]]()
    for value in values:
        typed.append(value.cast[D]())
    if chunked:
        return _numbers[D](typed, valid)
    return Series("x", Column[Scalar[D]](typed^, valid.copy()))


def _check_valid_decimal(
    actual: Series, dtype: DataType, want: List[Int128]
) raises:
    """`want` holds unscaled values, `_NULL` for a null row."""
    assert_true(actual.dtype() == dtype)
    assert_equal(len(actual), len(want))
    var flat = actual.rechunk()
    for row in range(len(want)):
        assert_equal(flat._decimal_valid(row), want[row] != _NULL)
        if want[row] != _NULL:
            assert_equal(flat._decimal_raw(row), want[row])


def _check_float_grid[
    D: DType
](values: List[Float64], grid: List[List[Int128]]) raises:
    var valid = List[Bool](length=len(values), fill=True)
    for chunked in [False, True]:
        var source = _float_series[D](values, valid, chunked)
        for width in [32, 64, 128]:
            var precision = 9 if width == 32 else 18 if width == 64 else 38
            var limit = Int128(10) ** precision
            for scale in range(precision + 1):
                var target = DataType.decimal(precision, scale, width)
                var want = List[Int128]()
                for row in range(len(values)):
                    var cell = grid[row][scale]
                    want.append(
                        cell if cell != _NULL and abs(cell) < limit else _NULL
                    )
                _check_valid_decimal(
                    source.cast(target, strict=False), target, want
                )


def test_float_to_decimal_rounds_at_every_scale_and_width() raises:
    _check_float_grid[DType.float16](
        [-2.69921875, 0.333251953125, 1000.5], _FLOAT16_GRID()
    )
    _check_float_grid[DType.float32](
        [0.2857142984867096, -0.10000000149011612, -123456.7890625],
        _FLOAT32_GRID(),
    )
    _check_float_grid[DType.float64](
        [0.2857142857142857, 0.1, -1234.5678], _FLOAT64_GRID()
    )


def test_float_to_decimal_ties_round_half_to_even() raises:
    # Ties are exact in binary (0.125, 2.5); 0.135, 0.285 and 1.005 are not
    # ties: their binary values sit just above or below the halfway point.
    var at_two: List[Float64] = [
        0.125,
        -0.125,
        0.375,
        -0.375,
        0.135,
        0.285,
        1.005,
        2.0 / 7.0,
        -0.004,
    ]
    var at_zero: List[Float64] = [2.5, -2.5, 3.5, -0.5, 0.5, 1.5]
    for chunked in [False, True]:
        for width in [32, 64, 128]:
            var two = DataType.decimal(9, 2, width)
            _check_valid_decimal(
                _float_series[DType.float64](
                    at_two, List[Bool](length=9, fill=True), chunked
                ).cast(two),
                two,
                [12, -12, 38, -38, 14, 28, 100, 29, 0],
            )
            var zero = DataType.decimal(9, 0, width)
            _check_valid_decimal(
                _float_series[DType.float32](
                    at_zero, List[Bool](length=6, fill=True), chunked
                ).cast(zero),
                zero,
                [2, -2, 4, 0, 0, 2],
            )


def test_float_to_decimal_overflow_nan_and_infinity() raises:
    var not_a_number = nan[DType.float64]()
    var infinity = inf[DType.float64]()
    var values: List[Float64] = [
        999.94,
        999.96,
        not_a_number,
        infinity,
        -infinity,
        -999.94,
        1.0,
    ]
    var valid: List[Bool] = [True, True, True, True, True, True, False]
    for chunked in [False, True]:
        for width in [32, 64, 128]:
            var target = DataType.decimal(4, 1, width)
            var source = _float_series[DType.float64](values, valid, chunked)
            _check_valid_decimal(
                source.cast(target, strict=False),
                target,
                [9999, _NULL, _NULL, _NULL, _NULL, -9999, _NULL],
            )
            var name = _decimal_name(width, 4, 1)
            assert_equal(
                _error(
                    _float_series[DType.float64]([999.96], [True], chunked),
                    target,
                    [],
                ),
                "cast from float64 to "
                + name
                + " failed at row 37 for value '999.96': value exceeds decimal"
                " precision 4",
            )
            for bad in [not_a_number, infinity, -infinity]:
                var message = _error(
                    _float_series[DType.float32]([bad], [True], chunked),
                    target,
                    [],
                )
                assert_true(
                    message.endswith("non-finite value has no decimal value"),
                    message,
                )


def test_float_to_decimal_eager_and_lazy() raises:
    # Issue #1605: 1/7 and 2/7 were null because the float's printed digits
    # ran past the scale.
    var frame = DataFrame(
        [
            Series("f", Column[Float32]([1, 2, 7])),
            Series("h", Column[Float16]([-2.7, 0.5, 1.5])),
            Series("d", Column[Float64]([1, 2, 7])),
        ]
    )
    var target = DataType.decimal(10, 2)
    var exprs: List[Expr] = [
        (col("f") / lit(Float32(7))).cast(target, strict=False).alias("f"),
        col("h").cast(target).alias("h"),
        (col("d") / lit(Float64(7))).cast(target).alias("d"),
    ]
    var eager = frame.select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for result in [eager^, lazy^]:
        _check_valid_decimal(result.column("f"), target, [14, 29, 100])
        _check_valid_decimal(result.column("h"), target, [-270, 50, 150])
        _check_valid_decimal(result.column("d"), target, [14, 29, 100])


def _string_cases(
    values: List[String], target: DataType, want: List[Int128]
) raises:
    var valid = List[Bool](length=len(values), fill=True)
    for chunked in [False, True]:
        var source = _texts(values, valid) if chunked else Series(
            "x", StringColumn(values.copy())
        )
        _check_valid_decimal(source.cast(target, strict=False), target, want)


def test_string_to_decimal_rounds_half_to_even() raises:
    # Issue #1621: digits past the scale made the cast fail even when they
    # were zeros. They round half to even, as float and decimal sources do;
    # a tie is a 5 followed only by zeros, however many digits follow.
    var many = String("1.2345678901234567890123456789012345678901234567")
    var tiny = String("0.00000000000000000000000000000000000000000000005")
    var above = String("0.0050000000000000000000000000000000000000000001")
    var values: List[String] = [
        "0.125",
        "0.135",
        "1.250",
        "-0.005",
        "-0.015",
        "-0.025",
        "0.005",
        "+1.255",
        "-1.255",
        many,
        tiny,
        above,
        "-" + above,
        "1.",
        ".125",
        "00001.235",
        "1.995",
        "9.995",
        " 1.25",
        "1.25 ",
        "",
        "-",
        ".",
        "1.2.3",
    ]
    var want: List[Int128] = [
        12,
        14,
        125,
        0,
        -2,
        -2,
        0,
        126,
        -126,
        123,
        0,
        1,
        -1,
        100,
        12,
        124,
        200,
        1000,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
    ]
    for width in [32, 64, 128]:
        _string_cases(values, DataType.decimal(9, 2, width), want)
        _string_cases(
            ["0.5", "1.5", "2.5", "-2.5", "-0.5"],
            DataType.decimal(9, 0, width),
            [0, 2, 2, -2, 0],
        )
    _string_cases(
        ["123456789012345678901234567890123456.785", "1234567.775"],
        DataType.decimal(38, 2),
        [Int128(12345678901234567890123456789012345678), 123456778],
    )
    var deep = "0." + String("0") * 37
    _string_cases(
        [deep + "15", deep + "25", deep + "05", deep + "051"],
        DataType.decimal(38, 38),
        [2, 2, 0, 1],
    )


def test_string_to_decimal_rounding_carry_and_overflow() raises:
    # Rounding can carry into a new integer digit: 9.995 is 10.00, which
    # fits four digits but not three.
    for width in [32, 64, 128]:
        var three = DataType.decimal(3, 2, width)
        _string_cases(
            ["9.995", "-9.995", "9.994", "-9.9949999"],
            three,
            [_NULL, _NULL, 999, -999],
        )
        _string_cases(
            ["9.995", "-9.995"], DataType.decimal(4, 2, width), [1000, -1000]
        )
        assert_equal(
            _error(_texts(["9.995"], [True]), three, []),
            "cast from string to "
            + _decimal_name(width, 3, 2)
            + " failed at row 37 for value '9.995': value exceeds decimal"
            " precision 3",
        )
    for width in [64, 128]:
        _string_cases(
            ["12345678901234567.895", "1234567890123456.785"],
            DataType.decimal(18, 2, width),
            [_NULL, 123456789012345678],
        )
    # Integer parts past 38 digits used to wrap around Int128.
    _string_cases(
        [
            "1" + String("0") * 40,
            "99999999999999999999999999999999999999.5",
            "-" + String("9") * 39,
            String("0") * 50 + "7",
        ],
        DataType.decimal(38, 0),
        [_NULL, _NULL, _NULL, 7],
    )


def test_string_to_decimal_exponents() raises:
    # Issue #1631: the exponent shifts the point, then digits past the scale
    # round half to even.
    var values: List[String] = [
        "1e2",
        "1.255e1",
        "1.2E-1",
        "+1.5E+1",
        ".5e1",
        "5.e1",
        "125e-3",
        "135e-3",
        "-5e-3",
        "-15e-3",
        "12500000000000001e-17",
        "999999999e-2",
        "0." + String("0") * 44 + "1e45",
        "1" + String("0") * 50 + "e-50",
        "1e-400",
        "0e99",
        "1e-99999999999999999999",
        "0e99999999999999999999",
        "1e7",
        "99999999.995e-1",
        "1e400",
        "1e99999999999999999999",
        "1e",
        "1e+",
        "e5",
        ".e2",
        "-e2",
        "1e2.5",
        "1e2e3",
        "1.2.3e1",
        "1 e2",
        "1e 2",
    ]
    var want: List[Int128] = [
        10000,
        1255,
        12,
        1500,
        500,
        5000,
        12,
        14,
        0,
        -2,
        13,
        999999999,
        100,
        100,
        0,
        0,
        0,
        0,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
        _NULL,
    ]
    for width in [32, 64, 128]:
        _string_cases(values, DataType.decimal(9, 2, width), want)
    # 35e37 is past 2^128, where a wrapped product would look in range.
    _string_cases(
        ["1e37", "99e36", "1e38", "35e37"],
        DataType.decimal(38, 0),
        [pow10(37), 99 * pow10(36), _NULL, _NULL],
    )
    _string_cases(
        ["1e-38", "5e-39", "15e-39", "1e0"],
        DataType.decimal(38, 38),
        [1, 0, 2, _NULL],
    )


def test_string_to_decimal_eager_and_lazy() raises:
    var frame = DataFrame(
        [Series("s", StringColumn(["0.125", "1.250", "0.135", "-0.005"]))]
    )
    var target = DataType.decimal(10, 2)
    var exprs: List[Expr] = [
        col("s").cast(target).alias("strict"),
        col("s").cast(DataType.decimal(3, 2), strict=False).alias("loose"),
    ]
    var eager = frame.select_exprs(exprs)
    var lazy = frame.lazy().select_exprs(exprs).collect()
    for result in [eager^, lazy^]:
        _check_valid_decimal(result.column("strict"), target, [12, 125, 14, 0])
        _check_valid_decimal(
            result.column("loose"), DataType.decimal(3, 2), [12, 125, 14, 0]
        )
    var wide = DataFrame([Series("s", StringColumn(["1.0", "9.995"]))])
    var three: List[Expr] = [col("s").cast(DataType.decimal(3, 2))]
    with assert_raises(contains="value exceeds decimal precision 3"):
        _ = wide.select_exprs(three)
    with assert_raises(contains="value exceeds decimal precision 3"):
        _ = wide.lazy().select_exprs(three).collect()
