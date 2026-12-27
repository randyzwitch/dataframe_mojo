"""The is_close kernel, which walks its operands' chunks together and
writes packed bits eight rows at a time, equals the tolerance test worked
out one row at a time from the operands read back as Float64: every bit of
the answer and of its validity, for operands of different types, cut into
chunks at different rows, windows that start inside a bitmap byte, one-row
operands read for every row, nulls, NaN, infinities and values on the
tolerance's edge."""
# contract-group: expr.value_functions
from std.math import isinf, isnan
from std.memory import bitcast
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataType, Series
from dataframe.kernels.closeness import is_close
from dataframe.storage.boolean import BoolColumn


def _model_close(
    x: Float64, y: Float64, abs_tol: Float64, rel_tol: Float64, nans_equal: Bool
) -> Bool:
    if isnan(x) or isnan(y):
        return nans_equal and isnan(x) and isnan(y)
    if x == y:
        return True
    if isinf(x) or isinf(y):
        return False
    return abs(x - y) <= max(rel_tol * max(abs(x), abs(y)), abs_tol)


def _read(series: Series) raises -> Tuple[List[Float64], List[Bool]]:
    """The rows as Float64 values and validity."""
    var wide = series.cast(DataType.FLOAT64).rechunk()
    ref column = wide._data[Column[Float64]]
    var values = List[Float64]()
    var valid = List[Bool]()
    for i in range(len(column)):
        values.append(column._get(i))
        valid.append(column._valid(i))
    return (values^, valid^)


def _typed(series: Series, kind: Int) raises -> Series:
    """kind 0: Float64. 1: Float32. 2: Int64. 3: UInt8. 4: Int128.
    5: Int16. 6: Float16. 7: Decimal(12, 2). 8: UInt64. Integer kinds need
    whole values the type holds."""
    if kind == 1:
        return series.cast(DataType.FLOAT32)
    if kind == 2:
        return series.cast(DataType.INT64)
    if kind == 3:
        return series.cast(DataType.UINT8)
    if kind == 4:
        return series.cast(DataType.INT128)
    if kind == 5:
        return series.cast(DataType.INT16)
    if kind == 6:
        return series.cast(DataType.FLOAT16)
    if kind == 7:
        return series.cast(DataType.decimal(12, 2))
    if kind == 8:
        return series.cast(DataType.UINT64)
    return series.copy()


def _laid_out(series: Series, layout: Int, pad: Int) raises -> Series:
    """layout 0: the rows as built, less `pad` rows at each end, so the
    window starts `pad` bits into its bitmaps. 1 and 2: the same rows cut
    into chunks at two different sets of places, with an empty chunk and
    chunks that end inside a byte and inside a block of 1024."""
    var n = len(series) - 2 * pad
    var rows = series.slice(pad, n)
    if layout == 0 or n < 3:
        return rows^
    var cuts: List[Int] = [1, 1, 6, n // 2 + 3, n - 1]
    if layout == 2:
        cuts = [2, n // 3, n // 3 + 9, n - 2, n - 2]
    var parts = List[Series]()
    var at = 0
    for cut in cuts:
        var end = max(at, min(cut, n))
        parts.append(rows.slice(at, end - at))
        at = end
    parts.append(rows.slice(at, n - at))
    return Series._from_chunks(parts)


def _check(
    left: Series,
    right: Series,
    abs_tol: Float64,
    rel_tol: Float64,
    nans_equal: Bool,
    label: String,
) raises:
    var a = _read(left)
    var b = _read(right)
    var n = 0
    if len(left) != 0 and len(right) != 0:
        n = max(len(left), len(right))
    var result = is_close(left, right, abs_tol, rel_tol, nans_equal)
    assert_equal(len(result), n, label)
    assert_true(result.dtype() == DataType.BOOL, label)
    assert_true(not result.is_chunked(), label)
    ref got = result._data[BoolColumn]
    var nulls = 0
    for i in range(n):
        var ia = 0 if len(left) == 1 else i
        var ib = 0 if len(right) == 1 else i
        var valid = a[1][ia] and b[1][ib]
        nulls += Int(not valid)
        var close = valid and _model_close(
            a[0][ia], b[0][ib], abs_tol, rel_tol, nans_equal
        )
        # A null row's answer bit is 0, so the packed bytes are a function
        # of the rows alone.
        if got._valid(i) != valid or got._get(i) != close:
            raise Error(
                label
                + " row "
                + String(i)
                + ": got "
                + String(got._get(i))
                + " valid "
                + String(got._valid(i))
            )
    if nulls == 0:
        # No validity bitmap is made when nothing is null.
        assert_equal(len(got._bits[]), 0, label)
    # Bits past the last row stay clear.
    for bit in range(n, 8 * len(got._data[])):
        assert_true((got._data[][bit >> 3] >> UInt8(bit & 7)) & 1 == 0, label)


def _floats(rows: Int, null_mode: Int, salt: Int) raises -> Series:
    """Values around every branch of the test: NaN, both infinities, both
    zeros, the largest magnitudes, and pairs of salts 0 and 1 that sit a
    hair inside and outside the relative and absolute tolerances.
    null_mode 0: none. 1: about a fifth. 2: all."""
    var nan = Float64(0) / Float64(0)
    var inf = Float64(1) / Float64(0)
    var special: List[Float64] = [
        nan,
        inf,
        -inf,
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.7e308,
        -1.7e308,
        5e-324,
        0.25,
    ]
    var values = List[Float64]()
    var valid = List[Bool]()
    var state = UInt64(0x2545F4914F6CDD1D)
    for i in range(rows):
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        var pick = Int(state % 97)
        var value: Float64
        if pick < 44:
            # Each salt walks the specials at its own rate, so every pair
            # of specials meets.
            value = special[(i // (1 + salt * 11) + salt * 3) % 11]
        else:
            var base = Float64(Int((state >> 20) % 4001) - 2000) / 16.0
            value = base
            if salt == 1:
                var edge = Int((state >> 40) % 8)
                if edge == 0:
                    value = base * (1.0 + 1e-9)
                elif edge == 1:
                    value = base * (1.0 + 0.9999999e-9)
                elif edge == 2:
                    value = base * (1.0 + 1.0000001e-9)
                elif edge == 3:
                    value = base + 0.125
                elif edge == 4:
                    value = base + 0.12500000001
                elif edge == 5:
                    value = base - 0.5
                elif edge == 6:
                    value = -base
        values.append(value)
        valid.append(
            null_mode == 0
            or (null_mode == 1 and (state >> 50) % 5 != UInt64(salt))
        )
    return Series("", Column[Float64](values^, valid))


def _wholes(rows: Int, null_mode: Int, salt: Int) raises -> Series:
    """Whole numbers 0 to 99, close to each other often."""
    var values = List[Float64]()
    var valid = List[Bool]()
    var state = UInt64(0x9E3779B97F4A7C15) + UInt64(salt)
    for i in range(rows):
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        values.append(Float64(Int((i * 7 + Int(state % 3) * salt) % 100)))
        valid.append(null_mode == 0 or (state >> 50) % 4 != 0)
    return Series("", Column[Float64](values^, valid))


def test_is_close_float_layouts_match_row_model() raises:
    var inf = Float64(1) / Float64(0)
    for rows in [0, 1, 2, 7, 8, 9, 64, 1023, 1024, 1025, 2500]:
        for null_mode in [0, 1, 2]:
            for pad in [0, 3]:
                var left = _floats(rows + 2 * pad, null_mode, 0)
                var right = _floats(rows + 2 * pad, null_mode % 2, 1)
                for la in range(3):
                    var a = _laid_out(left, la, pad)
                    var b = _laid_out(right, (la + 1) % 3, pad)
                    var label = (
                        "rows "
                        + String(rows)
                        + " nulls "
                        + String(null_mode)
                        + " pad "
                        + String(pad)
                        + " layout "
                        + String(la)
                    )
                    _check(a, b, 0.0, 1e-9, False, label)
                    _check(a, b, 0.125, 0.0, True, label)
                    _check(b, a, 0.0, 0.0, True, label)
                    _check(a, b, inf, 0.5, False, label)


def test_is_close_mixed_types_match_row_model() raises:
    for rows in [5, 1030]:
        for null_mode in [0, 1]:
            for kind in range(9):
                var whole = kind >= 2 and kind != 6
                var left = _typed(_wholes(rows + 6, null_mode, 0), kind)
                var right = _typed(
                    _wholes(rows + 6, 1 - null_mode, 1), (kind + 3) % 9
                )
                var a = _laid_out(left, 1, 3)
                var b = _laid_out(right, 2, 3)
                var label = (
                    "kind "
                    + String(kind)
                    + " rows "
                    + String(rows)
                    + " nulls "
                    + String(null_mode)
                )
                _check(a, b, 0.0, 1e-9, False, label)
                _check(a, b, 1.0, 0.0, False, label)
                _check(b, a, 0.0, 0.02, False, label)
                if not whole:
                    var f = _typed(_floats(rows + 6, null_mode, 1), kind)
                    var g = _typed(_floats(rows + 6, 0, 0), kind)
                    _check(
                        _laid_out(f, 2, 3),
                        _laid_out(g, 1, 3),
                        0.0,
                        1e-3,
                        True,
                        label,
                    )


def test_is_close_one_row_operands_are_read_for_every_row() raises:
    var nan = Float64(0) / Float64(0)
    var inf = Float64(1) / Float64(0)
    var many = _laid_out(_floats(2506, 1, 1), 1, 3)
    var dense = _laid_out(_floats(1500, 0, 0), 2, 0)
    var scalars: List[Float64] = [0.25, nan, inf, -inf, 0.0]
    for value in scalars:
        for valid in [True, False]:
            for kind in [0, 1]:
                var one = _typed(
                    Series("", Column[Float64]([value], [valid])), kind
                )
                var label = "scalar " + String(value) + " " + String(valid)
                _check(many, one, 0.5, 1e-9, True, label)
                _check(one, many, 0.0, 0.1, False, label)
                _check(one, dense, 0.5, 0.0, True, label)
                _check(one, one, 0.0, 0.0, True, label)
                _check(one, dense.slice(0, 0), 0.0, 0.0, True, label)
    var whole = _typed(Series("", Column[Float64]([7.0])), 3)
    _check(_typed(_wholes(300, 1, 0), 2), whole, 2.0, 0.0, False, "uint8")


def test_is_close_lengths() raises:
    var three = _floats(3, 0, 0)
    var two = _floats(2, 0, 1)
    with assert_raises(contains="Incompatible expression lengths"):
        _ = is_close(three, two, 0.0, 0.0, False)
    with assert_raises(contains="Incompatible expression lengths"):
        _ = is_close(three, two.slice(0, 0), 0.0, 0.0, False)
    assert_equal(
        len(is_close(two.slice(0, 0), two.slice(0, 0), 0.0, 0.0, True)), 0
    )


def _steps(value: Float64, ulps: Int) -> Float64:
    """`value` moved `ulps` representable numbers away from zero (toward
    it when negative); for finite values that are not zero."""
    return bitcast[DType.float64](
        UInt64(Int(bitcast[DType.uint64](value)) + ulps)
    )


def _edge_pairs() raises -> Tuple[List[Float64], List[Float64]]:
    """Every pair of special values, then pairs whose difference sits on
    the edge of a tolerance of 1e-9 relative or 0.125 absolute, a few
    representable numbers either side of it."""
    var nan = Float64(0) / Float64(0)
    var inf = Float64(1) / Float64(0)
    var special: List[Float64] = [
        nan,
        inf,
        -inf,
        0.0,
        -0.0,
        1.0,
        -1.0,
        1.7e308,
        -1.7e308,
        5e-324,
        0.125,
        -0.125,
    ]
    var xs = List[Float64]()
    var ys = List[Float64]()
    for x in special:
        for y in special:
            xs.append(x)
            ys.append(y)
    var bases: List[Float64] = [1.0, -3.5, 1e-200, 6.02e23, 123456.789, 2e15]
    for base in bases:
        for far in [base * (1.0 + 1e-9), base * (1.0 - 1e-9), base + 0.125]:
            for ulps in range(-3, 4):
                xs.append(base)
                ys.append(_steps(far, ulps))
                xs.append(_steps(far, ulps))
                ys.append(base)
    return (xs^, ys^)


def test_is_close_eight_rows_at_a_time_equals_one_row_at_a_time() raises:
    # A call on one row can only take the kernel's row-at-a-time code, so
    # it is the reference for the same row inside a longer call, where
    # whole output bytes are worked out eight rows at once: every lane,
    # every start within a byte, and the rows left over at the end.
    var inf = Float64(1) / Float64(0)
    var pairs = _edge_pairs()
    var count = len(pairs[0])
    for shift in [0, 3, 7, 8]:
        # Rotating the pairs puts each one in each lane.
        var xs = List[Float64]()
        var ys = List[Float64]()
        var x_valid = List[Bool]()
        var y_valid = List[Bool]()
        for i in range(count - shift):
            xs.append(pairs[0][i + shift])
            ys.append(pairs[1][i + shift])
            x_valid.append((i * 7 + shift) % 11 != 0)
            y_valid.append((i * 5 + shift) % 13 != 0)
        for nulls in [False, True]:
            var left = Series("", Column[Float64](xs.copy()))
            var right = Series("", Column[Float64](ys.copy()))
            if nulls:
                left = Series("", Column[Float64](xs.copy(), x_valid))
                right = Series("", Column[Float64](ys.copy(), y_valid))
            # A window `shift` rows in starts inside its bitmaps' bytes.
            var a = left.slice(shift % 8, len(left) - shift % 8)
            var b = right.slice(shift % 8, len(right) - shift % 8)
            var one = a.slice(1, 1)
            for setting in range(5):
                var abs_tol = 0.125 if setting == 1 or setting == 3 else 0.0
                var rel_tol = 1e-9 if setting == 0 or setting == 3 else 0.0
                if setting == 4:
                    abs_tol = inf
                var nans_equal = setting % 2 == 0
                var label = (
                    "shift " + String(shift) + " setting " + String(setting)
                )
                var whole = is_close(a, b, abs_tol, rel_tol, nans_equal)
                ref got = whole._data[BoolColumn]
                for i in range(len(a)):
                    var single = is_close(
                        a.slice(i, 1),
                        b.slice(i, 1),
                        abs_tol,
                        rel_tol,
                        nans_equal,
                    )
                    ref want = single._data[BoolColumn]
                    if got._get(i) != want._get(0) or got._valid(
                        i
                    ) != want._valid(0):
                        raise Error(label + " row " + String(i))
                _check(a, b, abs_tol, rel_tol, nans_equal, label)
                _check(one, b, abs_tol, rel_tol, nans_equal, label)
