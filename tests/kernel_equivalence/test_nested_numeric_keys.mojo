"""Every numeric leaf type as a list, array and struct value that is hashed,
grouped, counted and compared, against equal classes written out by hand:
-0.0 equal to 0.0 and every NaN one value, a null child apart from a zero
and from a null parent, and 128-bit values told apart by either half. Each
shape is read whole, as a slice that starts off a byte boundary, and as two
chunks, and its key bytes decode to the rows they came from."""
# contract-group: reduce.grouped
# contract-group: expr.nested
from std.memory import bitcast
from std.testing import assert_equal, assert_true

from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    ListColumn,
    Series,
    StructColumn,
    col,
    concat,
)
from dataframe.dtype import NUMERIC_DTYPES
from dataframe.kernels.distinct_statistics import _hash_bytes
from dataframe.kernels.nested_keys import (
    decode_nested_keys,
    encode_nested_keys,
)
from dataframe.storage.column import _pack_bits


def leaf[D: DType]() raises -> Tuple[Series, List[Int]]:
    """Values of type `D` and the class each belongs to; nulls are -1."""
    var values = List[Scalar[D]]()
    var classes = List[Int]()
    var next = 0

    def add(value: Scalar[D], same: Bool) {mut values, mut classes, mut next}:
        values.append(value)
        if not same:
            next += 1
        classes.append(next - 1)

    add(Scalar[D](0), False)
    add(Scalar[D](0), True)
    comptime if D.is_floating_point():
        add(-Scalar[D](0), True)
        # Two NaNs whose bits differ, then values 1 apart in the last bit.
        comptime if D == DType.float16:
            add(bitcast[D](UInt16(0x7E00)), False)
            add(bitcast[D](UInt16(0xFE01)), True)
            add(bitcast[D](UInt16(0x3C00)), False)
            add(bitcast[D](UInt16(0x3C01)), False)
        elif D == DType.float32:
            add(bitcast[D](UInt32(0x7FC00000)), False)
            add(bitcast[D](UInt32(0xFFC00001)), True)
            add(bitcast[D](UInt32(0x3F800000)), False)
            add(bitcast[D](UInt32(0x3F800001)), False)
        else:
            add(bitcast[D](UInt64(0x7FF8000000000000)), False)
            add(bitcast[D](UInt64(0xFFF8000000000001)), True)
            add(bitcast[D](UInt64(0x3FF0000000000000)), False)
            add(bitcast[D](UInt64(0x3FF0000000000001)), False)
    else:
        add(Scalar[D](1), False)
        add(Scalar[D](1), True)
        add(Scalar[D].MAX, False)
        add(~Scalar[D](0) - 1, False)
        comptime if D.is_signed():
            # All bits set, which as two 64-bit halves is a pair of equals.
            add(Scalar[D](-1), False)
            add(Scalar[D].MIN, False)
        comptime if D == DType.int128 or D == DType.uint128:
            # Equal halves, and the same two halves swapped.
            add((Scalar[D](1) << 64) + 1, False)
            add((Scalar[D](5) << 64) + 5, False)
            add((Scalar[D](5) << 64) + 1, False)
            add((Scalar[D](1) << 64) + 5, False)
    var valid = List[Bool](length=len(values), fill=True)
    for _ in range(2):
        values.append(Scalar[D](1))
        valid.append(False)
        classes.append(-1)
    return (Series("item", Column[Scalar[D]](values^, valid)), classes^)


def nested(
    leaves: Series, classes: List[Int], shape: Int
) raises -> Tuple[Series, List[Int]]:
    """The leaves as structs (0), lists (1) or arrays (2) of one value each,
    with two null parents at the end: the key and each row's class."""
    var n = len(leaves)
    var rows = List[Int]()
    for i in range(n):
        rows.append(i)
    # The null parents hold the first leaf, which must not be read.
    rows.append(0)
    rows.append(0)
    var child = concat(
        [DataFrame([leaves.copy()]), DataFrame([leaves.slice(0, 2)])]
    )
    var values = child.column("item").rechunk()
    var valid = List[Bool](length=n, fill=True)
    valid.append(False)
    valid.append(False)
    var all = List[Int]()
    for c in classes:
        all.append(c)
    all.append(-2)
    all.append(-2)
    var bits = _pack_bits(valid)
    if shape == 0:
        return (
            Series("key", StructColumn([values^], bits^, length=n + 2)),
            all^,
        )
    var offsets = List[Int64]()
    for i in range(n + 3):
        offsets.append(Int64(i))
    var lists = Series("key", ListColumn(offsets^, values^, bits^))
    if shape == 1:
        return (lists^, all^)
    return (lists.cast(DataType.array(leaves.dtype(), 1)), all^)


def expected_classes(classes: List[Int]) -> Int:
    var seen = List[Int]()
    for c in classes:
        if c not in seen:
            seen.append(c)
    return len(seen)


def check(key: Series, classes: List[Int], context: String) raises:
    var n = len(classes)
    assert_equal(len(key), n, context)
    var numbers = List[Int64]()
    for c in classes:
        numbers.append(Int64(c))
    var frame = DataFrame([key.copy(), Series("c", Column[Int64](numbers^))])
    var distinct = expected_classes(classes)

    # Hashes, alone and as part of a row.
    var hashes = key.hash(3)
    var rows = DataFrame([key.copy()]).hash_rows(seed=3)
    var bytes = encode_nested_keys(key)
    for i in range(n):
        for j in range(i):
            var same = classes[i] == classes[j]
            var at = context + " rows " + String(j) + ", " + String(i)
            assert_equal(hashes.get(i) == hashes.get(j), same, at + " hash")
            assert_equal(rows.get(i) == rows.get(j), same, at + " row hash")
            # Two null rows are two null strings.
            if classes[i] != -2 and classes[j] != -2:
                assert_equal(
                    bytes.get(i) == bytes.get(j), same, at + " key bytes"
                )

    # Groups and distinct values, eager and lazy.
    for lazily in [False, True]:
        var grouped: DataFrame
        var unique: DataFrame
        if lazily:
            grouped = (
                frame.lazy()
                .group_by("key")
                .agg([col("c").min().alias("low"), col("c").max().alias("top")])
                .collect()
            )
            unique = frame.lazy().unique(["key"]).collect()
        else:
            grouped = frame.group_by("key").agg(
                [col("c").min().alias("low"), col("c").max().alias("top")]
            )
            unique = frame.unique(["key"])
        assert_equal(grouped.height(), distinct, context + " groups")
        for g in range(grouped.height()):
            assert_true(
                grouped.item(g, "low") == grouped.item(g, "top"),
                context + ": a group of two classes",
            )
        assert_equal(unique.height(), distinct, context + " unique")
    # Windows partition by the same classes: every row's partition holds
    # its own class and no other.
    var windows: List[Expr] = [
        col("c").min().over("key").alias("low"),
        col("c").max().over("key").alias("top"),
    ]
    for lazily in [False, True]:
        var windowed = (
            frame.lazy()
            .with_columns(windows)
            .collect() if lazily else frame.with_columns(windows)
        )
        for i in range(n):
            assert_true(
                windowed.item(i, "low") == windowed.item(i, "c")
                and windowed.item(i, "top") == windowed.item(i, "c"),
                context + ": a window partition of two classes",
            )
    assert_equal(
        frame.select(col("key").n_unique()).item().int64(),
        Int64(distinct),
        context + " n_unique",
    )

    # The bytes read back as the column: same type, nulls and values.
    var decoded = decode_nested_keys(bytes, key.slice(0, 0))
    assert_true(decoded.dtype() == key.dtype(), context + " decoded type")
    assert_equal(decoded.null_count(), key.null_count(), context)
    var again = encode_nested_keys(decoded)
    for i in range(n):
        assert_true(again.get(i) == bytes.get(i), context + " decoded row")
        # A NaN is not equal to itself as a value: compare the text.
        var got = String(decoded.get(i)).replace("-0.0", "0.0")
        var want = String(key.get(i)).replace("-0.0", "0.0")
        assert_equal(
            got.replace("-nan", "nan"), want.replace("-nan", "nan"), context
        )


def test_numeric_leaves_in_every_shape_and_layout() raises:
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        var leaves = leaf[D]()
        var shapes: List[String] = ["struct", "list", "array"]
        for shape in range(3):
            var made = nested(leaves[0], leaves[1], shape)
            ref key = made[0]
            ref classes = made[1]
            var context = String(D) + " " + shapes[shape]
            check(key, classes, context)
            var n = len(classes)
            var tail = List[Int]()
            for i in range(3, n):
                tail.append(classes[i])
            check(key.slice(3, n - 3), tail, context + " sliced")
            var both = concat(
                [DataFrame([key.slice(2, n - 2)]), DataFrame([key.copy()])]
            )
            var repeated = List[Int]()
            for i in range(2, n):
                repeated.append(classes[i])
            for c in classes:
                repeated.append(c)
            check(both.column("key"), repeated, context + " chunked")


def test_flat_numeric_hashes_follow_equality() raises:
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        var leaves = leaf[D]()
        var hashes = leaves[0].hash()
        ref classes = leaves[1]
        for i in range(len(classes)):
            for j in range(i):
                assert_equal(
                    hashes.get(i) == hashes.get(j),
                    classes[i] == classes[j],
                    String(D) + " rows " + String(j) + ", " + String(i),
                )


def test_byte_hash_mixes_the_high_bits_of_neighbouring_words() raises:
    """Two 8-byte words with one bit flipped in each: every pair of bits
    gives a hash of its own. Flips that only a later flip could undo are
    the ones a hash without feedback from its high half loses."""
    var hashes = List[UInt64]()
    for first in range(64):
        for second in range(64):
            var bytes = List[UInt8](length=16, fill=0x5A)
            bytes[first >> 3] ^= UInt8(1) << UInt8(first & 7)
            bytes[8 + (second >> 3)] ^= UInt8(1) << UInt8(second & 7)
            hashes.append(_hash_bytes(Span(bytes)))
    hashes.append(_hash_bytes(Span(List[UInt8](length=16, fill=0x5A))))
    var frame = DataFrame([Series("h", Column[UInt64](hashes.copy()))])
    assert_equal(
        frame.select(col("h").n_unique()).item().int64(), Int64(len(hashes))
    )


def test_a_field_of_the_null_type_is_a_null_in_every_row() raises:
    var untyped = Series.full_null("n", DataType.NULL, 3)
    var frame = DataFrame([Series("a", Column[Int64]([1, 2, 1])), untyped^])
    var hashes = frame.hash_rows()
    assert_true(hashes.get(0) == hashes.get(2))
    assert_true(not (hashes.get(0) == hashes.get(1)))
