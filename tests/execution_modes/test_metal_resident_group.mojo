"""Grouped reductions can retain resident buffers after the source expires."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, Series, Expr, col
from dataframe.storage.boolean import BoolColumn
from dataframe_metal.resident import ResidentFrame


def _group_input() raises -> DataFrame:
    var keys = List[Int32]()
    var flags = List[Bool]()
    var wide = List[Int64]()
    var xs = List[Int32]()
    var fs = List[Float32]()
    var valid = List[Bool]()
    var seen = List[Bool]()
    for i in range(8210):
        keys.append(Int32(i % 13 - 6))
        flags.append(i % 3 == 1)
        wide.append(Int64(i % 17 - 9) * 4294967297)
        xs.append(Int32(i % 19 - 6))
        fs.append(Float32(i % 7 - 2) * 0.25)
        valid.append(i % 5 != 0)
        seen.append(i % 11 != 2)
    return DataFrame(
        [
            Series("key", Column[Int32](keys^, valid)),
            Series("flag", BoolColumn(flags^, seen)),
            Series("wide", Column[Int64](wide^, seen)),
            Series("x", Column[Int32](xs^, seen)),
            Series("f", Column[Float32](fs^, valid)),
        ]
    ).slice(3, 8193)


# requires: metal
def test_metal_resident_grouped_filters_and_tuples() raises:
    var frame = _group_input()
    var keys: List[String] = ["key", "flag"]
    var keep = col("wide") > 0
    var x = col("x")
    var fields: List[Expr] = [
        x.len().alias("n"),
        x.sum(min_count=2).alias("sum"),
        x.null_count().alias("missing"),
        x.count().alias("seen"),
        col("wide").max().alias("max"),
        col("f").mean().alias("avg"),
    ]
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        for drop in [False, True]:
            var expected = (
                frame.lazy()
                .filter(keep)
                .group_by(keys, maintain_order=True, drop_null_keys=drop)
                .agg(fields)
                .collect(engine="cpu")
            )
            var grouped = snapshot.filter(keep).group_by(
                keys, maintain_order=True, drop_null_keys=drop
            )
            var before = snapshot.transfers()
            var actual = grouped.agg(fields)
            var after = snapshot.transfers()
            assert_true(actual.equals(expected))
            assert_equal(actual.columns(), expected.columns())
            # Only the packed program and one ticket per group move to
            # the device. No source payload is uploaded again.
            assert_true(after[0] > before[0] and after[0] - before[0] < 4096)
            assert_true(after[1] > before[1])
            assert_true(after[2] - before[2] >= 5)
            assert_equal(snapshot.memory_info().live_reserved, live)
            assert_true(grouped.agg(fields).equals(expected))
        assert_true(
            snapshot.filter(col("x") > 99)
            .group_by("key")
            .agg(fields)
            .equals(
                frame.clear()
                .lazy()
                .group_by("key")
                .agg(fields)
                .collect(engine="cpu")
            )
        )
        assert_equal(snapshot.memory_info().live_reserved, live)
    # A group built from a temporary mapped snapshot retains input owners.
    var deferred = ResidentFrame(_group_input(), map_input=True).group_by(
        "wide", maintain_order=True
    )
    assert_true(
        deferred.agg(x.sum()).equals(
            frame.lazy()
            .group_by("wide", maintain_order=True)
            .agg(x.sum())
            .collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_resident_grouped_capacity_and_preflight() raises:
    var keys = List[Int64]()
    var values = List[Int32]()
    for i in range(2051):
        keys.append(Int64(i % 307) * 4294967311)
        values.append(Int32(i % 89))
    var frame = DataFrame(
        [Series("k", Column[Int64](keys^)), Series("v", Column[Int32](values^))]
    )
    var total = col("v").sum().alias("amount")
    var expected = (
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg(total)
        .collect(engine="cpu")
    )
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var grouped = snapshot.group_by("k", maintain_order=True)
    var before = snapshot.transfers()
    assert_true(grouped.agg(total).equals(expected))
    # 307 groups exhaust the first table at its half-full threshold.
    assert_equal(snapshot.transfers()[2] - before[2], 5)
    assert_equal(snapshot.memory_info().live_reserved, live)
    var empty = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    assert_true(
        empty.group_by("k")
        .agg(total)
        .equals(
            frame.clear().lazy().group_by("k").agg(total).collect(engine="cpu")
        )
    )
    assert_equal(empty.transfers()[2], 0)
    var limited = ResidentFrame(frame, memory_limit_bytes=live + 512)
    var launches = limited.transfers()[2]
    with assert_raises(contains="budget"):
        _ = limited.group_by("k").agg(total)
    with assert_raises(contains="Unsupported"):
        _ = limited.group_by("absent").agg(total)
    with assert_raises(contains="Unsupported"):
        _ = limited.group_by("k").agg([total.copy(), total.copy()])
    assert_equal(limited.transfers()[2], launches)
    assert_equal(limited.memory_info().live_reserved, live)
    assert_true(
        limited.select(col("v").sum()).equals(
            frame.lazy().select(col("v").sum()).collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_resident_grouped_logical_keys() raises:
    from dataframe import DataType
    from dataframe.dtype import CategoricalDictionary

    var labels = CategoricalDictionary()
    labels.append("north")
    labels.append("south")
    labels.append("unused")
    var valid: List[Bool] = [True, True, False, True, False, True, True, True]
    var seen: List[Bool] = [True, False, True, True, True, True, False, True]
    var frame = DataFrame(
        [
            Series(
                "area", Column[UInt32]([0, 1, UInt32.max, 0, 0, 1, 0, 0], valid)
            ).with_dtype(DataType.categorical(labels^)),
            Series(
                "tier", Column[UInt8]([0, 1, 0, 1, 0, 1, 1, 0], seen)
            ).with_dtype(DataType.enum(["high", "low", "unused"])),
            Series(
                "amount", Column[Int32]([0, -1, 9, 2, 0, -1, 2, 2], valid)
            ).with_dtype(DataType.decimal(8, 2, 32)),
            Series(
                "day", Column[Int64]([0, 1, -1, 1, 0, 1, 2, 1], seen)
            ).with_dtype(DataType.DATE),
            Series(
                "instant", Column[Int64]([0, 1, -1, 1, 0, 1, 2, 1], valid)
            ).with_dtype(DataType.datetime("ms", "UTC")),
            Series(
                "wide",
                Column[UInt64](
                    [0, UInt64.max, 1, 2, 3, UInt64.max, 4, 2], seen
                ),
            ),
            Series("small", Column[Int8]([1, 2, 0, -8, 2, 1, 1, -8], valid)),
            Series("v", Column[Int32]([0, 3, 2, 7, 1, -5, 3, 9])),
        ]
    ).slice(1, 7)
    var v = col("v")
    var fields: List[Expr] = [v.sum().alias("total"), v.len().alias("n")]
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var sets = List[List[String]]()
    for key in ["area", "tier", "day", "instant", "amount", "wide", "small"]:
        sets.append([key.copy()])
    sets.append(["area", "day", "tier", "amount"])
    sets.append(["wide", "small", "instant"])
    for keys in sets:
        for drop in [False, True]:
            var ref_frame = (
                frame.lazy()
                .filter(v > 0)
                .group_by(keys, maintain_order=True, drop_null_keys=drop)
                .agg(fields)
                .collect(engine="cpu")
            )
            var actual = (
                snapshot.filter(v > 0)
                .group_by(keys, maintain_order=True, drop_null_keys=drop)
                .agg(fields)
            )
            assert_true(actual.equals(ref_frame), keys[0])
            for key in keys:
                assert_equal(
                    actual.column(key).dtype(), frame.column(key).dtype()
                )
            assert_equal(snapshot.memory_info().live_reserved, live)
        var none = snapshot.filter(v > 100).group_by(keys).agg(fields)
        assert_equal(none.height(), 0)
        for key in keys:
            assert_equal(none.column(key).dtype(), frame.column(key).dtype())
    var empty = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    var zero = empty.group_by(["area", "day", "tier", "amount"]).agg(fields)
    assert_equal(zero.height(), 0)
    assert_equal(zero.column("area").dtype(), frame.column("area").dtype())
    assert_equal(empty.transfers()[2], 0)
    var grouped = snapshot.group_by("area", maintain_order=True)
    var counts: List[Expr] = [
        col("area").count().alias("valid"),
        col("area").null_count().alias("missing"),
    ]
    assert_true(
        grouped.agg(counts).equals(
            frame.lazy()
            .group_by("area", maintain_order=True)
            .agg(counts)
            .collect(engine="cpu")
        )
    )
    var before = snapshot.transfers()
    with assert_raises(contains="Unsupported"):
        _ = grouped.agg(col("area").sum().alias("codes"))
    assert_equal(snapshot.transfers()[2], before[2])


# requires: metal
def test_metal_resident_grouped_repeated_labels() raises:
    from dataframe import DataType
    from dataframe.dtype import CategoricalDictionary

    var names = CategoricalDictionary()
    for label in ["north", "south", "north", "south", "west", "unused", "west"]:
        names.append(label)
    var regions = DataType.categorical(names^)
    var kinds = CategoricalDictionary()
    for label in ["red", "blue", "blue", "green", "red"]:
        kinds.append(label)
    var colors = DataType.categorical(kinds^)
    var valid: List[Bool] = [
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        True,
        True,
        True,
        True,
    ]
    var area = Series(
        "area",
        Column[UInt32]([1, 2, 3, 0, 1, UInt32.max, 0, 6, 4, 0, 2], valid),
    ).with_dtype(regions)
    var color = Series(
        "color", Column[UInt32]([0, 4, 1, 0, 2, 3, 3, 4, 0, 1, 2])
    ).with_dtype(colors)
    var frame = DataFrame(
        [
            Series._from_chunks([area.slice(1, 3), area.slice(4, 7)]),
            color.slice(1, 10),
            Series(
                "live",
                BoolColumn(
                    [
                        True,
                        False,
                        True,
                        False,
                        True,
                        True,
                        False,
                        False,
                        True,
                        True,
                    ]
                ),
            ),
            Series("v", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
        ]
    )
    var v = col("v")
    var fields: List[Expr] = [
        v.sum().alias("total"),
        col("area").count().alias("valid"),
        v.len().alias("rows"),
    ]
    var keys: List[String] = ["area", "live", "color"]
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        for drop in [False, True]:
            var expected = (
                frame.lazy()
                .filter(v > 0)
                .group_by(keys, maintain_order=True, drop_null_keys=drop)
                .agg(fields)
                .collect(engine="cpu")
            )
            var actual = (
                snapshot.filter(v > 0)
                .group_by(keys, maintain_order=True, drop_null_keys=drop)
                .agg(fields)
            )
            assert_true(actual.equals(expected))
            assert_equal(actual.column("area").dtype(), regions)
            assert_equal(actual.column("color").dtype(), colors)
            assert_equal(actual.height(), 4 if drop else 5)
            assert_equal(actual.item(0, "total").int64(), Int64(4))
            var first = actual.column("area")
            var second = actual.column("color")
            assert_equal(first._data[Column[UInt32]]._get(0), UInt32(0))
            assert_equal(second._data[Column[UInt32]]._get(0), UInt32(0))
            assert_equal(first._data[Column[UInt32]]._get(1), UInt32(1))
            assert_equal(second._data[Column[UInt32]]._get(1), UInt32(1))
            assert_equal(snapshot.memory_info().live_reserved, live)
        var original = snapshot.collect().column("area").rechunk()
        assert_equal(original._data[Column[UInt32]]._get(0), UInt32(2))
    var copied = ResidentFrame(frame)
    var live = copied.memory_info().live_reserved
    var reference = copied.group_by(keys, maintain_order=True).agg(fields)
    var peak = copied.memory_info().peak_reserved
    var exact = ResidentFrame(frame, memory_limit_bytes=peak)
    assert_true(
        exact.group_by(keys, maintain_order=True).agg(fields).equals(reference)
    )
    var small = ResidentFrame(frame, memory_limit_bytes=peak - 1)
    var before = small.transfers()
    with assert_raises(contains="budget"):
        _ = small.group_by(keys).agg(fields)
    assert_equal(small.transfers()[2], before[2])
    assert_equal(small.transfers()[0], before[0])
    assert_equal(small.memory_info().live_reserved, live)
    var invalid = ResidentFrame(
        DataFrame(
            [
                Series("area", Column[UInt32]([2, 0, UInt32.max])).with_dtype(
                    regions
                ),
                Series("v", Column[Int32]([1, 2, 3])),
            ]
        )
    )
    with assert_raises(contains="outside its dictionary"):
        _ = invalid.group_by("area").agg(v.sum())
    assert_equal(
        invalid.filter(v < 3).group_by("area").agg(v.sum()).height(), 1
    )


# requires: metal
def test_metal_resident_grouped_dictionary_boundaries() raises:
    from dataframe import DataType
    from dataframe.dtype import CategoricalDictionary

    var labels = CategoricalDictionary()
    labels.append("north")
    labels.append("south")
    labels.append("north")
    var key = Series("k", Column[UInt32]([0, 1, 2])).with_dtype(
        DataType.categorical(labels^)
    )
    var values = Series("v", Column[Int32]([1, 2, 3]))
    var snapshot = ResidentFrame(DataFrame([key^, values.copy()]))
    var grouped = snapshot.group_by("k", maintain_order=True).agg(
        col("v").sum()
    )
    assert_equal(grouped.height(), 2)
    assert_equal(grouped.item(0, "v").int64(), Int64(4))
    assert_equal(grouped.item(1, "v").int64(), Int64(2))
    var bad = Series("k", Column[UInt8]([0, 1, 2])).with_dtype(
        DataType.enum(["north", "south"])
    )
    var invalid = ResidentFrame(DataFrame([bad^, values^]))
    var live = invalid.memory_info().live_reserved
    with assert_raises(contains="outside its dictionary"):
        _ = invalid.group_by("k").agg(col("v").sum())
    assert_equal(invalid.memory_info().live_reserved, live)
    var kept = invalid.filter(col("v") < 3).group_by("k").agg(col("v").sum())
    assert_equal(kept.height(), 2)


# requires: metal
def test_metal_resident_grouped_moments_reuse_scan() raises:
    from dataframe import DataType

    var data = _group_input()
    var key = Series(
        "when", Column[Int64](List[Int64](length=data.height(), fill=7))
    ).with_dtype(DataType.datetime("us", "UTC"))
    var frame = data.with_column(key^)
    var keys: List[String] = ["when", "key"]
    var x = col("x")
    var f = col("f")
    var keep = col("wide") > 0
    var fields: List[Expr] = [
        f.var(0).alias("population"),
        x.null_count().alias("missing"),
        x.std(1).alias("sample_sd"),
        f.sum().alias("sum"),
        f.std(0).alias("sd"),
        x.min().alias("first"),
        f.var(0).alias("again"),
        x.var(1).alias("sample"),
        x.len().alias("rows"),
        col("wide").max().alias("largest"),
    ]
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        for drop in [False, True]:
            var expected = (
                frame.lazy()
                .filter(keep)
                .group_by(keys, maintain_order=True, drop_null_keys=drop)
                .agg(fields)
                .collect(engine="cpu")
            )
            var grouped = snapshot.filter(keep).group_by(
                keys, maintain_order=True, drop_null_keys=drop
            )
            var before = snapshot.transfers()
            var actual = grouped.agg(fields)
            var after = snapshot.transfers()
            # Table initialization, the group scan, an Int64 extrema
            # resolver and two gathers. Aliases need no separate launches.
            assert_equal(after[2] - before[2], 5)
            assert_true(after[0] - before[0] < 4096)
            assert_equal(actual.columns(), expected.columns())
            assert_equal(actual.height(), expected.height())
            for name in actual.columns():
                if name in ["population", "sample_sd", "sd", "again", "sample"]:
                    for row in range(actual.height()):
                        # The Float32 measure and key share a validity mask.
                        # The null-key group has no valid Float32 values.
                        var missing = expected.item(row, name).is_null()
                        assert_equal(actual.item(row, name).is_null(), missing)
                        if missing:
                            continue
                        assert_true(
                            abs(
                                actual.item(row, name).float64()
                                - expected.item(row, name).float64()
                            )
                            < 1e-10
                        )
                else:
                    assert_true(
                        actual.column(name).equals(expected.column(name)), name
                    )
            assert_equal(snapshot.memory_info().live_reserved, live)
        var none = snapshot.filter(x > 200).group_by(keys).agg(fields)
        assert_true(
            none.equals(
                frame.clear()
                .lazy()
                .group_by(keys)
                .agg(fields)
                .collect(engine="cpu")
            )
        )
    var empty = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    assert_true(
        empty.group_by(keys)
        .agg(fields)
        .equals(
            frame.clear()
            .lazy()
            .group_by(keys)
            .agg(fields)
            .collect(engine="cpu")
        )
    )
    assert_equal(empty.transfers()[2], 0)


# requires: metal
def test_metal_resident_grouped_moment_limits_and_faults() raises:
    var frame = DataFrame(
        [
            Series("key", Column[UInt16]([4, 4, 1, 1, 2, 3, 3])),
            Series(
                "v",
                Column[Int64](
                    [2, 6, 1, 7, 17, 0, 0],
                    [True, True, True, True, True, False, False],
                ),
            ),
        ]
    )
    var v = col("v")
    var fields: List[Expr] = [
        v.std(0).alias("sd"),
        v.var(1).alias("sample"),
        v.var(0).alias("pop"),
        v.len().alias("rows"),
    ]
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var expected = (
        frame.lazy()
        .group_by("key", maintain_order=True)
        .agg(fields)
        .collect(engine="cpu")
    )
    var got = snapshot.group_by("key", maintain_order=True).agg(fields)
    assert_true(got.equals(expected))
    assert_equal(got.item(0, "sd").float64(), Float64(2))
    assert_equal(got.item(0, "sample").float64(), Float64(8))
    assert_true(got.item(2, "sample").is_null())
    assert_true(got.item(3, "pop").is_null())
    var peak = snapshot.memory_info().peak_reserved
    var exact = ResidentFrame(frame, memory_limit_bytes=peak)
    assert_true(
        exact.group_by("key", maintain_order=True).agg(fields).equals(expected)
    )
    var short = ResidentFrame(frame, memory_limit_bytes=peak - 1)
    var launches = short.transfers()[2]
    with assert_raises(contains="budget"):
        _ = short.group_by("key").agg(fields)
    assert_equal(short.transfers()[2], launches)
    assert_equal(short.memory_info().live_reserved, live)
    assert_equal(short.group_by("key").agg(v.sum()).height(), 4)
    var offset = Int64(1) << 54
    var unstable = ResidentFrame(
        DataFrame(
            [
                Series("k", Column[Int32]([1, 1, 1])),
                Series("v", Column[Int64]([offset, offset + 1, offset + 2])),
            ]
        )
    )
    var retained = unstable.memory_info().live_reserved
    with assert_raises(contains="CPU adjudication"):
        _ = unstable.group_by("k").agg(v.var(0))
    assert_equal(unstable.memory_info().live_reserved, retained)
    assert_equal(
        unstable.group_by("k").agg(v.count()).item(0, "v").int64(), Int64(3)
    )


# requires: metal
def test_metal_resident_grouped_selection_retry() raises:
    from dataframe import StringColumn

    var labels = List[String]()
    var valid = List[Bool]()
    var keys = List[Int32]()
    var values = List[Int32]()
    for i in range(2157):
        labels.append("猫a" if i % 3 else "no")
        valid.append(i % 11 != 0)
        keys.append(Int32(i % 307))
        values.append(Int32(i % 73))
    var source = Series("s", StringColumn(labels^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [source.slice(3, 117), source.slice(120, 2031)]
            ),
            Series("k", Column[Int32](keys^)).slice(3, 2148),
            Series("__resident_mask", Column[Int32](values^)).slice(3, 2148),
        ]
    )
    var keep = col("s").str().starts_with("猫")
    var v = col("__resident_mask")
    var fields: List[Expr] = [v.sum().alias("sum"), v.len().alias("n")]
    var expected = (
        frame.lazy()
        .filter(keep)
        .group_by("k", maintain_order=True)
        .agg(fields)
        .collect(engine="cpu")
    )
    assert_equal(expected.height(), 307)
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        var grouped = snapshot.filter(keep).group_by("k", maintain_order=True)
        var before = snapshot.transfers()
        assert_true(grouped.agg(fields).equals(expected))
        var after = snapshot.transfers()
        # One filter, two table initializations and scans, one key gather.
        assert_equal(after[2] - before[2], 6)
        assert_true(after[0] - before[0] < 4096)
        assert_equal(snapshot.memory_info().live_reserved, live)
        var peak = snapshot.memory_info().peak_reserved
        var exact = ResidentFrame(
            frame, map_input=mapped, memory_limit_bytes=peak
        )
        assert_true(
            exact.filter(keep)
            .group_by("k", maintain_order=True)
            .agg(fields)
            .equals(expected)
        )
        var limited = ResidentFrame(
            frame, map_input=mapped, memory_limit_bytes=peak - 1
        )
        # A table for 256 groups still fits. Reuse the selection and
        # route every occurrence of the same key to the same retry.
        var split = limited.filter(keep).group_by("k", maintain_order=True)
        assert_true(split.agg(fields).equals(expected))
        assert_true(limited.memory_info().peak_reserved < peak)
        assert_equal(limited.memory_info().live_reserved, live)
        assert_true(
            limited.filter(keep).selected_indices()
            == snapshot.filter(keep).selected_indices()
        )
        var launches = snapshot.transfers()[2]
        with assert_raises(contains="Unsupported"):
            _ = snapshot.filter(keep).group_by("__resident_mask_").agg(fields)
        with assert_raises(contains="Unknown resident"):
            _ = grouped.agg(col("__resident_mask_").sum())
        assert_equal(snapshot.transfers()[2], launches)
        assert_equal(snapshot.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_grouped_selection_moments() raises:
    from dataframe import StringColumn

    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["a", "abc", "b", "a", "z", "x", "ab", "aaa"],
                    [True, True, True, False, True, False, True, True],
                ),
            ),
            Series(
                "k",
                Column[Int32](
                    [1, 1, 1, 2, 2, 2, 3, 3],
                    [True, True, True, True, True, True, False, False],
                ),
            ),
            Series("v", Column[Int32]([2, 6, 10, 4, 8, 10, 7, 9])),
        ]
    )
    var keep = col("s").str().starts_with("a") | col("s").is_null()
    var condition = col("v") > 0
    var v = col("v")
    var fields: List[Expr] = [
        v.sum().alias("total"),
        v.var(0).alias("variance"),
        v.std(1).alias("sd"),
        v.len().alias("rows"),
    ]
    for drop in [False, True]:
        var expected = (
            frame.lazy()
            .filter(keep)
            .filter(condition)
            .group_by("k", maintain_order=True, drop_null_keys=drop)
            .agg(fields)
            .collect(engine="cpu")
        )
        var grouped = (
            ResidentFrame(frame, map_input=True)
            .filter(keep)
            .filter(condition)
            .group_by("k", maintain_order=True, drop_null_keys=drop)
        )
        var actual = grouped.agg(fields)
        assert_true(actual.equals(expected))
        assert_equal(actual.item(1, "variance").float64(), Float64(9))
    var empty = (
        frame.clear().lazy().group_by("k").agg(fields).collect(engine="cpu")
    )
    var none = col("s").str().starts_with("never")
    assert_true(
        ResidentFrame(frame)
        .filter(none)
        .group_by("k")
        .agg(fields)
        .equals(empty)
    )
    var zero = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    assert_true(zero.filter(keep).group_by("k").agg(fields).equals(empty))
    assert_equal(zero.transfers()[2], 0)


# requires: metal
def test_metal_resident_grouped_conditional_values() raises:
    from dataframe import when, StringColumn

    var frame = DataFrame(
        [
            Series("k", Column[Int32]([2, 2, 2, 1, 1, 1])),
            Series(
                "p",
                Column[Int32](
                    [0, 1, 0, 1, 1, 0], [True, True, True, True, True, False]
                ),
            ),
            Series("v", Column[Int64]([Int64.max, 1, 4, 2, 3, 6])),
            Series("w", Column[Int64]([2, 3, 4, 5, 6, 7])),
            Series("s", StringColumn(["a", "a", "b", "a", "a", "a"])),
        ]
    )
    var p = col("p")
    var v = col("v")
    var w = col("w")
    var keep = col("s").str().starts_with("a")
    var simple = when(p > 0).then(v + 1).otherwise(0)
    var general = when(p > 0).then((v + w) * v).otherwise(0)
    var bad = when(p == 0).then(v + 1).otherwise(0)
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        var grouped = snapshot.filter(keep).group_by("k", maintain_order=True)
        for value in [simple.copy(), general.copy()]:
            var fields: List[Expr] = [
                value.sum().alias("sum"),
                value.max().alias("high"),
                value.count().alias("count"),
                v.len().alias("rows"),
                value.var(0).alias("variance"),
            ]
            var expected = (
                frame.lazy()
                .filter(keep)
                .group_by("k", maintain_order=True)
                .agg(fields)
                .collect(engine="cpu")
            )
            var before = snapshot.transfers()[2]
            var actual = grouped.agg(fields)
            assert_equal(snapshot.transfers()[2] - before, 5)
            for name in actual.columns():
                if name == "variance":
                    for row in range(actual.height()):
                        assert_true(
                            abs(
                                actual.item(row, name).float64()
                                - expected.item(row, name).float64()
                            )
                            < 1e-10
                        )
                else:
                    assert_true(
                        actual.column(name).equals(expected.column(name)), name
                    )
            assert_equal(snapshot.memory_info().live_reserved, live)
        with assert_raises(contains="checked-value"):
            _ = grouped.agg(bad.count())
        assert_equal(snapshot.memory_info().live_reserved, live)
        assert_equal(
            grouped.agg(simple.sum().alias("total")).item(0, "total").int64(),
            Int64(2),
        )


# requires: metal
def test_metal_resident_grouped_typed_values() raises:
    from dataframe import DataType

    var frame = DataFrame(
        [
            Series("key", Column[Int32]([1, 2, 1, 2, 3, 3])),
            Series("n", Column[Int32]([3, 7, 2, 5, 8, 3])),
            Series("w", Column[Int64]([5, 6, 7, 8, 9, 10])),
            Series("big", Column[Int64]([3, 4, 5, 6, Int64.max, Int64.min])),
        ]
    )
    var x = col("n").cast(DataType.INT64) * col("w")
    var narrow = col("big").cast(DataType.INT32, strict=False)
    var fields: List[Expr] = [
        x.sum().alias("total"),
        x.min().alias("low"),
        x.max().alias("high"),
        narrow.sum().alias("sum"),
        narrow.count().alias("count"),
        narrow.null_count().alias("missing"),
    ]
    var expected = (
        frame.lazy()
        .group_by("key", maintain_order=True)
        .agg(fields)
        .collect(engine="cpu")
    )
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var grouped = snapshot.group_by("key", maintain_order=True)
    var result = grouped.agg(fields)
    assert_true(result.equals(expected))
    assert_equal(result.item(2, "missing").int64(), Int64(2))
    with assert_raises(contains="checked-value"):
        _ = grouped.agg(col("big").cast(DataType.INT32).count())
    assert_equal(snapshot.memory_info().live_reserved, live)
    assert_true(grouped.agg(fields).equals(expected))


# requires: metal
def test_metal_resident_grouped_text_keys() raises:
    from dataframe import StringColumn

    # The first two labels have the same 32-bit FNV-1a hash. Byte
    # comparison must also distinguish empty, missing and embedded NUL.
    var labels = StringColumn(
        [
            "off",
            "costarring",
            "liquid",
            "",
            "x",
            "猫",
            "a\x00b",
            "a",
            "costarring",
            "liquid",
            "猫",
            "",
            "",
            "off",
        ],
        [
            True,
            True,
            True,
            True,
            False,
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
    )
    var words = Series("s", labels^)
    var frame = DataFrame(
        [
            Series._from_chunks([words.slice(1, 5), words.slice(6, 7)]),
            Series("i", Column[Int32]([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])),
            Series(
                "v", Column[Int32]([2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14])
            ),
        ]
    )
    var s = col("s")
    var v = col("v")
    var fields: List[Expr] = [
        s.count().alias("valid"),
        s.null_count().alias("absent"),
        s.len().alias("rows"),
        v.sum().alias("total"),
        v.var(0).alias("variance"),
    ]
    var keys: List[String] = ["s", "i"]
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        for drop in [False, True]:
            var expected = (
                frame.lazy()
                .group_by(keys, maintain_order=True, drop_null_keys=drop)
                .agg(fields)
                .collect(engine="cpu")
            )
            var grouped = snapshot.group_by(
                keys, maintain_order=True, drop_null_keys=drop
            )
            var actual = grouped.agg(fields)
            assert_true(actual.equals(expected))
            assert_equal(actual.height(), 6 if drop else 7)
            assert_equal(actual.item(0, "total").int64(), Int64(12))
            assert_equal(actual.item(1, "total").int64(), Int64(14))
            assert_equal(actual.item(2, "total").int64(), Int64(17))
            if not drop:
                assert_equal(actual.item(3, "absent").int64(), Int64(2))
                assert_equal(actual.item(3, "valid").int64(), Int64(0))
            assert_equal(snapshot.memory_info().live_reserved, live)
        var keep = s.str().starts_with("a") | s.is_null()
        var expected = (
            frame.lazy()
            .filter(keep)
            .group_by("s", maintain_order=True)
            .agg(fields)
            .collect(engine="cpu")
        )
        assert_true(
            snapshot.filter(keep)
            .group_by("s", maintain_order=True)
            .agg(fields)
            .equals(expected)
        )
        assert_equal(snapshot.memory_info().live_reserved, live)
        assert_true(snapshot.collect().equals(frame))
    var empty = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    assert_true(
        empty.group_by("s")
        .agg(fields)
        .equals(
            frame.clear().lazy().group_by("s").agg(fields).collect(engine="cpu")
        )
    )
    assert_equal(empty.transfers()[2], 0)


# requires: metal
def test_metal_resident_grouped_binary_keys() raises:
    from dataframe import DataType, StringColumn

    var bytes = List[List[UInt8]]()
    bytes.append(List[UInt8]([UInt8(255), 0]))
    bytes.append(List[UInt8]([UInt8(255)]))
    bytes.append(List[UInt8]())
    bytes.append(List[UInt8]([UInt8(11)]))
    bytes.append(List[UInt8]([UInt8(255), 0]))
    bytes.append(List[UInt8]([UInt8(255)]))
    var b = Series(
        "b",
        StringColumn.from_bytes(bytes, [True, True, True, False, True, True]),
    ).with_dtype(DataType.BINARY)
    var expected = b.slice(0, 4)
    var frame = DataFrame([b^])
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var key = col("b")
    var result = snapshot.group_by("b", maintain_order=True).agg(
        [
            key.count().alias("present"),
            key.null_count().alias("absent"),
            key.len().alias("n"),
        ]
    )
    assert_true(result.column("b").equals(expected))
    assert_true(
        result.column("n").equals(Series("n", Column[Int64]([2, 2, 1, 1])))
    )
    assert_true(
        result.column("present").equals(
            Series("present", Column[Int64]([2, 2, 1, 0]))
        )
    )
    assert_true(
        result.column("absent").equals(
            Series("absent", Column[Int64]([0, 0, 0, 1]))
        )
    )
    var reduced = (
        snapshot.filter(key.bin().starts_with(List[UInt8]([UInt8(255)])))
        .group_by("b", maintain_order=True)
        .agg(key.len().alias("n"))
    )
    assert_true(reduced.column("b").equals(expected.slice(0, 2)))
    assert_equal(snapshot.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_grouped_text_capacity() raises:
    from dataframe import StringColumn

    var names = List[String]()
    for row in range(4103):
        names.append("café_" + String(row % 307))
    var frame = DataFrame([Series("s", StringColumn(names^))])
    var rows = col("s").len().alias("n")
    var expected = (
        frame.lazy()
        .group_by("s", maintain_order=True)
        .agg(rows)
        .collect(engine="cpu")
    )
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var before = snapshot.transfers()
    var actual = snapshot.group_by("s", maintain_order=True).agg(rows)
    var after = snapshot.transfers()
    assert_true(actual.equals(expected))
    # Two table attempts plus exactly the offsets and selected byte gathers.
    assert_equal(after[2] - before[2], 6)
    assert_true(after[0] - before[0] < 4096)
    assert_equal(snapshot.memory_info().live_reserved, live)
    var peak = snapshot.memory_info().peak_reserved
    var exact = ResidentFrame(frame, memory_limit_bytes=peak)
    assert_true(
        exact.group_by("s", maintain_order=True).agg(rows).equals(expected)
    )
    var short = ResidentFrame(frame, memory_limit_bytes=peak - 1)
    assert_true(
        short.group_by("s", maintain_order=True).agg(rows).equals(expected)
    )
    assert_true(short.memory_info().peak_reserved < peak)
    assert_equal(short.memory_info().live_reserved, live)
    assert_true(short.collect().equals(frame))


# requires: metal
def test_metal_resident_grouped_packed_predicate_budget() raises:
    from dataframe import StringColumn
    from dataframe_metal.accelerator.gpu.target import METAL_SIMD32

    var labels = List[String]()
    var keys = List[Int32]()
    var values = List[Int32]()
    var valid = List[Bool]()
    for row in range(65571):
        labels.append("yes" if row % 5 else "no")
        keys.append(Int32(row % 7))
        values.append(Int32(row % 19))
        valid.append(row % 11 != 0)
    var frame = DataFrame(
        [
            Series("s", StringColumn(labels^, valid)),
            Series("k", Column[Int32](keys^)),
            Series("v", Column[Int32](values^)),
        ]
    ).slice(3, 65567)
    var v = col("v")
    var keep = col("s").str().starts_with("y") | (v >= 17)
    var total = v.sum().alias("total")
    var expected = (
        frame.lazy()
        .filter(keep)
        .group_by("k", maintain_order=True)
        .agg(total)
        .collect(engine="cpu")
    )
    var baseline = ResidentFrame(frame)
    var live = baseline.memory_info().live_reserved
    var result = (
        baseline.filter(keep).group_by("k", maintain_order=True).agg(total)
    )
    assert_true(result.equals(expected))
    var peak = baseline.memory_info().peak_reserved
    comptime if METAL_SIMD32:
        # Even the grouped table plus all masks fit below the size of a
        # single unpacked flag vector for this input.
        assert_true(peak - live < 4 * frame.height())
    var exact = ResidentFrame(frame, memory_limit_bytes=peak)
    assert_true(
        exact.filter(keep)
        .group_by("k", maintain_order=True)
        .agg(total)
        .equals(expected)
    )
    var short = ResidentFrame(frame, memory_limit_bytes=peak - 1)
    with assert_raises(contains="budget"):
        _ = short.filter(keep).group_by("k").agg(total)
    assert_equal(short.memory_info().live_reserved, live)
    for size in [1, 31, 32, 33, 63, 64, 65]:
        var part = frame.slice(0, size)
        var oracle = (
            part.lazy()
            .filter(keep)
            .group_by("k", maintain_order=True)
            .agg(total)
            .collect(engine="cpu")
        )
        assert_true(
            ResidentFrame(part)
            .filter(keep)
            .group_by("k", maintain_order=True)
            .agg(total)
            .equals(oracle)
        )


# requires: metal
def test_metal_resident_grouped_partition_order() raises:
    # Cross the largest single-table limit. The second visit to each key
    # occurs in reverse order, far from its first occurrence.
    var keys = List[Int32]()
    var values = List[Int32]()
    var valid = List[Bool]()
    var n = 65539
    for i in range(2 * n):
        var k = i if i < n else 2 * n - 1 - i
        keys.append(Int32(k - 91))
        valid.append(k > 1)
        values.append(Int32(i % 29 - 11))
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^, valid)),
            Series("v", Column[Int32](values^)),
        ]
    )
    var v = col("v")
    var fields: List[Expr] = [
        v.sum().alias("s"),
        v.len().alias("n"),
        v.min().alias("lo"),
    ]
    var expected = (
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg(fields)
        .collect(engine="cpu")
    )
    assert_equal(expected.height(), n - 1)
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var result = snapshot.group_by("k", maintain_order=True).agg(fields)
    assert_true(result.equals(expected))
    assert_equal(snapshot.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_grouped_partition_moments() raises:
    var keys = List[Int32]()
    var valid = List[Bool]()
    var values = List[Int32]()
    for row in range(8192):
        keys.append(Int32(row % 2048))
        valid.append(row % 2048 != 10)
        values.append(Int32(row // 2048))
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^, valid)),
            Series("v", Column[Int32](values^)),
        ]
    )
    var v = col("v")
    var fields: List[Expr] = [v.var(0).alias("var"), v.sum().alias("s")]
    var expected = (
        frame.lazy()
        .group_by("k", maintain_order=True, drop_null_keys=True)
        .agg(fields)
        .collect(engine="cpu")
    )
    var live = ResidentFrame(frame).memory_info().live_reserved
    # One 512-slot moment table and its readback fit, but 1024 do not.
    var limit = live + 480000
    var limited = ResidentFrame(frame, memory_limit_bytes=limit)
    var grouped = limited.group_by(
        "k", maintain_order=True, drop_null_keys=True
    )
    assert_true(grouped.agg(fields).equals(expected))
    assert_true(limited.memory_info().peak_reserved <= limit)
    assert_equal(limited.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_grouped_partition_skew() raises:
    from dataframe_metal.group_layout import (
        in_group_partition,
        split_group_partition,
        GROUP_PARTITION_SHIFT,
        DROP_NULL_GROUP_KEYS,
    )
    from dataframe_metal.accelerator.gpu.group_hash import _key_hash

    # Check both edges of the deepest prefix, including leading zeroes.
    for target in [UInt32(0), UInt32(0xABCDEF00), UInt32(0xFFFFFF00)]:
        var path = UInt32(0)
        assert_true(in_group_partition(target, path))
        for depth in range(24):
            var left, right = split_group_partition(path)
            var here = in_group_partition(target, left)
            assert_true(here != in_group_partition(target, right))
            path = left if here else right
        var flags = DROP_NULL_GROUP_KEYS | UInt64(UInt32.max)
        var word = flags | (UInt64(path) << GROUP_PARTITION_SHIFT)
        assert_equal(UInt32(word >> GROUP_PARTITION_SHIFT), path)
        assert_true(in_group_partition(target | 255, path))
        assert_true(not in_group_partition(target ^ 256, path))
        with assert_raises(contains="partition exceeds"):
            _ = split_group_partition(path)

    # All keys share ten leading hash bits. Force the 256-group limit
    # with a small budget and visit the same keys in reverse order.
    var distinct = List[Int32]()
    var i = 0
    while len(distinct) < 320 and i < 1000000:
        var part = _key_hash(Int64(i)) ^ UInt32(0xA24B_AED5)
        var hash_value = (UInt32(0x9E37_79B9) ^ part) * UInt32(0x9E37_79B9)
        hash_value ^= hash_value >> 16
        if (hash_value >> 22) == 0x2D5:
            distinct.append(Int32(i))
        i += 1
    assert_equal(len(distinct), 320)
    var keys = List[Int32]()
    var values = List[Int32]()
    var valid = List[Bool]()
    for row in range(640):
        keys.append(distinct[row if row < 320 else 639 - row])
        values.append(Int32(row % 7))
        valid.append(row != 0)
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^, valid)),
            Series("v", Column[Int32](values^)),
        ]
    )
    var v = col("v")
    var fields: List[Expr] = [v.var(0).alias("var"), v.sum().alias("s")]
    var expected = (
        frame.lazy()
        .group_by("k", maintain_order=True, drop_null_keys=True)
        .agg(fields)
        .collect(engine="cpu")
    )
    assert_equal(expected.height(), 320)
    var live = ResidentFrame(frame).memory_info().live_reserved
    var limit = live + 480000
    var snapshot = ResidentFrame(frame, memory_limit_bytes=limit)
    var result = snapshot.group_by(
        "k", maintain_order=True, drop_null_keys=True
    ).agg(fields)
    assert_true(result.equals(expected))
    assert_true(snapshot.memory_info().peak_reserved <= limit)
    assert_equal(snapshot.memory_info().live_reserved, live)
