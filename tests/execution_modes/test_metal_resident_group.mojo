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
