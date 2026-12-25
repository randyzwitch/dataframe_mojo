"""Resident snapshots have independent lifetimes and charge one upload."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.resident import ResidentFrame


def _snapshot() raises -> ResidentFrame:
    var x = Series._from_chunks(
        [
            Series("x", Column[Int32]([99, -1, 2], [True, True, False])).slice(
                1, 2
            ),
            Series("x", Column[Int32]([3, 4])),
        ]
    )
    return ResidentFrame(
        DataFrame(
            [
                x^,
                Series("y", Column[Float32]([1.5, 2, 3, 4])),
                Series("z", Column[Int64]([1, 2, 3, 4])),
            ]
        )
    )


# requires: metal
def test_metal_resident_reuses_owned_columns() raises:
    var snapshot = _snapshot()
    var before = snapshot.transfers()
    var live = snapshot.memory_info().live_reserved
    assert_equal(before[0], 65)
    assert_equal(live, 65)
    for i in range(3):
        var subtotal = snapshot.select(
            col("x").sum().alias("total"), predicate=col("x") > i
        )
        # A sum of Int32 values is Int64.
        assert_equal(subtotal.column("total").int64().value(0), Int64(7))
        var all_rows = snapshot.select(col("x").sum())
        assert_equal(all_rows.column("x").int64().value(0), Int64(6))
        var wide = snapshot.select(col("z").sum(), predicate=col("z") <= 2)
        assert_equal(wide.column("z").int64().value(0), Int64(3))
        var floating = snapshot.select(
            col("y").sum(), predicate=col("y") >= 2.0
        )
        assert_equal(floating.column("y").float32().value(0), Float32(9))
    var after = snapshot.transfers()
    assert_equal(after[0], before[0])
    assert_equal(after[2] - before[2], 12)
    assert_equal(after[3] - before[3], 12)
    assert_true(after[1] > 0)
    assert_equal(snapshot.memory_info().live_reserved, live)
    with assert_raises():
        _ = snapshot.select(col("x").sum(), predicate=col("z") > 1)
    assert_equal(
        snapshot.select(col("x").mean()).column("x").float64().value(0),
        Float64(2),
    )


# requires: metal
def test_metal_resident_empty_pressure_and_overflow() raises:
    var empty = ResidentFrame(
        DataFrame([Series("x", Column[Int32](List[Int32]()))])
    )
    var total = empty.select(col("x").sum())
    assert_equal(total.column("x").int64().value(0), Int64(0))
    assert_equal(empty.transfers()[2], 0)
    var f = DataFrame([Series("x", Column[Int32]([Int32.max, 1]))])
    with assert_raises():
        _ = ResidentFrame(f, memory_limit_bytes=7)
    var small = ResidentFrame(f, memory_limit_bytes=8)
    with assert_raises():
        _ = small.select(col("x").sum())
    assert_equal(small.memory_info().live_reserved, 8)
    # Int32 values that add up past Int32 give an Int64 value. Int64 values
    # that add up past Int64 raise, and the snapshot stays usable.
    var table = ResidentFrame(f)
    var past32 = table.select(col("x").sum())
    assert_equal(past32.column("x").int64().value(0), Int64(Int32.max) + 1)
    assert_equal(table.memory_info().live_reserved, 8)
    var kept = table.select(col("x").sum(), predicate=col("x") < 10)
    assert_equal(kept.column("x").int64().value(0), Int64(1))
    var wide = ResidentFrame(
        DataFrame([Series("x", Column[Int64]([Int64.max, 1]))])
    )
    with assert_raises(contains="overflow"):
        _ = wide.select(col("x").sum())
    assert_equal(wide.memory_info().live_reserved, 16)
    var fits = wide.select(col("x").sum(), predicate=col("x") < 10)
    assert_equal(fits.column("x").int64().value(0), Int64(1))


# requires: metal
def test_metal_resident_rank_after_sum() raises:
    var snapshot = _snapshot()
    var uploads = snapshot.transfers()[0]
    _ = snapshot.select(col("x").sum())
    assert_equal(snapshot.topk_indices("x", 2), List[Int]([1, 3]))
    assert_equal(
        snapshot.topk_indices("x", 4, nulls_last=True), List[Int]([3, 2, 0, 1])
    )
    assert_equal(
        snapshot.topk_indices("z", 3, descending=False), List[Int]([0, 1, 2])
    )
    assert_equal(snapshot.transfers()[0], uploads)
    assert_equal(snapshot.memory_info().live_reserved, 65)
    with assert_raises():
        _ = snapshot.topk_indices("y", 2)
    with assert_raises():
        _ = snapshot.topk_indices("missing", 2)
    with assert_raises():
        _ = snapshot.topk_indices("x", 0)


# requires: metal
def test_metal_resident_summary() raises:
    var table = _snapshot()
    var before = table.transfers()
    var stats = table.select(
        [
            col("x").count().alias("n"),
            col("x").null_count().alias("missing"),
            col("x").mean().alias("avg"),
            col("x").min().alias("lo"),
            col("y").max().alias("hi"),
            col("z").sum().alias("sum"),
            col("z").var(ddof=0).alias("pop"),
            col("z").std().alias("sd"),
        ]
    )
    assert_equal(stats.column("n").int64().value(0), Int64(3))
    assert_equal(stats.column("missing").int64().value(0), Int64(1))
    assert_equal(stats.column("avg").float64().value(0), Float64(2))
    assert_equal(stats.column("lo").int32().value(0), Int32(-1))
    assert_equal(stats.column("hi").float32().value(0), Float32(4))
    assert_equal(stats.column("sum").int64().value(0), Int64(10))
    assert_equal(stats.column("pop").float64().value(0), Float64(1.25))
    assert_true(
        abs(stats.column("sd").float64().value(0) - 1.2909944487358056) < 1e-12
    )
    assert_equal(table.transfers()[2] - before[2], 1)
    assert_equal(table.memory_info().live_reserved, 65)

    var filtered = table.select(
        [col("y").mean().alias("m"), col("x").max().alias("mx")],
        predicate=col("z") > 2,
    )
    assert_equal(filtered.column("m").float64().value(0), Float64(3.5))
    assert_equal(filtered.column("mx").int32().value(0), Int32(4))
    var empty = ResidentFrame(
        DataFrame([Series("x", Column[Int64](List[Int64]()))])
    )
    var result = empty.select(
        [
            col("x").var().alias("v"),
            col("x").mean().alias("m"),
            col("x").count().alias("n"),
        ]
    )
    assert_equal(result.column("m").null_count(), 1)
    assert_equal(result.column("v").null_count(), 1)
    assert_equal(result.column("n").int64().value(0), Int64(0))
    assert_equal(empty.transfers()[2], 0)
    var invalid = ResidentFrame(
        DataFrame([Series("x", Column[Float32]([1, 2], [False, False]))])
    )
    var missing = invalid.select(
        [
            col("x").min().alias("lo"),
            col("x").null_count().alias("n"),
            col("x").std().alias("s"),
        ]
    )
    assert_equal(missing.column("lo").null_count(), 1)
    assert_equal(missing.column("n").int64().value(0), Int64(2))
    assert_equal(missing.column("s").null_count(), 1)
    with assert_raises():
        _ = table.select([col("z").median()])
