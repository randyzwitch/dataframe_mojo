"""Resident snapshots have independent lifetimes and charge one upload."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.storage.boolean import BoolColumn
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
    var across = snapshot.select(col("z").sum(), predicate=col("x") > 1)
    assert_equal(across.column("z").int64().value(0), Int64(7))
    assert_equal(
        snapshot.select(col("x").mean()).column("x").float64().value(0),
        Float64(2),
    )


def _mapped_snapshot() raises -> ResidentFrame:
    var source = DataFrame(
        [
            Series(
                "i32", Column[Int32]([9, 2, 7, 4], [True, False, True, True])
            ).slice(1, 3),
            Series("other", Column[Int32]([22, 16, 9, 4, 10])).slice(2, 3),
            Series("i64", Column[Int64]([0, 2, 3, 4])).slice(1, 3),
            Series("f32", Column[Float32]([0, 2, 3, 4])).slice(1, 3),
        ]
    )
    return ResidentFrame(source, map_input=True)


# requires: metal
def test_metal_resident_maps_owned_native_columns_and_keeps_backing() raises:
    from dataframe import cov

    var mapped = _mapped_snapshot()
    assert_equal(mapped.transfers()[0], 0)
    assert_true(mapped.memory_info().mapped_input > 0)
    assert_equal(len(mapped._backing), 4)
    var subtotal = mapped.select(col("i32").sum())
    assert_equal(subtotal.column("i32").dtype(), DataType.INT32.sum_type())
    assert_equal(
        subtotal.column("i32").cast(DataType.INT64).int64().value(0), Int64(11)
    )
    assert_equal(
        mapped.topk_indices("i32", 3, nulls_last=True), List[Int]([1, 2, 0])
    )
    var stats = mapped.select([cov(col("i32"), col("other")).alias("v")])
    assert_equal(stats.column("v").float64().value(0), Float64(-9))
    var filtered = _mapped_snapshot().filter(col("i64") >= 3)
    var result = filtered.select(col("f32").sum())
    assert_equal(result.column("f32").float32().value(0), Float32(7))
    assert_equal(filtered.topk_indices("i64", 3), List[Int]([2, 1]))

    var small_source = DataFrame([Series("x", Column[Int32]([3, 4]))])
    var small = ResidentFrame(
        small_source, memory_limit_bytes=8, map_input=True
    )
    assert_equal(small.transfers()[0], 8)
    assert_equal(small.memory_info().live_reserved, 8)
    assert_equal(len(small._backing), 0)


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
    assert_equal(snapshot.topk_indices("y", 2), List[Int]([3, 2]))
    assert_equal(snapshot.transfers()[0], uploads)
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


# requires: metal
def test_metal_resident_filter_chain() raises:
    var base = _snapshot()
    var before = base.transfers()
    var subset = base.filter(col("z") >= 2).filter(col("y") < 4.0)
    assert_equal(base.transfers()[0], before[0])
    assert_equal(base.transfers()[2], before[2])
    var stats = subset.select(
        [
            col("x").mean().alias("m"),
            col("z").sum().alias("sum"),
            col("x").null_count().alias("missing"),
            col("z").var(ddof=0).alias("v"),
        ]
    )
    assert_equal(stats.column("m").float64().value(0), Float64(3))
    assert_equal(stats.column("sum").int64().value(0), Int64(5))
    assert_equal(stats.column("missing").int64().value(0), Int64(1))
    assert_equal(stats.column("v").float64().value(0), Float64(0.25))
    assert_equal(base.transfers()[2] - before[2], 1)
    var prior = subset.transfers()
    assert_equal(subset.topk_indices("x", 4), List[Int]([1, 2]))
    assert_equal(subset.transfers()[3] - prior[3], 1)
    assert_equal(subset.transfers()[1] - prior[1], 16)
    assert_equal(
        subset.topk_indices("x", 4, nulls_last=True), List[Int]([2, 1])
    )
    assert_equal(subset.filter(col("x") > 4).topk_indices("z", 2), List[Int]())
    assert_equal(base.topk_indices("z", 2), List[Int]([3, 2]))
    assert_equal(base.memory_info().live_reserved, 65)
    var kept = _snapshot().filter(col("x").is_null())
    assert_equal(
        kept.select(col("z").sum()).column("z").int64().value(0), Int64(2)
    )
    with assert_raises():
        _ = kept.filter(col("bad") > 2).topk_indices("z", 1)
    assert_equal(kept.memory_info().live_reserved, 65)


# requires: metal
def test_metal_resident_pair_statistics() raises:
    from dataframe import Expr, corr, cov
    from std.math import isnan

    var left = Series._from_chunks(
        [
            Series("x", Column[Int32]([0, 1, 2], [True, True, False])).slice(
                1, 2
            ),
            Series("x", Column[Int32]([3, 4, 5])),
        ]
    )
    var right = Series._from_chunks(
        [
            Series("y", Column[Int32]([9, 8, 7, 6], [True, True, True, False])),
            Series("y", Column[Int32]([5])),
        ]
    )
    var frame = ResidentFrame(DataFrame([left^, right^]))
    var live = frame.memory_info().live_reserved
    var before = frame.transfers()
    var measures: List[Expr] = [
        corr(col("x"), col("y")).alias("r"),
        cov(col("x"), col("y")).alias("sample"),
        cov(col("x"), col("y"), ddof=0).alias("population"),
        cov(col("x"), col("y"), ddof=3).alias("insufficient"),
    ]
    var stats = frame.select(measures)
    assert_equal(frame.transfers()[0], before[0])
    assert_equal(frame.transfers()[3] - before[3], 1)
    assert_equal(stats.column("r").float64().value(0), Float64(-1))
    assert_equal(stats.column("sample").float64().value(0), Float64(-4))
    assert_equal(stats.column("population").float64().value(0), Float64(-8) / 3)
    assert_equal(stats.column("insufficient").float64().value(0), Float64(0))
    var filtered = frame.filter(col("x") > 1).select(measures)
    assert_equal(filtered.column("sample").float64().value(0), Float64(-2))
    var empty = frame.filter(col("y") < 0).select(measures)
    assert_true(isnan(empty.column("r").float64().value(0)))
    assert_equal(empty.column("sample").null_count(), 1)
    var one = frame.select(measures, predicate=col("x") > 4)
    assert_true(isnan(one.column("r").float64().value(0)))
    assert_equal(one.column("sample").float64().value(0), Float64(0))
    assert_equal(frame.memory_info().live_reserved, live)
    with assert_raises():
        _ = frame.select(corr(col("x"), col("y"), method="spearman"))
    with assert_raises():
        _ = frame.select(cov(col("x"), col("y"), ddof=-1))
    var extreme = ResidentFrame(
        DataFrame(
            [
                Series("x", Column[Int32]([Int32.min, Int32.max])),
                Series("y", Column[Int32]([Int32.max, Int32.min])),
            ]
        )
    )
    var wide = extreme.select(measures)
    assert_equal(wide.column("r").float64().value(0), Float64(-1))
    assert_equal(
        wide.column("sample").float64().value(0),
        -Float64(4294967295) * Float64(4294967295) / 2,
    )
    var offset = ResidentFrame(
        DataFrame(
            [
                Series(
                    "x",
                    Column[Int32]([Int32.max, Int32.max - 1, Int32.max - 2]),
                ),
                Series("y", Column[Int32]([9, 10, 11])),
            ]
        )
    )
    assert_equal(
        offset.select(measures).column("sample").float64().value(0), Float64(-1)
    )
    var constant = ResidentFrame(
        DataFrame(
            [
                Series("x", Column[Int32]([1, 1])),
                Series("y", Column[Int32]([0, 2])),
            ]
        )
    )
    assert_true(isnan(constant.select(measures).column("r").float64().value(0)))
    var small = ResidentFrame(
        DataFrame([Series("x", Column[Int32]([1, 2]))]), memory_limit_bytes=8
    )
    with assert_raises():
        _ = small.select(cov(col("x"), col("x")))
    assert_equal(small.memory_info().live_reserved, 8)


# requires: metal
def test_metal_resident_pair_rejects_floating_inputs() raises:
    from dataframe import corr, cov
    from std.math import nan

    # Resident Float32 is valid for summaries, including a column with a
    # NaN. A paired query must reject it before dispatch or integer conversion.
    var snapshot = ResidentFrame(
        DataFrame(
            [
                Series("x", Column[Int32]([1, 2, 3])),
                Series("y", Column[Float32]([1, nan[DType.float32](), 3])),
            ]
        )
    )
    var before = snapshot.transfers()
    with assert_raises():
        _ = snapshot.select(corr(col("x"), col("y")))
    with assert_raises():
        _ = snapshot.select(cov(col("y"), col("x")))
    assert_equal(snapshot.transfers()[2], before[2])
    assert_equal(snapshot.transfers()[1], before[1])

    # Scaling either input into Float32 would lose the information needed
    # for the CPU correlation and covariance on the original frame.
    var original = DataFrame(
        [
            Series("x", Column[Float64]([-1e300, 0, 1e300])),
            Series("y", Column[Float64]([1e-300, 0, -1e-300])),
        ]
    )
    var retained = ResidentFrame(original)
    assert_true(retained.collect().equals(original))
    var launches = retained.transfers()[2]
    with assert_raises():
        _ = retained.select(corr(col("x"), col("y")))
    with assert_raises():
        _ = retained.select(cov(col("x"), col("y")))
    assert_equal(launches, retained.transfers()[2])
    assert_equal(original.column("x").float64().value(2), Float64(1e300))
    assert_equal(original.column("y").float64().value(2), Float64(-1e-300))


# requires: metal
def test_metal_resident_selected_indices_preserve_original_payload_order() raises:
    var keys = List[Int32]()
    var scores = List[Float32]()
    var valid = List[Bool]()
    var expected = List[Int]()
    for i in range(1031):
        keys.append(Int32(i % 7))
        scores.append(Float32(i % 11))
        valid.append(i % 17 != 0)
        if i >= 3 and i % 7 > 2 and i % 11 <= 6 and i % 17 != 0:
            expected.append(i - 3)
    var frame = DataFrame(
        [
            Series("id", Column[Int32](keys^, valid)),
            Series("x", Column[Float32](scores^)),
        ]
    ).slice(3, 1028)
    for mapped in [True, False]:
        var base = ResidentFrame(frame, map_input=mapped)
        var live = base.memory_info().live_reserved
        var before = base.transfers()
        var all = base.selected_indices()
        assert_equal(len(all), frame.height())
        assert_equal(all[1027], 1027)
        assert_equal(base.transfers()[2], before[2])
        var view = base.filter(col("x") <= 6.0).filter(col("id") > 2)
        for _ in range(2):
            var rows = view.selected_indices()
            assert_equal(rows, expected)
            assert_true(frame.take(rows).equals(frame.take(expected)))
            assert_equal(base.memory_info().live_reserved, live)
        assert_true(base.transfers()[2] > before[2])
        assert_true(base.transfers()[0] - before[0] < frame.height() * 4)
        assert_equal(len(view.filter(col("id") > 9).selected_indices()), 0)
        with assert_raises(contains="Unsupported"):
            _ = base.filter(col("unknown") > 0).selected_indices()
    var empty = ResidentFrame(frame.slice(0, 0))
    assert_equal(len(empty.filter(col("id") > 0).selected_indices()), 0)
    # A full selection mask alone exceeds the remaining space. Check
    # source-relative tickets and shifted validity across many windows.
    var bounded = ResidentFrame(frame, memory_limit_bytes=10240)
    var held = bounded.memory_info().live_reserved
    var selected = bounded.filter(col("x") <= 6.0).filter(col("id") > 2)
    var starts = bounded.transfers()[2]
    assert_equal(selected.selected_indices(), expected)
    assert_true(bounded.transfers()[2] - starts > 3)
    assert_equal(selected.selected_indices(), expected)
    assert_equal(
        bounded.filter(col("x") >= 0.0).selected_indices(),
        bounded.selected_indices(),
    )
    assert_equal(len(bounded.filter(col("x") > 100.0).selected_indices()), 0)
    assert_equal(bounded.memory_info().live_reserved, held)
    assert_true(bounded.memory_info().peak_reserved <= 10240)
    var limited = ResidentFrame(frame, memory_limit_bytes=8500)
    var live = limited.memory_info().live_reserved
    with assert_raises(contains="budget"):
        _ = limited.filter(col("id") > 2).selected_indices()
    assert_equal(limited.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_mixed_pairs_and_summaries_keep_requested_order() raises:
    from dataframe import Expr, corr, cov

    var frame = ResidentFrame(
        DataFrame(
            [
                Series("x", Column[Int32]([1, 2, 3, 4, 5, 6])),
                Series(
                    "y",
                    Column[Int32](
                        [2, 4, 6, 8, 10, 12],
                        [True, True, False, True, True, True],
                    ),
                ),
                Series("a", Column[Int32]([10, 20, 30, 40, 50, 60])),
                Series("b", Column[Int32]([3, 6, 9, 12, 15, 18])),
                Series(
                    "z",
                    Column[Int64](
                        [10, 20, 0, 40, 50, 60],
                        [True, True, False, True, True, True],
                    ),
                ),
            ]
        )
    )
    var expressions: List[Expr] = [
        col("z").sum().alias("total"),
        corr(col("x"), col("y")).alias("xy_corr"),
        cov(col("a"), col("b"), ddof=0).alias("ab_population"),
        cov(col("x"), col("y")).alias("xy_sample"),
        corr(col("a"), col("b")).alias("ab_corr"),
        col("z").null_count().alias("__resident_selected"),
        col("z").count().alias("z_count"),
    ]
    var live_bytes = frame.memory_info().live_reserved
    var selected = frame.filter(col("x") > 1).select(
        expressions, predicate=col("x") < 5
    )
    assert_equal(frame.memory_info().live_reserved, live_bytes)
    var names: List[String] = [
        "total",
        "xy_corr",
        "ab_population",
        "xy_sample",
        "ab_corr",
        "__resident_selected",
        "z_count",
    ]
    assert_equal(selected.columns(), names)
    assert_equal(selected.item(0, "total").int64(), Int64(60))
    assert_equal(selected.item(0, "xy_corr").float64(), Float64(1))
    assert_equal(selected.item(0, "xy_sample").float64(), Float64(4))
    assert_equal(selected.item(0, "ab_population").float64(), Float64(20))
    assert_equal(selected.item(0, "ab_corr").float64(), Float64(1))
    assert_equal(selected.item(0, "__resident_selected").int64(), Int64(1))
    assert_equal(selected.item(0, "z_count").int64(), Int64(2))
    with assert_raises():
        _ = frame.select(
            [
                corr(col("x"), col("a")).alias("duplicate"),
                col("z").sum().alias("duplicate"),
            ]
        )


# requires: metal
def test_metal_resident_collect_reads_snapshot_and_filters_in_windows() raises:
    var source = DataFrame(
        [
            Series(
                "i32",
                Column[Int32](
                    [90, 1, 2, 3, 4, 5],
                    [True, True, False, True, True, True],
                ),
            ).slice(1, 5),
            Series("i64", Column[Int64]([10, 11, 12, 13, 14, 15])).slice(1, 5),
            Series(
                "f32", Column[Float32]([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
            ).slice(1, 5),
        ]
    )
    for mapped in [False, True]:
        var snapshot = ResidentFrame(source, map_input=mapped)
        var before = snapshot.transfers()
        var all_rows = snapshot.collect()
        assert_true(all_rows.equals(source))
        assert_equal(snapshot.transfers()[0], before[0])
        assert_equal(snapshot.transfers()[1] - before[1], 81)
        var filtered = (
            snapshot.filter(col("i64") >= 12).filter(col("f32") < 5.0).collect()
        )
        assert_true(filtered.equals(source.take([1, 2, 3])))
        var after = snapshot.transfers()
        assert_true(after[0] > before[0])
        assert_true(after[1] > before[1])
        assert_true(after[2] > before[2])
        assert_true(snapshot.collect().equals(source))
        assert_equal(snapshot.transfers()[0], after[0])
        assert_true(
            snapshot.filter(col("i32") > 100).collect().equals(source.clear())
        )


# requires: metal
def test_metal_resident_collect_observes_budget() raises:
    var source = DataFrame([Series("x", Column[Int32]([7, 8]))])
    var snapshot = ResidentFrame(source, memory_limit_bytes=8)
    with assert_raises(contains="budget"):
        _ = snapshot.collect()
    assert_equal(snapshot.memory_info().live_reserved, 8)


# requires: metal
def test_metal_resident_collect_crosses_readback_windows() raises:
    var values = List[Int32]()
    var valid = List[Bool]()
    for row in range(601):
        values.append(Int32(row))
        valid.append(row % 7 != 0)
    var source = DataFrame(
        [Series("x", Column[Int32](values^, valid)).slice(1, 600)]
    )
    var snapshot = ResidentFrame(source, memory_limit_bytes=3072)
    var initial = snapshot.memory_info().live_reserved
    var downloaded = snapshot.transfers()[1]
    assert_true(snapshot.collect().equals(source))
    # 2400 value bytes plus 75 bitmap bytes and shared window edges.
    assert_true(snapshot.transfers()[1] - downloaded < 2500)
    assert_equal(snapshot.memory_info().live_reserved, initial)
    var wanted = List[Int]()
    for i in range(600):
        if (i + 1) % 7 and i + 1 >= 31:
            wanted.append(i)
    var selected = snapshot.filter(col("x") >= 31)
    assert_true(selected.collect().equals(source.take(wanted)))
    assert_true(selected.collect().equals(source.take(wanted)))
    assert_equal(snapshot.memory_info().live_reserved, initial)


# requires: metal
def test_metal_resident_collect_projected_pages_and_readback() raises:
    var ids = List[Int32]()
    var tags = List[Int32]()
    var values = List[Int64]()
    var valid = List[Bool]()
    var wanted = List[Int]()
    for i in range(301):
        ids.append(Int32(i))
        tags.append(Int32(i % 3))
        values.append(Int64(10 * i))
        valid.append(i % 5 != 0)
        if i > 0 and i % 3 == 1:
            wanted.append(i - 1)
    var source = DataFrame(
        [
            Series("id", Column[Int32](ids^)),
            Series("g", Column[Int32](tags^)),
            Series("v", Column[Int64](values^, valid)),
        ]
    ).slice(1, 300)
    var projected = DataFrame([source.column("v"), source.column("id")])
    var snapshot = ResidentFrame(source, memory_limit_bytes=5500)
    var initial = snapshot.memory_info().live_reserved
    var before = snapshot.transfers()
    var order: List[String] = ["v", "id"]
    assert_true(
        snapshot.collect(columns=["id"], offset=71, limit=4).equals(
            DataFrame([source.column("id").slice(71, 4)])
        )
    )
    assert_equal(snapshot.transfers()[1] - before[1], 16)
    var view = snapshot.filter(col("g") == 1)
    var expected = projected.take(wanted)
    var start = snapshot.transfers()
    assert_true(
        view.collect(columns=order, offset=14, limit=21).equals(
            expected.slice(14, 21)
        )
    )
    assert_true(snapshot.transfers()[1] - start[1] < 1500)
    assert_true(
        view.collect(columns=order, offset=98, limit=Int(Int64.max)).equals(
            expected.slice(98)
        )
    )
    assert_true(
        view.collect(columns=order, offset=101).equals(projected.clear())
    )
    var downloads = snapshot.transfers()[1]
    assert_true(view.collect(columns=order, limit=0).equals(projected.clear()))
    assert_true(
        snapshot.collect(columns=order, offset=301).equals(projected.clear())
    )
    assert_equal(downloads, snapshot.transfers()[1])
    with assert_raises(contains="Duplicate"):
        _ = snapshot.collect(columns=["id", "id"])
    with assert_raises(contains="offset"):
        _ = snapshot.collect(offset=-1)
    with assert_raises(contains="limit"):
        _ = snapshot.collect(limit=-2)
    assert_true(snapshot.collect().equals(source))
    assert_equal(snapshot.memory_info().live_reserved, initial)
    assert_true(snapshot.memory_info().peak_reserved <= 5500)


# requires: metal
def test_metal_resident_collect_preserves_payload_width_and_temporal_metadata() raises:
    from dataframe import lit

    var right = Series("u64", Column[UInt64]([UInt64.max, 1, 0, 42]))
    var frame = DataFrame(
        [
            Series(
                "f64",
                Column[Float64](
                    [1e300, 0, -1e-300, 2], [True, False, True, True]
                ),
            ),
            Series("i8", Column[Int8]([-128, -1, 0, 127])),
            Series("i16", Column[Int16]([-32768, 1, 0, 32767])),
            Series("u8", Column[UInt8]([0, 1, 2, 255])),
            Series("u16", Column[UInt16]([0, 65535, 1, 3])),
            Series("u32", Column[UInt32]([0, UInt32.max, 1, 3])),
            Series._from_chunks([right.slice(0, 2), right.slice(2, 2)]),
            Series("f16", Column[Float16]([0.5, -1, 2, 4])),
            Series("x", Column[Int32]([1, 2, 3, 4])),
            Series(
                "t",
                Column[Int64](
                    [99, 0, 3, 2, 1], [True, True, False, True, True]
                ),
            )
            .slice(1, 4)
            .with_dtype(DataType.datetime("ms", "UTC")),
        ]
    )
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        assert_true(snapshot.collect().equals(frame))
        var rows = snapshot.filter(col("x") >= 2)
        assert_true(rows.collect().equals(frame.slice(1, 3)))
        var time = snapshot.filter(
            col("t") >= lit(Int64(1), DataType.datetime("ms", "UTC"))
        )
        assert_true(time.collect().equals(frame.slice(2, 2)))
        var indices: List[Int] = [2, 3]
        assert_equal(time.selected_indices(), indices)
        with assert_raises(contains="Unsupported"):
            _ = snapshot.filter(
                col("t") >= lit(Int64(1), DataType.datetime("us", "UTC"))
            ).collect()
        assert_equal(snapshot.topk_indices("u64", 2), List[Int]([0, 3]))
        assert_equal(snapshot.memory_info().live_reserved, live)
        assert_true(snapshot.collect().equals(frame))
    var empty = ResidentFrame(frame.clear())
    assert_true(empty.collect().equals(frame.clear()))


# requires: metal
def test_metal_resident_collect_dictionary_and_decimal_payloads() raises:
    from dataframe.dtype import CategoricalDictionary

    var dictionary = CategoricalDictionary()
    dictionary.append("snow")
    dictionary.append("雪")
    var labels = Series(
        "cat",
        Column[UInt32](
            [0, 1, UInt32.max, 0, 1], [True, True, False, True, True]
        ),
    ).with_dtype(DataType.categorical(dictionary^))
    var levels: List[String] = ["B", "A"]
    for i in range(260):
        levels.append(String(i))
    var frame = DataFrame(
        [
            Series("key", Column[Int32]([4, 0, 2, 1])),
            Series._from_chunks([labels.slice(1, 1), labels.slice(2, 3)]),
            Series("small", Column[UInt8]([0, 1, 0, 1])).with_dtype(
                DataType.enum(["B", "A"])
            ),
            Series("wide", Column[UInt16]([0, 1, 260, 257])).with_dtype(
                DataType.enum(levels)
            ),
            Series(
                "cost",
                Column[Int32]([42, -1234, 0, 999], [True, True, False, True]),
            ).with_dtype(DataType.decimal(8, 2, 32)),
            Series(
                "price", Column[Int64]([999999999999999999, -1, 12, 0])
            ).with_dtype(DataType.decimal(18, 4, 64)),
        ]
    )
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        var copy = snapshot.collect()
        assert_true(copy.equals(frame))
        for name in frame.columns():
            assert_true(copy.column(name).dtype() == frame.column(name).dtype())
        var rows: List[Int] = [0, 2]
        var page = snapshot.filter(col("key") >= 2).collect()
        assert_true(page.equals(frame.take(rows)))
        assert_true(
            snapshot.collect(columns=["cat", "wide"], offset=1, limit=2).equals(
                DataFrame(
                    [
                        frame.column("cat").slice(1, 2),
                        frame.column("wide").slice(1, 2),
                    ]
                )
            )
        )
        for name in ["cat", "small", "cost", "price"]:
            with assert_raises():
                _ = snapshot.topk_indices(name, 2)
        assert_equal(snapshot.memory_info().live_reserved, live)
    var too_wide = DataFrame(
        [Series("x", Column[Int128]([1])).with_dtype(DataType.decimal(30, 5))]
    )
    with assert_raises(contains="Unsupported"):
        _ = ResidentFrame(too_wide)


# requires: metal
def test_metal_resident_bool_bitmap_roundtrip_slices_and_chunks() raises:
    var first = Series(
        "flag",
        BoolColumn([True, False, True, True], [True, False, True, True]),
    ).slice(1, 3)
    var second = Series(
        "flag", BoolColumn([False, True, True], [True, True, False])
    ).slice(1, 2)
    var flags = Series._from_chunks([first^, second^])
    var frame = DataFrame(
        [flags.copy(), Series("id", Column[Int32]([10, 11, 12, 13, 14]))]
    )
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        assert_equal(snapshot.transfers()[2], 0)
        var roundtrip = snapshot.collect(columns=["flag"])
        assert_true(roundtrip.column("flag").equals(flags))
        assert_equal(snapshot.transfers()[2], 0)
        assert_equal(snapshot.transfers()[1], 2)
        var chosen = snapshot.filter(col("flag")).collect(columns=["id"])
        assert_true(chosen.column("id").equals(frame.column("id").slice(1, 3)))
        var filtered = snapshot.filter(col("id") > 10).collect(columns=["flag"])
        assert_true(filtered.column("flag").equals(flags.slice(1, 4)))


# requires: metal
def test_metal_resident_bool_empty_and_budget_rejection() raises:
    var empty = ResidentFrame(
        DataFrame([Series("flag", BoolColumn(List[Bool]()))])
    )
    assert_equal(empty.collect().column("flag").dtype(), DataType.BOOL)
    assert_equal(empty.transfers()[2], 0)
    var frame = DataFrame([Series("flag", BoolColumn([True, False, True]))])
    with assert_raises(contains="budget"):
        _ = ResidentFrame(frame, memory_limit_bytes=1)


# requires: metal
def test_metal_resident_bool_window_crosses_bytes_and_constant_chunks() raises:
    var part = Series("x", BoolColumn([True, False, True, True, False]))
    var flags = Series._from_chunks(
        [
            part.copy(),
            Series("x", BoolColumn._repeated(False, 9, True)),
            Series("x", BoolColumn._repeated(True, 4, False)),
            part.copy(),
        ]
    )
    var snapshot = ResidentFrame(DataFrame([flags.copy()]))
    assert_equal(snapshot.transfers()[0], 6)
    for start in range(16):
        var page = snapshot.collect(offset=start, limit=8)
        assert_true(page.column("x").equals(flags.slice(start, 8)))

    var small = ResidentFrame(DataFrame([flags.copy()]), memory_limit_bytes=175)
    var hits = small.filter(col("x")).selected_indices()
    assert_equal(hits, [0, 2, 3, 18, 20, 21])
    assert_true(small.transfers()[2] > 1)


# requires: metal
def test_metal_resident_sparse_page_skips_gaps_in_one_payload_wait() raises:
    var flags = List[Int32]()
    var values = List[Int64]()
    var valid = List[Bool]()
    for i in range(4098):
        flags.append(Int32(i in [1, 3, 4, 1028, 4095, 4096]))
        values.append(Int64(i) * 7)
        valid.append(i != 1028)
    var source = DataFrame(
        [
            Series("keep", Column[Int32](flags^)),
            Series("v", Column[Int64](values^, valid)),
        ]
    ).slice(1, 4096)
    for mapped in [False, True]:
        var snapshot = ResidentFrame(source, map_input=mapped)
        var initial = snapshot.memory_info().live_reserved
        var view = snapshot.filter(col("keep") == 1)
        var before = snapshot.transfers()
        var indices = view.selected_indices()
        var selected = snapshot.transfers()
        var page = view.collect(columns=["v"], offset=1, limit=4)
        var after = snapshot.transfers()
        var expected = DataFrame(
            [
                Series(
                    "v",
                    Column[Int64](
                        [21, 28, 0, 28665], [True, True, False, True]
                    ),
                )
            ]
        )
        assert_true(page.equals(expected))
        assert_equal(len(indices), 6)
        # Count and status plus four Int64 values and validity bytes.
        assert_equal(after[1] - selected[1], 8 + 4 * 9)
        assert_equal(after[3] - selected[3], 2)
        assert_true(after[1] - selected[1] < selected[1] - before[1])
        assert_equal(snapshot.memory_info().live_reserved, initial)
        assert_true(view.collect().equals(source.take(indices)))


# requires: metal
def test_metal_resident_ranked_payload() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var scores = Series(
        "s",
        Column[Int32](
            [99, 3, 9, 0, 9, 7, 1], [True, True, True, False, True, True, True]
        ),
    ).slice(1, 6)
    var frame = DataFrame(
        [
            scores.copy(),
            Series("d", Column[Int64]([0, 1, 2, 3, 4, 5])).with_dtype(
                DataType.DATE
            ),
            Series(
                "v",
                Column[Float64](
                    [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
                    [True, True, False, False, True, True],
                ),
            ),
            Series(
                "flag",
                BoolColumn(
                    [True, False, False, True, True, True],
                    [True, True, True, False, True, True],
                ),
            ),
        ]
    )
    for mapped in [True, False]:
        var base = ResidentFrame(frame, map_input=mapped)
        var source = base.filter(col("s") > 2)
        # The filter uploads its predicate descriptor each time. Returning
        # the payload should have exactly the same upload cost as indices.
        var initial = source.transfers()
        assert_equal(source.topk_indices("s", 3), List[Int]([1, 3, 4]))
        var before = source.transfers()
        var got = source.topk("s", 3, columns=["v", "flag", "d"])
        var after = source.transfers()
        assert_equal(after[0] - before[0], before[0] - initial[0])
        # Three tickets, two eight-byte fields and one Bool, each with
        # one validity byte per selected value.
        assert_equal(after[1] - before[1], 3 * (4 + 9 + 9 + 2))
        assert_equal(got.height(), 3)
        assert_equal(got.width(), 3)
        assert_true(got.column("d").dtype() == DataType.DATE)
        assert_true(got.item(0, "v").float64() == 1.5)
        assert_true(got.item(1, "v").is_null())
        assert_true(got.item(1, "flag").is_null())
        assert_true(got.item(2, "flag").bool())
        assert_true(got.item(2, "v").float64() == 4.5)
        var ascending = base.topk(
            "s", 2, descending=False, nulls_last=True, columns=["s"]
        )
        assert_true(ascending.item(0, "s").int32() == 1)
        assert_true(ascending.item(1, "s").int32() == 3)
        var fewer = source.topk("s", 8)
        assert_true(fewer.height() == 4)
        assert_true(fewer.item(3, "s").int32() == 3)
        var empty = source.filter(col("s") > 10).topk("s", 2, columns=["d"])
        assert_true(
            empty.height() == 0 and empty.column("d").dtype() == DataType.DATE
        )
        with assert_raises(contains="Duplicate"):
            _ = source.topk("s", 2, columns=["s", "s"])


# requires: metal
def test_metal_resident_fragmented_page_retains_tickets() raises:
    var ids = List[Int32]()
    var values = List[Float64]()
    var flags = List[Bool]()
    var valid = List[Bool]()
    var matches = List[Int]()
    for i in range(66054):
        ids.append(Int32(i % 3))
        values.append(Float64(i) + 0.125)
        flags.append(i % 7 != 4)
        valid.append(i % 11 != 3)
        if i >= 5 and i % 3 == 1:
            matches.append(i - 5)
    var source = DataFrame(
        [
            Series("tag", Column[Int32](ids^)),
            Series("d", Column[Float64](values^, valid)),
            Series("b", BoolColumn(flags^, valid)),
        ]
    ).slice(5, 66049)
    var projected = source.select(["b", "d"]).take(matches)
    for mapped in [False, True]:
        var base = ResidentFrame(source, map_input=mapped)
        var view = base.filter(col("tag") == 1)
        var initial = base.memory_info().live_reserved
        for start in [5, 21803]:
            var before = base.transfers()
            var actual = view.collect(
                columns=["b", "d"], offset=start, limit=143
            )
            var after = base.transfers()
            assert_true(actual.equals(projected.slice(start, 143)))
            var windows = 1 if start == 5 else 2
            # One count and status per window, then only the requested values
            # and validity bytes. No input ticket array leaves the device.
            assert_equal(after[1] - before[1], 8 * windows + 143 * 11)
            assert_equal(after[3] - before[3], 3 * windows)
            assert_equal(base.memory_info().live_reserved, initial)
        var before = base.transfers()
        assert_true(view.collect(offset=len(matches)).equals(source.clear()))
        assert_equal(base.transfers()[1] - before[1], 16)
        assert_equal(base.memory_info().live_reserved, initial)
        assert_true(view.collect().equals(source.take(matches)))
        assert_equal(base.memory_info().live_reserved, initial)


# requires: metal
def test_metal_resident_page_budget_switches_between_gathers() raises:
    var tags = List[Int32]()
    var values = List[Int64]()
    var wanted = List[Int]()
    for i in range(4096):
        tags.append(Int32(i % 2))
        values.append(Int64(i + 1000))
        if i % 2 == 0:
            wanted.append(i)
    var frame = DataFrame(
        [
            Series("tag", Column[Int32](tags^)),
            Series("day", Column[Int64](values^)).with_dtype(DataType.DATE),
        ]
    )
    var expected = DataFrame([frame.column("day")]).take(wanted)
    # 52,000 spare bytes fit the existing host ticket route for a whole
    # window and a small device page, but not a worst-case full gather.
    var budget = 4096 * 12 + 52000
    var table = ResidentFrame(frame, memory_limit_bytes=budget)
    var live = table.memory_info().live_reserved
    var view = table.filter(col("tag") == 0)
    for small in [True, False, True]:
        var before = table.transfers()
        var page = view.collect(columns=["day"], limit=128 if small else -1)
        var after = table.transfers()
        if small:
            assert_true(page.equals(expected.slice(0, 128)))
            assert_equal(after[1] - before[1], 8 + 128 * 9)
            assert_equal(after[3] - before[3], 2)
        else:
            assert_true(page.equals(expected))
            assert_equal(after[3] - before[3], 3)
        assert_equal(page.column("day").dtype(), DataType.DATE)
        assert_true(table.memory_info().peak_reserved <= budget)
        assert_equal(table.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_variable_payloads_and_ranked_pages() raises:
    from dataframe import StringColumn

    var labels = List[String]()
    var blobs = List[List[UInt8]]()
    var valid = List[Bool]()
    var keys = List[Int32]()
    for i in range(65577):
        labels.append(String("é🙂") + String(i) + "雪" if i % 13 else String())
        var raw: List[UInt8] = [0, 255, UInt8(i % 251)]
        if i % 17 == 0:
            raw = List[UInt8]()
        blobs.append(raw^)
        valid.append(i % 7 != 0)
        keys.append(Int32(i % 11))
    var words = Series("s", StringColumn(labels^, valid))
    var mixed = Series._from_chunks(
        [words.slice(3, 531), words.slice(534, 65040)]
    )
    var bytes = Series("b", StringColumn.from_bytes(blobs, valid)).with_dtype(
        DataType.BINARY
    )
    var frame = DataFrame(
        [
            mixed.copy(),
            Series("x", Column[Int32](keys^)).slice(3, 65571),
            bytes.slice(3, 65571),
        ]
    )
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        assert_true(snapshot.collect().equals(frame))
        var view = snapshot.filter(col("x") >= 3)
        var ids = view.selected_indices()
        var expected = frame.take(ids)
        assert_true(view.collect().equals(expected))
        var before = view.transfers()
        var page = view.collect(columns=["b", "s"], offset=3, limit=21)
        var want = expected.slice(3, 21)
        var download = 8 + 4 * 22 * 2
        for name in ["s", "b"]:
            assert_true(page.column(name).equals(want.column(name)))
            var field = want.column(name).rechunk()
            ref column = field._data[StringColumn]
            for row in range(21):
                if column.is_valid(row):
                    download += column._byte_length(row)
        assert_equal(view.transfers()[1] - before[1], download)
        var ranked = view.topk_indices("x", 128)
        assert_true(view.topk("x", 128).equals(frame.take(ranked)))
        assert_true(
            view.select([col("x").null_count().alias("n")]).item(0, "n").int64()
            == 0
        )
        assert_equal(snapshot.memory_info().live_reserved, live)
        var none = view.filter(col("x") < 0).collect()
        assert_equal(none.height(), 0)
        assert_equal(none.column("b").dtype(), DataType.BINARY)


def _text_view_after_release() raises -> ResidentFrame:
    from dataframe import StringColumn

    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["hidden", "a\x00b", "", "é", "🙂"],
                    [False, True, True, True, True],
                ),
            ),
            Series("i", Column[Int32]([0, 1, 2, 3, 4])),
        ]
    )
    return ResidentFrame(frame, map_input=True).filter(col("i") > 0)


# requires: metal
def test_metal_resident_text_lifetime_and_budget() raises:
    from dataframe import StringColumn

    var view = _text_view_after_release()
    var expected = Series("s", StringColumn(["a\x00b", "", "é", "🙂"]))
    assert_true(view.collect(columns=["s"]).column("s").equals(expected))
    assert_true(
        view.topk("i", 2, columns=["s"])
        .column("s")
        .equals(expected.take([3, 2]))
    )
    var only = DataFrame([Series("s", StringColumn(["0123456789", "", "xx"]))])
    # Four offsets and twelve bytes, staged once at construction.
    with assert_raises(contains="memory budget"):
        _ = ResidentFrame(only, memory_limit_bytes=55)
    var bounded = ResidentFrame(only, memory_limit_bytes=56)
    assert_equal(bounded.memory_info().live_reserved, 28)
    assert_true(bounded.collect().equals(only))
    assert_true(bounded.collect(offset=1, limit=1).equals(only.slice(1, 1)))
    assert_equal(bounded.memory_info().live_reserved, 28)
    var empty = only.slice(0, 0)
    assert_true(
        ResidentFrame(empty, memory_limit_bytes=0).collect().equals(empty)
    )


# requires: metal
def test_metal_resident_byte_windows_split_one_value() raises:
    from dataframe import StringColumn

    # Put a four-byte scalar across a one-MiB transfer boundary.
    var bytes = List[UInt8](length=1048575, fill=65)
    var large = String(unsafe_from_utf8=Span(bytes)) + "🙂end"
    var words = List[String](length=303, fill="ok")
    words[221] = large.copy()
    var ids = List[Int32](length=303, fill=0)
    ids[221] = 3
    ids[223] = 1
    var frame = DataFrame(
        [Series("k", Column[Int32](ids^)), Series("s", StringColumn(words^))]
    )
    var resident = ResidentFrame(frame)
    var live = resident.memory_info().live_reserved
    var page = resident.filter(col("k") > 0)
    var before = page.transfers()
    var result = page.collect(columns=["s"])
    assert_equal(result.column("s").string().value(0), large)
    assert_equal(result.column("s").string().value(1), "ok")
    assert_equal(
        page.transfers()[1] - before[1], 8 + 12 + large.byte_length() + 2
    )
    assert_true(page.topk("k", 2, columns=["s"]).equals(result))
    assert_equal(resident.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_short_text_pages_skip_unselected_bytes() raises:
    from dataframe import StringColumn

    var bytes = List[UInt8](length=1048577, fill=106)
    var big = String(unsafe_from_utf8=Span(bytes))
    for n in [5, 31, 32, 33, 255, 65541]:
        var keys = List[Int32](length=n, fill=0)
        var strings = List[String](length=n, fill="")
        keys[n - 5] = 1
        keys[n - 2] = 2
        keys[n - 1] = 3
        strings[n - 5] = "é"
        strings[n - 4] = big.copy()
        strings[n - 2] = "blue"
        strings[n - 1] = "🙂"
        var frame = DataFrame(
            [
                Series("k", Column[Int32](keys^)),
                Series("s", StringColumn(strings^)),
            ]
        )
        var page = ResidentFrame(frame).filter(col("k") > 0)
        var before = page.transfers()
        var result = page.collect(columns=["s"], limit=2)
        assert_true(
            result.column("s").equals(Series("s", StringColumn(["é", "blue"])))
        )
        # Eight status bytes per window and three offsets plus six bytes.
        assert_equal(
            page.transfers()[1] - before[1], (16 if n > 65536 else 8) + 12 + 6
        )
        assert_true(page.collect(offset=1).equals(frame.slice(n - 2, 2)))


# requires: metal
def test_metal_resident_text_rejects_bad_device_ranges() raises:
    from dataframe import StringColumn

    var frame = DataFrame(
        [
            Series("k", Column[Int32]([0, 1, 0])),
            Series("s", StringColumn(["a", "b", "c"])),
        ]
    )
    var page = ResidentFrame(frame).filter(col("k") > 0)
    var ctx = page._scope.context()
    var directory = page._text["s"][].directory.copy()
    var live = page.memory_info().live_reserved
    # Fault injection into a private snapshot. No payload copy may be
    # attempted for reversed, out-of-bounds or nonempty null spans.
    for first in [UInt32(3), UInt32(1), UInt32(0x80000001)]:
        var bad: List[UInt32] = [0, first, UInt32(4 if first == 1 else 2), 3]
        page._scope.enqueue_upload(ctx, directory, bad.unsafe_ptr())
        page._scope.synchronize()
        _ = bad^
        with assert_raises(contains="Invalid resident text ticket or length"):
            _ = page.collect(columns=["s"])
        assert_equal(page.memory_info().live_reserved, live)
    var good: List[UInt32] = [0, 1, 2, 3]
    page._scope.enqueue_upload(ctx, directory, good.unsafe_ptr())
    page._scope.synchronize()
    _ = good^
    assert_equal(page.collect(columns=["s"]).column("s").string().value(0), "b")


# requires: metal
def test_metal_resident_text_host_tickets_skip_large_gaps() raises:
    from dataframe import StringColumn

    var keys = List[Int32](length=4096, fill=0)
    var strings = List[String](length=4096, fill="")
    var bytes = List[UInt8](length=3000, fill=65)
    keys[1] = 1
    keys[2] = 1
    keys[4095] = 1
    strings[1] = "a"
    strings[2] = "b"
    strings[12] = String(unsafe_from_utf8=Span(bytes))
    strings[4095] = "z"
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^)),
            Series("s", StringColumn(strings^)),
        ]
    )
    # 52,000 spare bytes allow the full flag window, but the conservative
    # device gather estimate exceeds it without a page limit.
    var budget = 4096 * 8 + 4 + 3003 + 52000
    var view = ResidentFrame(frame, memory_limit_bytes=budget).filter(
        col("k") > 0
    )
    var live = view.memory_info().live_reserved
    var before = view.transfers()
    var got = view.collect(columns=["s"])
    assert_true(
        got.column("s").equals(Series("s", StringColumn(["a", "b", "z"])))
    )
    assert_true(view.transfers()[1] - before[1] < 256)
    assert_true(view.transfers()[3] - before[3] > 3)
    assert_true(view.memory_info().peak_reserved <= budget)
    assert_equal(view.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_text_predicate_selection_and_ranking() raises:
    from dataframe import StringColumn

    var labels = List[String]()
    var blobs = List[List[UInt8]]()
    var valid = List[Bool]()
    var ids = List[Int32]()
    for i in range(1043):
        labels.append(
            ["", "a", "aé", "aab", "é", "猫", "🙂", "A", "abb", "ab", "a\x00b"][
                i % 11
            ]
        )
        blobs.append(List[UInt8]([UInt8(i % 3), 255, 0]))
        valid.append(i % 13 != 0)
        ids.append(Int32(i - 3))
    var words = Series("s", StringColumn(labels^, valid))
    var raw = Series("b", StringColumn.from_bytes(blobs, valid)).with_dtype(
        DataType.BINARY
    )
    var frame = DataFrame(
        [
            Series._from_chunks([words.slice(3, 38), words.slice(41, 995)]),
            raw.slice(3, 1033),
            Series("id", Column[Int32](ids^)).slice(3, 1033),
        ]
    )
    var base = ResidentFrame(frame)
    var live = base.memory_info().live_reserved
    var s = col("s").str()
    var key: List[UInt8] = [0, 255]
    var labels_in: List[String] = ["é", "ab", ""]
    for predicate in [
        s.starts_with("a"),
        ~s.ends_with("b"),
        s.contains("é", literal=True),
        s.contains("", literal=True),
        s.contains("[a-z]+"),
        s.contains("^(é|a+)b?$"),
        ~s.contains("^(a|猫)"),
        s.contains("(?s)^.$"),
        col("s").ne_missing("ab"),
        ~col("s").ne_missing("ab"),
        col("s") < "ab",
        col("s").is_in(labels_in),
        col("b").bin().contains(key),
        ~col("b").bin().ends_with(key),
    ]:
        var expected = frame.lazy().filter(predicate).collect(engine="cpu")
        var selected = List[Int]()
        for j in range(expected.height()):
            selected.append(Int(expected.item(j, "id").int32()))
        var view = base.filter(predicate)
        var before = view.transfers()
        assert_equal(view.selected_indices(), selected)
        assert_true(view.transfers()[2] > before[2])
        assert_true(view.collect().equals(expected))
        var want = expected.slice(2, 7)
        assert_true(
            view.collect(columns=["b", "s"], offset=2, limit=7)
            .column("b")
            .equals(want.column("b"))
        )
        var ranked = List[Int]()
        for j in range(min(7, len(selected))):
            ranked.append(selected[len(selected) - 1 - j])
        assert_equal(view.topk_indices("id", 7), ranked)
        assert_true(
            view.topk("id", 7, columns=["s"])
            .column("s")
            .equals(frame.column("s").take(ranked))
        )
        assert_equal(base.memory_info().live_reserved, live)
    var none = base.filter(s.starts_with("never"))
    assert_equal(len(none.selected_indices()), 0)
    assert_equal(none.collect().height(), 0)
    assert_equal(none.topk("id", 7).height(), 0)
    var empty = ResidentFrame(frame.slice(0, 0), memory_limit_bytes=0)
    assert_equal(empty.filter(s.contains("a|b")).collect().height(), 0)
    assert_equal(empty.transfers()[2], 0)
    with assert_raises(contains="Unsupported"):
        _ = base.filter(s.contains("(a?)*")).selected_indices()
    var chain = base.filter(s.contains("a")).filter(col("id") > 4)
    assert_true(
        chain.collect().equals(
            frame.lazy()
            .filter(s.contains("a") & (col("id") > 4))
            .collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_resident_text_predicate_transfers_and_budget() raises:
    from dataframe import StringColumn

    var labels = List[String]()
    var indices = List[Int]()
    for row in range(1025):
        labels.append("x" if row % 3 else "y")
        if row % 3:
            indices.append(row)
    var frame = DataFrame([Series("s", StringColumn(labels^))])
    var base = ResidentFrame(frame, memory_limit_bytes=10300)
    var live = base.memory_info().live_reserved
    var view = base.filter(col("s").str().starts_with("x"))
    for _ in range(2):
        var before = view.transfers()
        assert_equal(view.selected_indices(), indices)
        # Three windows of 429, 429 and 167 rows. Upload three padded
        # pattern words and five block prefixes. The original 1,025 bytes
        # and 1,026 offsets stay resident.
        assert_equal(view.transfers()[0] - before[0], 3 * 8 + 5 * 4)
        assert_equal(base.memory_info().live_reserved, live)
    assert_true(
        view.collect(offset=294, limit=20).equals(
            frame.take(indices).slice(294, 20)
        )
    )
    var small = DataFrame([Series("s", StringColumn(["a", "b"]))])
    var tight = ResidentFrame(small, memory_limit_bytes=28)
    var before = tight.transfers()
    with assert_raises(contains="memory budget"):
        _ = tight.filter(col("s").str().contains("(a|b)")).selected_indices()
    assert_equal(tight.transfers()[2], before[2])
    assert_equal(tight.memory_info().live_reserved, 14)


# requires: metal
def test_metal_resident_intersects_text_and_numeric_masks() raises:
    from dataframe import StringColumn

    var words = List[String]()
    var scores = List[Int32]()
    var payload = List[List[UInt8]]()
    var valid_text = List[Bool]()
    var valid_key = List[Bool]()
    var ids = List[Int32]()
    for i in range(1035):
        words.append(["aba", "aéb", "a", "", "é", "ab", "ba", "aa"][i % 8])
        scores.append(Int32(i % 23))
        payload.append(List[UInt8]([UInt8(255), UInt8(i % 5)]))
        valid_key.append(i % 7 != 2)
        valid_text.append(i % 13 != 5)
        ids.append(Int32(i - 3))
    var frame = DataFrame(
        [
            Series("s", StringColumn(words^, valid_text)),
            Series("x", Column[Int32](scores^, valid_key)),
            Series("b", StringColumn.from_bytes(payload, valid_key)).with_dtype(
                DataType.BINARY
            ),
            Series("id", Column[Int32](ids^)),
        ]
    ).slice(3, 1029)
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var prefix = col("s").str().starts_with("a")
    var ending = col("s").str().contains("(é|a)b$")
    var key = (col("x") >= 4) & (col("x") <= 17)
    var raw = ~col("b").bin().ends_with(List[UInt8]([UInt8(2)]))
    for predicate in [
        prefix & key,
        key & prefix,
        prefix & ending,
        (prefix & key) & (raw & ending),
        (col("s").ne_missing("ab") & (col("x") > 8)),
        ((col("x") > 20) | (col("x") < 3)) & prefix,
    ]:
        var expected = frame.lazy().filter(predicate).collect(engine="cpu")
        var selected = List[Int]()
        for i in range(expected.height()):
            selected.append(Int(expected.item(i, "id").int32()))
        var view = snapshot.filter(predicate)
        var before = view.transfers()
        assert_equal(view.selected_indices(), selected)
        assert_true(view.transfers()[0] - before[0] < frame.height() * 4)
        assert_true(view.collect().equals(expected))
        assert_true(
            view.collect(columns=["s"], offset=7, limit=11)
            .column("s")
            .equals(expected.slice(7, 11).column("s"))
        )
        var want = List[Int]()
        for i in range(min(11, len(selected))):
            want.append(selected[len(selected) - 1 - i])
        assert_equal(view.topk_indices("id", 11), want)
        assert_true(
            view.topk("id", 11, columns=["s"])
            .column("s")
            .equals(frame.column("s").take(want))
        )
        assert_equal(snapshot.memory_info().live_reserved, live)
    var mixed = snapshot.filter(prefix).filter(key).filter(raw).filter(ending)
    var expected = (
        frame.lazy().filter(prefix & key & raw & ending).collect(engine="cpu")
    )
    assert_true(mixed.collect().equals(expected))
    assert_equal(snapshot.memory_info().live_reserved, live)
    for mixed_predicate in [
        prefix | key,
        ~(prefix & key),
        (raw | key) & (prefix | ending),
        ~(raw | (key & prefix)),
    ]:
        var actual = snapshot.filter(mixed_predicate).collect()
        assert_true(
            actual.equals(
                frame.lazy().filter(mixed_predicate).collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_resident_predicate_chain_windows_and_preflight() raises:
    from dataframe import StringColumn

    var labels = List[String]()
    var ids = List[Int]()
    for i in range(1025):
        labels.append(["a", "b", "c"][i % 3])
        if i % 3 == 1:
            ids.append(i)
    var frame = DataFrame([Series("s", StringColumn(labels^))])
    var base = ResidentFrame(frame, memory_limit_bytes=10300)
    var live = base.memory_info().live_reserved
    var keep = col("s").str().starts_with("b")
    var view = base.filter(~col("s").str().ends_with("a")).filter(keep)
    assert_equal(view.selected_indices(), ids)
    assert_true(
        view.collect(offset=136, limit=18).equals(
            frame.take(ids).slice(136, 18)
        )
    )
    assert_equal(base.memory_info().live_reserved, live)
    var small = DataFrame([Series("s", StringColumn(["a", "b"]))])
    var tight = ResidentFrame(small, memory_limit_bytes=64)
    var before = tight.transfers()
    with assert_raises(contains="memory budget"):
        _ = (
            tight.filter(keep)
            .filter(col("s").str().contains("(a|b)"))
            .selected_indices()
        )
    assert_equal(tight.transfers()[0], before[0])
    assert_equal(tight.transfers()[2], before[2])
    assert_equal(tight.memory_info().live_reserved, 14)
    assert_equal(tight.filter(keep).selected_indices(), List[Int]([1]))


# requires: metal
def test_metal_resident_filtered_summary_reuses_selection() raises:
    from dataframe import StringColumn, Expr, corr, cov

    var labels = List[String]()
    var valid = List[Bool]()
    var numbers = List[Int32]()
    var scaled = List[Int32]()
    var wide = List[Int64]()
    var missing = List[Bool]()
    for i in range(4101):
        labels.append(["a", "aba", "é", "ab", "", "other"][i % 6])
        valid.append(i % 17 != 3)
        numbers.append(Int32(i % 19))
        scaled.append(2 * Int32(i % 19))
        wide.append(Int64(i % 11))
        missing.append(i % 13 != 2)
    var words = Series("label", StringColumn(labels^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks([words.slice(3, 97), words.slice(100, 3999)]),
            Series("x", Column[Int32](numbers^, missing)).slice(3, 4096),
            Series("y", Column[Int32](scaled^)).slice(3, 4096),
            Series("__resident_mask", Column[Int64](wide^, missing)).slice(
                3, 4096
            ),
        ]
    )
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var text = col("label").str().contains("^(a+|é|ab)$")
    var keep = col("y") > 6
    var z = col("__resident_mask")
    var ordinary: List[Expr] = [
        z.sum().alias("total"),
        z.count().alias("n"),
        z.null_count().alias("__resident_selected"),
        col("x").min().alias("lo"),
        col("y").max().alias("hi"),
    ]
    var expected = (
        frame.lazy()
        .filter(text & keep)
        .select_exprs(ordinary)
        .collect(engine="cpu")
    )
    var view = snapshot.filter(text)
    var before = snapshot.transfers()
    var simple = view.select(ordinary, predicate=keep.copy())
    assert_true(simple.equals(expected))
    var after = snapshot.transfers()
    # One numeric predicate, one regex stage, one reduction.
    assert_equal(after[2] - before[2], 3)
    assert_true(after[1] - before[1] < 4 * frame.height())
    var mixed = ordinary.copy()
    mixed.append(corr(col("x"), col("y")).alias("xy"))
    mixed.append(cov(col("x"), col("y"), ddof=0).alias("population"))
    mixed.append(corr(col("y"), col("x")).alias("yx"))
    var stats = snapshot.filter(keep & text).select(mixed)
    var final = snapshot.transfers()
    for name in expected.columns():
        assert_true(stats.column(name).equals(expected.column(name)))
    assert_true(abs(stats.item(0, "xy").float64() - 1) < 1e-12)
    assert_true(abs(stats.item(0, "yx").float64() - 1) < 1e-12)
    var reference = (
        frame.lazy()
        .filter(text & keep)
        .select(cov(col("x"), col("y"), ddof=0))
        .collect(engine="cpu")
    )
    assert_true(
        abs(
            stats.item(0, "population").float64()
            - reference.column(reference.columns()[0]).float64().value(0)
        )
        < 1e-8
    )
    # Each distinct ordered pair consumes the existing flags, requiring
    # only one further launch and nine Int64 partials per 256 rows.
    assert_equal(final[2] - after[2], 5)
    assert_equal(final[0] - after[0], after[0] - before[0])
    assert_equal(final[1] - after[1], after[1] - before[1] + 2 * 16 * 9 * 8)
    assert_equal(snapshot.memory_info().live_reserved, live)
    var selected = snapshot.select(
        z.sum().alias("total"), predicate=text.copy()
    )
    assert_true(
        selected.equals(
            frame.lazy()
            .filter(text)
            .select(z.sum().alias("total"))
            .collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_resident_filtered_summary_moments_nulls_and_budget() raises:
    from dataframe import StringColumn, Expr, corr, cov

    var binary: List[List[UInt8]] = [
        [255, 0],
        [255, 0],
        [2],
        [255, 0],
        [255, 0],
        [255, 0],
    ]
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["a", "a", "a", "b", "a", "a"],
                    [True, True, True, True, False, True],
                ),
            ),
            Series(
                "b",
                StringColumn.from_bytes(
                    binary, [True, True, True, True, True, True]
                ),
            ).with_dtype(DataType.BINARY),
            Series("x", Column[Int32]([1, 3, 5, 7, 9, 11])),
            Series(
                "f",
                Column[Float32](
                    [1, 3, 5, 7, 9, 11], [True, True, True, True, True, False]
                ),
            ),
        ]
    )
    var s = col("s").str()
    var blob = col("b").bin().starts_with(List[UInt8]([UInt8(255)]))
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var subset = snapshot.filter(blob).filter(s.starts_with("a"))
    var exprs: List[Expr] = [
        col("f").var(ddof=0).alias("v"),
        col("f").std(ddof=0).alias("sd"),
        col("f").mean().alias("avg"),
        col("f").null_count().alias("missing"),
        col("x").sum().alias("total"),
    ]
    var result = subset.select(exprs)
    assert_equal(result.item(0, "v").float64(), Float64(1))
    assert_equal(result.item(0, "sd").float64(), Float64(1))
    assert_equal(result.item(0, "avg").float64(), Float64(2))
    assert_equal(result.item(0, "missing").int64(), Int64(1))
    assert_equal(result.item(0, "total").int64(), Int64(15))
    var pair = subset.select(cov(col("x"), col("x"), ddof=0).alias("v"))
    assert_true(abs(pair.item(0, "v").float64() - Float64(56) / 3) < 1e-12)
    var none = snapshot.filter(s.starts_with("none")).select(exprs)
    assert_equal(none.column("v").null_count(), 1)
    assert_equal(none.item(0, "missing").int64(), Int64(0))
    var empty = ResidentFrame(frame.slice(0, 0), memory_limit_bytes=0)
    var empty_stats = empty.filter(blob).select(exprs)
    assert_equal(empty_stats.column("avg").null_count(), 1)
    assert_equal(empty_stats.item(0, "missing").int64(), Int64(0))
    assert_equal(empty.transfers()[2], 0)
    with assert_raises():
        _ = subset.select(col("__resident_mask").sum())
    with assert_raises():
        _ = subset.select(col("f").median())
    with assert_raises():
        _ = subset.select(corr(col("x"), col("f")))
    assert_equal(snapshot.memory_info().live_reserved, live)
    assert_true(subset.select(exprs).equals(result))
    var bounded = ResidentFrame(frame, memory_limit_bytes=512)
    var held = bounded.memory_info().live_reserved
    with assert_raises(contains="memory budget"):
        _ = bounded.filter(s.starts_with("a")).select(exprs)
    assert_equal(bounded.memory_info().live_reserved, held)
    assert_equal(
        bounded.filter(s.starts_with("a")).selected_indices(),
        List[Int]([0, 1, 2, 5]),
    )


# requires: metal
def test_metal_resident_boolean_truth_tables() raises:
    from dataframe import StringColumn

    # All 27 combinations of true, false and missing for three independent
    # leaves, repeated across SIMD groups and a partial last block.
    var names = List[String]()
    var valid_names = List[Bool]()
    var numbers = List[Int32]()
    var valid_numbers = List[Bool]()
    var flags = List[Bool]()
    var valid_flags = List[Bool]()
    var ids = List[Int32]()
    for i in range(1037):
        var x = i % 3
        var y = (i // 3) % 3
        var z = (i // 9) % 3
        names.append("aé" if x == 1 else "b")
        valid_names.append(x != 2)
        numbers.append(Int32(y))
        valid_numbers.append(y != 2)
        flags.append(z == 1)
        valid_flags.append(z != 2)
        ids.append(Int32(i - 3))
    var frame = DataFrame(
        [
            Series("s", StringColumn(names^, valid_names)),
            Series("x", Column[Int32](numbers^, valid_numbers)),
            Series("ok", BoolColumn(flags, valid_flags)),
            Series("id", Column[Int32](ids^)),
        ]
    ).slice(3, 1031)
    var base = ResidentFrame(frame)
    var live = base.memory_info().live_reserved
    var a = col("s").str().contains("^(aé|猫)$")
    var b = col("x") > 0
    var c = col("ok")
    var d = col("s").str().ends_with("b")
    var missing = col("s").eq_missing("aé")
    for condition in [
        a | b,
        b | a,
        ~(a | b),
        ~(a & b),
        ~(~a | ~b),
        ~~(a | b),
        a | ~b,
        ~a | b,
        (a | b) & c,
        a | (b & c),
        ~((a | b) & c),
        ~(a & (b | c)),
        (a & b) | (c & d),
        (a | b) & (c | d),
        ~((a | ~c) & (b | ~d)),
        (a | d) | b,
        (a | b) | c,
        (a | b) | d,
        ~(missing & b),
        missing | col("x").is_null(),
        col("s").ne_missing("aé") | c,
        ~(col("s").ne_missing("aé") | ~b),
    ]:
        var expected = frame.lazy().filter(condition).collect(engine="cpu")
        var rows = List[Int]()
        for i in range(expected.height()):
            rows.append(Int(expected.item(i, "id").int32()))
        var view = base.filter(condition)
        assert_equal(view.selected_indices(), rows)
        assert_true(view.collect().equals(expected))
        assert_true(
            view.collect(columns=["s"], offset=2, limit=7)
            .column("s")
            .equals(expected.slice(2, 7).column("s"))
        )
        var want = List[Int]()
        for i in range(min(4, len(rows))):
            want.append(rows[len(rows) - 1 - i])
        assert_equal(view.topk_indices("id", 4), want)
        var result = view.select(col("id").count().alias("n"))
        assert_equal(result.item(0, "n").int64(), Int64(expected.height()))
        assert_equal(base.memory_info().live_reserved, live)
    var expected = frame.lazy().filter((a | b) & (d | c)).collect(engine="cpu")
    assert_true(base.filter(a | b).filter(d | c).collect().equals(expected))
    var empty = ResidentFrame(frame.slice(0, 0), memory_limit_bytes=0)
    assert_equal(empty.filter(a | b).collect().height(), 0)
    assert_equal(empty.transfers()[2], 0)
    var before = base.transfers()
    with assert_raises(contains="Unsupported"):
        _ = base.filter(a | col("s").str().contains("(a?)*")).collect()
    var large = a.copy()
    for _ in range(16):
        large = large | d
    with assert_raises(contains="Unsupported"):
        _ = base.filter(large).selected_indices()
    assert_equal(base.transfers()[2], before[2])


# requires: metal
def test_metal_resident_boolean_reuses_slots_within_budget() raises:
    from dataframe import StringColumn

    var labels = List[String]()
    var ids = List[Int]()
    for i in range(1025):
        labels.append(["a", "b", "c", "d", "e"][i % 5])
        if i % 5 != 4:
            ids.append(i)
    var frame = DataFrame([Series("s", StringColumn(labels^))])
    var base = ResidentFrame(frame, memory_limit_bytes=10300)
    var live = base.memory_info().live_reserved
    var s = col("s").str()
    var a = s.starts_with("a")
    var b = s.starts_with("b")
    var c = s.ends_with("c")
    var d = s.ends_with("d")
    var before = base.transfers()
    var left = base.filter(((a | b) | c) | d)
    assert_equal(left.selected_indices(), ids)
    # Two live slots give 319-row windows. Four descriptors per window
    # and seven block prefixes, with no re-upload of snapshot data.
    assert_equal(base.transfers()[0] - before[0], 4 * 4 * 8 + 7 * 4)
    var nested = base.filter(a | (b | (c | d)))
    assert_equal(nested.selected_indices(), ids)
    var expected = frame.take(ids).slice(160, 88)
    assert_true(nested.collect(offset=160, limit=88).equals(expected))
    assert_equal(base.memory_info().live_reserved, live)
    var tiny = ResidentFrame(frame.slice(0, 2), memory_limit_bytes=54)
    before = tiny.transfers()
    with assert_raises(contains="memory budget"):
        _ = tiny.filter(a | b).selected_indices()
    assert_equal(tiny.transfers()[2], before[2])
    assert_equal(tiny.transfers()[0], before[0])
    assert_equal(tiny.memory_info().live_reserved, 14)
    assert_equal(tiny.filter(a).selected_indices(), List[Int]([0]))


def _resident_layout_sample() raises -> DataFrame:
    from dataframe import StringColumn
    from dataframe.dtype import CategoricalDictionary

    var dictionary = CategoricalDictionary()
    dictionary.append("first")
    dictionary.append("second")
    var valid: List[Bool] = [
        True,
        True,
        False,
        False,
        True,
        True,
        False,
        True,
        True,
    ]
    var blobs: List[List[UInt8]] = [
        [1],
        [255],
        [2],
        [],
        [0, 255],
        [],
        [254],
        [9],
        [9, 255],
    ]
    var cat = Series(
        "cat",
        Column[UInt32](
            [0, 1, UInt32.max, UInt32.max, 0, 1, UInt32.max, 1, 0], valid
        ),
    ).with_dtype(DataType.categorical(dictionary^))
    var text = Series(
        "s",
        StringColumn(
            ["x", "a", "", "ignored", "b", "é", "null", "ab", ""], valid
        ),
    )
    return DataFrame(
        [
            Series._from_chunks([text.slice(0, 3), text.slice(3, 6)]),
            Series("data", StringColumn.from_bytes(blobs, valid)).with_dtype(
                DataType.BINARY
            ),
            Series(
                "ok",
                BoolColumn(
                    [True, False, False, True, False, True, False, False, True],
                    valid,
                ),
            ),
            cat.copy(),
            Series(
                "category", Column[UInt8]([0, 1, 1, 0, 1, 0, 0, 1, 0], valid)
            ).with_dtype(DataType.enum(["A", "B"])),
            Series(
                "cost", Column[Int32]([2, 3, 0, 0, -1, 10, 0, 5, 66], valid)
            ).with_dtype(DataType.decimal(8, 2, 32)),
            Series(
                "moment", Column[Int64]([5, 0, 1, 4, 2, 3, 5, 6, 7], valid)
            ).with_dtype(DataType.datetime("ms", "UTC")),
            Series(
                "small", Column[Float16]([1, 2, 3, 4, 5, 6, 7, 8, 9], valid)
            ),
            Series(
                "double", Column[Float64]([1, 2, 3, 4, 5, 6, 7, 8, 9], valid)
            ),
            Series(
                "wide",
                Column[UInt64]([1, UInt64.max, 0, 3, 4, 5, 6, 7, 8], valid),
            ),
            Series("i", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7, 8])),
        ]
    ).slice(1, 8)


# requires: metal
def test_metal_resident_counts_all_snapshot_layouts() raises:
    from dataframe import Expr

    var frame = _resident_layout_sample()
    var counts = List[Expr]()
    for name in frame.columns():
        counts.append(col(name).len().alias(name + "_rows"))
        counts.append(col(name).count().alias(name + "_valid"))
        counts.append(col(name).null_count().alias(name + "_nulls"))
    counts.append(col("i").sum().alias("total"))
    for mapped in [False, True]:
        var base = ResidentFrame(frame, map_input=mapped)
        var live = base.memory_info().live_reserved
        var all_rows = base.select(counts)
        assert_true(
            all_rows.equals(
                frame.lazy().select_exprs(counts).collect(engine="cpu")
            )
        )
        for condition in [
            col("i") >= 3,
            col("s").str().starts_with("a") | (col("i") < 5),
            col("s").ne_missing("ab"),
            col("i") < 0,
        ]:
            var expected = (
                frame.lazy()
                .filter(condition)
                .select_exprs(counts)
                .collect(engine="cpu")
            )
            var answer = base.filter(condition).select(counts)
            assert_true(answer.equals(expected))
            assert_equal(base.memory_info().live_reserved, live)
        with assert_raises():
            _ = base.select(
                [col("double").count().alias("a"), col("s").len().alias("a")]
            )
        with assert_raises():
            _ = base.select(col("unknown").len())
        assert_equal(base.memory_info().live_reserved, live)
    var fields = List[Series]()
    var wide = List[Expr]()
    for j in range(5):
        var key = "v" + String(j)
        fields.append(
            Series(key, Column[Int32]([1, 2, 3, 4], [True, False, True, True]))
        )
        if j == 0:
            wide.append(col(key).sum())
        else:
            wide.append(col(key).count())
    var numbers = DataFrame(fields^)
    var many = ResidentFrame(numbers)
    assert_true(
        many.select(wide).equals(
            numbers.lazy().select_exprs(wide).collect(engine="cpu")
        )
    )
    var empty = ResidentFrame(frame.slice(0, 0), memory_limit_bytes=0)
    assert_equal(empty.select(col("s").len()).item(0, "s").int64(), Int64(0))
    assert_equal(
        empty.select(col("s").null_count()).item(0, "s").int64(), Int64(0)
    )
    assert_equal(empty.transfers()[2], 0)


# requires: metal
def test_metal_resident_counts_reuse_validity_and_bound_downloads() raises:
    from dataframe import StringColumn, Expr

    var names = List[String](length=1025, fill="x")
    names[10] = String("long") * 262144
    var valid = List[Bool](length=1025, fill=True)
    valid[2] = False
    valid[512] = False
    var frame = DataFrame([Series("s", StringColumn(names^, valid))])
    var base = ResidentFrame(frame)
    var before = base.transfers()
    var length = base.select(col("s").len().alias("n"))
    assert_equal(length.item(0, "n").int64(), Int64(1025))
    assert_equal(base.transfers()[2], before[2])
    var expressions: List[Expr] = [
        col("s").count().alias("valid"),
        col("s").null_count().alias("missing"),
        col("s").len().alias("n"),
        col("s").count().alias("again"),
    ]
    var all_rows = base.select(expressions)
    assert_equal(all_rows.item(0, "valid").int64(), Int64(1023))
    assert_equal(all_rows.item(0, "missing").int64(), Int64(2))
    assert_equal(all_rows.item(0, "again").int64(), Int64(1023))
    var after = base.transfers()
    assert_equal(after[2] - before[2], 1)
    assert_equal(after[1] - before[1], 5 * 8)
    assert_equal(after[0], before[0])
    var answer = base.filter(col("s").ne_missing("x")).select(expressions)
    assert_equal(answer.item(0, "valid").int64(), Int64(1))
    assert_equal(answer.item(0, "missing").int64(), Int64(2))
    assert_equal(answer.item(0, "n").int64(), Int64(3))
    assert_equal(base.transfers()[1] - after[1], 5 * 8)
    assert_equal(base.transfers()[2] - after[2], 2)
    var small = DataFrame([Series("s", StringColumn(["a", "b"]))])
    var tight = ResidentFrame(small, memory_limit_bytes=34)
    with assert_raises(contains="memory budget"):
        _ = tight.select(col("s").count())
    assert_equal(tight.memory_info().live_reserved, 14)
    assert_equal(tight.select(col("s").len()).item(0, "s").int64(), Int64(2))


# requires: metal
def test_metal_resident_validity_all_layouts() raises:
    var frame = _resident_layout_sample()
    for mapped in [False, True]:
        var base = ResidentFrame(frame, map_input=mapped)
        var live = base.memory_info().live_reserved
        for name in frame.columns():
            for condition in [col(name).is_null(), col(name).is_not_null()]:
                var expected = (
                    frame.lazy().filter(condition).collect(engine="cpu")
                )
                var view = base.filter(condition)
                var rows = List[Int]()
                for i in range(expected.height()):
                    rows.append(Int(expected.item(i, "i").int32()) - 1)
                assert_equal(view.selected_indices(), rows)
                assert_true(view.collect().equals(expected))
                assert_equal(
                    view.select(col("s").len().alias("n")).item(0, "n").int64(),
                    Int64(len(rows)),
                )
                assert_equal(base.memory_info().live_reserved, live)
        var condition = (
            ~(col("double").is_not_null() & (col("i") < 6))
            & ~col("data").is_null()
        )
        assert_true(
            base.filter(condition)
            .collect()
            .equals(frame.lazy().filter(condition).collect(engine="cpu"))
        )
        assert_equal(
            base.filter(col("cat").is_null()).topk_indices("i", 3),
            List[Int]([5, 2, 1]),
        )
        var total = base.select(
            col("i").sum().alias("total"), predicate=col("s").is_null()
        )
        assert_equal(total.item(0, "total").int64(), Int64(11))
        with assert_raises(contains="Unsupported"):
            _ = base.filter(col("missing").is_null()).selected_indices()
        assert_equal(base.memory_info().live_reserved, live)
    var empty = ResidentFrame(frame.clear(), memory_limit_bytes=0)
    assert_equal(empty.filter(col("data").is_null()).collect().height(), 0)
    assert_equal(empty.transfers()[2], 0)


# requires: metal
def test_metal_resident_validity_pages_and_transfers() raises:
    from dataframe import StringColumn

    var ids = List[Int32]()
    var values = List[Float64]()
    var valid = List[Bool]()
    var present = List[Bool]()
    var labels = List[String]()
    for i in range(1031):
        ids.append(Int32(i))
        values.append(Float64(i))
        valid.append(i % 5 != 2)
        present.append(i % 7 != 3)
        labels.append("aa" if i % 2 else "")
    labels[1] = String("long") * 262144
    var frame = DataFrame(
        [
            Series("id", Column[Int32](ids^)),
            Series("x", Column[Float64](values.copy(), valid)),
            Series("all", Column[Float64](values^)),
            Series("s", StringColumn(labels^, present)),
        ]
    )
    var base = ResidentFrame(frame)
    var before = base.transfers()
    var view = base.filter(col("s").is_null() | col("x").is_null())
    var expected = (
        frame.lazy()
        .filter(col("s").is_null() | col("x").is_null())
        .collect(engine="cpu")
    )
    var n = view.select(col("s").len().alias("n"))
    assert_equal(n.item(0, "n").int64(), Int64(expected.height()))
    var after = base.transfers()
    assert_equal(after[0], before[0])
    assert_equal(after[1] - before[1], 40)
    assert_equal(after[2] - before[2], 4)
    assert_true(
        view.collect(columns=["id"], offset=29, limit=218)
        .column("id")
        .equals(expected.slice(29, 218).column("id"))
    )
    assert_true(view.collect().equals(expected))
    assert_equal(base.filter(col("all").is_null()).collect().height(), 0)
    assert_equal(
        base.filter(~col("all").is_null()).collect(columns=["id"]).height(),
        1031,
    )
    var mixed = (col("s").is_null() | col("s").str().starts_with("a")) & col(
        "x"
    ).is_not_null()
    assert_true(
        base.filter(mixed)
        .collect()
        .equals(frame.lazy().filter(mixed).collect(engine="cpu"))
    )
    # A non-byte-aligned window start must shift the validity address.
    var numeric = DataFrame([frame.column("x"), frame.column("id")])
    var tight = ResidentFrame(numeric, memory_limit_bytes=15000)
    var live = tight.memory_info().live_reserved
    var missing = tight.filter(col("x").is_null())
    var rows = List[Int]()
    for i in range(1031):
        if i % 5 == 2:
            rows.append(i)
    assert_equal(missing.selected_indices(), rows)
    assert_true(missing.collect().equals(numeric.take(rows)))
    var bounded = missing.select(col("id").sum().alias("total"))
    var unbounded = ResidentFrame(numeric)
    var result = unbounded.filter(col("x").is_null()).select(
        col("id").sum().alias("total")
    )
    assert_equal(result.item(0, "total").int64(), Int64(105987))
    assert_true(bounded.equals(result))
    assert_equal(tight.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_count_windows() raises:
    from dataframe import StringColumn, Expr

    var ids = List[Int32]()
    var values = List[UInt64]()
    var valid = List[Bool]()
    var present = List[Bool]()
    var labels = List[String]()
    for i in range(1034):
        ids.append(Int32(i))
        values.append(UInt64(i))
        valid.append(i % 5 != 2)
        present.append(i % 7 != 3)
        labels.append("a" if i % 3 else "b")
    var frame = DataFrame(
        [
            Series("s", StringColumn(labels^, present)),
            Series("x", Column[UInt64](values^, valid)),
            Series("i", Column[Int32](ids^)),
        ]
    ).slice(3, 1031)
    var base = ResidentFrame(frame)
    var live = base.memory_info().live_reserved
    var expressions: List[Expr] = [
        col("i").len().alias("n"),
        col("x").count().alias("x_present"),
        col("s").null_count().alias("s_missing"),
        col("x").null_count().alias("x_missing"),
        col("s").count().alias("s_present"),
        col("i").count().alias("i_present"),
    ]
    var predicate = col("s").is_null() | col("x").is_null()
    var expected = (
        frame.lazy()
        .filter(predicate)
        .select_exprs(expressions)
        .collect(engine="cpu")
    )
    # With 102 bytes free, two ten-word masks leave room for just
    # one partial. Three 320-row windows and a 71-row tail suffice.
    var tight = ResidentFrame(frame, memory_limit_bytes=live + 102)
    var before = tight.transfers()
    var result = tight.filter(predicate).select(expressions)
    var after = tight.transfers()
    assert_true(result.equals(expected))
    assert_equal(after[0], before[0])
    assert_equal(after[1] - before[1], 4 * 2 * 8)
    assert_equal(after[2] - before[2], 4 * 5)
    assert_equal(tight.memory_info().live_reserved, live)
    assert_equal(tight.memory_info().peak_reserved, live + 102)
    var text = col("s").str().starts_with("b") | col("x").is_null()
    assert_true(
        tight.filter(text)
        .select(expressions)
        .equals(
            frame.lazy()
            .filter(text)
            .select_exprs(expressions)
            .collect(engine="cpu")
        )
    )
    var normal = ResidentFrame(frame, memory_limit_bytes=live + 512)
    var condition = (col("i") > 650) & col("s").is_not_null()
    assert_true(
        normal.select(expressions, predicate=condition.copy()).equals(
            frame.lazy()
            .filter(condition)
            .select_exprs(expressions)
            .collect(engine="cpu")
        )
    )
    # Without a filter the grid can stride over the entire column
    # with just one block. Read back both totals for each input once.
    var small = ResidentFrame(frame, memory_limit_bytes=live + 21)
    var prior = small.transfers()
    assert_true(
        small.select(expressions).equals(
            frame.lazy().select_exprs(expressions).collect(engine="cpu")
        )
    )
    assert_equal(small.transfers()[1] - prior[1], 16)
    assert_equal(small.transfers()[2] - prior[2], 2)
    var refused = ResidentFrame(frame, memory_limit_bytes=live + 29)
    var start = refused.transfers()
    with assert_raises(contains="memory budget"):
        _ = refused.filter(predicate).select(expressions)
    assert_equal(refused.transfers()[0], start[0])
    assert_equal(refused.transfers()[2], start[2])
    assert_equal(refused.memory_info().live_reserved, live)
    with assert_raises(contains="Duplicate"):
        _ = refused.filter(predicate).select(
            [col("s").len().alias("v"), col("x").count().alias("v")]
        )
    assert_equal(refused.transfers()[2], start[2])


# requires: metal
def test_metal_resident_packed_pair_windows() raises:
    from dataframe import StringColumn, Expr, corr, cov
    from std.math import isnan

    var a = List[Int32]()
    var b = List[Int32]()
    var av = List[Bool]()
    var bv = List[Bool]()
    var labels = List[String]()
    var present = List[Bool]()
    for i in range(1034):
        a.append(Int32(i % 37 - 18))
        b.append(Int32(5 - i % 13))
        av.append(i % 5 != 2)
        bv.append(i % 11 != 1)
        labels.append("a" if i % 3 else "b")
        present.append(i % 7 != 3)
    var frame = DataFrame(
        [
            Series("s", StringColumn(labels^, present)),
            Series("x", Column[Int32](a^, av)),
            Series("y", Column[Int32](b^, bv)),
        ]
    ).slice(3, 1031)
    var x = col("x")
    var y = col("y")
    var s = col("s")
    var predicate = s.is_null() | x.is_null()
    var exprs: List[Expr] = [
        corr(x, y).alias("r"),
        x.len().alias("n"),
        cov(x, y, ddof=0).alias("population"),
        s.null_count().alias("missing"),
        cov(y, x).alias("reverse"),
        x.count().alias("valid"),
        cov(y, y, ddof=2).alias("self_pair"),
    ]
    var base = ResidentFrame(frame)
    var live = base.memory_info().live_reserved
    # A one-block pair reduction takes 149 bytes. Leave one placeholder
    # and two ten-word masks for three 320-row windows and a 71-row tail.
    var limited = ResidentFrame(frame, memory_limit_bytes=live + 230)
    var before = limited.transfers()
    var actual = limited.filter(predicate).select(exprs)
    var after = limited.transfers()
    assert_equal(after[0], before[0])
    # Three mask launches, two validity scans and three ordered pairs.
    assert_equal(after[2] - before[2], 4 * 8)
    assert_equal(after[1] - before[1], 4 * 3 * 72 + (3 * 2 + 1) * 2 * 8)
    assert_equal(limited.memory_info().live_reserved, live)
    assert_equal(limited.memory_info().peak_reserved, live + 230)
    assert_true(actual.equals(base.filter(predicate).select(exprs)))
    # The conjunction needs 136 bytes for a one-clause numeric program,
    # 16 for the literal, one mask word and 150 bytes for the scan.
    var mixed = s.str().starts_with("a") & (x > -10)
    var short = ResidentFrame(frame, memory_limit_bytes=live + 305)
    var initial = short.transfers()
    with assert_raises(contains="memory budget"):
        _ = short.filter(mixed).select(exprs)
    assert_equal(short.transfers()[2], initial[2])
    assert_equal(short.memory_info().live_reserved, live)
    var minimum = ResidentFrame(frame, memory_limit_bytes=live + 306)
    for condition in [predicate.copy(), mixed.copy()]:
        var expected = (
            frame.lazy()
            .filter(condition)
            .select_exprs(exprs)
            .collect(engine="cpu")
        )
        var answer = minimum.select(exprs, predicate=condition.copy())
        assert_equal(answer.columns(), expected.columns())
        for key in ["n", "missing", "valid"]:
            assert_true(answer.column(key).equals(expected.column(key)))
        for key in ["r", "population", "reverse", "self_pair"]:
            assert_true(
                abs(
                    answer.item(0, key).float64()
                    - expected.item(0, key).float64()
                )
                < 1e-10
            )
    assert_equal(minimum.memory_info().peak_reserved, live + 306)
    assert_equal(minimum.memory_info().live_reserved, live)
    # A standalone Int32 is_null binds to the numeric predicate program.
    # It has a descriptor even though the mixed validity tree above does not.
    var none = minimum.filter(x.is_null()).select(exprs)
    assert_true(isnan(none.item(0, "r").float64()))
    assert_true(none.item(0, "population").is_null())
    assert_equal(none.item(0, "valid").int64(), Int64(0))
    assert_true(none.item(0, "n").int64() > 0)
    var tiny = ResidentFrame(frame, memory_limit_bytes=live + 157)
    var prior = tiny.transfers()
    with assert_raises(contains="memory budget"):
        _ = tiny.filter(predicate).select(exprs)
    with assert_raises(contains="Duplicate"):
        _ = tiny.filter(predicate).select(
            [x.count().alias("bad"), cov(x, y).alias("bad")]
        )
    with assert_raises(contains="Int32"):
        _ = tiny.filter(predicate).select(corr(s, y))
    assert_equal(tiny.transfers()[2], prior[2])
    assert_equal(tiny.memory_info().live_reserved, live)
    # Without a filter even one group can stride over every row.
    var one = ResidentFrame(frame, memory_limit_bytes=live + 149)
    var start = one.transfers()
    assert_true(one.select(cov(x, y)).equals(base.select(cov(x, y))))
    assert_equal(one.transfers()[1] - start[1], 72)
    assert_equal(one.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_sum_minimum_scratch() raises:
    var a = List[Int32]()
    var b = List[Int64]()
    var f = List[Float32]()
    var valid = List[Bool]()
    for i in range(1030):
        a.append(Int32(i % 23 - 9))
        b.append(Int64(i % 17 - 8) * 4294967297)
        f.append(Float32(i % 11 - 4) * 0.25)
        valid.append(i % 11 != 0)
    var frame = DataFrame(
        [
            Series("x", Column[Int32](a^, valid)),
            Series("y", Column[Int64](b^, valid)),
            Series("f", Column[Float32](f^, valid)),
        ]
    ).slice(3, 1025)
    var live = ResidentFrame(frame).memory_info().live_reserved
    for name in ["x", "y", "f"]:
        var width = 12 if name == "f" else 20
        var limit = live + 2 * width + 1
        var limited = ResidentFrame(frame, memory_limit_bytes=limit)
        var x = col(name)
        var keep = x > 0
        if name == "f":
            keep = x > 0.0
        var measure = x.sum(min_count=300).alias("total")
        var before = limited.transfers()
        var actual = limited.select(measure, predicate=keep.copy())
        var expected = (
            frame.lazy().filter(keep).select(measure).collect(engine="cpu")
        )
        assert_true(actual.equals(expected), name)
        assert_true(not actual.item(0, "total").is_null())
        var after = limited.transfers()
        assert_equal(after[0], before[0])
        assert_equal(after[1] - before[1], 5 * width)
        assert_equal(after[2] - before[2], 5)
        assert_true(
            limited.select(x.sum(min_count=1026)).item(0, name).is_null()
        )
        assert_true(
            limited.select(x.sum()).equals(
                frame.lazy().select(x.sum()).collect(engine="cpu")
            )
        )
        assert_equal(limited.memory_info().live_reserved, live)
        assert_true(limited.memory_info().peak_reserved <= limit)
        var tiny = ResidentFrame(frame, memory_limit_bytes=limit - 1)
        var launches = tiny.transfers()[2]
        with assert_raises(contains="budget"):
            _ = tiny.select(measure)
        assert_equal(tiny.transfers()[2], launches)
        assert_equal(tiny.memory_info().live_reserved, live)
    var wide = List[Int64](length=257, fill=0)
    wide[0] = Int64.max
    wide[256] = 1
    var overflow = ResidentFrame(
        DataFrame([Series("b", Column[Int64](wide^))]),
        memory_limit_bytes=257 * 8 + 41,
    )
    with assert_raises(contains="overflow"):
        _ = overflow.select(col("b").sum())
    assert_equal(
        overflow.select(col("b").sum(), predicate=col("b") < 2)
        .item(0, "b")
        .int64(),
        Int64(1),
    )


# requires: metal
def test_metal_resident_numeric_grid_windows() raises:
    var values = List[Int32]()
    var floats = List[Float32]()
    var valid = List[Bool]()
    var keys = List[Int64]()
    for i in range(8200):
        values.append(Int32(i % 23 - 9))
        floats.append(Float32(i % 11 - 4) * 0.25)
        valid.append(i % 7 != 1)
        keys.append(Int64(i % 29 - 11))
    var frame = DataFrame(
        [
            Series("x", Column[Int32](values^, valid)),
            Series("f", Column[Float32](floats^, valid)),
            Series("k", Column[Int64](keys^)),
        ]
    ).slice(5, 8193)
    var x = col("x")
    var f = col("f")
    var keep = col("k") > 0
    var live = ResidentFrame(frame).memory_info().live_reserved
    var limited = ResidentFrame(frame, memory_limit_bytes=live + 8192)
    from dataframe import Expr

    var fields: List[Expr] = [
        x.sum().alias("sum"),
        x.min().alias("min"),
        f.mean().alias("avg"),
        f.max().alias("max"),
    ]
    for moments in range(2):
        if moments:
            fields.append(x.var(1).alias("var"))
        for filtered in [False, True]:
            var expected = frame.lazy()
            if filtered:
                expected = expected.filter(keep)
            var reference = expected.select_exprs(fields).collect(engine="cpu")
            var before = limited.transfers()
            var got = limited.filter(keep).select(
                fields
            ) if filtered else limited.select(fields)
            assert_true(limited.transfers()[2] - before[2] > 1)
            assert_equal(got.columns(), reference.columns())
            for name in got.columns():
                if name == "var":
                    assert_true(
                        abs(
                            got.item(0, name).float64()
                            - reference.item(0, name).float64()
                        )
                        < 1e-10
                    )
                else:
                    assert_true(
                        got.column(name).equals(reference.column(name)), name
                    )
            assert_equal(limited.memory_info().live_reserved, live)
            assert_true(limited.memory_info().peak_reserved <= live + 8192)
    var none = limited.filter(col("k") > 100).select(fields)
    assert_true(none.item(0, "max").is_null())
    assert_true(none.item(0, "var").is_null())
    var small = ResidentFrame(frame, memory_limit_bytes=live + 128)
    var launches = small.transfers()[2]
    with assert_raises(contains="budget"):
        _ = small.filter(keep).select(fields)
    assert_equal(small.transfers()[2], launches)
    assert_equal(small.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_mixed_summary_windows() raises:
    from dataframe import StringColumn, Expr, corr, cov

    var a = List[Int32]()
    var b = List[Int32]()
    var wide = List[Int64]()
    var readings = List[Float32]()
    var labels = List[String]()
    var valid = List[Bool]()
    var present = List[Bool]()
    for i in range(65570):
        a.append(Int32(i % 17 - 8))
        b.append(Int32(3 * (i % 17 - 8) + 1))
        wide.append((Int64(1) << 36) + Int64(i))
        readings.append(Float32(i % 8 - 3))
        labels.append("ok" if i % 3 else "skip")
        valid.append(i % 13 != 2)
        present.append(i % 7 != 4)
    var frame = DataFrame(
        [
            # Finish staging the text before placing the fixed-width columns.
            Series("s", StringColumn(labels^, present)),
            Series("x", Column[Int32](a^, valid)),
            Series("y", Column[Int32](b^)),
            Series("f", Column[Float32](readings^, valid)),
            Series("__resident_mask", Column[Int64](wide^, present)),
        ]
    ).slice(3, 65567)
    var x = col("x")
    var y = col("y")
    var f = col("f")
    var s = col("s")
    var wide_key = col("__resident_mask")
    var exprs: List[Expr] = [
        f.var(ddof=0).alias("var"),
        x.len().alias("n"),
        x.sum().alias("sx"),
        cov(x, y, ddof=0).alias("cov"),
        wide_key.sum().alias("sum64"),
        f.mean().alias("mean"),
        x.min().alias("min"),
        corr(x, y).alias("corr"),
        f.null_count().alias("missing"),
        f.std().alias("std"),
        s.count().alias("labels"),
        wide_key.max().alias("max"),
    ]
    var base = ResidentFrame(frame)
    var live = base.memory_info().live_reserved
    # Even one packed mask of the full column needs 8,196 bytes.
    var limited = ResidentFrame(frame, memory_limit_bytes=live + 8192)
    for predicate in [
        s.str().starts_with("ok") & (y > -10),
        s.is_null() | x.is_null(),
    ]:
        var expected = (
            frame.lazy()
            .filter(predicate)
            .select_exprs(exprs)
            .collect(engine="cpu")
        )
        var before = limited.transfers()
        var answer = limited.filter(predicate).select(exprs)
        var after = limited.transfers()
        assert_true(after[2] - before[2] > 10)
        assert_equal(answer.columns(), expected.columns())
        for name in ["sx", "n", "sum64", "min", "missing", "labels", "max"]:
            assert_true(answer.column(name).equals(expected.column(name)), name)
        for name in ["var", "std", "mean", "cov", "corr"]:
            assert_true(
                abs(
                    answer.item(0, name).float64()
                    - expected.item(0, name).float64()
                )
                < 1e-10
            )
        assert_equal(limited.memory_info().live_reserved, live)
        assert_true(limited.memory_info().peak_reserved <= live + 8192)
        var derived = (x + y).null_count().alias("__resident_selected")
        var derived_result = limited.filter(predicate).select(derived)
        assert_equal(
            derived_result.item(0, "__resident_selected").int64(),
            expected.item(0, "missing").int64(),
        )
        # The same scan without moments also has to retain exact sums.
        var sums: List[Expr] = [
            x.sum().alias("sx"),
            f.mean().alias("mean"),
            wide_key.max().alias("max"),
        ]
        assert_true(
            limited.filter(predicate)
            .select(sums)
            .equals(base.filter(predicate).select(sums))
        )
    var none = limited.filter(s.str().starts_with("never")).select(exprs)
    assert_equal(none.item(0, "n").int64(), Int64(0))
    assert_true(none.item(0, "var").is_null())
    assert_true(none.item(0, "max").is_null())
    var tiny = ResidentFrame(frame, memory_limit_bytes=live + 128)
    var before = tiny.transfers()
    with assert_raises(contains="budget"):
        _ = tiny.filter(s.is_null()).select(exprs)
    assert_equal(tiny.transfers()[2], before[2])
    assert_equal(tiny.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_windowed_float_proof() raises:
    var values = List[Float32](length=8193, fill=0)
    # Each window's sum is exact in Float64. The combined exponent
    # range cannot prove CPU accumulation order safe.
    values[0] = 1e25
    values[8192] = 1
    var frame = DataFrame(
        [
            Series("f", Column[Float32](values^)),
        ]
    )
    var live = ResidentFrame(frame).memory_info().live_reserved
    var base = ResidentFrame(frame, memory_limit_bytes=live + 8192)
    var view = base.filter(col("f").is_not_null())
    with assert_raises(contains="accumulation order"):
        _ = view.select(col("f").mean())
    assert_equal(base.memory_info().live_reserved, live)
    assert_equal(
        view.select(col("f").count()).item(0, "f").int64(), Int64(8193)
    )


# requires: metal
def test_metal_resident_row_text() raises:
    from dataframe import StringColumn

    var words = List[String]()
    var patterns = List[String]()
    var valid = List[Bool]()
    var present = List[Bool]()
    var ids = List[Int32]()
    for i in range(1036):
        words.append(["", "aa", "aé", "🙂b", "a\x00b", "éa", "abc"][i % 7])
        patterns.append(["a", "b", "", "é", "🙂", "\x00", "abc", "xyz"][i % 8])
        valid.append(i % 13 != 1)
        present.append(i % 17 != 2)
        ids.append(Int32(i - 3))
    var text = Series("s", StringColumn(words^, valid))
    var keys = Series("p", StringColumn(patterns^, present))
    var frame = DataFrame(
        [
            Series._from_chunks([text.slice(3, 39), text.slice(42, 994)]),
            Series._from_chunks([keys.slice(3, 114), keys.slice(117, 919)]),
            Series("id", Column[Int32](ids^)).slice(3, 1033),
        ]
    )
    var snapshot = ResidentFrame(frame)
    var live = snapshot.memory_info().live_reserved
    var a = col("s").str()
    var p = col("p")
    var prefix = a.starts_with(p)
    var suffix = a.ends_with(p)
    var contains = a.contains(p, literal=True)
    for expr in [
        prefix.copy(),
        ~suffix,
        contains.copy(),
        ~contains,
        prefix | suffix,
        ~(contains & (col("id") > 400)),
        (prefix | col("s").is_null()) & ~suffix,
        a.starts_with(col("s")),
    ]:
        var expected = frame.lazy().filter(expr).collect(engine="cpu")
        var selected = List[Int]()
        for row in range(expected.height()):
            selected.append(Int(expected.item(row, "id").int32()))
        var view = snapshot.filter(expr)
        var before = view.transfers()
        assert_equal(view.selected_indices(), selected)
        assert_true(view.transfers()[2] > before[2])
        assert_true(
            view.collect(offset=2, limit=10).equals(expected.slice(2, 10))
        )
        var top = List[Int]()
        for i in range(min(len(selected), 7)):
            top.append(selected[len(selected) - 1 - i])
        assert_equal(view.topk_indices("id", 7), top)
        for summary in [col("id").sum(), col("s").count()]:
            var want = (
                frame.lazy().filter(expr).select(summary).collect(engine="cpu")
            )
            assert_true(view.select(summary).equals(want))
        assert_equal(snapshot.memory_info().live_reserved, live)
    var direct = snapshot.filter(contains)
    var before = direct.transfers()
    _ = direct.selected_indices()
    # No pattern descriptors. Only a four-byte prefix per 256 rows.
    assert_true(direct.transfers()[0] - before[0] <= 20)
    var expected = (
        frame.lazy().filter(prefix).filter(~suffix).collect(engine="cpu")
    )
    assert_true(
        snapshot.filter(prefix).filter(~suffix).collect().equals(expected)
    )
    var empty = ResidentFrame(frame.clear())
    assert_equal(len(empty.filter(contains).selected_indices()), 0)


# requires: metal
def test_metal_resident_row_text_limits() raises:
    from dataframe import StringColumn

    var cond = col("s").str().contains(col("p"), literal=True)
    for width in [256, 257]:
        var key = String("a") * width
        var frame = DataFrame(
            [
                Series("s", StringColumn(["x", key.copy()])),
                Series("p", StringColumn(["x", key.copy()])),
            ]
        )
        var base = ResidentFrame(frame)
        var before = base.transfers()
        var query = base.filter(col("s").is_not_null() & cond)
        if width == 256:
            assert_equal(query.selected_indices(), List[Int]([0, 1]))
        else:
            with assert_raises(contains="byte limits"):
                _ = query.selected_indices()
            assert_equal(base.transfers()[2], before[2])
    var labels = List[String](length=1025, fill="a")
    var frame = DataFrame(
        [
            Series("s", StringColumn(labels.copy())),
            Series("p", StringColumn(labels^)),
        ]
    )
    var limited = ResidentFrame(frame, memory_limit_bytes=16000)
    var live = limited.memory_info().live_reserved
    var view = limited.filter(cond)
    for _ in range(2):
        var before = view.transfers()
        assert_equal(len(view.selected_indices()), 1025)
        assert_true(view.transfers()[0] - before[0] < 100)
        assert_equal(limited.memory_info().live_reserved, live)


# requires: metal
def test_metal_resident_bitmap_float_proof() raises:
    from dataframe import StringColumn

    var values = List[Float32](length=65567, fill=0)
    # Each window's sum is exact in Float64. The combined exponent
    # range cannot prove CPU accumulation order safe.
    values[0] = 1e25
    values[65566] = 1
    var frame = DataFrame(
        [
            # A directory predicate requires a selection even when the
            # Float32 column itself has no validity bitmap.
            Series(
                "s", StringColumn(List[String](length=65567, fill=String("")))
            ),
            Series("f", Column[Float32](values^)),
        ]
    )
    var live = ResidentFrame(frame).memory_info().live_reserved
    var base = ResidentFrame(frame, memory_limit_bytes=live + 8192)
    var view = base.filter(col("s").is_not_null())
    with assert_raises(contains="accumulation order"):
        _ = view.select(col("f").mean())
    assert_equal(base.memory_info().live_reserved, live)
    assert_equal(
        view.select(col("f").count()).item(0, "f").int64(), Int64(65567)
    )


# requires: metal
def test_metal_resident_numeric_bitmap_boundaries() raises:
    from dataframe import StringColumn, Expr
    from dataframe_metal.accelerator.gpu.target import METAL_SIMD32

    var labels = List[String]()
    var valid = List[Bool]()
    var numbers = List[Int64]()
    for i in range(32780):
        labels.append("x" if i % 3 == 0 else "y")
        valid.append(i % 7 != 1)
        numbers.append(Int64(i % 17 - 9))
    var frame = DataFrame(
        [
            Series("s", StringColumn(labels^, valid)),
            Series("__resident_mask", Column[Int64](numbers^, valid)),
        ]
    ).slice(3, 32771)
    var x = col("__resident_mask")
    var s = col("s")
    var keep = (s.str().starts_with("x") | (x < -3)) & s.is_not_null()
    var fields: List[Expr] = [
        x.sum().alias("sum"),
        x.min().alias("min"),
        x.len().alias("n"),
        (x + 1).null_count().alias("missing"),
    ]
    for size in [1, 31, 32, 33, 63, 64, 65, 32771]:
        var part = frame.slice(0, size)
        var expected = (
            part.lazy().filter(keep).select_exprs(fields).collect(engine="cpu")
        )
        var snapshot = ResidentFrame(part)
        var live = snapshot.memory_info().live_reserved
        var actual = snapshot.filter(keep).select(fields)
        assert_true(actual.equals(expected))
        assert_equal(snapshot.memory_info().live_reserved, live)
        if size == 32771:
            comptime if METAL_SIMD32:
                assert_true(
                    snapshot.memory_info().peak_reserved - live < 4 * size
                )
            var bounded = ResidentFrame(part, memory_limit_bytes=live + 4096)
            assert_true(bounded.filter(keep).select(fields).equals(expected))
            assert_equal(bounded.memory_info().live_reserved, live)
            assert_true(bounded.memory_info().peak_reserved <= live + 4096)


# requires: metal
def test_metal_resident_summary_checked_conditions() raises:
    from dataframe import when, Expr

    var frame = DataFrame(
        [
            Series("v", Column[Int64]([Int64.max, 2, 3, 4, 5])),
            Series(
                "p",
                Column[Int32]([0, 1, 1, 1, 1], [True, True, True, False, True]),
            ),
            Series("w", Column[Int64]([3, 1, 2, 3, 1])),
        ]
    )
    var p = col("p")
    var v = col("v")
    var w = col("w")
    var simple = when(p > 0).then(v + 1).otherwise(0)
    var general = when(p > 0).then((v + w) * v).otherwise(0)
    var fault = when(p == 0).then(v + 1).otherwise(0)
    var typed = v.cast(DataType.INT32, strict=False)
    for mapped in [False, True]:
        var snapshot = ResidentFrame(frame, map_input=mapped)
        var live = snapshot.memory_info().live_reserved
        for value in [simple.copy(), general.copy(), typed.copy()]:
            var fields: List[Expr] = [
                value.sum().alias("sum"),
                value.min().alias("lo"),
                value.max().alias("hi"),
                value.count().alias("n"),
                value.null_count().alias("missing"),
                value.var(0).alias("variance"),
                value.std(1).alias("sd"),
            ]
            var expected = (
                frame.lazy().select_exprs(fields).collect(engine="cpu")
            )
            var before = snapshot.transfers()
            var got = snapshot.select(fields)
            var after = snapshot.transfers()
            assert_equal(after[2] - before[2], 1)
            for name in ["sum", "lo", "hi", "n", "missing"]:
                assert_true(
                    got.column(name).equals(expected.column(name)), name
                )
            for name in ["variance", "sd"]:
                assert_true(
                    abs(
                        got.item(0, name).float64()
                        - expected.item(0, name).float64()
                    )
                    < 1e-10
                )
            assert_equal(snapshot.memory_info().live_reserved, live)
        with assert_raises(contains="overflow"):
            _ = snapshot.select(fault.count())
        with assert_raises(contains="overflow"):
            _ = snapshot.select(v.cast(DataType.INT32).count())
        assert_equal(snapshot.memory_info().live_reserved, live)
        assert_equal(
            snapshot.select(simple.sum().alias("s")).item(0, "s").int64(),
            Int64(13),
        )


# requires: metal
def test_metal_resident_summary_typed_windows() raises:
    from dataframe import when, StringColumn, Expr

    var labels = List[String]()
    var n = List[Int32]()
    var wide = List[Int64]()
    for i in range(65573):
        labels.append("A" if i % 3 else "B")
        n.append(Int32(i % 11 - 5))
        wide.append(Int64(i % 7) if i % 3 else Int64.max)
    var frame = DataFrame(
        [
            Series("s", StringColumn(labels^)),
            Series("n", Column[Int32](n^)),
            Series("x", Column[Int64](wide^)),
        ]
    ).slice(3, 65567)
    var keep = col("s").str().starts_with("A")
    var x = col("x")
    var signed = col("n").cast(DataType.INT64) * x
    var adjusted = when(col("n") > 0).then(x + 1).otherwise(0)
    var fields: List[Expr] = [
        signed.sum().alias("total"),
        signed.min().alias("min"),
        adjusted.max().alias("high"),
        adjusted.sum().alias("amount"),
        x.cast(DataType.INT32).count().alias("valid"),
    ]
    var expected = (
        frame.lazy().filter(keep).select_exprs(fields).collect(engine="cpu")
    )
    var live = ResidentFrame(frame).memory_info().live_reserved
    var limited = ResidentFrame(frame, memory_limit_bytes=live + 8192)
    var before = limited.transfers()[2]
    assert_true(limited.filter(keep).select(fields).equals(expected))
    assert_true(limited.transfers()[2] - before > 2)
    assert_equal(limited.memory_info().live_reserved, live)
    assert_true(limited.memory_info().peak_reserved <= live + 8192)
    with assert_raises(contains="overflow"):
        _ = limited.filter(~keep).select(x.cast(DataType.INT32).count())
    assert_equal(limited.memory_info().live_reserved, live)
    assert_true(limited.filter(keep).select(fields).equals(expected))
