"""Exact native distinct equivalence classes and bounded schema admission."""
# contract-group: execution.backends
from std.memory import bitcast
from std.math import isnan
from std.testing import assert_equal, assert_true, assert_false
from dataframe import Column, DataFrame, Expr, Series, col
from dataframe_metal.accelerator.gpu.distinct_value import (
    distinct_canonical,
    distinct_same,
    distinct_hash,
)
from dataframe_metal.distinct_plan import plan_distinct
from dataframe_metal.distinct_layout import (
    DistinctLayout,
    MAX_DISTINCT_CAPACITY,
)


def test_metal_distinct_float_classes_match_cpu_equality_with_nan_and_null() raises:
    var values: List[UInt32] = [
        0,
        0x80000000,
        1,
        0x80000001,
        0x3F800000,
        0xBF800000,
        0x7F800000,
        0xFF800000,
        0x7F800001,
        0x7FC12345,
        0xFFC54321,
    ]
    for a in values:
        for b in values:
            var x = bitcast[DType.float32](a)
            var y = bitcast[DType.float32](b)
            for av in [False, True]:
                for bv in [False, True]:
                    var expected = (
                        av == bv if not av
                        or not bv else x == y
                        or (isnan(x) and isnan(y))
                    )
                    assert_equal(
                        distinct_same(UInt64(a), av, UInt64(b), bv, 2), expected
                    )
                    if expected:
                        assert_equal(
                            distinct_hash(UInt64(a), av, 2, 127),
                            distinct_hash(UInt64(b), bv, 2, 127),
                        )
    assert_equal(distinct_canonical(0x80000000, 2), UInt64(0))
    assert_equal(distinct_canonical(0xFFC54321, 2), UInt64(0x7FC00000))
    assert_false(distinct_same(0, False, 0, True, 2))


def test_metal_distinct_integer_classes_preserve_wide_values_and_resource_bounds() raises:
    var values: List[Int64] = [
        Int64.min,
        -1,
        0,
        1,
        Int64(1 << 60),
        Int64(1 << 60) + 1,
        Int64.max,
    ]
    for a in values:
        for b in values:
            assert_equal(
                distinct_same(
                    bitcast[DType.uint64](a),
                    True,
                    bitcast[DType.uint64](b),
                    True,
                    1,
                ),
                a == b,
            )
    assert_equal(distinct_canonical(255, 3), UInt64(1))
    var small = DistinctLayout(512, 4, 16384)
    small.check()
    var large = DistinctLayout(131072, 4, MAX_DISTINCT_CAPACITY)
    large.check()
    assert_true(large.words() * 4 < 40000000)
    assert_true(small.unique_offset() >= small.nulls_offset() + 512 * 4)


def test_metal_distinct_plans_share_null_modes_and_support_native_tuple_groups() raises:
    var frame = DataFrame(
        [
            Series("n", Column[Int32]([1, 2, 3])),
            Series("w", Column[Int64]([1, 2, 3])),
            Series("f", Column[Float32]([1, 2, 3])),
            Series("b", Column[Bool]([True, False, True])),
            Series("k", Column[Int32]([1, 2, 1])),
            Series("j", Column[Int64]([0, 1, 0])),
        ]
    )
    var outputs = List[Expr]()
    for name in ["n", "w", "f", "b"]:
        outputs.extend(
            [
                col(name).n_unique().alias(name + "all"),
                col(name).n_unique(ignore_nulls=True).alias(name + "nonnull"),
                col(name).drop_nulls().n_unique().alias(name + "dropped"),
            ]
        )
    for grouped in [False, True]:
        var selected = frame.lazy().filter(col("b") | (col("n") > 0))
        var query = selected.group_by(["k", "j"]).agg(
            outputs
        ) if grouped else selected.select_exprs(outputs)
        var plan = plan_distinct(query)
        assert_true(Bool(plan))
        assert_equal(len(plan.value().fields), 4)
        assert_equal(len(plan.value().outputs), 12)
        assert_equal(Bool(plan.value().keys), grouped)
        for field in range(4):
            assert_false(plan.value().outputs[field * 3].ignore_nulls)
            assert_true(plan.value().outputs[field * 3 + 1].ignore_nulls)
            assert_true(plan.value().outputs[field * 3 + 2].ignore_nulls)
    assert_false(
        Bool(plan_distinct(frame.lazy().select((col("n") + 1).n_unique())))
    )


def test_metal_distinct_cpu_oracle_keeps_wide_integers_nan_zero_and_null_classes() raises:
    var base = Int64(1 << 60)
    var integers = DataFrame(
        [
            Series(
                "w",
                Column[Int64](
                    [base, base + 1, base + 2, base, 0],
                    [True, True, True, True, False],
                ),
            )
        ]
    )
    var observed = (
        integers.lazy()
        .select_exprs(
            [
                col("w").n_unique().alias("all"),
                col("w").n_unique(ignore_nulls=True).alias("nonnull"),
            ]
        )
        .collect(engine="cpu")
    )
    assert_equal(observed.item(0, "all").int64(), Int64(4))
    assert_equal(observed.item(0, "nonnull").int64(), Int64(3))
    var floats = List[Float32]()
    for raw in [
        UInt32(0),
        UInt32(0x80000000),
        UInt32(0x7FC12345),
        UInt32(0xFFC54321),
        UInt32(1),
        UInt32(0x80000001),
        UInt32(0x7F800000),
        UInt32(0xFF800000),
        UInt32(0x3F800000),
        UInt32(0),
    ]:
        floats.append(bitcast[DType.float32](raw))
    var frame = DataFrame(
        [
            Series(
                "f",
                Column[Float32](
                    floats^,
                    [
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        False,
                    ],
                ),
            )
        ]
    )
    var counts = (
        frame.lazy()
        .select_exprs(
            [
                col("f").n_unique().alias("all"),
                col("f").n_unique(ignore_nulls=True).alias("nonnull"),
            ]
        )
        .collect(engine="cpu")
    )
    assert_equal(counts.item(0, "all").int64(), Int64(8))
    assert_equal(counts.item(0, "nonnull").int64(), Int64(7))


def test_metal_distinct_placement_keys_separate_low_and_uncertain_cardinality() raises:
    from dataframe_metal.distinct_properties import cardinality_key
    from dataframe_metal.distinct_plan import distinct_key

    var low = List[Int32](length=8192, fill=7)
    var high = List[Int32]()
    for i in range(8192):
        high.append(Int32(i))
    var a = DataFrame([Series("n", Column[Int32](low^))])
    var b = DataFrame([Series("n", Column[Int32](high^))])
    var ap = plan_distinct(a.lazy().select(col("n").n_unique()))
    var bp = plan_distinct(b.lazy().select(col("n").n_unique()))
    assert_true(Bool(ap) and Bool(bp))
    assert_equal(distinct_key(ap.value()), distinct_key(bp.value()))
    assert_true(":distinct_cardinality=1" in cardinality_key(ap.value(), a))
    assert_true(
        ":distinct_cardinality=uncertain" in cardinality_key(bp.value(), b)
    )


# requires: metal
def test_metal_distinct_public_native_null_nan_zero_and_tuple_groups() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.distinct_reduce import execute_distinct
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    var base = Int64(1 << 60)
    var nan = bitcast[DType.float32](UInt32(0x7FC12345))
    var other_nan = bitcast[DType.float32](UInt32(0xFFC54321))
    var zero = bitcast[DType.float32](UInt32(0x80000000))
    var tiny = bitcast[DType.float32](UInt32(1))
    var frame = DataFrame(
        [
            Series(
                "n",
                Column[Int32](
                    [9, 4, 4, -2, -2, 1, 8, 3],
                    [False, True, True, True, True, True, False, True],
                ),
            ),
            Series(
                "w",
                Column[Int64](
                    [
                        base + 9,
                        base + 4,
                        base + 4,
                        base - 2,
                        base - 2,
                        base + 1,
                        base + 8,
                        base + 3,
                    ],
                    [False, True, True, True, True, True, False, True],
                ),
            ),
            Series(
                "f",
                Column[Float32](
                    [nan, zero, 0, tiny, -tiny, other_nan, nan, 7],
                    [True, True, True, True, True, True, True, False],
                ),
            ),
            Series(
                "b",
                Column[Bool](
                    [True, False, True, False, True, False, True, True],
                    [False, True, True, True, False, True, True, False],
                ),
            ),
            Series("p", Column[Int32]([0, 1, 0, 1, 1, 0, 1, 1])),
            Series(
                "k",
                Column[Int32](
                    [2, 1, 2, 1, 2, 1, 3, 3],
                    [True, True, True, True, True, True, False, False],
                ),
            ),
            Series(
                "j",
                Column[Int64](
                    [
                        base,
                        base + 1,
                        base,
                        base + 1,
                        base,
                        base + 1,
                        base + 2,
                        base + 2,
                    ]
                ),
            ),
        ]
    )
    var chunked = List[Series]()
    for name in frame.columns():
        var source = frame.column(name)
        chunked.append(
            Series._from_chunks(
                [source.slice(0, 1), source.slice(1, 4), source.slice(5, 3)]
            )
        )
    frame = DataFrame(chunked^)
    var outputs = List[Expr]()
    for name in ["n", "w", "f", "b"]:
        outputs.extend(
            [
                col(name).n_unique().alias(name + "all"),
                col(name).n_unique(ignore_nulls=True).alias(name + "nonnull"),
                col(name).drop_nulls().n_unique().alias(name + "dropped"),
            ]
        )
    for start in [0, 1, 5]:
        for empty in [False, True]:
            var data = frame.slice(0, 0) if empty else frame.slice(
                start, frame.height() - start
            )
            for grouped in [False, True]:
                for filtered in [False, True]:
                    var selected = data.lazy().filter(
                        col("p") > 0
                    ) if filtered else data.lazy()
                    var query = selected.group_by(
                        ["k", "j"], maintain_order=True
                    ).agg(outputs) if grouped else selected.select_exprs(
                        outputs
                    )
                    var cpu = query.collect(engine="cpu")
                    assert_true(execute_distinct(query)[0].equals(cpu))
                    assert_true(execute_timed(query)[0].equals(cpu))
                    assert_true(query.collect(accelerator=runtime).equals(cpu))


# requires: metal
def test_metal_distinct_public_growth_and_resource_limit_fallback_are_exact() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.distinct_reduce import execute_distinct
    from dataframe_metal.accelerator.faults import is_data_fault

    var runtime = require_metal()
    for rows in [20000, 1048577]:
        var values = List[Int32](capacity=rows)
        for row in range(rows):
            values.append(Int32(row))
        var frame = DataFrame([Series("n", Column[Int32](values^))])
        var query = frame.lazy().select(col("n").n_unique().alias("count"))
        if rows == 20000:
            assert_equal(
                execute_distinct(query)[0].item(0, "count").int64(), Int64(rows)
            )
        else:
            var failed = False
            try:
                _ = execute_distinct(query)
            except error:
                assert_true(is_data_fault(error))
                failed = True
            assert_true(failed)
        assert_equal(
            query.collect(accelerator=runtime).item(0, "count").int64(),
            Int64(rows),
        )


def _fragmented_distinct_input() raises -> DataFrame:
    # Independently allocated key and value owners, different boundaries,
    # unaligned validity bitmaps, zero/null keys and repeated extrema.
    var k1 = Series(
        "region",
        Column[Int32](
            [1, 0, -7, 0, Int32.max], [True, True, True, False, True]
        ),
    )
    var k2 = Series(
        "region",
        Column[Int32](
            [1, 0, 0, -7, Int32.max], [True, False, True, True, True]
        ),
    )
    var key = Series._from_chunks([k1.slice(1, 4), k2.slice(1, 4)])
    var v1 = Series(
        "value",
        Column[Int64]([7, Int64.min, Int64.max, -5], [True, True, True, False]),
    )
    var v2 = Series(
        "value",
        Column[Int64](
            [9, -1, 4, Int64.min, Int64.max, -1],
            [True, True, False, True, True, True],
        ),
    )
    var value = Series._from_chunks([v1.slice(1, 3), v2.slice(1, 5)])
    return DataFrame([key^, value^])


def test_exact_distinct_segment_admission_uses_physical_owners() raises:
    from dataframe_metal.distinct_plan import chunked_distinct

    var frame = _fragmented_distinct_input()
    var agg = col("value").n_unique().alias("counts")
    var query = frame.lazy().group_by("region").agg([agg.copy()])
    assert_true(chunked_distinct(plan_distinct(query).value(), frame))
    var contiguous = frame.rechunk()
    var direct = contiguous.lazy().group_by("region").agg([agg.copy()])
    assert_false(chunked_distinct(plan_distinct(direct).value(), contiguous))
    var filtered = (
        frame.lazy()
        .filter(col("value") > 0)
        .group_by("region")
        .agg([agg.copy()])
    )
    assert_false(chunked_distinct(plan_distinct(filtered).value(), frame))
    var mixed = (
        frame.lazy()
        .group_by(["region", "value"])
        .agg([col("value").n_unique().alias("counts")])
    )
    assert_false(chunked_distinct(plan_distinct(mixed).value(), frame))


# requires: metal
def test_metal_distinct_chunk_records_preserve_cross_span_classes_and_first_rows() raises:
    from dataframe.execution_observation import DeviceObservation
    from std.memory import ArcPointer
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = _fragmented_distinct_input()
    var full = (
        frame.lazy()
        .group_by("region", maintain_order=True)
        .agg(
            [
                col("value").n_unique().alias("all"),
                col("value").n_unique(ignore_nulls=True).alias("nonnull"),
            ]
        )
    )
    var expected = full.collect(engine="cpu")
    var obs = ArcPointer(DeviceObservation())
    full._plan._device_observation = obs
    assert_true(execute_distinct(full)[0].equals(expected))
    assert_equal(obs[].upload_bytes.load(), Int64(0))
    assert_true(obs[].completed_launches.load() > 1)
    assert_true(full.collect(accelerator=runtime).equals(expected))
    assert_true(execute_distinct(full, False)[0].equals(expected))

    # The same physical column can serve as both key and distinct input.
    var alias = (
        frame.lazy()
        .group_by("region", maintain_order=True)
        .agg(
            [
                col("region").n_unique().alias("all"),
                col("region").drop_nulls().n_unique().alias("nonnull"),
            ]
        )
    )
    assert_true(execute_distinct(alias)[0].equals(alias.collect(engine="cpu")))


# requires: metal
def test_metal_distinct_fragmented_repeated_pairs_fit_first_table() raises:
    from dataframe.execution_observation import DeviceObservation
    from std.memory import ArcPointer
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var keys = List[Series]()
    var fields = List[Series]()
    for _ in range(2):
        var k = List[Int32]()
        var v = List[Int32]()
        for i in range(9000):
            k.append(Int32(i % 2))
            v.append(Int32(i // 2))
        keys.append(Series("g", Column[Int32](k^)))
        fields.append(Series("n", Column[Int32](v^)))
    var frame = DataFrame(
        [Series._from_chunks(keys^), Series._from_chunks(fields^)]
    )
    var query = (
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg([col("n").n_unique().alias("cardinality")])
    )
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var result = execute_distinct(query)[0].copy()
    assert_equal(obs[].completed_launches.load(), Int64(1))
    assert_equal(result.height(), 2)
    assert_equal(result.item(0, "cardinality").int64(), Int64(4500))
    assert_equal(result.item(1, "cardinality").int64(), Int64(4500))


# requires: metal
def test_metal_distinct_chunked_float_and_packed_boolean_classes() raises:
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var nan1 = bitcast[DType.float32](UInt32(0x7FC12345))
    var nan2 = bitcast[DType.float32](UInt32(0xFFC54321))
    var negzero = bitcast[DType.float32](UInt32(0x80000000))
    var f1 = Series("measure", Column[Float32]([8, nan1, 0, 3]))
    var f2 = Series(
        "measure",
        Column[Float32](
            [8, 8, negzero, 3, nan2, negzero, 3],
            [True, True, True, False, True, True, True],
        ),
    )
    var b1 = Series("flag", Column[Bool]([False, True, False, True]))
    var b2 = Series(
        "flag",
        Column[Bool](
            [False, True, False, False, True, False, True],
            [True, True, True, False, True, True, True],
        ),
    )
    var frame = DataFrame(
        [
            _fragmented_distinct_input().column("region"),
            Series._from_chunks([f1.slice(1, 3), f2.slice(2, 5)]),
            Series._from_chunks([b1.slice(1, 3), b2.slice(2, 5)]),
        ]
    )
    for name in ["measure", "flag"]:
        var query = (
            frame.lazy()
            .group_by("region", maintain_order=True)
            .agg(
                [
                    col(name).n_unique().alias("all"),
                    col(name).n_unique(ignore_nulls=True).alias("nonnull"),
                ]
            )
        )
        assert_true(
            execute_distinct(query)[0].equals(query.collect(engine="cpu"))
        )


def _late_distinct_capacity(grow_groups: Bool) raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var keys = List[Series]()
    var fields = List[Series]()
    for chunk in range(4):
        var k = List[Int32]()
        var v = List[Int32]()
        for i in range(262144):
            k.append(
                Int32(i) if grow_groups
                and chunk == 3
                and i < 512 else Int32(i % 2)
            )
            # These 12,288 values arrive before the optional late groups.
            v.append(Int32(i) if chunk == 2 and i >= 249856 else Int32(0))
        keys.append(Series("g", Column[Int32](k^)))
        fields.append(Series("v", Column[Int32](v^)))
    var frame = DataFrame(
        [Series._from_chunks(keys^), Series._from_chunks(fields^)]
    )
    var query = (
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg([col("v").n_unique().alias("n")])
    )
    var expected = query.collect(engine="cpu")
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    assert_true(execute_distinct(query)[0].equals(expected))
    assert_equal(obs[].completed_launches.load(), Int64(4))
    # Each attempt copies control and the three result arrays together.
    var replay_groups = 1024 if grow_groups else 512
    assert_equal(
        obs[].download_bytes.load(), Int64(32 + 3 * (512 + replay_groups) * 4)
    )


# requires: metal
def test_metal_distinct_rare_value_retry_keeps_small_group_result() raises:
    _late_distinct_capacity(False)


# requires: metal
def test_metal_distinct_late_group_and_value_overflow_share_one_retry() raises:
    _late_distinct_capacity(True)


# requires: metal
def test_metal_distinct_run_heads_preserve_nulls_canonical_pairs_and_order() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var kparts = List[Series]()
    var fparts = List[Series]()
    var wparts = List[Series]()
    var bparts = List[Series]()
    var base = 0
    for n in [31, 32, 33, 255, 256, 257, 1]:
        var keys = List[Int32]()
        var floats = List[Float32]()
        var wide = List[Int64]()
        var bools = List[Bool]()
        var kvalid = List[Bool]()
        var vvalid = List[Bool]()
        for i in range(n + 3):
            var row = max(0, base + i - 3)
            var block = row // 19
            keys.append(Int32((block // 4) % 3))
            kvalid.append((block // 4) % 4 != 0)
            vvalid.append(block % 7 != 0)
            # Neighbors have different NaN payloads or zero signs but share
            # one canonical class. Wide neighbors differ only above bit 31.
            var bits = UInt32(0x7FC0_0000 + i % 17) if block % 2 else (
                UInt32(0x8000_0000) if i % 2 else UInt32(0)
            )
            floats.append(bitcast[DType.float32](bits))
            wide.append((Int64(block % 3) << 40) | Int64(11))
            bools.append(block % 3 != 0)
        var k = Series("k", Column[Int32](keys^, kvalid^))
        var f = Series("f", Column[Float32](floats^, vvalid.copy()))
        var w = Series("w", Column[Int64](wide^, vvalid.copy()))
        var b = Series("b", Column[Bool](bools^, vvalid^))
        kparts.append(k.slice(3, n))
        fparts.append(f.slice(3, n))
        wparts.append(w.slice(3, n))
        bparts.append(b.slice(3, n))
        base += n
    var frame = DataFrame(
        [
            Series._from_chunks(kparts^),
            Series._from_chunks(fparts^),
            Series._from_chunks(wparts^),
            Series._from_chunks(bparts^),
        ]
    )
    for name in ["f", "w", "b"]:
        var q = (
            frame.lazy()
            .group_by("k", maintain_order=True)
            .agg(
                [
                    col(name).n_unique().alias("all"),
                    col(name).n_unique(ignore_nulls=True).alias("nonnull"),
                ]
            )
        )
        var expected = q.collect(engine="cpu")
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        assert_true(execute_distinct(q)[0].equals(expected))
        assert_equal(obs[].upload_bytes.load(), Int64(0))
        assert_equal(obs[].completed_launches.load(), Int64(4))


def test_grouped_distinct_mixed_plan_shares_bindings_and_separates_placement() raises:
    from dataframe_metal.distinct_plan import distinct_key

    var frame = DataFrame(
        [
            Series("g", Column[Int32]([1, 2])),
            Series("v", Column[Int64]([4, 5])),
            Series("f", Column[Float32]([1, 2])),
        ]
    )
    var distinct = col("v").n_unique().alias("d")
    var outputs: List[Expr] = [
        col("f").len().alias("rows"),
        col("v").sum().alias("s"),
        distinct.copy(),
        col("v").sum(min_count=3).alias("masked"),
    ]
    var grouped = frame.lazy().group_by("g")
    var query = grouped.agg(outputs)
    var plan = plan_distinct(query).value().copy()
    assert_equal(len(plan.inputs), 1)
    assert_equal(len(plan.fields), 1)
    assert_equal(len(plan.sums), 1)
    assert_equal(plan.aggregate_stride(), 5)
    var pure = plan_distinct(grouped.agg([distinct.copy()])).value().copy()
    assert_true(distinct_key(pure) != distinct_key(plan))
    var changed = (
        plan_distinct(
            grouped.agg([distinct.copy(), col("v").sum(min_count=2).alias("s")])
        )
        .value()
        .copy()
    )
    var other = (
        plan_distinct(
            grouped.agg([distinct.copy(), col("v").sum(min_count=3).alias("s")])
        )
        .value()
        .copy()
    )
    assert_true(distinct_key(changed) != distinct_key(other))
    assert_false(Bool(plan_distinct(frame.lazy().select_exprs(outputs))))
    assert_false(Bool(plan_distinct(grouped.agg([col("v").sum()]))))
    assert_false(
        Bool(plan_distinct(grouped.agg([distinct.copy(), col("f").sum()])))
    )


# requires: metal
def test_metal_distinct_mixed_segmented_rows_sums_and_nulls() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    # Eight rows, three independent sets of native boundaries and sliced bitmaps.
    # Equal key/value pairs straddle boundaries and have different addends.
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("g", Column[Int32]([9, 3, 3, 3, 3])).slice(1, 4),
                    Series(
                        "g",
                        Column[Int32](
                            [9, 3, 0, 0, 3], [True, True, False, False, True]
                        ),
                    ).slice(1, 4),
                ]
            ),
            Series._from_chunks(
                [
                    Series("v", Column[Int32]([9, 1, 1, 1])).slice(1, 3),
                    Series(
                        "v",
                        Column[Int32](
                            [9, 1, 2, 2, 2, 1],
                            [True, True, True, False, False, False],
                        ),
                    ).slice(1, 5),
                ]
            ),
            Series._from_chunks(
                [
                    Series("s", Column[Int64]([9, Int64.max, -1])).slice(1, 2),
                    Series(
                        "s",
                        Column[Int64](
                            [9, -Int64.max, 33, 4, 5, 6, 7],
                            [True, True, False, True, False, False, True],
                        ),
                    ).slice(1, 6),
                ]
            ),
        ]
    )
    var outputs: List[Expr] = [
        col("s").sum().alias("total"),
        col("v").n_unique().alias("all"),
        col("g").len().alias("rows"),
        col("v").drop_nulls().n_unique().alias("valid"),
        col("s").sum(min_count=6).alias("masked"),
    ]
    var query = frame.lazy().group_by("g", maintain_order=True).agg(outputs)
    var expected = query.collect(engine="cpu")
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    assert_true(execute_distinct(query)[0].equals(expected))
    assert_equal(obs[].completed_launches.load(), Int64(3))
    assert_equal(obs[].upload_bytes.load(), Int64(0))
    assert_true(execute_distinct(query, False)[0].equals(expected))
    assert_true(query.collect(accelerator=runtime).equals(expected))
    var filtered = (
        frame.lazy()
        .filter(col("g").is_not_null())
        .group_by(["g", "v"], maintain_order=True)
        .agg(
            [
                col("s").n_unique().alias("d"),
                col("s").sum().alias("w"),
                col("v").sum().alias("n"),
                col("v").len().alias("rows"),
            ]
        )
    )
    assert_true(
        execute_distinct(filtered)[0].equals(filtered.collect(engine="cpu"))
    )


# requires: metal
def test_metal_distinct_mixed_retry_and_masked_overflow() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.accelerator.faults import is_data_fault
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var distinct = List[Int32]()
    var keys = List[Int32]()
    for i in range(9203):
        distinct.append(Int32(i))
        keys.append(Int32(i % 7))
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^)),
            Series("d", Column[Int32](distinct^)),
        ]
    )
    var query = (
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg(
            [
                col("d").n_unique().alias("sets"),
                col("d").sum().alias("total"),
                col("k").len().alias("rows"),
            ]
        )
    )
    var expected = query.collect(engine="cpu")
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    assert_true(execute_distinct(query)[0].equals(expected))
    assert_equal(obs[].completed_launches.load(), Int64(4))

    var big = DataFrame(
        [
            Series("k", Column[Int32]([0, 0])),
            Series("s", Column[Int64]([Int64.max, Int64.max])),
        ]
    )
    var outputs: List[Expr] = [
        col("k").n_unique().alias("d"),
        col("s").sum(min_count=3).alias("masked"),
        col("s").len().alias("rows"),
    ]
    var masked = big.lazy().group_by("k").agg(outputs)
    assert_true(
        execute_distinct(masked)[0].equals(masked.collect(engine="cpu"))
    )
    var empty = big.slice(0, 0).lazy().group_by("k").agg(outputs)
    assert_true(execute_distinct(empty)[0].equals(empty.collect(engine="cpu")))
    var failed = False
    try:
        _ = execute_distinct(
            big.lazy()
            .group_by("k")
            .agg([col("k").n_unique().alias("d"), col("s").sum().alias("sum")])
        )
    except error:
        assert_true(is_data_fault(error))
        failed = True
    assert_true(failed)


# requires: metal
def test_metal_distinct_local_sums_preserve_carries_and_sparse_groups() raises:
    from dataframe_metal.accelerator.gpu.chunked_distinct import (
        DISTINCT_BLOCK_ROWS,
        LOCAL_GROUP_SLOTS,
        use_local_distinct_sums,
    )
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    assert_true(use_local_distinct_sums(LOCAL_GROUP_SLOTS, DISTINCT_BLOCK_ROWS))
    assert_false(
        use_local_distinct_sums(LOCAL_GROUP_SLOTS + 1, DISTINCT_BLOCK_ROWS)
    )
    assert_false(use_local_distinct_sums(2, 3))
    for domain in [7, 271]:
        var groups = List[Series]()
        var distinct = List[Series]()
        var sums = List[Series]()
        var row = 0
        for length in [257, 383, 405]:
            var g = List[Int32]()
            var v = List[Int32]()
            var s = List[Int64]()
            var valid = List[Bool]()
            for _ in range(length):
                var key = 0 if row < 512 else (row % domain)
                g.append(Int32(key))
                v.append(Int32((row // 7) % 4))
                # Each of the first two full blocks would overflow Int64 by
                # itself. Their partials cancel only after global publication.
                var addend = Int64.max if row < 256 else (
                    -Int64.max if row < 512 else Int64(row - 750)
                )
                s.append(addend)
                valid.append(row < 512 or (key != 1 and row % 9 != 4))
                row += 1
            groups.append(Series("k", Column[Int32](g^)))
            distinct.append(Series("d", Column[Int32](v^)))
            sums.append(Series("s", Column[Int64](s^, valid)))
        var frame = DataFrame(
            [
                Series._from_chunks(groups),
                Series._from_chunks(distinct),
                Series._from_chunks(sums),
            ]
        )
        var query = (
            frame.lazy()
            .group_by("k", maintain_order=True)
            .agg(
                [
                    col("d").n_unique().alias("unique"),
                    col("s").sum(min_count=1).alias("net"),
                    col("s").sum(min_count=row + 1).alias("masked"),
                    col("d").len().alias("rows"),
                ]
            )
        )
        assert_true(
            execute_distinct(query)[0].equals(query.collect(engine="cpu"))
        )


def test_segmented_distinct_group_estimate_respects_available_scratch() raises:
    from dataframe_metal.distinct_sizing import _group_capacity_for_sample
    from dataframe_metal.group_layout import GENERAL_TABLE_LIMIT

    var floor = 2048
    var value_words = 3 * 16384
    var stride = 5
    var bytes_for_4096 = 4 * (4 + value_words + (4 + stride) * 4096)
    assert_equal(
        _group_capacity_for_sample(floor, 3500, value_words, stride, -1), 8192
    )
    assert_equal(
        _group_capacity_for_sample(
            floor, 3500, value_words, stride, bytes_for_4096
        ),
        4096,
    )
    assert_equal(
        _group_capacity_for_sample(
            floor, 3500, value_words, stride, bytes_for_4096 - 1
        ),
        floor,
    )
    assert_equal(
        _group_capacity_for_sample(floor, 100, value_words, stride, -1), floor
    )
    assert_equal(
        _group_capacity_for_sample(
            floor, GENERAL_TABLE_LIMIT, value_words, stride, -1
        ),
        GENERAL_TABLE_LIMIT,
    )


# requires: metal
def test_metal_distinct_sized_for_rare_keys_preserves_order_and_counts() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.accelerator.gpu.query_scope import Scope
    from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
    from dataframe_metal.chunked_distinct_reduce import execute_chunked_distinct
    from dataframe_metal.distinct_sizing import chunked_distinct_capacities
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var ks = List[Series]()
    var vs = List[Series]()
    var ss = List[Series]()
    var n = 161033
    var spans = 7
    for part in range(spans):
        var g = List[Int32]()
        var v = List[Int32]()
        var s = List[Int64]()
        var valid_v = List[Bool]()
        var valid_s = List[Bool]()
        for row in range(part * n // spans, (part + 1) * n // spans):
            var key = (row // 11) % 3073 + 1 if row % 11 == 0 else row % 3
            g.append(Int32(key))
            v.append(Int32(key % 7))
            s.append(Int64(row - 50000))
            valid_v.append(key != 2 and row % 127 != 6)
            valid_s.append(key != 1 and row % 19 != 3)
        ks.append(Series("k", Column[Int32](g^)))
        vs.append(Series("v", Column[Int32](v^, valid_v)))
        ss.append(Series("s", Column[Int64](s^, valid_s)))
    var frame = DataFrame(
        [
            Series._from_chunks(ks),
            Series._from_chunks(vs),
            Series._from_chunks(ss),
        ]
    )
    var sizes = chunked_distinct_capacities(frame, "k", "v")
    var offers = (
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg(
            [
                col("v").n_unique().alias("all"),
                col("v").n_unique(ignore_nulls=True).alias("nonnull"),
                col("s").sum(min_count=1).alias("net"),
                col("v").len().alias("rows"),
                col("s").sum(min_count=n + 1).alias("masked"),
            ]
        )
    )
    var expected = offers.collect(engine="cpu")
    assert_true(sizes[2] < expected.height())
    assert_true(sizes[0] // 2 >= expected.height())
    var offered = plan_distinct(offers)
    var obs = ArcPointer(DeviceObservation())
    var scope = Scope(observation=obs)
    var timings = HandoffTimings()
    var actual = execute_chunked_distinct(
        frame, offered.value(), scope, timings
    )
    assert_true(actual.equals(expected))
    assert_equal(obs[].completed_launches.load(), Int64((spans + 1) // 2))
    assert_equal(obs[].upload_bytes.load(), Int64(0))
    assert_equal(obs[].download_bytes.load(), Int64(4 * (4 + 8 * sizes[0])))
    assert_equal(scope.info()[0], 0)


def test_segmented_distinct_retry_bounds_hidden_pairs_and_probe_faults() raises:
    from dataframe_metal.distinct_sizing import (
        retry_chunked_distinct_capacities,
    )
    from dataframe_metal.distinct_layout import DISTINCT_CAPACITY_FAULT
    from dataframe_metal.group_layout import (
        GROUP_CAPACITY_FAULT,
        GENERAL_TABLE_LIMIT,
    )

    var group = retry_chunked_distinct_capacities(
        4096, 16384, GROUP_CAPACITY_FAULT, 218081, False
    )
    assert_equal(group[0], 8192)
    assert_equal(group[1], 131072)
    var pairs = retry_chunked_distinct_capacities(
        4096, 16384, DISTINCT_CAPACITY_FAULT, 218081, False
    )
    assert_equal(pairs[0], 4096)
    assert_equal(pairs[1], 524288)
    var hidden = retry_chunked_distinct_capacities(
        group[0], group[1], DISTINCT_CAPACITY_FAULT, 218081, True
    )
    assert_equal(hidden[0], group[0])
    assert_equal(hidden[1], MAX_DISTINCT_CAPACITY)
    var both = retry_chunked_distinct_capacities(
        group[0],
        group[1],
        GROUP_CAPACITY_FAULT | DISTINCT_CAPACITY_FAULT,
        218081,
        True,
    )
    assert_equal(both[0], GENERAL_TABLE_LIMIT)
    assert_equal(both[1], MAX_DISTINCT_CAPACITY)


# requires: metal
def test_metal_distinct_rare_unsampled_groups_reach_final_retry() raises:
    from std.memory import ArcPointer
    from std.random.philox import Random
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = 10403
    var draw_count = 4096
    var sampled = List[Bool](length=n, fill=False)
    var random = Random(seed=0x9E3779B97F4A7C15)
    for i in range(draw_count):
        var draw = random.step()
        var word = (UInt64(draw[0]) << 32) | UInt64(draw[1])
        var start = i * n // draw_count
        sampled[
            start + Int(word % UInt64((i + 1) * n // draw_count - start))
        ] = True
    var kg = List[Series]()
    var vv = List[Series]()
    var distinct = 0
    for part in range(2):
        var k = List[Int32]()
        var v = List[Int32]()
        for i in range(part * n // 2, (part + 1) * n // 2):
            # Both initial tables miss the hidden groups. The final allocation
            # must count rows and classes once even after re-running all spans.
            if sampled[i]:
                k.append(0)
            else:
                k.append(Int32(1 + distinct % 800))
                distinct += 1
            v.append(Int32(i % 5))
        kg.append(Series("k", Column[Int32](k^)))
        vv.append(Series("v", Column[Int32](v^)))
    var frame = DataFrame([Series._from_chunks(kg), Series._from_chunks(vv)])
    var query = (
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg(
            [
                col("v").n_unique().alias("classes"),
                col("v").len().alias("rows"),
                col("v").sum().alias("sum"),
            ]
        )
    )
    var expected = query.collect(engine="cpu")
    assert_equal(expected.height(), 801)
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    assert_true(execute_distinct(query)[0].equals(expected))
    assert_equal(obs[].completed_launches.load(), Int64(3))


# requires: metal
def test_metal_distinct_paired_tickets_resolve_their_physical_winner() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.distinct_reduce import execute_distinct
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var keys = List[Series]()
    var values = List[Series]()
    # Unequal, non-block-aligned owners. Readers from either side can
    # encounter the other's ticket first, with different bitmap offsets.
    for i in range(3):
        var n = [259, 1031, 273][i]
        var skip = [3, 271, 67][i]
        var k = List[Int32]()
        var v = List[Int64]()
        var present = List[Bool]()
        for r in range(skip + n):
            var row = r - skip
            k.append(Int32(row & 1))
            var which = (row // 2 + i) & 3
            v.append((Int64(which) << 40) | 3)
            present.append(row % 11 != 0)
        keys.append(Series("k", Column[Int32](k^)).slice(skip, n))
        values.append(Series("v", Column[Int64](v^, present)).slice(skip, n))
    var frame = DataFrame(
        [Series._from_chunks(keys), Series._from_chunks(values)]
    )
    var query = (
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg(
            [
                col("v").n_unique().alias("all"),
                col("v").n_unique(ignore_nulls=True).alias("valid"),
                col("v").sum().alias("net"),
                col("k").len().alias("rows"),
            ]
        )
    )
    var expected = query.collect(engine="cpu")
    for group in range(2):
        assert_equal(expected.item(group, "all").int64(), Int64(5))
        assert_equal(expected.item(group, "valid").int64(), Int64(4))
    for _ in range(3):
        var observation = ArcPointer(DeviceObservation())
        query._plan._device_observation = observation
        assert_true(execute_distinct(query)[0].equals(expected))
        assert_equal(observation[].completed_launches.load(), Int64(2))
        assert_equal(observation[].upload_bytes.load(), Int64(0))
