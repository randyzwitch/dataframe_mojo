"""Materialized equality joins return all duplicate pairs and original payloads."""
# contract-group: execution.backends

from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.equijoin import execute_equijoin, plan_equijoin
from tests.support.metal_outcomes import require_metal


def _cut[
    D: DType
](
    name: String, values: List[Scalar[D]], valid: List[Bool], cut: Int
) raises -> Series:
    var a = List[Scalar[D]](length=3, fill=0)
    var b = List[Scalar[D]](length=5, fill=0)
    var av = List[Bool](length=3, fill=False)
    var bv = List[Bool](length=5, fill=True)
    for i in range(len(values)):
        if i < cut:
            a.append(values[i])
            av.append(valid[i])
        else:
            b.append(values[i])
            bv.append(valid[i])
    return Series._from_chunks(
        [
            Series(name, Column[Scalar[D]](a^, av)).slice(3, cut),
            Series(name, Column[Scalar[D]](b^, bv)).slice(5, len(values) - cut),
        ]
    )


def _frames() raises -> Tuple[DataFrame, DataFrame]:
    var left = DataFrame(
        [
            _cut[DType.int64](
                "k",
                [2, 1, 2, 0, 3, 1],
                [True, True, True, False, True, True],
                2,
            ),
            _cut[DType.uint32](
                "tag",
                [5, 6, 5, 5, 0, 6],
                [True, True, True, True, False, True],
                4,
            ),
            Series("id", Column[Int32]([0, 1, 2, 3, 4, 5])),
        ]
    )
    var right = DataFrame(
        [
            _cut[DType.int64](
                "rk",
                [2, 1, 2, 2, 0, 1, 3],
                [True, True, True, True, False, True, True],
                3,
            ),
            _cut[DType.uint32](
                "rt",
                [5, 6, 5, 9, 5, 6, 0],
                [True, True, True, True, True, True, False],
                1,
            ),
            Series("id", Column[Int32]([10, 11, 12, 13, 14, 15, 16])),
        ]
    )
    return (left^, right^)


# requires: metal
def test_metal_full_join_uncoalesced_matches_public_cpu_join() raises:
    _ = require_metal()
    var left = DataFrame(
        [
            Series("lk", Column[Int32]([1, 2])),
            Series("lid", Column[Int32]([10, 20])),
        ]
    )
    var right = DataFrame(
        [
            Series("rk", Column[Int32]([2, 3])),
            Series("rid", Column[Int32]([200, 300])),
        ]
    )
    var query = left.lazy().join(
        right.lazy(),
        left_on=["lk"],
        right_on=["rk"],
        how="full",
        coalesce=False,
        suffix="_build",
    )
    assert_true(Bool(plan_equijoin(query)))
    var actual = execute_equijoin(query)[0].copy()
    var expected = left.join(
        right,
        left_on=["lk"],
        right_on=["rk"],
        how="full",
        coalesce=False,
        suffix="_build",
    )
    assert_true(
        actual.sort(["lid", "rid"], nulls_last=True).equals(
            expected.sort(["lid", "rid"], nulls_last=True)
        )
    )


# requires: metal
def test_metal_full_join_coalesces_numeric_keys_and_matches_cpu() raises:
    _ = require_metal()
    var left = DataFrame(
        [
            Series("k", Column[Int32]([1, 2, 0], [True, True, False])),
            Series("lid", Column[Int32]([10, 20, 30])),
        ]
    )
    var right = DataFrame(
        [
            Series("rk", Column[Int32]([2, 3, 0], [True, True, False])),
            Series("rid", Column[Int32]([200, 300, 400])),
        ]
    )
    var query = left.lazy().join(
        right.lazy(),
        left_on=["k"],
        right_on=["rk"],
        how="full",
        coalesce=True,
    )
    assert_true(Bool(plan_equijoin(query)))
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var actual = execute_equijoin(query)[0].copy()
    assert_true(obs[].completed_launches.load() > 0)
    var keys = Series(
        "k", Column[Int32]([1, 2, 0, 3, 0], [True, True, False, True, False])
    )
    assert_true(actual.column("k").equals(keys))
    var expected = left.join(
        right, left_on=["k"], right_on=["rk"], how="full", coalesce=True
    )
    var order: List[String] = ["lid", "rid"]
    assert_true(
        actual.sort(order, nulls_last=True).equals(
            expected.sort(order, nulls_last=True)
        )
    )


# requires: metal
def test_metal_full_join_coalesces_when_one_side_is_empty() raises:
    _ = require_metal()
    var left = DataFrame([Series("k", Column[Int32]([1, 2]))])
    var right = DataFrame([Series("rk", Column[Int32]([2, 3]))])
    var empty_left = (
        left.clear()
        .lazy()
        .join(
            right.lazy(),
            left_on=["k"],
            right_on=["rk"],
            how="full",
            coalesce=True,
        )
    )
    var empty_right = left.lazy().join(
        right.clear().lazy(),
        left_on=["k"],
        right_on=["rk"],
        how="full",
        coalesce=True,
    )
    assert_true(
        execute_equijoin(empty_left)[0]
        .column("k")
        .equals(right.column("rk").rename("k"))
    )
    assert_true(execute_equijoin(empty_right)[0].equals(left))
    for query in [empty_left^, empty_right^]:
        assert_true(Bool(plan_equijoin(query)))
        assert_true(
            execute_equijoin(query)[0].equals(
                query.collect(engine="cpu", optimize=False, streaming=False)
            )
        )


# requires: metal
def test_metal_full_join_coalesces_local_dictionary_and_float_keys() raises:
    from .test_metal_dictionary_group import _coded_key

    _ = require_metal()
    var left = DataFrame(
        [
            _coded_key("s", ["β", "γ"], [0, 1], [True, True]),
            Series("x", Column[Float64]([0, 1])),
        ]
    )
    var right = DataFrame(
        [
            _coded_key("s", ["η", "β"], [1, 0], [True, True]),
            Series("x", Column[Float64]([-0.0, 3])),
        ]
    )
    var query = left.lazy().join(
        right.lazy(), on=["s", "x"], how="full", coalesce=True
    )
    assert_true(Bool(plan_equijoin(query)))
    var expected = DataFrame(
        [
            Series("s", StringColumn(["β", "γ", "η"])),
            Series("x", Column[Float64]([0, 1, 3])),
        ]
    )
    for mapped in [True, False]:
        var actual = execute_equijoin(query, mapped)[0].copy()
        assert_true(actual.equals(expected))
        assert_equal(
            bitcast[DType.uint64](actual.item(0, "x").float64()), UInt64(0)
        )


# requires: metal
def test_metal_full_join_sliced_null_duplicate_and_unmatched_rows() raises:
    var runtime = require_metal()
    var frames = _frames()
    var query = (
        frames[0]
        .lazy()
        .join(
            frames[1].lazy(),
            left_on=["k", "tag"],
            right_on=["rk", "rt"],
            how="full",
            coalesce=False,
            suffix="_build",
        )
    )
    assert_true(Bool(plan_equijoin(query)))
    var expected = query.collect(engine="cpu")
    assert_equal(expected.height(), 13)
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var actual = execute_equijoin(query)[0].copy()
    var order: List[String] = ["id", "id_build"]
    assert_true(
        actual.sort(order, nulls_last=True).equals(
            expected.sort(order, nulls_last=True)
        )
    )
    assert_true(execute_equijoin(query, False)[0].equals(actual))
    assert_true(obs[].completed_launches.load() > 0)
    var profile = query.profile(accelerator=runtime)
    assert_true(
        profile[0]
        .sort(order, nulls_last=True)
        .equals(expected.sort(order, nulls_last=True))
    )
    var used = False
    for row in range(profile[1].height()):
        if (
            profile[1].item(row, "result_used").bool()
            and profile[1].item(row, "result_device").string() == "metal"
        ):
            used = True
            assert_true(
                profile[1].item(row, "gpu_completed_launches").int64() > 0
            )
    assert_true(used)


# requires: metal
def test_metal_full_join_empty_inputs_matches_public_cpu_join() raises:
    _ = require_metal()
    var frames = _frames()
    var empty_left = (
        frames[0]
        .clear()
        .lazy()
        .join(
            frames[1].lazy(),
            left_on=["k"],
            right_on=["rk"],
            how="full",
            coalesce=False,
        )
    )
    var empty_right = (
        frames[0]
        .lazy()
        .join(
            frames[1].clear().lazy(),
            left_on=["k"],
            right_on=["rk"],
            how="full",
            coalesce=False,
        )
    )
    for query in [empty_left^, empty_right^]:
        var actual = execute_equijoin(query)[0].copy()
        assert_true(
            actual.equals(
                query.collect(engine="cpu", optimize=False, streaming=False)
            )
        )


# requires: metal
def test_metal_multi_key_join_materializes_all_pairs_and_outer_nulls() raises:
    var runtime = require_metal()
    var frames = _frames()
    for outer in [False, True]:
        var query = (
            frames[0]
            .lazy()
            .join(
                frames[1].lazy(),
                left_on=["k", "tag"],
                right_on=["rk", "rt"],
                how="left" if outer else "inner",
                suffix="_build",
                coalesce=not outer,
            )
        )
        var ai: List[Int]
        var bi: List[Int]
        if outer:
            ai = [0, 0, 1, 1, 2, 2, 3, 4, 5, 5]
            bi = [0, 2, 1, 5, 0, 2, -1, -1, 1, 5]
        else:
            ai = [0, 0, 1, 1, 2, 2, 5, 5]
            bi = [0, 2, 1, 5, 0, 2, 1, 5]
        var expected = frames[0].take(ai)
        if outer:
            for name in ["rk", "rt"]:
                expected = expected.with_column(
                    frames[1].column(name).take_or_null(bi)
                )
        expected = expected.with_column(
            frames[1].column("id").take_or_null(bi).rename("id_build")
        )
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        for mapped in [True, False]:
            assert_true(execute_equijoin(query, mapped)[0].equals(expected))
        assert_true(obs[].completed_launches.load() > 0)
        var prof = query.profile(accelerator=runtime)
        var used = 0
        for row in range(prof[1].height()):
            if (
                prof[1].item(row, "result_used").bool()
                and prof[1].item(row, "result_device").string() == "metal"
            ):
                used += 1
                assert_true(
                    prof[1].item(row, "gpu_completed_launches").int64() > 0
                )
        assert_true(used > 0)
        # Joins permit reordered results under physical build-side swaps.
        var order: List[String] = ["id", "id_build"]
        assert_true(prof[0].sort(order).equals(expected.sort(order)))


# requires: metal
def test_metal_join_local_dictionary_aliases_and_ieee_tuple_keys() raises:
    from .test_metal_dictionary_group import _coded_key

    _ = require_metal()
    var na = bitcast[DType.float64](UInt64(0x7FF8_0000_0000_0001))
    var nb = bitcast[DType.float64](UInt64(0xFFF8_0000_0000_0007))
    var minus = bitcast[DType.float64](UInt64(1) << 63)
    var a = _coded_key(
        "s", ["β", "γ", "β"], [0, 2, 1, 0], [True, True, True, True]
    )
    var z = _coded_key("s", ["γ", "β"], [0, 1, 1], [True, True, False])
    var lhs = DataFrame(
        [
            Series._from_chunks([a.slice(1, 3), z.slice(1, 2)]),
            Series("v", Column[Float64]([na, minus, 0, minus, na])),
            Series("l", Column[Int32]([0, 1, 2, 3, 4])),
        ]
    )
    var x = _coded_key("s", ["γ", "β"], [0, 1, 1, 0], [True, True, True, True])
    var y = _coded_key("s", ["β", "γ", "β"], [0, 2, 1], [True, True, True])
    var rhs = DataFrame(
        [
            Series._from_chunks([x.slice(1, 3), y.slice(1, 2)]),
            Series("v", Column[Float64]([nb, 0, minus, minus, nb])),
            Series("r", Column[Int32]([10, 11, 12, 13, 14])),
        ]
    )
    var q = lhs.lazy().join(rhs.lazy(), on=["s", "v"], how="left")
    var ai: List[Int] = [0, 1, 2, 2, 3, 3, 4]
    var bi: List[Int] = [0, 2, 1, 3, 1, 3, -1]
    var expected = lhs.take(ai).with_column(rhs.column("r").take_or_null(bi))
    var got = execute_equijoin(q)[0].copy()
    assert_true(got.equals(expected))
    assert_equal(
        bitcast[DType.uint64](got.column("v").float64()._get(0)),
        UInt64(0x7FF8_0000_0000_0001),
    )


# requires: metal
def test_metal_join_validation_empty_and_late_fanout_budget() raises:
    var runtime = require_metal()
    var frames = _frames()
    var lhs = frames[0].select(["k", "id"])
    var rhs = frames[1].select(["rk", "id"])
    var invalid = lhs.lazy().join(
        rhs.lazy(), left_on=["k"], right_on=["rk"], how="left", validate="m:1"
    )
    with assert_raises(contains="right input has key"):
        _ = invalid.collect(accelerator=runtime)
    var good = lhs.lazy().join(
        rhs.slice(0, 2).lazy(),
        left_on=["k"],
        right_on=["rk"],
        how="left",
        validate="m:1",
    )
    assert_true(
        execute_equijoin(good)[0]
        .sort(["id"])
        .equals(good.collect(engine="cpu").sort(["id"]))
    )
    var empty = lhs.lazy().join(
        rhs.clear().lazy(), left_on=["k"], right_on=["rk"], how="left"
    )
    assert_true(execute_equijoin(empty)[0].equals(empty.collect(engine="cpu")))
    var hot = DataFrame(
        [Series("k", Column[Int32](List[Int32](length=128, fill=7)))]
    )
    var fanout = hot.lazy().join(hot.lazy(), on=["k"], how="inner")
    var obs = ArcPointer(DeviceObservation())
    fanout._plan._device_observation = obs
    fanout._plan._device_memory_limit = 65536
    # The two complete output arrays alone need 131,072 device bytes.
    var limited = execute_equijoin(fanout, False)[0].copy()
    assert_equal(limited.height(), 16384)
    assert_true(obs[].completed_launches.load() > 0)
    assert_true(obs[].peak_reserved_bytes.load() <= 65536)
    assert_true(limited.equals(fanout.collect(engine="cpu")))
    fanout._plan._device_memory_limit = 1
    with assert_raises(contains="memory budget"):
        _ = execute_equijoin(fanout, False)
    fanout._plan._device_memory_limit = -1
    assert_true(limited.equals(execute_equijoin(fanout, False)[0]))


# requires: metal
def test_metal_physical_right_join_restores_both_key_layouts() raises:
    _ = require_metal()
    var left = DataFrame(
        [
            Series("k", Column[Int32]([2, 2, 5])),
            Series("id", Column[Int64]([20, 21, 25])),
        ]
    )
    var right = DataFrame(
        [
            Series("rk", Column[Int32]([2, 7, 0], [True, True, False])),
            Series("id", Column[Int64]([10, 17, 19])),
        ]
    )
    var ai: List[Int] = [0, 1, -1, -1]
    var bi: List[Int] = [0, 0, 1, 2]
    for coalesce in [True, False]:
        var query = left.lazy().join(
            right.lazy(),
            left_on=["k"],
            right_on=["rk"],
            how="right",
            coalesce=coalesce,
            suffix="_other",
        )
        var columns = List[Series]()
        if not coalesce:
            columns.append(left.column("k").take_or_null(ai))
        columns.append(left.column("id").take_or_null(ai))
        columns.append(right.column("rk").take(bi))
        columns.append(right.column("id").take(bi).rename("id_other"))
        assert_true(execute_equijoin(query)[0].equals(DataFrame(columns^)))


# requires: metal
def test_metal_equijoin_duplicates_across_build_sort_runs() raises:
    _ = require_metal()
    var keys = List[Int64]()
    var good = List[Bool]()
    var ids = List[Int32]()
    for i in range(517):
        keys.append((Int64(i % 5) << 40) + 9)
        good.append(i % 17 != 0)
        ids.append(Int32(i))
    var left = DataFrame(
        [
            Series("k", Column[Int64]([keys[4], keys[1], 7, keys[2]])),
            Series("l", Column[Int32]([0, 1, 2, 3])),
        ]
    )
    var right = DataFrame(
        [
            _cut[DType.int64]("k", keys, good, 181),
            Series("r", Column[Int32](ids^)),
        ]
    )
    var expected_l = List[Int32]()
    var expected_r = List[Int32]()
    var valid_r = List[Bool]()
    for row in range(4):
        var key = left.column("k").int64()._get(row)
        var found = False
        for i in range(len(keys)):
            if good[i] and keys[i] == key:
                expected_l.append(Int32(row))
                expected_r.append(Int32(i))
                valid_r.append(True)
                found = True
        if not found:
            expected_l.append(Int32(row))
            expected_r.append(0)
            valid_r.append(False)
    var expected = DataFrame(
        [
            Series("l", Column[Int32](expected_l^)),
            Series("r", Column[Int32](expected_r^, valid_r)),
        ]
    )
    var query = left.lazy().join(right.lazy(), on=["k"], how="left")
    assert_true(execute_equijoin(query)[0].select(["l", "r"]).equals(expected))


# requires: metal
def test_metal_join_group_reduces_match_tickets_without_gathering() raises:
    from dataframe import Expr, col
    from dataframe_metal.equijoin import plan_equijoin_group
    from dataframe_metal.handoff import execute_timed

    var runtime = require_metal()
    var left = DataFrame(
        [
            Series(
                "id",
                Column[Int32](
                    [2, 1, 2, 1, 3, 0], [True, True, True, True, True, False]
                ),
            ),
            Series(
                "g",
                Column[Int32](
                    [8, 0, 7, 0, 9, 4], [True, False, True, False, True, True]
                ),
            ),
            Series("v", Column[Int64]([5, 6, 8, 10, 100, 100])),
        ]
    )
    var right = DataFrame(
        [
            Series(
                "id",
                Column[Int32]([1, 2, 2, 1, 0], [True, True, True, True, False]),
            ),
            Series("j", Column[Int64]([4, 3, 9, 4, 4])),
            Series(
                "v",
                Column[Int64](
                    [11, 13, 17, 19, 100], [True, False, True, True, True]
                ),
            ),
        ]
    )
    var names: List[String] = ["g", "j"]
    var outputs: List[Expr] = [
        col("v").sum().alias("left_sum"),
        col("v_build").sum(min_count=1).alias("right_sum"),
        col("v_build").count().alias("right_count"),
    ]
    var join = left.lazy().join(right.lazy(), on=["id"], suffix="_build")
    var query = join.group_by(names, maintain_order=True).agg(outputs)
    var expected = DataFrame(
        [
            Series(
                "g",
                Column[Int32]([8, 8, 0, 7, 7], [True, True, False, True, True]),
            ),
            Series("j", Column[Int64]([3, 9, 4, 3, 9])),
            Series("left_sum", Column[Int64]([5, 5, 32, 8, 8])),
            Series(
                "right_sum",
                Column[Int64](
                    [0, 17, 60, 0, 17], [False, True, True, False, True]
                ),
            ),
            Series("right_count", Column[Int64]([0, 1, 4, 0, 1])),
        ]
    )
    assert_true(Bool(plan_equijoin_group(query)))
    for mapped in [True, False]:
        assert_true(execute_timed(query, mapped)[0].equals(expected))
    for optimize in [True, False]:
        var profile = query.profile(
            accelerator=runtime, streaming=False, optimize=optimize
        )
        assert_true(profile[0].sort(names).equals(expected.sort(names)))
        assert_equal(profile[1].height(), 3)
        assert_equal(
            profile[1].item(2, "algorithm").string(), "handoff join aggregation"
        )
        assert_equal(profile[1].item(2, "result_device").string(), "metal")
        assert_true(profile[1].item(2, "gpu_completed_launches").int64() > 0)
    var streamed = query.profile(accelerator=runtime, streaming=True)
    assert_true(streamed[0].sort(names).equals(expected.sort(names)))
    for row in range(streamed[1].height()):
        assert_true(
            streamed[1].item(row, "algorithm").string()
            != "handoff join aggregation"
        )
    var empty = (
        left.lazy()
        .join(right.clear().lazy(), on=["id"], suffix="_build")
        .group_by(names, maintain_order=True)
        .agg(outputs)
    )
    assert_true(
        empty.collect(accelerator=runtime, streaming=False).equals(
            expected.clear()
        )
    )
    var outer = (
        left.lazy()
        .join(right.lazy(), on=["id"], how="left", suffix="_build")
        .group_by(names)
        .agg(outputs)
    )
    assert_true(not Bool(plan_equijoin_group(outer)))
    assert_true(
        outer.collect(accelerator=runtime, streaming=False)
        .sort(names)
        .equals(outer.collect(engine="cpu", streaming=False).sort(names))
    )


# requires: metal
def test_metal_equijoin_device_prefix_preserves_sparse_outer_rows() raises:
    _ = require_metal()
    var right = DataFrame(
        [
            Series("k", Column[Int32]([1, 2, 1, 3, 1])),
            Series("r", Column[Int32]([0, 1, 2, 3, 4])),
        ]
    )
    var build_keys: List[Int32] = [1, 2, 1, 3, 1]
    # The partial last tile and the transition across the second scan level
    # need carries. Entire empty inner tiles can share the same prefix.
    for rows in [255, 256, 257, 65537]:
        var key = List[Int32](capacity=rows)
        var valid = List[Bool](capacity=rows)
        var tickets = List[Int32](capacity=rows)
        for row in range(rows):
            key.append(Int32(1 + row % 5) if row % 1024 < 257 else Int32(9))
            valid.append(row % 17 != 0)
            tickets.append(Int32(row))
        var left = DataFrame(
            [
                Series("k", Column[Int32](key.copy(), valid)),
                _cut[DType.int32](
                    "l", tickets, List[Bool](length=rows, fill=True), rows // 2
                ),
            ]
        )
        for how in ["inner", "left"]:
            var expected_left = List[Int32]()
            var expected_right = List[Int32]()
            var found_right = List[Bool]()
            for row in range(rows):
                var matched = False
                if valid[row]:
                    for build_row in range(len(build_keys)):
                        if key[row] == build_keys[build_row]:
                            expected_left.append(Int32(row))
                            expected_right.append(Int32(build_row))
                            found_right.append(True)
                            matched = True
                if how == "left" and not matched:
                    expected_left.append(Int32(row))
                    expected_right.append(0)
                    found_right.append(False)
            var query = left.lazy().join(right.lazy(), on=["k"], how=how)
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            var actual = execute_equijoin(query)[0].select(["l", "r"])
            var expected = DataFrame(
                [
                    Series("l", Column[Int32](expected_left^)),
                    Series("r", Column[Int32](expected_right^, found_right)),
                ]
            )
            assert_true(actual.equals(expected))
            assert_equal(
                obs[].download_bytes.load(), Int64(24 if how == "inner" else 16)
            )


# requires: metal
def test_metal_equijoin_device_prefix_empty_and_overflow_totals() raises:
    _ = require_metal()
    var left = DataFrame(
        [Series("k", Column[Int32](List[Int32](length=65536, fill=7)))]
    )
    var right = DataFrame([Series("k", Column[Int32]([1]))])
    var empty = left.lazy().join(right.lazy(), on=["k"], how="inner")
    var obs = ArcPointer(DeviceObservation())
    empty._plan._device_observation = obs
    assert_equal(execute_equijoin(empty)[0].height(), 0)
    assert_equal(obs[].download_bytes.load(), Int64(12))
    assert_true(obs[].completed_launches.load() > 0)

    var overflow = left.lazy().join(left.lazy(), on=["k"], how="inner")
    with assert_raises(
        contains="equijoin output exceeds UInt32 ticket capacity"
    ):
        _ = execute_equijoin(overflow)


# requires: metal
def test_metal_outer_join_reuses_preserved_rows_with_one_result_each() raises:
    _ = require_metal()
    var preserved = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [1, 99, 0, 2, 1, 7], [True, True, False, True, True, True]
                ),
            ),
            _cut[DType.int64](
                "l",
                [11, 12, 13, 14, 15, 16],
                [True, False, True, True, True, False],
                2,
            ),
        ]
    )
    var build = DataFrame(
        [
            Series("k", Column[Int32]([2, 1, 8])),
            _cut[DType.int32]("r", [10, 20, 80], [False, True, True], 1),
        ]
    )
    var matched: List[Int] = [1, -1, -1, 0, 1, -1]
    var missing = List[Int](length=preserved.height(), fill=-1)
    for how in ["left", "right"]:
        for empty in [False, True]:
            var other = build.clear() if empty else build.copy()
            var query = preserved.lazy().join(
                other.lazy(), on=["k"], how=how
            ) if how == "left" else other.lazy().join(
                preserved.lazy(), on=["k"], how=how
            )
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            var result = execute_equijoin(query)[0].copy()
            var expected = preserved.column("l")
            assert_equal(result.height(), preserved.height())
            assert_true(result.column("l").equals(expected))
            assert_equal(result.column("l").n_chunks(), expected.n_chunks())
            assert_true(result.column("k").equals(preserved.column("k")))
            assert_true(
                result.column("r").equals(
                    other.column("r").take_or_null(
                        missing if empty else matched
                    )
                )
            )
            assert_equal(
                obs[].download_bytes.load(),
                Int64(0 if empty else 4),
            )
            if not empty:
                assert_true(obs[].completed_launches.load() > 0)


# requires: metal
def test_metal_unique_integer_join_compacts_sparse_probe_rows() raises:
    _ = require_metal()
    var high = UInt64.max - 3
    var keys = List[UInt64](length=514, fill=17)
    var valid = List[Bool](length=514, fill=True)
    var rows = List[Int32](capacity=len(keys))
    for row in range(len(keys)):
        rows.append(Int32(row))
    keys[1] = high
    keys[255] = 0
    keys[259] = high
    valid[259] = False
    keys[512] = high
    var left = DataFrame(
        [
            _cut[DType.uint64]("k", keys, valid, 273),
            Series("l", Column[Int32](rows^)),
        ]
    )
    var right = DataFrame(
        [
            _cut[DType.uint64](
                "k", [0, high, 17, 17], [True, True, False, False], 1
            ),
            Series("r", Column[Int32]([41, 42, 43, 44])),
        ]
    )
    var query = left.lazy().join(right.lazy(), on=["k"], how="inner")
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var expected = DataFrame(
        [
            Series("l", Column[Int32]([1, 255, 512])),
            Series("r", Column[Int32]([42, 41, 42])),
        ]
    )
    var actual = execute_equijoin(query)[0].select(["l", "r"])
    assert_true(actual.equals(expected))
    assert_equal(obs[].download_bytes.load(), Int64(12))
    var copying = ArcPointer(DeviceObservation())
    query._plan._device_observation = copying
    var copied = execute_equijoin(query, False)[0].select(["l", "r"])
    assert_true(copied.equals(expected))
    assert_equal(copying[].download_bytes.load(), Int64(12 + 8 * 3))
    assert_true(obs[].completed_launches.load() > 0)


# requires: metal
def test_metal_join_filter_sum_keeps_match_tickets_on_device() raises:
    from dataframe import col
    from dataframe_metal.handoff import execute_timed

    from dataframe_metal.join_filter_sum import (
        plan_join_filter_sum,
        filter_join_input,
    )

    var runtime = require_metal()
    var left = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [1, 99, 2, 2, 3, 1], [True, True, True, True, False, True]
                ),
            ),
            Series(
                "v",
                Column[Int32](
                    [8, 10, 14, 0, 30, -3],
                    [True, True, True, False, True, True],
                ),
            ),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int32]([2, 1, 3])),
            Series("rank", Column[Int32]([9, 6, 2], [True, True, False])),
        ]
    )
    var cases = [
        left.lazy()
        .join(right.lazy(), on=["k"], how="inner")
        .filter((col("rank") >= 6) & (col("rank") <= 10))
        .select(col("v").sum(min_count=1).alias("total")),
        left.lazy()
        .join(right.lazy(), on=["k"], how="inner")
        .filter((col("v") >= -3) & (col("v") < 10))
        .select(col("rank").sum(min_count=1).alias("total")),
        left.lazy()
        .join(right.lazy(), on=["k"], how="inner")
        .filter(col("rank") < 0)
        .select(col("v").sum(min_count=1).alias("total")),
    ]
    for i in range(len(cases)):
        var joined = plan_join_filter_sum(cases[i])
        assert_true(Bool(joined))
        var pruned = filter_join_input(joined.value())
        assert_true(cases[i]._plan._frames[0].equals(left))
        assert_true(cases[i]._plan._frames[1].equals(right))
        var slot = 0 if i == 1 else 1
        assert_true(
            pruned._plan._frames[slot].height()
            < cases[i]._plan._frames[slot].height()
        )
        var obs = ArcPointer(DeviceObservation())
        cases[i]._plan._device_observation = obs
        var total = Int64(19 if i == 0 else (12 if i == 1 else 0))
        var expected = DataFrame(
            [
                Series(
                    "total",
                    Column[Int64]([total], [i != 2]),
                )
            ]
        )
        assert_true(execute_timed(cases[i])[0].equals(expected))
        assert_equal(obs[].download_bytes.load(), Int64(24))
        assert_true(obs[].completed_launches.load() > 0)
        var profile = cases[i].profile(
            accelerator=runtime, streaming=False, optimize=False
        )
        assert_true(profile[0].equals(expected))
        var last = profile[1].height() - 1
        assert_equal(
            profile[1].item(last, "algorithm").string(),
            "handoff join filter reduction",
        )
        assert_equal(profile[1].item(last, "download_bytes").int64(), Int64(24))
    var dup = right.vstack(right).rechunk()
    var fallback = (
        left.lazy()
        .join(dup.lazy(), on=["k"], how="inner")
        .filter(col("rank") >= 6)
        .select(col("v").sum().alias("total"))
    )
    assert_true(
        execute_timed(fallback)[0].equals(fallback.collect(engine="cpu"))
    )
    var left_fallback = (
        left.lazy()
        .join(dup.lazy(), on=["k"], how="inner")
        .filter(col("v") >= 0)
        .select(col("rank").sum(min_count=1).alias("total"))
    )
    assert_true(
        execute_timed(left_fallback)[0].equals(
            left_fallback.collect(engine="cpu")
        )
    )

    # The build scratch can exceed a budget that still fits after the
    # materialized fallback pushes the selective predicate into the build.
    var unmatched = DataFrame(
        [
            Series("k", Column[Int32](List[Int32](length=512, fill=-1))),
            Series("v", Column[Int32](List[Int32](length=512, fill=3))),
        ]
    )
    var build_keys = List[Int32](capacity=8192)
    for row in range(8192):
        build_keys.append(Int32(row))
    var ranks = List[Int32](length=8192, fill=0)
    ranks[0] = 6
    ranks[1] = 9
    var large_build = DataFrame(
        [
            Series("k", Column[Int32](build_keys^)),
            Series("rank", Column[Int32](ranks^)),
        ]
    )
    var bounded = (
        unmatched.lazy()
        .join(large_build.lazy(), on=["k"], how="inner")
        .filter(col("rank") >= 6)
        .select(col("v").sum(min_count=1).alias("total"))
    )
    var expected = bounded.collect(engine="cpu")
    var observed = ArcPointer(DeviceObservation())
    bounded._plan._device_observation = observed
    bounded._plan._device_memory_limit = 64 * 1024
    assert_true(execute_timed(bounded, False)[0].equals(expected))
    assert_equal(observed[].download_bytes.load(), Int64(16))


def test_metal_full_join_prices_duplicate_and_unmatched_rows() raises:
    from dataframe_metal.handoff import layout_keys
    from dataframe_metal.equijoin_cost import EXACT_BUILD_LIMIT

    # Two identical probes each match both copies of -1. The other
    # probe rows and all unused build rows, including nulls, survive.
    var left = DataFrame(
        [Series("k", Column[Int16]([-1, -1, 2, 0], [True, True, True, False]))]
    )
    var right = DataFrame(
        [
            Series(
                "k",
                Column[Int16](
                    [-1, -1, 3, 3, 0], [True, True, True, True, False]
                ),
            )
        ]
    )
    var full = left.lazy().join(
        right.lazy(), on=["k"], how="full", coalesce=True
    )
    var keys = layout_keys(full)
    var signature = String(
        ":full_exact_v1:domain=2:matched=2:unmatched_build=3:output=9:peak=2"
    )
    assert_true(signature in keys[0])
    assert_true(signature in keys[1])
    assert_equal(full.collect(engine="cpu").height(), 9)
    var separate = left.lazy().join(
        right.lazy(), on=["k"], how="full", coalesce=False
    )
    assert_true(layout_keys(separate)[0] != keys[0])
    var different = DataFrame(
        [Series("k", Column[Int16]([-1, 3, 2, 0], [True, True, True, False]))]
    )
    var more = different.lazy().join(
        right.lazy(), on=["k"], how="full", coalesce=True
    )
    var other = layout_keys(more)
    assert_true(":matched=2:unmatched_build=1:output=7:peak=2" in other[0])
    assert_true(keys[1] != other[1])
    var large = DataFrame(
        [
            Series(
                "k",
                Column[Int16](
                    List[Int16](length=EXACT_BUILD_LIMIT + 1, fill=0)
                ),
            )
        ]
    )
    for q in [
        large.lazy().join(right.lazy(), on=["k"], how="full"),
        left.lazy().join(large.lazy(), on=["k"], how="full"),
    ]:
        assert_equal(layout_keys(q)[0], String())


def test_metal_dense_left_calibration_requires_exact_build_range() raises:
    from dataframe_metal.handoff import layout_keys

    var keys = List[Int32](capacity=5003)
    var probe = List[Int32](capacity=10006)
    for row in range(5003):
        keys.append(Int32(row - 100))
    for row in range(10006):
        probe.append(Int32(row - 100))
    var left = DataFrame([Series("k", Column[Int32](probe^))])
    var right = DataFrame(
        [_cut[DType.int32]("k", keys, List[Bool](length=5003, fill=True), 3041)]
    )
    var query = left.lazy().join(right.lazy(), on=["k"], how="left")
    assert_true(
        ":dense_build_v1:build16=8:matched16=8" in layout_keys(query)[0]
    )
    # A single duplicate in the second owner can defeat a sampled uniqueness
    # test even when the build's endpoints and row count still match.
    keys[4097] = keys[4096]
    var duplicate = DataFrame([Series("k", Column[Int32](keys^))])
    var declined = left.lazy().join(duplicate.lazy(), on=["k"], how="left")
    assert_equal(layout_keys(declined)[0], String())


def _assert_used_key_operator(
    report: DataFrame, operation: String, label: String
) raises:
    # A physical join can be followed by a projection restoring the
    # public column order. Check the operator that owns the key work.
    var used = 0
    for row in range(report.height()):
        if (
            report.item(row, "operator").string().startswith(operation)
            and report.item(row, "result_used").bool()
        ):
            used += 1
            var launches = report.item(row, "gpu_launches").int64()
            var completed = report.item(row, "gpu_completed_launches").int64()
            if (
                report.item(row, "result_device").string() != "metal"
                or report.item(row, "device_status").string() != "completed"
                or launches == 0
                or completed != launches
            ):
                raise Error(
                    label,
                    report.item(row, "operator").string(),
                    report.item(row, "device_status").string(),
                    report.item(row, "fallback_reason").string(),
                    launches,
                    completed,
                )
    assert_true(used == 1, label)


# requires: metal
def test_metal_narrow_signed_tuple_keys_in_joins_and_groups() raises:
    from dataframe import col
    from dataframe_metal.group_keys import sample_key_word

    var runtime = require_metal()
    var valid: List[Bool] = [True, True, True, True, False, True, True]
    var left = DataFrame(
        [
            _cut[DType.int8]("k", [-128, -1, -1, 0, 8, 127, -1], valid, 3),
            _cut[DType.int16](
                "b", [-32768, -1, -1, 1, 2, 32767, 255], valid, 5
            ),
            Series("lid", Column[Int32]([0, 1, 2, 3, 4, 5, 6])),
        ]
    )
    var right = DataFrame(
        [
            _cut[DType.int8]("k", [-128, -1, -1, 0, 8, 127, -3], valid, 4),
            _cut[DType.int16](
                "b", [-32768, -1, -1, 1, 2, 32767, 255], valid, 2
            ),
            Series("rid", Column[Int32]([0, 1, 2, 3, 4, 5, 6])),
        ]
    )
    assert_equal(sample_key_word(left.item(0, "k"), DataType.INT8), Int64(-128))
    assert_equal(
        sample_key_word(left.item(0, "b"), DataType.INT16), Int64(-32768)
    )
    var order: List[String] = ["lid", "rid"]
    for keys in [
        List[String](["k"]),
        List[String](["b"]),
        List[String](["k", "b"]),
    ]:
        for how in ["inner", "left", "right", "full"]:
            var q = left.lazy().join(
                right.lazy(), on=keys, how=how, coalesce=True
            )
            assert_true(Bool(plan_equijoin(q)))
            var cpu = q.collect(engine="cpu").sort(order, nulls_last=True)
            for mapped in [False, True]:
                var result = execute_equijoin(q, mapped)
                assert_true(result[0].sort(order, nulls_last=True).equals(cpu))
            var observed = q.profile(accelerator=runtime)
            assert_true(observed[0].sort(order, nulls_last=True).equals(cpu))
            _assert_used_key_operator(
                observed[1],
                "JOIN ",
                String(how) + " " + keys[0] + String(len(keys)),
            )
        var groups = (
            left.lazy()
            .group_by(keys, maintain_order=True)
            .agg(col("lid").sum())
        )
        var answer = groups.profile(accelerator=runtime)
        assert_true(answer[0].equals(groups.collect(engine="cpu")))
        _assert_used_key_operator(
            answer[1], "GROUP_BY ", keys[0] + String(len(keys))
        )
        for key in keys:
            assert_equal(
                answer[0].column(key).dtype(), left.column(key).dtype()
            )


# requires: metal
def test_metal_requested_join_survives_plain_projection() raises:
    from dataframe import col

    var runtime = require_metal()
    var left = DataFrame(
        [
            Series("k", Column[Int32]([1, 2, 2])),
            Series("id", Column[Int32]([1, 2, 3])),
        ]
    )
    var right = DataFrame(
        [Series("k", Column[Int32]([2, 4])), Series("p", Column[Int32]([5, 6]))]
    )
    var query = (
        left.lazy()
        .join(right.lazy(), on=["k"], how="left")
        .select_exprs([col("p").alias("result"), col("id")])
    )
    var actual = query.profile(accelerator=runtime)
    assert_true(
        actual[0].sort("id").equals(query.collect(engine="cpu").sort("id"))
    )
    _assert_used_key_operator(actual[1], "JOIN ", "projected left join")


# requires: metal
def test_metal_plain_text_joins_share_ids_across_chunks() raises:
    from .test_metal_dictionary_group import _coded_key
    from dataframe_metal.handoff import layout_keys
    from dataframe_metal.equijoin_inputs import _JoinLabels

    var runtime = require_metal()
    var source = Series(
        "s",
        StringColumn(
            ["skip", "é", "é", "", "skip", "雪", "é", "a\x00b"],
            [True, True, True, True, False, True, True, True],
        ),
    )
    var left = DataFrame(
        [
            Series._from_chunks([source.slice(1, 3), source.slice(4, 4)]),
            Series("num", Column[Int32]([0, 1, 1, 1, 0, 1, 0])),
            Series("lid", Column[Int32]([0, 1, 2, 3, 4, 5, 6])),
        ]
    )
    var first = _coded_key(
        "s", ["", "é", "é", "雪"], [3, 2, 1, 0], [True, True, True, True]
    )
    var last = Series(
        "s",
        StringColumn(
            ["a", "skip", "unique", "a\x00b"], [True, False, True, True]
        ),
    )
    var right = DataFrame(
        [
            Series._from_chunks([first.copy(), last.copy()]),
            Series("num", Column[Int32]([0, 0, 1, 1, 0, 1, 1, 0])),
            Series("rid", Column[Int32]([10, 11, 12, 13, 14, 15, 16, 17])),
        ]
    )
    var order: List[String] = ["lid", "rid"]
    for keys in [List[String](["s"]), List[String](["s", "num"])]:
        for how in ["inner", "left", "right", "full"]:
            var q = left.lazy().join(
                right.lazy(), on=keys, how=how, coalesce=True
            )
            assert_true(Bool(plan_equijoin(q)))
            assert_equal(layout_keys(q)[0], String())
            var expected = q.collect(engine="cpu").sort(order, nulls_last=True)
            if how == "inner" and len(keys) == 1:
                assert_equal(expected.height(), 7)
            for mapped in [False, True]:
                var direct = execute_equijoin(q, mapped)
                assert_true(
                    direct[0].sort(order, nulls_last=True).equals(expected),
                    String(how)
                    + " keys="
                    + String(len(keys))
                    + " mapped="
                    + String(mapped),
                )
            var observed = q.profile(accelerator=runtime)
            assert_true(
                observed[0].sort(order, nulls_last=True).equals(expected)
            )
            _assert_used_key_operator(observed[1], "JOIN ", String(how))
    # A second occurrence fits exactly. A new label, even empty, needs
    # an entry. An unknown membership probe must not grow the domain.
    var domain = _JoinLabels(34)
    _ = domain.encode(source.slice(1, 1))
    _ = domain.encode(source.slice(6, 1))
    _ = domain.encode(source.slice(2, 2), probe_only=True)
    assert_equal(domain.remaining, 0)
    with assert_raises(contains="lookup budget"):
        _ = domain.encode(source.slice(3, 1))


# requires: metal
def test_metal_join_streams_payload_pages() raises:
    _ = require_metal()
    var keys = List[Int32]()
    var valid = List[Bool]()
    var right_keys = List[Int32]()
    var other_valid = List[Bool]()
    var ids = List[Int32]()
    var labels = List[String]()
    for i in range(271):
        keys.append(Int32(7 if i % 53 else 11))
        right_keys.append(Int32(7 if i % 47 else 13))
        valid.append(i % 89 != 0)
        other_valid.append(i % 97 != 0)
        ids.append(Int32(i))
        labels.append(String("é-") + String(i))
    var left = DataFrame(
        [
            _cut[DType.int32]("k", keys, valid, 73),
            Series("a", Column[Int32](ids.copy())),
        ]
    )
    var right = DataFrame(
        [
            _cut[DType.int32]("rk", right_keys, other_valid, 119),
            Series("b", Column[Int32](ids^)),
            Series("label", StringColumn(labels^, other_valid)),
        ]
    )
    for how in ["inner", "left", "right", "full"]:
        for coalesce in [True, False]:
            var q = left.lazy().join(
                right.lazy(),
                left_on=["k"],
                right_on=["rk"],
                how=how,
                coalesce=coalesce,
            )
            var full = execute_equijoin(q, False)[0].copy()
            var expected = q.collect(
                engine="cpu", optimize=False, streaming=False
            )
            assert_true(
                full.sort(["a", "b"]).equals(expected.sort(["a", "b"])), how
            )
            for budget in [65536, 1048576]:
                var stats = ArcPointer(DeviceObservation())
                q._plan._device_memory_limit = budget
                q._plan._device_observation = stats
                var actual = execute_equijoin(q, False)[0].copy()
                assert_true(actual.equals(full), how)
                assert_true(actual.height() > 65536)
                assert_true(actual.column("a").is_chunked())
                for piece in actual.column("a").chunks():
                    assert_true(len(piece) <= 65536)
                assert_true(stats[].peak_reserved_bytes.load() <= Int64(budget))
                assert_true(stats[].completed_launches.load() > 1)
                assert_equal(
                    stats[].completed_launches.load(), stats[].launches.load()
                )


# requires: metal
def test_metal_join_page_order_rejects_cross_page_errors() raises:
    from dataframe_metal.equijoin import _PairOrder

    var first: List[UInt32] = [0, 0]
    var ids: List[UInt32] = [1, 3]
    var next: List[UInt32] = [0]
    var duplicate: List[UInt32] = [3]
    var missing: List[UInt32] = [UInt32.max]
    var gap: List[UInt32] = [2]
    var state = _PairOrder()
    state.consume(Span(first), Span(ids), 3, 5, True)
    with assert_raises(contains="Invalid build"):
        state.consume(Span(next), Span(duplicate), 3, 5, True)
    with assert_raises(contains="Invalid null"):
        state.consume(Span(next), Span(missing), 3, 5, True)
    with assert_raises(contains="Invalid preserved"):
        state.consume(Span(gap), Span(duplicate), 3, 5, True)
    with assert_raises(contains="Incomplete outer"):
        state.finish(3, True)


# requires: metal
def test_metal_join_reuses_build_across_probe_windows() raises:
    from dataframe_metal.metal import MetalRuntime
    from dataframe_metal.equijoin import _window_sizes
    from dataframe.storage.boolean import BoolColumn

    _ = require_metal()
    var values = List[Int32]()
    var ids = List[Int32]()
    var flag = List[Bool]()
    var valid = List[Bool]()
    for i in range(1037):
        values.append(Int32(i % 21))
        ids.append(Int32(i))
        flag.append(i % 4 < 2)
        valid.append(i % 17 != 2)
    var large = DataFrame(
        [
            _cut[DType.int32](
                "k", values, List[Bool](length=len(values), fill=True), 331
            ),
            Series("flag", BoolColumn(flag^, valid^)),
            Series("a", Column[Int32](ids^)),
        ]
    ).slice(3, 1031)
    var small = DataFrame(
        [
            Series("k", Column[Int32]([0, 1, 1, 2, 5, 8, 13, 50])),
            Series(
                "flag",
                BoolColumn([True, False, False, True, True, True, True, False]),
            ),
            Series("b", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7])),
        ]
    )
    for composite in [False, True]:
        var names: List[String] = ["k"]
        if composite:
            names.append("flag")
        var width, _ = _window_sizes(
            large.height(), small.height(), len(names), 4096
        )
        assert_true(0 < width and width < large.height() // 5)
        for how in ["left", "inner", "right", "full"]:
            var right = how == "right"
            var a = small.copy() if right else large.copy()
            var b = large.copy() if right else small.copy()
            var q = a.lazy().join(b.lazy(), on=names, how=how, coalesce=True)
            var expected = q.collect(
                engine="cpu", optimize=False, streaming=False
            )
            var whole = execute_equijoin(q, False)[0].copy()
            assert_true(
                whole.sort(["a", "b"]).equals(expected.sort(["a", "b"])), how
            )
            var stats = ArcPointer(DeviceObservation())
            q._plan._device_observation = stats
            q._plan._device_memory_limit = 4096
            var bounded = execute_equijoin(q)[0].copy()
            assert_true(bounded.equals(whole), how)
            assert_true(stats[].peak_reserved_bytes.load() <= 4096)
            assert_true(stats[].completed_launches.load() > 10)
            assert_equal(
                stats[].completed_launches.load(), stats[].launches.load()
            )
            if not composite:
                # Exactly one build and one complete probe, with no validity buffers.
                assert_equal(
                    stats[].upload_bytes.load(),
                    Int64(4 * (large.height() + small.height())),
                )
            if how == "left":
                var result, report = q.profile(
                    accelerator=MetalRuntime(memory_limit_bytes=4096)
                )
                assert_true(result.equals(whole))
                assert_equal(
                    report.item(report.height() - 1, "result_device").string(),
                    "metal",
                )
    # A one-to-one promise spans the entire probe, including distinct
    # slices whose individual keys might each appear unique.
    var unique = large.lazy().join(
        small.slice(0, 2).lazy(), on=["k"], how="left", validate="1:1"
    )
    var before = ArcPointer(DeviceObservation())
    unique._plan._device_observation = before
    unique._plan._device_memory_limit = 4096
    with assert_raises(contains="left input has key"):
        _ = execute_equijoin(unique)
    assert_equal(before[].launches.load(), Int64(0))


# requires: metal
def test_metal_join_spills_build_and_probe() raises:
    from dataframe_metal.metal import MetalRuntime
    from dataframe_metal.equijoin import _window_sizes

    _ = require_metal()
    var n = 293
    var ids = List[Int32]()
    var keys = List[Int32]()
    var valid = List[Bool]()
    var groups = List[Float64]()
    var nan = Float64(0) / Float64(0)
    for i in range(n):
        keys.append(Int32(3 if i % 31 else i + 10))
        ids.append(Int32(i))
        valid.append(i % 53 != 0)
        groups.append([nan, 0.0, -0.0, 5.0][i % 4])
    var left = DataFrame(
        [
            _cut[DType.int32]("k", keys, valid, 91),
            Series("x", Column[Float64](groups.copy())),
            Series("a", Column[Int32](ids.copy())),
        ]
    ).slice(1, 289)
    var right = DataFrame(
        [
            _cut[DType.int32]("k", keys, valid, 133),
            Series("x", Column[Float64](groups^)),
            Series("b", Column[Int32](ids^)),
        ]
    ).slice(2, 282)
    for composite in [False, True]:
        var names: List[String] = ["k"]
        if composite:
            names.append("x")
        var _, width = _window_sizes(
            left.height(), right.height(), len(names), 4096
        )
        assert_true(0 < width and width < right.height() // 5)
        for how in ["inner", "left", "right", "full"]:
            var query = left.lazy().join(
                right.lazy(), on=names, how=how, coalesce=True
            )
            var expected = query.collect(
                engine="cpu", optimize=False, streaming=False
            )
            var whole, baseline = execute_equijoin(query, False)
            assert_equal(baseline.join_spill_bytes, 0)
            assert_true(
                whole.sort(["a", "b"]).equals(expected.sort(["a", "b"])), how
            )
            var stats = ArcPointer(DeviceObservation())
            query._plan._device_observation = stats
            query._plan._device_memory_limit = 4096
            var actual, times = execute_equijoin(query, False)
            assert_true(actual.equals(whole), how)
            assert_true(times.join_spill_bytes > 0)
            assert_true(stats[].peak_reserved_bytes.load() <= 4096)
            assert_true(stats[].completed_launches.load() > 10)
            assert_equal(
                stats[].launches.load(), stats[].completed_launches.load()
            )
            if not composite:
                # Dense duplicates share ranges instead of one record per pair.
                assert_true(times.join_spill_bytes < actual.height() * 4)
                assert_true(actual.height() > 65536)
                for chunk in actual.column("a").chunks():
                    assert_true(len(chunk) <= 4096)
                if how == "left":
                    var value, report = query.profile(
                        accelerator=MetalRuntime(memory_limit_bytes=4096)
                    )
                    assert_true(value.equals(whole))
                    assert_equal(
                        report.item(
                            report.height() - 1, "result_device"
                        ).string(),
                        "metal",
                    )


# requires: metal
def test_metal_join_spill_unmatched_and_late_hits() raises:
    _ = require_metal()
    var keys = List[Int64](length=263, fill=99)
    keys[0] = 3
    keys[129] = 3
    keys[262] = 3
    var ids = List[Int32]()
    for i in range(len(keys)):
        ids.append(Int32(i))
    var build = DataFrame(
        [
            Series("k", Column[Int64](keys^)),
            Series("id", Column[Int32](ids^)),
        ]
    )
    for key in [1, 3]:
        var probe = DataFrame([Series("k", Column[Int64]([Int64(key), -1]))])
        for how in ["left", "inner", "full"]:
            var query = probe.lazy().join(
                build.lazy(), on=["k"], how=how, coalesce=True
            )
            var expected = execute_equijoin(query, False)[0].copy()
            query._plan._device_memory_limit = 2048
            var actual, times = execute_equijoin(query, False)
            assert_true(actual.equals(expected))
            assert_equal(times.join_spill_bytes > 0, key == 3)
            if how == "left" and key == 3:
                assert_equal(actual.height(), 4)
                assert_equal(actual.item(0, "id").int32(), Int32(0))
                assert_equal(actual.item(1, "id").int32(), Int32(129))
                assert_equal(actual.item(2, "id").int32(), Int32(262))
                assert_true(actual.item(3, "id").is_null())


# requires: metal
def test_metal_join_string_domain_windows() raises:
    from .test_metal_dictionary_group import _coded_key
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var vocab: List[String] = ["é", "é", "", "雪", "a\x00b", "a", "left"]
    var reverse: List[String] = [
        "right",
        "a",
        "a\x00b",
        "雪",
        "",
        "é",
        "é",
        "é",
    ]
    var values = List[String]()
    var codes = List[UInt32]()
    var reversed_codes = List[UInt32]()
    var valid = List[Bool]()
    var ids = List[Int32]()
    for i in range(109):
        values.append(vocab[i % 7])
        codes.append(UInt32(i % 7))
        reversed_codes.append(UInt32(7 if i % 11 == 1 else i % 7))
        valid.append(i % 13 != 0)
        ids.append(Int32(i))
    var a = _coded_key("k", vocab, codes^, valid)
    var b = _coded_key("k", reverse, reversed_codes^, valid)
    var plain = Series("k", StringColumn(values^, valid))
    var left = DataFrame(
        [
            Series._from_chunks([plain.slice(1, 44), a.slice(45, 59)]),
            b.slice(2, 103).rename("s"),
            Series("lid", Column[Int32](ids.copy())).slice(1, 103),
        ]
    )
    var right = DataFrame(
        [
            b.slice(3, 101),
            a.slice(6, 101).rename("s"),
            Series("rid", Column[Int32](ids^)).slice(3, 101),
        ]
    )
    for composite in [False, True]:
        var names: List[String] = ["k"]
        if composite:
            names.append("s")
        for reuse in [False, True]:
            var short = right.slice(0, 9 if reuse else right.height())
            for how in ["left", "right", "inner", "full"]:
                var flip = how == "right"
                var probe = short.copy() if flip else left.copy()
                var build = left.copy() if flip else short.copy()
                var q = probe.lazy().join(
                    build.lazy(), on=names, how=how, coalesce=True
                )
                var reference = q.collect(
                    engine="cpu", optimize=False, streaming=False
                )
                var whole = execute_equijoin(q, False)[0].copy()
                var order: List[String] = ["lid", "rid"]
                assert_true(
                    whole.sort(order).equals(reference.sort(order)), how
                )
                var stats = ArcPointer(DeviceObservation())
                q._plan._device_observation = stats
                q._plan._device_memory_limit = 3072
                var actual, timing = execute_equijoin(q)
                assert_true(actual.equals(whole), how)
                assert_equal(timing.join_spill_bytes > 0, not reuse)
                assert_true(stats[].peak_reserved_bytes.load() <= 3072)
                assert_true(stats[].completed_launches.load() > 1)
                assert_equal(
                    stats[].completed_launches.load(), stats[].launches.load()
                )
                if how == "full" and composite:
                    var answer, report = q.profile(
                        accelerator=MetalRuntime(memory_limit_bytes=3072)
                    )
                    assert_true(answer.equals(whole))
                    _assert_used_key_operator(
                        report, "JOIN ", "windowed string join"
                    )


# requires: metal
def test_metal_join_build_staging_boundary() raises:
    from dataframe_metal.equijoin import _window_sizes

    _ = require_metal()
    # 1600 bytes of build codes fit at every budget below. The two order
    # arrays alone take another 800, before accounting for native inputs.
    var probe = DataFrame([Series("k", Column[Int64]([1, 2, 3, 4]))])
    var build = DataFrame(
        [Series("k", Column[Int64](List[Int64](length=100, fill=3)))]
    )
    var query = probe.lazy().join(build.lazy(), on=["k"], how="left")
    var reference = execute_equijoin(query, False)[0].copy()
    for budget in [2048, 3612, 3613, 3805]:
        var width, spill = _window_sizes(4, 100, 1, budget)
        assert_equal(spill > 0, budget < 3613)
        assert_equal(width, 4 if budget == 3613 else 0)
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        query._plan._device_memory_limit = budget
        var actual, timing = execute_equijoin(query, False)
        assert_true(actual.equals(reference))
        assert_equal(timing.join_spill_bytes > 0, budget < 3613)
        assert_true(observed[].peak_reserved_bytes.load() <= Int64(budget))
        assert_true(observed[].completed_launches.load() > 0)


# requires: metal
def test_metal_join_group_spills_and_replays_tickets() raises:
    from dataframe import col
    from dataframe_metal.handoff import execute_timed
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    # The left backing array alone exceeds the entire device budget.
    var g = List[Int32]()
    var valid = List[Bool]()
    for i in range(20001):
        g.append(Int32(i % 7))
        valid.append(i % 11 != 0)
    var left = DataFrame(
        [
            Series("k", Column[Int32](List[Int32](length=311, fill=1))),
            Series("g", Column[Int32](g^, valid)).slice(3, 311),
            Series("v", Column[Int64](List[Int64](length=311, fill=5))),
        ]
    )
    var j = List[Int64]()
    var values = List[Float32]()
    var present = List[Bool]()
    for i in range(137):
        j.append(Int64(i % 5))
        values.append(Float32(i % 13 - 5))
        present.append(i % 5 != 1 and i % 17 != 0)
    var right = DataFrame(
        [
            Series("k", Column[Int32](List[Int32](length=137, fill=1))),
            Series("j", Column[Int64](j^)),
            Series("v", Column[Float32](values^, present)),
        ]
    )
    var keys: List[String] = ["g", "j"]
    var q = (
        left.lazy()
        .join(right.lazy(), on=["k"], suffix="_build")
        .group_by(keys, maintain_order=True)
        .agg(
            [
                col("v").sum().alias("n"),
                col("v_build").sum(min_count=1).alias("total"),
                col("v_build").count().alias("seen"),
            ]
        )
    )
    var expected = q.collect(engine="cpu", streaming=False, optimize=False)
    var direct = execute_timed(q, False)
    assert_equal(direct[1].join_spill_bytes, 0)
    assert_true(direct[0].sort(keys).equals(expected.sort(keys)))
    var stats = ArcPointer(DeviceObservation())
    q._plan._device_observation = stats
    q._plan._device_memory_limit = 65536
    var bounded, times = execute_timed(q, False)
    assert_true(bounded.equals(direct[0]))
    assert_equal(times.join_spill_bytes, 8 * 311 * 137)
    assert_true(stats[].peak_reserved_bytes.load() <= 65536)
    assert_true(stats[].completed_launches.load() > 100)
    assert_equal(stats[].completed_launches.load(), stats[].launches.load())
    var result, report = q.profile(
        accelerator=MetalRuntime(memory_limit_bytes=65536),
        streaming=False,
        optimize=False,
    )
    assert_true(result.equals(bounded))
    var last = report.height() - 1
    assert_equal(
        report.item(last, "algorithm").string(), "handoff join aggregation"
    )
    assert_equal(report.item(last, "result_device").string(), "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_join_group_retries_in_join_order() raises:
    from dataframe import col
    from dataframe_metal.metal import MetalRuntime
    from dataframe_metal.handoff import execute_timed

    _ = require_metal()
    var values = List[Int64]()
    for i in range(523):
        values.append(Int64((i * 37) % 137))
    var left = DataFrame(
        [
            Series("k", Column[Int32](List[Int32](length=523, fill=8))),
            Series("g", Column[Int64](values^)),
        ]
    )
    var right = DataFrame(
        [
            Series("k", Column[Int32]([8, 8, 8, 8])),
            Series("v", Column[Int32]([3, 4, 5, 6])),
        ]
    )
    for count in [1, 64, 65, 137, 523]:
        var q = (
            left.slice(0, count)
            .lazy()
            .join(right.lazy(), on=["k"])
            .group_by(["g"], maintain_order=True)
            .agg(col("v").sum().alias("s"))
        )
        var whole = execute_timed(q, False)[0].copy()
        var stats = ArcPointer(DeviceObservation())
        q._plan._device_observation = stats
        q._plan._device_memory_limit = 32768
        var actual, times = execute_timed(q)
        assert_true(actual.equals(whole))
        if count == 1 or count == 523:
            var result, report = q.profile(
                accelerator=MetalRuntime(memory_limit_bytes=32768),
                optimize=False,
                streaming=False,
            )
            assert_true(result.equals(whole))
            assert_equal(
                report.item(report.height() - 1, "result_device").string(),
                "metal",
            )
        assert_equal(actual.height(), min(137, count))
        for i in range(actual.height()):
            assert_equal(actual.item(i, "g").int64(), Int64((i * 37) % 137))
            assert_equal(
                actual.item(i, "s").int64(),
                Int64(18 * ((count - i + 136) // 137)),
            )
        assert_true(stats[].peak_reserved_bytes.load() <= 32768)
        assert_equal(stats[].launches.load(), stats[].completed_launches.load())
        assert_equal(times.join_spill_bytes, 0 if count == 1 else count * 4 * 8)


# requires: metal
def test_metal_join_group_spilled_text_build_and_empty() raises:
    from dataframe import col
    from dataframe_metal.handoff import execute_timed

    _ = require_metal()
    var strings = List[String]()
    var groups = List[Int32]()
    for i in range(3007):
        strings.append("雪" if i % 3 else "é")
        groups.append(Int32(i % 3))
    var right = DataFrame(
        [
            Series("k", StringColumn(strings^)),
            Series("g", Column[Int32](groups^)),
        ]
    )
    var left = DataFrame(
        [
            Series("k", StringColumn(["no", "雪", "é", "雪"])),
            Series("v", Column[Int32]([9, 2, 5, 1])),
        ]
    )
    for count in [1, 4]:
        var q = (
            left.slice(0, count)
            .lazy()
            .join(right.lazy(), on=["k"])
            .group_by(["g"], maintain_order=True)
            .agg(col("v").sum().alias("s"))
        )
        var expected = q.collect(engine="cpu", streaming=False, optimize=False)
        var whole = execute_timed(q, False)[0].copy()
        q._plan._device_memory_limit = 32768
        var actual, times = execute_timed(q)
        assert_true(actual.equals(whole))
        assert_true(actual.sort("g").equals(expected.sort("g")))
        if count == 1:
            assert_equal(actual.height(), 0)
            assert_equal(times.join_spill_bytes, 0)
        else:
            # Range files as well as the two replay files.
            assert_true(times.join_spill_bytes > 8 * 3007)
            assert_equal(actual.height(), 3)


# requires: metal
def test_metal_join_group_partitions_nullable_wide_keys() raises:
    from dataframe import col
    from dataframe_metal.handoff import execute_timed
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var values = List[Int64]()
    var valid = List[Bool]()
    var amounts = List[Int64]()
    for i in range(233):
        # Low bits are all identical. Some keys differ only by sign.
        var n = Int64(i % 71) << 40
        values.append(n if i % 2 == 0 else -n)
        valid.append(i % 37 != 3)
        amounts.append(Int64(i % 8 - 2))
    var left = DataFrame(
        [
            Series("id", Column[Int32](List[Int32](length=233, fill=1))),
            Series("g", Column[Int64](values^, valid)),
            Series("a", Column[Int64](amounts^)),
        ]
    )
    # Null and valid zero initially have identical value words. Both
    # names and group labels must survive partitioning across two owners.
    var right = DataFrame(
        [
            Series("id", Column[Int32]([1, 1, 1, 1, 1])),
            Series(
                "g",
                Column[Int32](
                    [0, 0, 0, 0, 0], [False, True, True, False, True]
                ),
            ),
            Series(
                "v",
                Column[Float32](
                    [1, 2, 3, 4, 5], [False, True, True, False, True]
                ),
            ),
        ]
    )
    var keys: List[String] = ["g", "g_r"]
    var query = (
        left.lazy()
        .join(right.lazy(), on=["id"], suffix="_r")
        .group_by(keys, maintain_order=True)
        .agg(
            [
                col("a").sum().alias("left_total"),
                col("v").sum(min_count=1).alias("right_total"),
                col("v").count().alias("n"),
            ]
        )
    )
    var expected = query.collect(engine="cpu", streaming=False, optimize=False)
    var whole = execute_timed(query, False)[0].copy()
    assert_true(whole.sort(keys).equals(expected.sort(keys)))
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 8192
    var actual, times = execute_timed(query, False)
    assert_true(actual.equals(whole))
    assert_true(actual.height() > 256)
    assert_true(times.join_spill_bytes > 8 * 233 * 5)
    assert_true(stats[].peak_reserved_bytes.load() <= 8192)
    assert_equal(stats[].completed_launches.load(), stats[].launches.load())
    var value, report = query.profile(
        accelerator=MetalRuntime(memory_limit_bytes=8192),
        optimize=False,
        streaming=False,
    )
    assert_true(value.equals(whole))
    var last = report.height() - 1
    assert_equal(
        report.item(last, "algorithm").string(), "handoff join aggregation"
    )
    assert_equal(report.item(last, "result_device").string(), "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_join_group_surpasses_one_table() raises:
    from dataframe import col
    from dataframe_metal.handoff import execute_timed
    from dataframe_metal.group_layout import GENERAL_GROUP_LIMIT

    _ = require_metal()
    var n = GENERAL_GROUP_LIMIT + 1
    var values = List[Int32](capacity=n)
    for i in range(n):
        values.append(Int32(n - i))
    var left = DataFrame(
        [
            Series("id", Column[Int32](List[Int32](length=n, fill=1))),
            Series("g", Column[Int32](values^)),
        ]
    )
    var right = DataFrame(
        [
            Series("id", Column[Int32]([1, 1])),
            Series("v", Column[Int32]([2, 5])),
        ]
    )
    var q = (
        left.lazy()
        .join(right.lazy(), on=["id"])
        .group_by(["g"], maintain_order=True)
        .agg(col("v").sum().alias("s"))
    )
    var expected = q.collect(engine="cpu", streaming=False, optimize=False)
    var stats = ArcPointer(DeviceObservation())
    q._plan._device_observation = stats
    q._plan._device_memory_limit = 1048576
    var actual, times = execute_timed(q)
    assert_equal(actual.height(), n)
    assert_true(actual.sort("g").equals(expected.sort("g")))
    var group = actual.column("g").numeric[DType.int32]()
    var total = actual.column("s").numeric[DType.int64]()
    for i in range(n):
        assert_equal(group._get(i), Int32(n - i))
        assert_equal(total._get(i), Int64(7))
    assert_true(times.join_spill_bytes > n * 16)
    assert_true(stats[].peak_reserved_bytes.load() <= 1048576)
    assert_true(stats[].completed_launches.load() > 20)
    assert_equal(stats[].launches.load(), stats[].completed_launches.load())


# requires: metal
def test_metal_join_selected_mixed_group_statistics() raises:
    from dataframe import col
    from dataframe_metal.handoff import execute_timed
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    # Each key recurs on later pages. Upper and lower halves of the
    # winners change independently. The first group's sum exceeds Int64.
    var groups = List[Int32]()
    var wide = List[Int64]()
    var narrow = List[Int32]()
    var valid = List[Bool]()
    for i in range(37 * 12):
        var g = i % 37
        var j = i // 37
        groups.append(Int32(g))
        valid.append(g != 1 and j != 4)
        narrow.append(Int32(3 - j))
        if g == 0:
            wide.append(Int64.max - Int64(j))
        elif g == 2:
            wide.append(Int64.min + Int64(11 - j))
        elif j == 11:
            wide.append(Int64.min)
        elif j == 10:
            wide.append(Int64.max)
        else:
            wide.append(Int64(j - 3))
    var left = DataFrame(
        [
            Series(
                "id", Column[Int32](List[Int32](length=len(groups), fill=1))
            ),
            Series("g", Column[Int32](groups^)),
            Series("a", Column[Int64](wide^, valid)),
            Series("n", Column[Int32](narrow^, valid)),
        ]
    )
    var right = DataFrame(
        [
            Series("id", Column[Int32]([1, 1, 1])),
            Series("f", Column[Float32]([-2, 7, 8], [True, False, True])),
            Series("t", Column[Int64]([1, 7, 8], [False, True, True])),
        ]
    )
    var q = (
        left.lazy()
        .join(right.lazy(), on=["id"])
        .group_by(["g"], maintain_order=True)
        .agg(
            [
                col("a").min().alias("lo"),
                col("a").max().alias("hi"),
                col("a").sum(min_count=100).alias("below_threshold"),
                col("a").mean().alias("avg"),
                col("a").len().alias("rows"),
                col("a").count().alias("present"),
                col("a").null_count().alias("missing"),
                col("n").min().alias("small"),
                col("n").max().alias("large"),
                col("n").mean().alias("n_avg"),
                col("f").sum().alias("total"),
                col("f").mean().alias("f_avg"),
                col("f").min().alias("f_min"),
                col("f").max().alias("f_max"),
                col("f").null_count().alias("f_missing"),
                col("t").null_count().alias("t_missing"),
            ]
        )
    )
    var expected = q.collect(engine="cpu", streaming=False, optimize=False)
    var unbounded = execute_timed(q, False)[0].copy()
    assert_true(unbounded.sort("g").equals(expected.sort("g")))
    var obs = ArcPointer(DeviceObservation())
    q._plan._device_observation = obs
    q._plan._device_memory_limit = 16384
    var actual, times = execute_timed(q)
    assert_true(actual.equals(unbounded))
    assert_true(times.join_spill_bytes > 8 * 37 * 12 * 3)
    assert_true(obs[].peak_reserved_bytes.load() <= 16384)
    assert_equal(obs[].completed_launches.load(), obs[].launches.load())
    assert_equal(actual.item(0, "lo").int64(), Int64.max - 11)
    assert_equal(actual.item(0, "hi").int64(), Int64.max)
    assert_true(actual.item(0, "below_threshold").is_null())
    assert_true(actual.item(1, "avg").is_null())
    assert_true(actual.item(1, "lo").is_null())
    assert_equal(actual.item(1, "missing").int64(), Int64(36))
    assert_equal(actual.item(2, "lo").int64(), Int64.min)
    assert_equal(actual.item(2, "hi").int64(), Int64.min + 11)
    assert_equal(actual.item(3, "lo").int64(), Int64.min)
    assert_equal(actual.item(3, "hi").int64(), Int64.max)
    for optimize in [False, True]:
        var value, report = q.profile(
            accelerator=MetalRuntime(memory_limit_bytes=16384),
            optimize=optimize,
            streaming=False,
        )
        assert_true(value.equals(unbounded))
        var last = report.height() - 1
        assert_equal(
            report.item(last, "algorithm").string(), "handoff join aggregation"
        )
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
