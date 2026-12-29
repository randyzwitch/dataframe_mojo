"""Dictionary-backed string keys preserve label identity in a Metal sum."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false
from dataframe import Column, DataFrame, DataType, Series, StringColumn, col
from dataframe.categorical import decode
from dataframe.dtype import CategoricalDictionary
from dataframe.storage.string import StringCodes
from dataframe_metal.metal import MetalRuntime
from dataframe_metal.dictionary_pair_reduce import _combine_dictionary_stripes
from dataframe_metal.dictionary_group import (
    plan_dictionary_group,
    execute_dictionary_group,
    _signed_group_codes,
)
from dataframe_metal.accelerator.gpu.target import METAL_TARGET


def test_metal_dictionary_group_labels_nulls_and_order() raises:
    for repeated in [False, True]:
        var dictionary = CategoricalDictionary()
        dictionary.append("west")
        dictionary.append("west" if repeated else "east")
        var codes: List[UInt32] = [1, 0, 0, 1, 0]
        var dtype = DataType.categorical(dictionary^)
        var key = decode(
            Series(
                "k",
                Column[UInt32](codes.copy(), [True, False, True, True, True]),
            ).with_dtype(dtype)
        )
        var values = Series(
            "v",
            Column[Int64]([9, 4, 5, 3, 1], [True, True, False, True, False]),
        )
        var plain = (
            DataFrame([key.copy(), values.copy()])
            .lazy()
            .group_by("k")
            .agg([col("v").sum()])
        )
        assert_true(plan_dictionary_group(plain).value().needs_encoding())
        key._data[StringColumn]._codes = ArcPointer(
            StringCodes(ArcPointer(codes^), dtype)
        )
        var coded_frame = DataFrame([key^, values^])
        var plan = (
            coded_frame.lazy()
            .group_by("k", maintain_order=True)
            .agg([col("v").sum(min_count=1).alias("total")])
        )
        var matched = plan_dictionary_group(plan)
        if repeated:
            assert_false(Bool(matched))
        else:
            assert_true(Bool(matched))
            comptime if METAL_TARGET:
                var result = execute_dictionary_group(
                    plan, matched.value(), True
                )
                assert_true(result[0].equals(plan.collect(engine="cpu")))
                var plain_tail = DataFrame(
                    [
                        Series("k", Column[String](["other", "east"])),
                        Series("v", Column[Int64]([3, 2])),
                    ]
                )
                var mixed = (
                    coded_frame.vstack(plain_tail)
                    .lazy()
                    .group_by("k", maintain_order=True)
                    .agg([col("v").sum(min_count=1).alias("total")])
                )
                assert_true(
                    plan_dictionary_group(mixed).value().needs_encoding()
                )
                assert_true(
                    mixed.collect(accelerator=MetalRuntime()).equals(
                        mixed.collect(engine="cpu")
                    )
                )


def _coded_key(
    name: String,
    labels: List[String],
    var codes: List[UInt32],
    valid: List[Bool],
) raises -> Series:
    var dictionary = CategoricalDictionary()
    for label in labels:
        dictionary.append(label)
    var dtype = DataType.categorical(dictionary^)
    var key = decode(
        Series(name, Column[UInt32](codes.copy(), valid)).with_dtype(dtype)
    )
    key._data[StringColumn]._codes = ArcPointer(
        StringCodes(ArcPointer(codes^), dtype)
    )
    return key^


def test_metal_dictionary_pair_groups_by_both_labels() raises:
    var left = _coded_key(
        "l",
        ["west", "east"],
        [0, 1, 1, 0, 0, 1, 0],
        [True, True, False, True, False, True, True],
    )
    var right = _coded_key(
        "r",
        ["east", "west"],
        [0, 1, 0, 0, 1, 0, 0],
        [True, False, True, True, False, True, True],
    )
    # Independent bit offsets and chunk boundaries, including a repeated
    # tuple, nulls in either or both keys, and an all-null value group.
    var a = Series._from_chunks([left.slice(1, 3), left.slice(0, 4)])
    var b = Series._from_chunks([right.slice(2, 4), right.slice(0, 3)])
    var v = Series(
        "v",
        Column[Int32](
            [9, 4, 2, 1, 5, 0, 3], [True, False, True, True, True, False, True]
        ),
    )
    var frame = DataFrame([a^, b^, v^])
    var keys: List[String] = ["l", "r"]
    var total = col("v").sum(min_count=1).alias("total")
    var plan = (
        frame.lazy().group_by(keys, maintain_order=True).agg([total.copy()])
    )
    assert_true(
        plan_dictionary_group(plan).value().dense_dictionary(frame.height())
    )
    var direct = _signed_group_codes(left.slice(1, 3)).numeric[DType.int32]()
    ref string = left._data[StringColumn]
    assert_equal(
        Int(direct.unsafe_values()),
        Int(string._codes.value()[].codes.unsafe_ptr().unsafe_offset(1)),
    )
    assert_equal(direct.validity_offset(), 1)
    var reordered = _coded_key(
        "r", ["west", "east"], [0, 1, 0], [True, True, True]
    )
    var mixed = frame.with_column(
        Series._from_chunks([right.slice(2, 4), reordered^])
    )
    var translated = (
        mixed.lazy().group_by(keys, maintain_order=True).agg([total.copy()])
    )
    var matched = plan_dictionary_group(translated)
    assert_true(Bool(matched))
    assert_equal(len(matched.value().maps), 2)
    assert_false(Bool(matched.value().maps[0][].ends))
    assert_equal(matched.value().maps[1][].values, [UInt32(1), 0])
    comptime if METAL_TARGET:
        var expected = plan.collect(engine="cpu")
        var profiled = plan.profile(accelerator=MetalRuntime())
        assert_true(profiled[0].equals(expected))
        var launches = Int64(0)
        for row in range(profiled[1].height()):
            launches += profiled[1].item(row, "gpu_completed_launches").int64()
        # Three intersections of the independent key and value chunk ranges.
        assert_equal(launches, Int64(2))
        var copied = execute_dictionary_group(
            plan, plan_dictionary_group(plan).value(), False
        )
        assert_true(copied[0].equals(expected))
        var remapped = translated.profile(accelerator=MetalRuntime())
        assert_true(remapped[0].equals(translated.collect(engine="cpu")))
        var completed = Int64(0)
        for row in range(remapped[1].height()):
            completed += remapped[1].item(row, "gpu_completed_launches").int64()
        assert_equal(completed, Int64(2))


def test_metal_dense_pair_domain_and_wide_sums() raises:
    from std.testing import assert_raises

    var labels = List[String]()
    for i in range(255):
        labels.append(String(i))
    var keys: List[String] = ["a", "b"]
    var a = _coded_key("a", labels, [1, 1, 1, 0], [True, True, True, True])
    var b = _coded_key("b", labels, [0, 0, 0, 1], [True, True, True, True])
    var large = Int64(1) << 40
    var sums = Series(
        "v", Column[Int64]([large, -large, -1, 3], [True, True, True, False])
    )
    var frame = DataFrame([a.copy(), b.copy(), sums.copy()])
    var plan = (
        frame.lazy()
        .group_by(keys, maintain_order=True)
        .agg([col("v").sum(min_count=2).alias("s")])
    )
    var matched = plan_dictionary_group(plan)
    assert_true(matched.value().dense_dictionary(4))
    assert_false(matched.value().dense_dictionary(0))
    assert_false(matched.value().dense_dictionary(Int(Int32.max)))
    labels.append("outside")
    var wider = frame.with_column(
        _coded_key("a", labels, [1, 1, 1, 0], [True, True, True, True])
    )
    var sparse = (
        wider.lazy()
        .group_by(keys, maintain_order=True)
        .agg([col("v").sum(min_count=1)])
    )
    assert_false(plan_dictionary_group(sparse).value().dense_dictionary(4))
    comptime if METAL_TARGET:
        assert_true(
            plan.collect(accelerator=MetalRuntime()).equals(
                plan.collect(engine="cpu")
            )
        )
        assert_true(
            sparse.collect(accelerator=MetalRuntime()).equals(
                sparse.collect(engine="cpu")
            )
        )
        for negative in [False, True]:
            var boundary = Int64.min if negative else Int64.max
            var delta = Int64(-1) if negative else Int64(1)
            var bad = frame.with_column(
                Series("v", Column[Int64]([boundary, delta, 0, 0]))
            )
            var overflow = bad.lazy().group_by(keys).agg([col("v").sum()])
            with assert_raises(contains="int64 expression sum overflow"):
                _ = execute_dictionary_group(
                    overflow, plan_dictionary_group(overflow).value(), True
                )
            var narrow = frame.with_column(
                Series(
                    "v",
                    Column[Int32](
                        [
                            Int32.min if negative else Int32.max,
                            Int32(delta),
                            0,
                            0,
                        ]
                    ),
                )
            )
            # An Int32 total past Int32 is an Int64 value (#1876). The
            # frames are compared row by row, so the groups keep their
            # first-row order on both engines.
            var past32 = (
                narrow.lazy()
                .group_by(keys, maintain_order=True)
                .agg([col("v").sum()])
            )
            assert_true(
                execute_dictionary_group(
                    past32, plan_dictionary_group(past32).value(), True
                )[0].equals(past32.collect(engine="cpu"))
            )


def test_dictionary_sums_keep_sparse_pairs_across_native_chunks() raises:
    from dataframe.execution_observation import DeviceObservation

    var labels = List[String]()
    for i in range(300):
        labels.append("value " + String(i))
    var l = _coded_key(
        "zone",
        labels,
        [299, 1, 7, 299, 0, 299, 1],
        [True, True, False, True, False, True, True],
    )
    var r = _coded_key(
        "kind",
        labels,
        [2, 0, 44, 2, 0, 2, 0],
        [True, False, True, True, False, True, False],
    )
    var v = Series("delta", Column[Int64]([11, 8, 3, -5, 4, 2, -4]))
    var frame = DataFrame(
        [
            Series._from_chunks([l.slice(0, 2), l.slice(3, 4)]),
            Series._from_chunks([r.slice(1, 3), r.slice(0, 3)]),
            Series._from_chunks([v.slice(2, 1), v.slice(0, 5)]),
        ]
    )
    var keys: List[String] = ["zone", "kind"]
    for count in [1, 2]:
        var selected = List[String]()
        for i in range(count):
            selected.append(keys[i].copy())
        var plan = (
            frame.lazy()
            .group_by(selected, maintain_order=True)
            .agg([col("delta").sum(min_count=1).alias("net")])
        )
        var matched = plan_dictionary_group(plan)
        assert_true(Bool(matched))
        assert_equal(
            matched.value().dense_dictionary(frame.height()), count == 1
        )
        comptime if METAL_TARGET:
            var expected = plan.collect(engine="cpu")
            for wrap in [False, True]:
                var obs = ArcPointer(DeviceObservation())
                plan._plan._device_observation = obs
                var actual = execute_dictionary_group(
                    plan, matched.value(), wrap
                )
                assert_true(actual[0].equals(expected))
                assert_true(obs[].completed_launches.load() > 0)
                if wrap:
                    assert_equal(obs[].upload_bytes.load(), Int64(0))


def test_sparse_dictionary_sum_all_null_tuple_and_highest_packed_code() raises:
    from dataframe.expr import SUM
    from dataframe_metal.dictionary_pair_reduce import execute_dictionary_sum
    from dataframe_metal.multi_plan import ReductionOutput

    comptime if METAL_TARGET:
        var hi = Int32(65534)
        var frame = DataFrame(
            [
                Series(
                    "a",
                    Column[Int32]([hi, 0, hi, hi], [True, False, True, False]),
                ),
                Series(
                    "b",
                    Column[Int32]([hi, hi, hi, 0], [True, False, True, False]),
                ),
                Series("v", Column[Int64]([9, 2, -4, -3])),
            ]
        )
        var output = ReductionOutput(0, "total", SUM, 1)
        var result = execute_dictionary_sum[False, True](
            frame, output, None, 65535, 65535, True
        )
        assert_equal(result[0].height(), 2)
        assert_equal(result[0].item(0, "a").int32(), hi)
        assert_equal(result[0].item(0, "b").int32(), hi)
        assert_equal(result[0].item(0, "total").int64(), Int64(5))
        assert_true(result[0].item(1, "a").is_null())
        assert_true(result[0].item(1, "b").is_null())
        assert_equal(result[0].item(1, "total").int64(), Int64(-1))


# requires: metal
def test_single_dictionary_sum_combines_full_width_addends_without_overflow() raises:
    comptime if METAL_TARGET:
        var keys = List[UInt32](length=129, fill=0)
        var valid = List[Bool](length=129, fill=True)
        var values = List[Int64](capacity=129)
        for row in range(128):
            values.append(Int64.max if row < 64 else -Int64.max)
        values.append(17)
        var key = _coded_key("key", ["hot"], keys^, valid^)
        var frame = DataFrame([key^, Series("v", Column[Int64](values^))])
        var plan = (
            frame.lazy()
            .group_by("key", maintain_order=True)
            .agg([col("v").sum(min_count=1).alias("total")])
        )
        var result = plan.collect(accelerator=MetalRuntime())
        assert_true(result.equals(plan.collect(engine="cpu")))
        assert_equal(
            result.column("total").numeric[DType.int64]().value(0), Int64(17)
        )


# requires: metal
def test_lazy_parquet_dictionary_group_handles_plain_and_mixed_inputs() raises:
    from dataframe import scan_parquet
    from tests.interchange.test_parquet import fixture
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    for file in ["dictionary", "plain", "mixed-dictionary"]:
        var query = (
            scan_parquet(fixture(file))
            .group_by("s", maintain_order=True)
            .agg(
                [
                    col("x").min().alias("lo"),
                    col("x").count().alias("n"),
                ]
            )
        )
        var result = query.profile(accelerator=runtime, batch_size=2)
        assert_true(result[0].equals(query.collect(engine="cpu")))
        var submitted = Int64(0)
        var completed = Int64(0)
        for i in range(result[1].height()):
            submitted += result[1].item(i, "gpu_launches").int64()
            completed += result[1].item(i, "gpu_completed_launches").int64()
        assert_equal(submitted, completed)
        assert_true(completed > 0, file)


def test_dictionary_stripe_sampling_respects_keys_nulls_and_dispatch_boundaries() raises:
    var unique = List[Int32]()
    var local = List[Int32]()
    var striped = List[Int32]()
    var hot = List[Int32]()
    for i in range(1024):
        unique.append(Int32(i))
        local.append(Int32(i // 32))
        striped.append(Int32(i % 32))
        hot.append(1)
    var full: List[Int] = [1024]
    assert_false(
        _combine_dictionary_stripes(Series("key", Column[Int32](unique^)), full)
    )
    assert_false(
        _combine_dictionary_stripes(Series("key", Column[Int32](local^)), full)
    )
    var stripes = Series("key", Column[Int32](striped^))
    assert_true(_combine_dictionary_stripes(stripes, full))
    assert_false(
        _combine_dictionary_stripes(stripes, List[Int](length=32, fill=32))
    )
    var nulls = Series(
        "key", Column[Int32](hot^, List[Bool](length=1024, fill=False))
    )
    assert_true(_combine_dictionary_stripes(nulls, full))
    assert_false(_combine_dictionary_stripes(nulls.slice(0, 12), [12]))


# requires: metal
def test_single_dictionary_batches_offset_spans_for_direct_and_striped_keys() raises:
    from dataframe.execution_observation import DeviceObservation
    from dataframe.expr import SUM
    from dataframe_metal.dictionary_pair_reduce import execute_dictionary_sum
    from dataframe_metal.multi_plan import ReductionOutput

    comptime if METAL_TARGET:
        for striped in [False, True]:
            var keys = List[Series]()
            var start = 0
            for length in [193, 257, 79]:
                var data = List[Int32]()
                var valid = List[Bool]()
                var pad = 3 + start % 5
                for i in range(pad + length):
                    var row = start + i - pad
                    var key = Int32(row % 4 if striped else row % 197)
                    # Discover a fresh group in each of the second span and odd tail.
                    if row == 135 or row == 200 or row == 450:
                        key = Int32(row + 200)
                    data.append(key)
                    valid.append(row % 17 != 4)
                keys.append(
                    Series("k", Column[Int32](data^, valid^)).slice(pad, length)
                )
                start += length
            var values = List[Series]()
            start = 0
            for length in [135, 65, 329]:
                var data = List[Int64]()
                var valid = List[Bool]()
                var pad = 5 + start % 3
                for i in range(pad + length):
                    var row = start + i - pad
                    data.append(Int64(row % 13 - 6) * (Int64(1) << 34))
                    valid.append(row % 11 != 1)
                values.append(
                    Series("v", Column[Int64](data^, valid^)).slice(pad, length)
                )
                start += length
            var key = Series._from_chunks(keys^)
            var lengths: List[Int] = [135, 58, 7, 250, 79]
            assert_equal(_combine_dictionary_stripes(key, lengths), striped)
            var frame = DataFrame([key^, Series._from_chunks(values^)])
            var expected = (
                frame.lazy()
                .group_by("k", maintain_order=True)
                .agg([col("v").sum(min_count=1).alias("total")])
                .collect(engine="cpu")
            )
            var obs = ArcPointer(DeviceObservation())
            var actual = execute_dictionary_sum[True](
                frame, ReductionOutput(0, "total", SUM, 1), obs, 651, 0, True
            )
            assert_true(actual[0].equals(expected))
            assert_equal(obs[].completed_launches.load(), Int64(3))


def test_metal_dictionary_counts_and_fused_sums() raises:
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.handoff import region_key
    from dataframe_metal.calibration import shape_key

    var k = _coded_key(
        "key",
        ["a", "b"],
        [1, 1, 0, 1, 0, 0],
        [True, False, True, True, False, True],
    )
    var other = _coded_key(
        "other",
        ["x", "y"],
        [0, 1, 0, 0, 1, 0],
        [True, True, False, True, True, False],
    )
    var a = Series(
        "a",
        Column[Int32](
            [7, 1, 4, -2, 9, 4], [True, False, True, True, False, True]
        ),
    )
    var b = Series(
        "b",
        Column[Int64](
            [4, 8, -6, 9, 1, -3], [False, True, True, False, True, True]
        ),
    )
    var nan = Float32(0) / Float32(0)
    var frame = DataFrame(
        [
            Series._from_chunks([k.slice(1, 2), k.slice(0, 4)]),
            Series._from_chunks([other.slice(1, 2), other.slice(0, 4)]),
            Series._from_chunks([a.slice(0, 3), a.slice(3, 3)]),
            b^,
            Series(
                "f",
                Column[Float32](
                    [nan, 0, 2, 3, 4, 5], [True, False, True, True, False, True]
                ),
            ),
            Series("note", Column[String](["a", "b", "c", "d", "e", "f"])),
        ]
    )
    var both: List[String] = ["key", "other"]
    for n in [1, 2]:
        var keys = List[String]()
        for i in range(n):
            keys.append(both[i].copy())
        var plan = (
            frame.lazy()
            .group_by(keys, maintain_order=True)
            .agg(
                [
                    col("a").len().alias("rows"),
                    col("key").count().alias("nonnull_keys"),
                    col("a").sum(min_count=2).alias("a_sum"),
                    col("b").count().alias("nonnull_b"),
                    col("b").sum(min_count=1).alias("b_sum"),
                    col("f").count().alias("points"),
                ]
            )
        )
        if n == 2:
            var key_counts = (
                frame.lazy()
                .group_by(keys, maintain_order=True)
                .agg(
                    [
                        col("key").count().alias("l"),
                        col("other").count().alias("r"),
                        col("a").sum(),
                        col("b").sum(),
                        col("f").count(),
                    ]
                )
            )
            assert_true(Bool(plan_dictionary_group(key_counts)))
            comptime if METAL_TARGET:
                assert_true(
                    key_counts.collect(accelerator=MetalRuntime()).equals(
                        key_counts.collect(engine="cpu")
                    )
                )
        var unsupported = frame.lazy().group_by(keys).agg([col("note").count()])
        assert_false(Bool(plan_dictionary_group(unsupported)))
        var length = (
            frame.lazy()
            .group_by(keys, maintain_order=True)
            .agg(
                [
                    col("note").len().alias("rows"),
                ]
            )
        )
        var key_length = (
            frame.lazy()
            .group_by(keys, maintain_order=True)
            .agg(
                [
                    col("key").len().alias("other_alias"),
                ]
            )
        )
        assert_equal(
            shape_key(key_length, region_key(key_length)),
            shape_key(length, region_key(length)),
        )
        for query in [plan.copy(), length.copy()]:
            var matched = plan_dictionary_group(query)
            assert_true(Bool(matched))
            comptime if METAL_TARGET:
                var expected = query.collect(engine="cpu")
                var obs = ArcPointer(DeviceObservation())
                var forced = query.copy()
                forced._plan._device_observation = obs
                var result = execute_dictionary_group(
                    forced, matched.value(), True
                )
                assert_true(result[0].equals(expected))
                assert_true(obs[].completed_launches.load() > 0)

    comptime if METAL_TARGET:
        from std.testing import assert_raises

        var k2 = _coded_key("k", ["a"], [0, 0], [True, True])
        var overflow = (
            DataFrame(
                [
                    k2^,
                    Series("v", Column[Int64]([Int64.max, 1])),
                ]
            )
            .lazy()
            .group_by("k")
            .agg(
                [
                    col("v").count().alias("n"),
                    col("v").sum().alias("total"),
                ]
            )
        )
        with assert_raises(contains="int64 expression sum overflow"):
            _ = execute_dictionary_group(
                overflow, plan_dictionary_group(overflow).value(), True
            )
        var empty = (
            DataFrame(
                [
                    _coded_key("k", ["a"], List[UInt32](), List[Bool]()),
                    Series("v", Column[Int32](List[Int32]())),
                ]
            )
            .lazy()
            .group_by("k")
            .agg(
                [
                    col("v").len().alias("rows"),
                    col("v").sum().alias("total"),
                ]
            )
        )
        var empty_match = plan_dictionary_group(empty)
        assert_true(Bool(empty_match))
        assert_true(
            String(":code_spans[]") in shape_key(empty, region_key(empty))
        )
        var empty_result = execute_dictionary_group(
            empty, empty_match.value(), True
        )
        assert_true(empty_result[0].equals(empty.collect(engine="cpu")))


def test_dictionary_fused_sparse_state_projection() raises:
    from dataframe import Expr
    from dataframe.execution_observation import DeviceObservation

    var labels = List[String]()
    for i in range(300):
        labels.append("label" + String(i))
    var A = _coded_key(
        "left",
        labels,
        [0, 1, 0, 0, 1, 0],
        [True, True, False, True, True, False],
    )
    var B = _coded_key(
        "right",
        labels,
        [1, 0, 0, 1, 0, 0],
        [True, False, False, True, False, False],
    )
    var frame = DataFrame(
        [
            A^,
            B^,
            Series(
                "v",
                Column[Int64](
                    [Int64.max, 2, 3, -Int64.max, -1, 9],
                    [True, True, False, True, True, False],
                ),
            ),
            Series(
                "f",
                Column[Float32](
                    [0, 1, 2, 3, 4, 5], [True, True, False, False, False, False]
                ),
            ),
            Series("w", Column[Int32]([1, 2, 3, 4, 5, 6])),
            Series("x", Column[Int32]([2, 3, 4, 5, 6, 7])),
            Series("y", Column[Int32]([0, 0, 1, 1, 2, 2])),
        ]
    )
    var keys: List[String] = ["left", "right"]
    var outputs: List[Expr] = [
        col("v").sum(min_count=1).alias("net"),
        col("v").sum(min_count=3).alias("enough"),
        col("w").sum().alias("w_sum"),
        col("x").count().alias("x_n"),
        col("f").count().alias("f_n"),
        col("left").count().alias("a_n"),
        col("right").count().alias("b_n"),
        col("y").len().alias("rows"),
    ]
    var excess = (
        frame.lazy()
        .group_by(keys)
        .agg(
            [
                col("v").sum(),
                col("f").count(),
                col("w").sum(),
                col("x").count(),
                col("y").sum(),
            ]
        )
    )
    assert_false(Bool(plan_dictionary_group(excess)))
    # Three disjoint source windows exercise one paired dispatch and an odd tail.
    # The final window includes a nullable tuple and independent field bitmaps.
    var split = (
        frame.slice(3, 3).vstack(frame.slice(0, 3)).vstack(frame.slice(4, 2))
    )
    for source in [frame.copy(), split^]:
        var query = (
            source.lazy().group_by(keys, maintain_order=True).agg(outputs)
        )
        var expected_wrapped_launches = (
            1 if source.height() == frame.height() else 2
        )
        var matched = plan_dictionary_group(query)
        assert_true(Bool(matched))
        assert_false(matched.value().dense_dictionary(frame.height()))
        comptime if METAL_TARGET:
            var expected = query.collect(engine="cpu")
            for wrap in [False, True]:
                var observation = ArcPointer(DeviceObservation())
                query._plan._device_observation = observation
                var result = execute_dictionary_group(
                    query, matched.value(), wrap
                )
                assert_true(result[0].equals(expected))
                assert_equal(
                    observation[].completed_launches.load(),
                    Int64(expected_wrapped_launches if wrap else 1),
                )
                if wrap:
                    assert_equal(observation[].upload_bytes.load(), Int64(0))
                    assert_equal(observation[].download_bytes.load(), Int64(0))


def test_metal_chunk_local_dictionary_domains() raises:
    from std.testing import assert_raises
    from dataframe.execution_observation import DeviceObservation

    var a = _coded_key(
        "k", ["west", "east"], [1, 0, 1, 1, 0], [True, True, False, True, True]
    )
    var b = _coded_key(
        "k",
        ["east", "north", "west"],
        [2, 0, 1, 2, 1],
        [True, True, True, True, False],
    )
    var key = Series._from_chunks([a.slice(1, 3), b.slice(1, 4), a.slice(3, 2)])
    var right = Series._from_chunks([b.slice(0, 5), a.slice(0, 4)]).rename("r")
    var values = Series(
        "v",
        Column[Int32](
            [2, 3, 4, 6, 7, -8, 9, 10, 12],
            [True, True, False, True, True, True, False, True, True],
        ),
    )
    var frame = DataFrame([key.copy(), right^, values^])
    for nkeys in [1, 2]:
        var keys: List[String] = ["k"]
        if nkeys == 2:
            keys.append("r")
        var q = (
            frame.lazy()
            .group_by(keys, maintain_order=True)
            .agg(
                [
                    col("k").len().alias("rows"),
                    col("k").count().alias("present"),
                    col("v").sum(min_count=1).alias("sum"),
                    col("v").min().alias("minimum"),
                    col("v").max().alias("maximum"),
                ]
            )
        )
        var matched = plan_dictionary_group(q)
        ref op = matched.value()
        assert_equal(len(op.maps), nkeys)
        assert_equal(len(op.dictionaries[0].dictionary()[]), 3)
        assert_equal(op.maps[0][].ends, [3, 7, 9])
        assert_equal(op.maps[0][].values, [UInt32(1), 2, 0])
        assert_true(String(":translated") in op.grouped_key(q))
        var raw = _signed_group_codes(key)
        assert_equal(
            Int(raw.chunks()[1]._data[Column[Int32]]._data.unsafe_ptr()),
            Int(b._data[StringColumn]._codes.value()[].codes.unsafe_ptr()),
        )
        comptime if METAL_TARGET:
            var sum_query = (
                frame.lazy()
                .group_by(keys, maintain_order=True)
                .agg([col("v").sum()])
            )
            for query in [q.copy(), sum_query.copy()]:
                for wrap in [True, False]:
                    var actual = execute_dictionary_group(
                        query, plan_dictionary_group(query).value(), wrap
                    )
                    assert_true(actual[0].equals(query.collect(engine="cpu")))
            # Key-domain boundaries are at rows 3 and 7 for k, plus row 5 for r.
            # Both Int64 extrema passes must use the local dictionary of each
            # half of a paired dispatch (and the singleton tail for k alone).
            var high = Int64(5) << 32
            var wide = frame.with_column(
                Series(
                    "v",
                    Column[Int64](
                        [
                            high + 9,
                            high + 1,
                            -high + 5,
                            high + 2,
                            -high + 7,
                            -high + 3,
                            high + 8,
                            high + 4,
                            -high + 2,
                        ],
                        [True, True, False, True, True, True, True, True, True],
                    ),
                )
            )
            var extrema = (
                wide.lazy()
                .group_by(keys, maintain_order=True)
                .agg(
                    [
                        col("v").min().alias("lo"),
                        col("v").max().alias("hi"),
                        col("v").count().alias("n"),
                    ]
                )
            )
            var oracle = extrema.collect(engine="cpu")
            var matched = plan_dictionary_group(extrema)
            var extrema_plan = matched.take()
            var lookup_bytes = 0
            for mapping in extrema_plan.maps:
                lookup_bytes += 4 * len(mapping[].values)
            for wrap in [True, False]:
                var observed = ArcPointer(DeviceObservation())
                extrema._plan._device_observation = observed
                var actual = execute_dictionary_group(
                    extrema, extrema_plan, wrap
                )
                assert_true(actual[0].equals(oracle))
                var spans = 3 if nkeys == 1 else 4
                var launches = (spans + 1) // 2 if wrap else spans
                assert_equal(
                    observed[].completed_launches.load(), Int64(2 * launches)
                )
                if wrap:
                    assert_equal(
                        observed[].upload_bytes.load(), Int64(lookup_bytes)
                    )
                    assert_equal(observed[].download_bytes.load(), Int64(0))
    comptime if METAL_TARGET:
        # An invalid local code must not become valid in the larger union.
        var broken = a.copy()
        var codes: List[UInt32] = [2, 0, 1, 1, 0]
        broken._data[StringColumn]._codes = ArcPointer(
            StringCodes(
                ArcPointer(codes^), a._data[StringColumn]._codes.value()[].dtype
            )
        )
        var invalid = Series._from_chunks([broken.slice(0, 1), b.slice(0, 1)])
        var query = (
            DataFrame([invalid^])
            .lazy()
            .group_by("k")
            .agg([col("k").len().alias("rows")])
        )
        with assert_raises(contains="dictionary code outside its key domain"):
            _ = execute_dictionary_group(
                query, plan_dictionary_group(query).value(), True
            )


def test_metal_mixed_dictionary_union_capacity() raises:
    from dataframe_metal.dictionary_domain import group_dictionary_domain
    from dataframe_metal.group_layout import GENERAL_GROUP_LIMIT

    var labels = List[String](capacity=GENERAL_GROUP_LIMIT - 1)
    for i in range(GENERAL_GROUP_LIMIT - 1):
        labels.append(String(i))
    var full = _coded_key("k", labels, [0], [True])
    var shared = _coded_key("k", ["1"], [0], [True])
    var extra = _coded_key("k", ["new"], [0], [True])
    var admitted = group_dictionary_domain(
        Series._from_chunks([full.copy(), shared^])
    )
    assert_true(Bool(admitted))
    assert_equal(
        len(admitted.value()[0].dictionary()[]), GENERAL_GROUP_LIMIT - 1
    )
    assert_false(
        Bool(group_dictionary_domain(Series._from_chunks([full^, extra^])))
    )


def test_dictionary_native_mappings_share_only_equal_page_ranges() raises:
    from std.ffi import external_call
    from std.memory import Pointer
    from dataframe_metal.accelerator.gpu.native_page_inputs import (
        NativePageInputs,
    )
    from dataframe_metal.accelerator.gpu.query_scope import Scope
    from dataframe_metal.accelerator.gpu.shared_pages import SharedPages

    comptime if METAL_TARGET:
        var page = Int(external_call["getpagesize", Int32]())
        var input = SharedPages(page * 2, page)
        var bytes = Pointer[UInt8, MutAnyOrigin](
            unsafe_from_address=input.address
        )
        var scope = Scope(budget=page * 2)
        var cache = NativePageInputs()
        bytes[unsafe_offset=3] = UInt8(21)
        bytes[unsafe_offset=55] = UInt8(34)
        bytes[unsafe_offset=page + 9] = UInt8(89)
        var left = cache._map(scope, input.address + 3, 1)
        var right = cache._map(scope, input.address + 55, 1)
        assert_equal(len(cache.buffers), 1)
        var other = cache._map(scope, input.address + page + 9, 1)
        assert_equal(len(cache.buffers), 2)
        var rejected = False
        try:
            _ = cache._map(scope, input.address + page - 2, 4)
        except:
            rejected = True
        assert_true(rejected)
        assert_equal(len(cache.buffers), 2)
        assert_equal(Int(scope._state[].live.load()), page * 2)
        assert_equal(
            scope.read_control(
                left[0].create_sub_buffer[DType.uint8](left[1], 1)
            )[0],
            UInt8(21),
        )
        assert_equal(
            scope.read_control(
                right[0].create_sub_buffer[DType.uint8](right[1], 1)
            )[0],
            UInt8(34),
        )
        assert_equal(
            scope.read_control(
                other[0].create_sub_buffer[DType.uint8](other[1], 1)
            )[0],
            UInt8(89),
        )
        _ = (left^, right^, other^, cache^, input^)


def test_translated_pair_registers_both_table_layouts_and_extrema_passes() raises:
    from dataframe.execution_observation import DeviceObservation

    for domain in [3, 300]:
        var labels = List[String]()
        var reverse = List[String]()
        for i in range(domain):
            labels.append("k" + String(i))
            reverse.append("k" + String(domain - 1 - i))
        var a = _coded_key("a", labels, [0, 1, 0], [True, True, False])
        var b = _coded_key("b", labels, [1, 0, 0], [True, True, False])
        var c = _coded_key("a", reverse, [1, 2, 0], [True, True, False])
        var d = _coded_key("b", reverse, [2, 1, 0], [True, True, False])
        var frame = DataFrame(
            [
                Series._from_chunks([a^, c^]),
                Series._from_chunks([b^, d^]),
                Series("v", Column[Int64]([1, -9, 2, 7, -3, 4])),
            ]
        )
        var query = (
            frame.lazy()
            .group_by(["a", "b"], maintain_order=True)
            .agg(
                [
                    col("v").min().alias("lo"),
                    col("v").max().alias("hi"),
                    col("v").len().alias("rows"),
                ]
            )
        )
        var matched = plan_dictionary_group(query)
        assert_true(Bool(matched))
        assert_equal(
            matched.value().dense_dictionary(frame.height()), domain == 3
        )
        assert_equal(len(matched.value().maps), 2)
        comptime if METAL_TARGET:
            var expected = query.collect(engine="cpu")
            var observed = ArcPointer(DeviceObservation())
            query._plan._device_observation = observed
            assert_true(
                execute_dictionary_group(query, matched.value(), True)[
                    0
                ].equals(expected)
            )
            # One paired dispatch per Int64 extrema pass for either table layout.
            assert_equal(observed[].completed_launches.load(), Int64(2))


def test_dictionary_ranges_filter_before_group_claim_and_extrema_replay() raises:
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.handoff import region_key

    var left = _coded_key(
        "k", ["a", "b", "c"], [0, 0, 1, 2, 0], [True, True, True, True, True]
    )
    var tail = _coded_key(
        "k", ["c", "b", "a"], [1, 0, 0, 2], [True, True, False, True]
    )
    var key = Series._from_chunks([left.slice(1, 4), tail.copy()])
    var right = _coded_key(
        "r",
        ["x", "y"],
        [0, 1, 0, 1, 1, 0, 0, 0],
        [True, True, False, True, True, True, False, True],
    )
    var a = Series("p", Column[Int64]([7, 0, 2, 2], [True, True, True, False]))
    var b = Series(
        "p",
        Column[Int64](
            [7, 3, 9, 2, 3, 1], [False, True, True, True, True, True]
        ),
    )
    var p = Series._from_chunks([a.slice(1, 3), b.slice(1, 5)])
    var wide = Series(
        "v",
        Column[Int64](
            [
                0x200000000,
                0x100000005,
                2,
                0x100000004,
                -0x100000000,
                0x100000008,
                0x100000001,
                0x100000003,
            ]
        ),
    )
    var narrow = Series(
        "n",
        Column[Int32](
            [9, 4, 8, 7, 9, 5, 3, 8],
            [True, False, True, True, True, True, True, True],
        ),
    )
    var frame = DataFrame([key^, right^, p^, wide^, narrow^])
    for arity in [1, 2]:
        var keys: List[String] = ["k"]
        if arity == 2:
            keys.append("r")
        var groups = (
            frame.lazy()
            .filter(col("p") > 1)
            .filter(col("p") <= 3)
            .group_by(keys, maintain_order=True)
        )
        var query = groups.agg(
            [
                col("k").len().alias("rows"),
                col("n").sum(min_count=1).alias("sum"),
                col("v").min().alias("lo"),
                col("v").max().alias("hi"),
            ]
        )
        var matched = plan_dictionary_group(query)
        assert_true(Bool(matched))
        assert_true(Bool(matched.value().predicate))
        assert_true(Bool(matched.value().maps))
        assert_true(String(":range:v1:") in region_key(query))
        var answer = query.collect(engine="cpu")
        if arity == 1:
            assert_equal(answer.height(), 4)
            assert_true(
                answer.column("k").equals(
                    Series(
                        "k",
                        Column[String](
                            ["b", "a", "c", ""], [True, True, True, False]
                        ),
                    )
                )
            )
        comptime if METAL_TARGET:
            for wrap in [False, True]:
                var observed = query.copy()
                var obs = ArcPointer(DeviceObservation())
                observed._plan._device_observation = obs
                var actual = execute_dictionary_group(
                    observed, matched.value(), wrap
                )
                assert_true(actual[0].equals(answer))
                assert_true(obs[].completed_launches.load() > 0)
            assert_true(
                query.collect(accelerator=MetalRuntime()).equals(answer)
            )
    # A predicate-only column can be bound beside four aggregate inputs.
    var full = frame.with_column(frame.column("n").rename("x"))
    full = full.with_column(frame.column("v").rename("y"))
    var four = (
        full.lazy()
        .filter(col("p") == 2)
        .group_by("k", maintain_order=True)
        .agg([col("n").sum(), col("v").sum(), col("x").count(), col("y").max()])
    )
    var four_plan = plan_dictionary_group(four)
    assert_equal(len(four_plan.value().inputs), 4)
    comptime if METAL_TARGET:
        var actual = execute_dictionary_group(four, four_plan.value(), True)
        assert_true(actual[0].equals(four.collect(engine="cpu")))
    var empty = (
        frame.lazy()
        .filter((col("p") > 9) & (col("p") < 0))
        .group_by("k")
        .agg(col("k").len().alias("rows"))
    )
    assert_true(Bool(plan_dictionary_group(empty)))
    comptime if METAL_TARGET:
        var actual = execute_dictionary_group(
            empty, plan_dictionary_group(empty).value(), True
        )
        assert_true(actual[0].equals(empty.collect(engine="cpu")))
    var disjoint = (
        frame.lazy()
        .filter((col("p") > 0) | (col("n") < 5))
        .group_by("k")
        .agg(col("v").sum())
    )
    assert_false(Bool(plan_dictionary_group(disjoint)))


def test_dictionary_ranges_match_float_total_order_and_sparse_groups() raises:
    from std.memory import bitcast

    var labels = List[String]()
    for i in range(257):
        labels.append(String(i))
    var k = _coded_key(
        "k", labels, [0, 1, 2, 3, 4], [True, True, True, True, False]
    )
    var r = _coded_key(
        "r", labels, [256, 255, 254, 253, 252], [True, True, True, False, False]
    )
    var floating: List[Float32] = [
        bitcast[DType.float32](UInt32(1)),
        -0.0,
        bitcast[DType.float32](UInt32(0x7FC00001)),
        5.0,
        -1.0,
    ]
    var frame = DataFrame(
        [
            k^,
            r^,
            Series(
                "p", Column[Float32](floating^, [True, True, True, False, True])
            ),
            Series("v", Column[Int32]([1, 2, 3, 4, 5])),
        ]
    )
    for predicate in [
        col("p") > 0,
        (col("p") >= 0) & (col("p") <= 1),
        col("v") >= 3,
    ]:
        var query = (
            frame.lazy()
            .filter(predicate)
            .group_by(["k", "r"], maintain_order=True)
            .agg(col("v").sum(min_count=1))
        )
        var matched = plan_dictionary_group(query)
        assert_true(Bool(matched))
        assert_false(matched.value().dense_dictionary(frame.height()))
        comptime if METAL_TARGET:
            var expected = query.collect(engine="cpu")
            for wrap in [True, False]:
                var actual = execute_dictionary_group(
                    query, matched.value(), wrap
                )
                assert_true(actual[0].equals(expected))


def test_metal_resident_chunk_dictionary_translation() raises:
    from dataframe.storage.retained import RetainedBuffers
    from dataframe_metal.dictionary_domain import group_dictionary_domain

    var first = _coded_key("k", ["aa", "bb"], [0, 1, 0], [True, False, True])
    var second = _coded_key("k", ["bb", "cc"], [1, 0], [True, True])
    var keys = Series._from_chunks([first.copy(), second.copy(), first.copy()])
    var cold = RetainedBuffers()
    keys._retained_buffers(cold)
    var original = group_dictionary_domain(keys).value().copy()
    var warm = RetainedBuffers()
    keys._retained_buffers(warm)
    assert_true(warm.bytes > cold.bytes)
    var allocated = warm.bytes
    keys.rename("another")._retained_buffers(warm)
    assert_equal(warm.bytes, allocated)
    var reused = group_dictionary_domain(keys.rename("another")).value().copy()
    assert_equal(Int(reused[1].value().ptr()), Int(original[1].value().ptr()))
    assert_equal(
        Int(reused[0].dictionary().ptr()), Int(original[0].dictionary().ptr())
    )

    var sliced = group_dictionary_domain(keys.slice(2, 4)).value().copy()
    assert_true(sliced[1].value().ptr() != original[1].value().ptr())
    assert_equal(sliced[1].value()[].ends, [1, 3, 4])
    assert_equal(original[1].value()[].ends, [3, 5, 8])
    var reversed = (
        group_dictionary_domain(
            Series._from_chunks([second.copy(), first.copy()])
        )
        .value()
        .copy()
    )
    assert_equal(reversed[0].categories(), [String("bb"), "cc", "aa"])
    assert_equal(reversed[1].value()[].values, [UInt32(2), 0])
    assert_false(Bool(group_dictionary_domain(keys.slice(3, 2)).value()[1]))

    # Changing eligibility or label bytes on the same dictionary object
    # must be observed, even with identical cardinality and byte lengths.
    var labels = second._data[StringColumn]._codes.value()[].dtype.dictionary()
    labels[].grows = True
    assert_false(Bool(group_dictionary_domain(keys)))
    labels[].grows = False
    labels[].bytes.writable()[2] = UInt8(100)
    var changed = group_dictionary_domain(keys).value().copy()
    assert_equal(changed[0].categories(), [String("aa"), "bb", "dc"])
    assert_true(changed[1].value().ptr() != original[1].value().ptr())
    assert_equal(original[0].categories(), [String("aa"), "bb", "cc"])
    assert_equal(
        Int(group_dictionary_domain(keys).value()[1].value().ptr()),
        Int(changed[1].value().ptr()),
    )
    changed[0].dictionary()[].append("foreign")
    var repaired = group_dictionary_domain(keys).value().copy()
    assert_equal(repaired[0].categories(), [String("aa"), "bb", "dc"])
    assert_true(repaired[1].value().ptr() != changed[1].value().ptr())
    labels[].canonical = [UInt32(0), 0]
    assert_false(Bool(group_dictionary_domain(keys)))


# requires: metal
def test_metal_plain_string_groups_preserve_labels_and_order() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import region_key
    from dataframe_metal.calibration import shape_key

    var runtime = require_metal()
    var labels = Series(
        "k",
        StringColumn(
            [
                "ignore",
                "é",
                "",
                "ignored",
                "é",
                "🙂",
                "é",
                "ignored",
                "",
                "東京",
                "last",
            ],
            [
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
            ],
        ),
    )
    var key = Series._from_chunks(
        [labels.slice(1, 3), labels.slice(4, 4), labels.slice(8, 2)]
    )
    var code = _coded_key(
        "other",
        ["first", "second"],
        [0, 1, 0, 1, 0, 0, 0, 1, 0],
        [True, True, False, True, True, True, False, True, True],
    )
    var value = Series(
        "v",
        Column[Int64](
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
            [True, False, True, True, True, True, True, True, True],
        ),
    )
    var frame = DataFrame([key.copy(), code.copy(), value.copy()])
    var one = (
        frame.lazy()
        .group_by("k", maintain_order=True)
        .agg([col("v").sum().alias("total")])
    )
    var result = one.profile(accelerator=runtime)
    assert_true(result[0].equals(one.collect(engine="cpu")))
    assert_equal(result[0].height(), 6)
    assert_equal(result[0].item(0, "total").int64(), Int64(7))
    assert_equal(result[0].item(1, "total").int64(), Int64(8))
    assert_true(result[0].item(2, "k").is_null())
    assert_equal(result[0].item(2, "total").int64(), Int64(10))
    assert_true(
        result[1].item(result[1].height() - 1, "result_device").string()
        == "metal"
    )
    var coded = (
        frame.lazy()
        .group_by("other", maintain_order=True)
        .agg([col("v").sum().alias("total")])
    )
    assert_true(region_key(one) != region_key(coded))
    var empty = (
        frame.clear()
        .lazy()
        .group_by("k", maintain_order=True)
        .agg([col("v").sum().alias("total")])
    )
    assert_true(Bool(plan_dictionary_group(empty)))
    assert_true(
        empty.collect(accelerator=runtime).equals(empty.collect(engine="cpu"))
    )
    assert_true(String(":code_spans[") not in shape_key(one, region_key(one)))
    var too_small = one.copy()
    too_small._plan._device_memory_limit = 35
    assert_false(Bool(plan_dictionary_group(too_small)))
    for second in [
        code.copy(),
        Series(
            "other", StringColumn(["a", "b", "a", "b", "b", "a", "b", "a", "a"])
        ),
    ]:
        var pair = DataFrame([key.copy(), second.copy(), value.copy()])
        for filtering in [False, True]:
            var q = pair.lazy()
            if filtering:
                q = q.filter(col("v") >= 4)
            var grouped = q.group_by(["k", "other"], maintain_order=True).agg(
                [
                    col("k").count().alias("present"),
                    col("v").sum(min_count=1).alias("total"),
                    col("v").min().alias("lo"),
                    col("v").max().alias("hi"),
                    col("v").len().alias("rows"),
                ]
            )
            var cpu = grouped.collect(engine="cpu")
            var profile = grouped.profile(accelerator=runtime)
            assert_true(profile[0].equals(cpu))
            ref report = profile[1]
            assert_true(
                report.item(report.height() - 1, "result_device").string()
                == "metal"
            )
            var plan = plan_dictionary_group(grouped)
            assert_true(plan.value().needs_encoding())
            assert_true(
                execute_dictionary_group(grouped, plan.value(), False)[
                    0
                ].equals(cpu)
            )


# requires: metal
def test_metal_plain_string_group_domain_limits() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_raises
    from dataframe_metal.dictionary_group import _encode_group_labels

    _ = require_metal()
    var labels = List[String](capacity=65536)
    for row in range(65536):
        labels.append(String(row))
    var source = Series("k", StringColumn(labels^))
    var encoded = _encode_group_labels(source.slice(0, 65535))
    assert_equal(len(encoded[1].dictionary()[]), 65535)
    with assert_raises(contains="65535 labels"):
        _ = _encode_group_labels(source)
    var totals = Series("v", Column[Int32]([4, 5, 6]))
    var nulls = Series(
        "k", StringColumn(["a", "b", "c"], [False, False, False])
    )
    var q = (
        DataFrame([nulls^, totals^])
        .lazy()
        .group_by("k", maintain_order=True)
        .agg([col("v").sum()])
    )
    var answer = execute_dictionary_group(
        q, plan_dictionary_group(q).value(), False
    )
    assert_true(answer[0].equals(q.collect(engine="cpu")))
