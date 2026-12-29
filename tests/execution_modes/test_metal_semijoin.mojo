"""Native membership joins preserve exactly the matching input tickets."""
# contract-group: execution.backends

from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, StringColumn, BoolColumn
from dataframe.execution_observation import DeviceObservation
from dataframe.join_type import JOIN_RIGHT_ANTI, JOIN_RIGHT_SEMI
from dataframe_metal.semijoin import (
    execute_semijoin,
    plan_semijoin,
    semijoin_layout_keys,
    semijoin_key,
)


def _parts[
    D: DType
](
    name: String, values: List[Scalar[D]], valid: List[Bool], cut: Int
) raises -> Series:
    # Distinct owners, different leading value and validity offsets.
    var first_values = List[Scalar[D]](length=3, fill=0)
    var first_valid = List[Bool](length=3, fill=False)
    var last_values = List[Scalar[D]](length=5, fill=0)
    var last_valid = List[Bool](length=5, fill=True)
    for i in range(len(values)):
        if i < cut:
            first_values.append(values[i])
            first_valid.append(valid[i])
        else:
            last_values.append(values[i])
            last_valid.append(valid[i])
    var first = Series(name, Column[Scalar[D]](first_values^, first_valid^))
    var last = Series(name, Column[Scalar[D]](last_values^, last_valid^))
    return Series._from_chunks(
        [first.slice(3, cut), last.slice(5, len(values) - cut)]
    )


# requires: metal
def test_metal_semijoin_independent_keys_duplicate_nulls_and_preserved_side() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    comptime for width in range(2):
        comptime D = DType.int64 if width else DType.int32
        var high: Scalar[D] = 7
        var other: Scalar[D] = 9
        comptime if width:
            high = ((Int64(1) << 40) + 7).cast[D]()
            other = ((Int64(2) << 40) + 7).cast[D]()
        var probe = DataFrame(
            [
                _parts[D](
                    "probe",
                    [7, high, other, 0, 0, -5, high, 7],
                    [True, True, True, False, True, True, True, True],
                    3,
                ),
                _parts[DType.int32](
                    "output_alias",
                    [20, 21, 22, 23, 24, 25, 26, 27],
                    [True, False, True, True, False, True, True, True],
                    5,
                ),
            ]
        )
        var build = DataFrame(
            [
                _parts[D](
                    "build",
                    [high, 0, high, -5, high],
                    [True, False, True, True, True],
                    2,
                ),
                Series("unread_build", Column[Int32]([0, 0, 0, 0, 0])),
            ]
        )
        # The narrow fixture's high value also equals 7.
        var semi_rows: List[Int]
        var anti_rows: List[Int]
        comptime if width:
            semi_rows = [1, 5, 6]
            anti_rows = [0, 2, 3, 4, 7]
        else:
            semi_rows = [0, 1, 5, 6, 7]
            anti_rows = [2, 3, 4]
        for anti in [False, True]:
            var expected = probe.take(anti_rows if anti else semi_rows)
            var mode = String("anti" if anti else "semi")
            var logical = probe.lazy().join(
                build.lazy(), left_on=["probe"], right_on=["build"], how=mode
            )
            assert_true(logical.collect(engine="cpu").equals(expected))
            assert_true(logical.collect(accelerator=runtime).equals(expected))
            for flipped in [False, True]:
                var query = logical.copy()
                if flipped:
                    query = build.lazy().join(
                        probe.lazy(),
                        left_on=["build"],
                        right_on=["probe"],
                        how=mode,
                    )
                    query._plan._nodes[
                        2
                    ].how = JOIN_RIGHT_ANTI if anti else JOIN_RIGHT_SEMI
                var plan = plan_semijoin(query)
                assert_true(Bool(plan))
                assert_true(Bool(semijoin_layout_keys(query, plan.value())[0]))
                var mapped_upload = Int64(0)
                for mapped in [True, False]:
                    var obs = ArcPointer(DeviceObservation())
                    query._plan._device_observation = obs
                    var result = execute_semijoin(query, mapped)
                    assert_true(result[0].equals(expected))
                    assert_equal(
                        obs[].completed_launches.load(),
                        Int64(6 if mapped else 4),
                    )
                    if mapped:
                        mapped_upload = obs[].upload_bytes.load()
                        assert_equal(mapped_upload, Int64(4))
                    else:
                        assert_true(
                            obs[].upload_bytes.load()
                            >= mapped_upload + Int64((8 if width else 4) * 13)
                        )
                    assert_equal(
                        obs[].download_bytes.load(),
                        Int64(16 + 4 * expected.height()),
                    )
                var projected = query.copy()
                projected._plan._nodes[1 if flipped else 0].set_scan_projection(
                    ["probe"]
                )
                projected._plan._nodes[0 if flipped else 1].set_scan_projection(
                    ["build"]
                )
                var projected_expected = expected.select(["probe"])
                var projected_plan = plan_semijoin(projected)
                assert_true(Bool(projected_plan))
                assert_true(
                    Bool(
                        semijoin_layout_keys(projected, projected_plan.value())[
                            0
                        ]
                    )
                )
                for mapped in [True, False]:
                    assert_true(
                        execute_semijoin(projected, mapped)[0].equals(
                            projected_expected
                        )
                    )

    # One backing slot may represent both input scans. Node projections
    # still differ and the build scan's columns cannot leak to the result.
    var shared = DataFrame(
        [
            Series("a", Column[Int32]([1, 3, 2])),
            Series("b", Column[Int32]([3, 3, 4])),
            Series("payload", Column[Int32]([10, 11, 12])),
        ]
    )
    var same_slot = shared.lazy().join(
        shared.lazy(), left_on=["a"], right_on=["b"], how="semi"
    )
    same_slot._plan._nodes[1].set_source_slot(
        same_slot._plan._nodes[0].source_slot()
    )
    same_slot._plan._nodes[0].set_scan_projection(["payload", "a"])
    same_slot._plan._nodes[1].set_scan_projection(["b"])
    var shared_expected = shared.select(["payload", "a"]).take([1])
    assert_true(execute_semijoin(same_slot)[0].equals(shared_expected))


# requires: metal
def test_metal_semijoin_empty_shapes_and_hash_chain_adjudication() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var keys = List[Int64]()
    # All words are distinct but their combined 32-bit hash input is zero.
    for i in range(513):
        var raw = (UInt64(i) << 32) | UInt64(UInt32(i) * 0x9E37_79B9)
        keys.append(bitcast[DType.int64](raw))
    var rhs = DataFrame([Series("k", Column[Int64](keys.copy()))])
    var lhs = DataFrame([Series("k", Column[Int64]([keys[512], -1, keys[0]]))])
    for anti in [True, False]:
        var how = String("anti" if anti else "semi")
        var empty = lhs.lazy().join(rhs.clear().lazy(), on=["k"], how=how)
        var observed = ArcPointer(DeviceObservation())
        empty._plan._device_observation = observed
        var answer = execute_semijoin(empty)
        if anti:
            assert_true(answer[0].equals(lhs))
        else:
            assert_true(answer[0].equals(lhs.clear()))
        assert_equal(observed[].completed_launches.load(), Int64(0))
        var no_probe = lhs.clear().lazy().join(rhs.lazy(), on=["k"], how=how)
        assert_true(execute_semijoin(no_probe)[0].equals(lhs.clear()))
        var query = lhs.lazy().join(rhs.lazy(), on=["k"], how=how)
        with assert_raises(
            contains="membership join exceeded bounded hash capacity"
        ):
            _ = execute_semijoin(query)
        var expected = lhs.take([1]) if anti else lhs.take([0, 2])
        # Join order is unspecified. CPU adjudication may build the smaller
        # left side and emit its matching rows in a different encounter order.
        var actual = query.collect(accelerator=runtime)
        assert_true(actual.sort(["k"]).equals(expected.sort(["k"])))
        var profiled = query.profile(accelerator=runtime)
        assert_true(profiled[0].sort(["k"]).equals(expected.sort(["k"])))
        var discarded = False
        var adjudicated = False
        for row in range(profiled[1].height()):
            ref report = profiled[1]
            var launches = report.item(row, "gpu_launches").int64()
            if launches > 0:
                discarded = True
                assert_true(not report.item(row, "result_used").bool())
                assert_equal(
                    report.item(row, "gpu_completed_launches").int64(),
                    launches,
                )
            if report.item(row, "execution_attempt").int64() == 1:
                adjudicated = True
                assert_true(report.item(row, "result_used").bool())
                assert_equal(report.item(row, "result_device").string(), "cpu")
                assert_equal(
                    report.item(row, "fallback_reason").string(),
                    "data_fault_adjudication",
                )
        assert_true(discarded and adjudicated)
        query._plan._device_memory_limit = 1
        with assert_raises(contains="memory budget"):
            _ = execute_semijoin(query)


def test_metal_membership_plan_declines_other_join_contracts() raises:
    var lhs = DataFrame(
        [Series("a", Column[Int32]([1])), Series("b", Column[Int32]([2]))]
    )
    var wide = DataFrame([Series("a", Column[Int64]([1]))])
    assert_true(
        not plan_semijoin(lhs.lazy().join(wide.lazy(), on=["a"], how="semi"))
    )
    var pair = lhs.lazy().join(lhs.lazy(), on=["a", "b"], how="anti")
    assert_true(Bool(plan_semijoin(pair)))
    var mixed = DataFrame(
        [Series("a", Column[Int32]([1])), Series("b", Column[Int64]([2]))]
    )
    assert_true(
        not plan_semijoin(
            lhs.lazy().join(mixed.lazy(), on=["a", "b"], how="anti")
        )
    )
    var text = DataFrame([Series("a", StringColumn(["x"]))])
    assert_true(
        Bool(plan_semijoin(text.lazy().join(text.lazy(), on=["a"], how="semi")))
    )
    assert_true(
        not plan_semijoin(lhs.lazy().join(lhs.lazy(), on=["a"], how="inner"))
    )
    var plain = lhs.lazy().join(lhs.lazy(), on=["a"], how="semi")
    assert_true(Bool(plan_semijoin(plain)))
    var retained = plain.copy()
    retained._plan._nodes[0].set_scan_projection(["a"])
    retained._plan._nodes[1].set_scan_projection(["a"])
    assert_true(Bool(plan_semijoin(retained)))
    for side in range(2):
        var projected = plain.copy()
        projected._plan._nodes[side].set_scan_projection(["b"])
        assert_true(not plan_semijoin(projected))
        var failed = plain.copy()
        failed._plan._nodes[side].source_failure = "failed test source"
        assert_true(not plan_semijoin(failed))


def _repeat_fixture(bitmap: Bool) raises -> DataFrame:
    from dataframe.storage.buffer import _Buffer

    # One ordinary leading chunk prevents a schema-only check of its first
    # chunk from detecting the encoded second chunk.
    var tail = Column[Int32]([7, 7, 7, 7], [True, False, True, True])
    if bitmap:
        tail._bits = _Buffer[UInt8].repeating(UInt8(0), 1)
    else:
        tail._data = _Buffer[Int32].repeating(Int32(7), 4)
    return DataFrame(
        [
            Series._from_chunks(
                [Series("k", Column[Int32]([-1, 2])), Series("k", tail^)]
            )
        ]
    )


def _was_filled(frame: DataFrame, bitmap: Bool) raises -> Bool:
    var chunks = frame.column("k").chunks()
    ref tail = chunks[1]._data[Column[Int32]]
    if bitmap:
        return tail._bits[].repeat.value()[].is_filled()
    return tail._data[].repeat.value()[].is_filled()


# requires: metal
def test_metal_membership_declines_repeat_storage_on_either_key_before_mapping() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var regular = DataFrame([Series("k", Column[Int32]([-1, 7, 4]))])
    var plain = regular.lazy().join(
        regular.slice(0, 2).lazy(), on=["k"], how="semi"
    )
    var bound = plan_semijoin(plain)
    assert_true(Bool(bound))
    for bitmap in [False, True]:
        for preserved in [False, True]:
            var repeated = _repeat_fixture(bitmap)
            var reference = _repeat_fixture(bitmap)
            var query = (
                repeated.lazy()
                .join(
                    regular.lazy(), on=["k"], how="semi"
                ) if preserved else regular.lazy()
                .join(repeated.lazy(), on=["k"], how="semi")
            )
            var cpu_query = (
                reference.lazy()
                .join(
                    regular.lazy(), on=["k"], how="semi"
                ) if preserved else regular.lazy()
                .join(reference.lazy(), on=["k"], how="semi")
            )
            assert_true(not _was_filled(repeated, bitmap))
            assert_true(not plan_semijoin(query))
            # Even a caller reusing a prior plan cannot sample this buffer.
            assert_true(not semijoin_layout_keys(query, bound.value())[0])
            with assert_raises(contains="Unsupported Metal semi/anti join"):
                _ = execute_semijoin(query)
            assert_true(not _was_filled(repeated, bitmap))
            var expected = cpu_query.collect(engine="cpu")
            var result = query.profile(accelerator=runtime)
            for row in range(result[1].height()):
                assert_equal(
                    result[1].item(row, "gpu_completed_launches").int64(),
                    Int64(0),
                )
            # The CPU executor may legitimately materialize a key for its
            # hash table. Offering that join to Metal must add no expansion.
            assert_equal(
                _was_filled(repeated, bitmap), _was_filled(reference, bitmap)
            )
            var wanted: List[Int32] = [-1]
            if not bitmap:
                for _ in range(3 if preserved else 1):
                    wanted.append(7)
            var wanted_frame = DataFrame([Series("k", Column[Int32](wanted^))])
            # CPU fallback may build either input and reorder the rows;
            # compare the complete relation, including duplicate keys.
            var actual = result[0].sort(["k"])
            assert_true(
                actual.equals(wanted_frame.sort(["k"])),
                String(
                    "bitmap=",
                    bitmap,
                    " preserved=",
                    preserved,
                    " actual=",
                    result[0],
                    " expected=",
                    wanted_frame,
                ),
            )
            assert_true(actual.equals(expected.sort(["k"])))


# requires: metal
def test_metal_membership_tuple_preserves_positions_and_bounds() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime

    var runtime = require_metal()
    var p = List[Int64]()
    var q = List[Int32]()
    var a = List[Bool]()
    var b = List[Bool]()
    var ids = List[Int32]()
    var hit = List[Int]()
    var miss = List[Int]()
    for i in range(779):
        var group = i % 19
        var member = i % 13
        p.append((Int64(group) << 40) + 7)
        q.append(Int32(member))
        a.append(i % 23 != 2)
        b.append(i % 31 != 7)
        ids.append(Int32(i))
        if i % 23 != 2 and i % 31 != 7 and member == group % 13:
            hit.append(i)
        else:
            miss.append(i)
    var probe = DataFrame(
        [
            _parts[DType.int64]("user", p^, a^, 101),
            _parts[DType.int32]("day", q^, b^, 498),
            Series("id", Column[Int32](ids^)),
        ]
    )
    var u = List[Int64]()
    var d = List[Int32]()
    var known = List[Bool]()
    for i in range(1311):
        var group = i % 19
        u.append((Int64(group) << 40) + 7)
        d.append(Int32((group + Int(i % 7 == 0)) % 13))
        known.append(i % 7 != 0)
    var build = DataFrame(
        [
            Series("u", Column[Int64](u^)),
            _parts[DType.int32]("when", d^, known^, 129),
        ]
    )
    for anti in [False, True]:
        var how = String("anti" if anti else "semi")
        var expected = probe.take(miss if anti else hit)
        var query = probe.lazy().join(
            build.lazy(),
            left_on=["user", "day"],
            right_on=["u", "when"],
            how=how,
        )
        assert_true(query.collect(engine="cpu").sort(["id"]).equals(expected))
        for optimize in [True, False]:
            var report = query.profile(accelerator=runtime, optimize=optimize)
            assert_true(report[0].equals(expected))
            var last = report[1].height() - 1
            assert_equal(
                report[1].item(last, "result_device").string(), "metal"
            )
            assert_true(
                report[1].item(last, "gpu_completed_launches").int64() >= 7
            )
        for flipped in [True, False]:
            var physical = query.copy()
            if flipped:
                physical = build.lazy().join(
                    probe.lazy(),
                    left_on=["u", "when"],
                    right_on=["user", "day"],
                    how=how,
                )
                physical._plan._nodes[
                    2
                ].how = JOIN_RIGHT_ANTI if anti else JOIN_RIGHT_SEMI
            var plan = plan_semijoin(physical)
            assert_true(Bool(plan))
            assert_true(
                semijoin_key(plan.value()).startswith("sorted_membership_join:")
            )
            assert_true(not semijoin_layout_keys(physical, plan.value())[0])
            for mapped in [True, False]:
                var obs = ArcPointer(DeviceObservation())
                physical._plan._device_observation = obs
                var result = execute_semijoin(physical, mapped)
                assert_true(result[0].equals(expected))
                assert_equal(
                    obs[].launches.load(), obs[].completed_launches.load()
                )
                # A two-word status, one short scan and preserved tickets.
                assert_true(
                    obs[].download_bytes.load()
                    <= Int64(32 + 4 * expected.height())
                )
        # The 85,000-byte allowance holds the build and 98 of 779
        # probe rows at a time. Selected positions must cross tile seams.
        var tiled = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=85000)
        )
        assert_true(tiled[0].equals(expected))
        var end = tiled[1].height() - 1
        assert_equal(tiled[1].item(end, "result_device").string(), "metal")
        assert_true(tiled[1].item(end, "peak_reserved_bytes").int64() <= 85000)
        assert_true(tiled[1].item(end, "gpu_completed_launches").int64() > 30)
        var limited = query.copy()
        var observation = ArcPointer(DeviceObservation())
        limited._plan._device_observation = observation
        limited._plan._device_memory_limit = 4096
        with assert_raises(contains="budget"):
            _ = execute_semijoin(limited)
        assert_equal(observation[].launches.load(), Int64(0))
        # Supplying the accelerator explicitly forces eligible work.
        # A budget rejection remains visible to that caller.
        with assert_raises(contains="budget"):
            _ = query.profile(accelerator=MetalRuntime(memory_limit_bytes=4096))


# requires: metal
def test_metal_membership_labels_nan_signed_zero_and_null_components() raises:
    from tests.support.metal_outcomes import require_metal
    from .test_metal_dictionary_group import _coded_key

    var runtime = require_metal()
    var nan = bitcast[DType.float64](UInt64(0x7FF8000000000001))
    var other = bitcast[DType.float64](UInt64(0xFFF8000000000011))
    var probe = DataFrame(
        [
            _coded_key(
                "country",
                ["uk", "us", "ca"],
                [0, 0, 1, 1, 2, 0, 2, 0],
                [True, True, True, True, True, True, False, True],
            ),
            _parts[DType.float64](
                "price",
                [-0.0, 0.0, nan, nan, 2.0, 3.0, 2.0, 0.0],
                [True, True, True, True, True, True, True, False],
                3,
            ),
            Series(
                "active",
                BoolColumn(
                    [True, False, True, True, False, False, False, True],
                    [True, True, True, False, True, True, True, True],
                ),
            ),
            Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7])),
        ]
    )
    var build = DataFrame(
        [
            _coded_key(
                "country",
                ["ca", "uk", "us"],
                [1, 2, 0, 1, 1, 2],
                [True, True, True, True, True, True],
            ),
            Series(
                "price",
                Column[Float64]([Float64(0.0), other, 2.0, 0.0, 3.0, other]),
            ),
            Series(
                "active",
                BoolColumn(
                    [True, True, False, True, False, True],
                    [True, True, True, True, False, True],
                ),
            ),
        ]
    )
    var keys: List[String] = ["country", "price", "active"]
    for anti in [False, True]:
        var how = String("anti" if anti else "semi")
        var expected = probe.take([1, 3, 5, 6, 7]) if anti else probe.take(
            [0, 2, 4]
        )
        var q = probe.lazy().join(build.lazy(), on=keys, how=how)
        assert_true(Bool(plan_semijoin(q)))
        assert_true(q.collect(engine="cpu").sort(["id"]).equals(expected))
        for mapped in [True, False]:
            var result = execute_semijoin(q, mapped)
            assert_true(result[0].equals(expected))
        var profiled = q.profile(accelerator=runtime)
        assert_true(profiled[0].equals(expected))
        assert_equal(
            profiled[1]
            .item(profiled[1].height() - 1, "result_device")
            .string(),
            "metal",
        )
        var empty = probe.lazy().join(build.clear().lazy(), on=keys, how=how)
        var obs = ArcPointer(DeviceObservation())
        empty._plan._device_observation = obs
        var none = execute_semijoin(empty)
        assert_true(none[0].equals(probe.copy() if anti else probe.clear()))
        assert_equal(obs[].launches.load(), Int64(0))
        for key in keys:
            var single = probe.lazy().join(
                build.lazy(), on=[key.copy()], how=how
            )
            var wanted = single.collect(engine="cpu").sort(["id"])
            assert_true(execute_semijoin(single)[0].equals(wanted))


# requires: metal
def test_metal_plain_text_membership_windows() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime
    from .test_metal_dictionary_group import _coded_key

    _ = require_metal()
    var labels = List[String]()
    var valid = List[Bool]()
    var ids = List[Int32]()
    var hit = List[Int]()
    var miss = List[Int]()
    for i in range(779):
        var found = i % 5 < 2
        if not found:
            labels.append(String(i))
        elif i % 5 == 0:
            labels.append("雪")
        else:
            labels.append("")
        valid.append(i % 11 != 0)
        ids.append(Int32(i))
        if found and i % 11 != 0:
            hit.append(i)
        else:
            miss.append(i)
    var text = Series("key", StringColumn(labels^, valid))
    var probe = DataFrame(
        [
            Series._from_chunks([text.slice(0, 231), text.slice(231, 548)]),
            Series("id", Column[Int32](ids^)),
        ]
    )
    var build = DataFrame(
        [
            _coded_key(
                "code",
                ["", "雪", "skip"],
                [1, 0, 1, 2],
                [True, True, True, False],
            )
        ]
    )
    for how in ["semi", "anti"]:
        var q = probe.lazy().join(
            build.lazy(), left_on=["key"], right_on=["code"], how=how
        )
        var expected = probe.take(hit if how == "semi" else miss)
        assert_true(q.collect(engine="cpu").sort(["id"]).equals(expected))
        for mapped in [False, True]:
            var direct = execute_semijoin(q, mapped)
            assert_true(
                direct[0].equals(expected),
                String(how) + " mapped=" + String(mapped),
            )
        var result = q.profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        assert_true(result[0].equals(expected))
        var end = result[1].height() - 1
        assert_equal(result[1].item(end, "result_device").string(), "metal")
        assert_true(result[1].item(end, "peak_reserved_bytes").int64() <= 4096)
        assert_true(result[1].item(end, "gpu_completed_launches").int64() > 30)
        var limited = q.copy()
        var observed = ArcPointer(DeviceObservation())
        limited._plan._device_observation = observed
        limited._plan._device_memory_limit = 32
        with assert_raises(contains="budget"):
            _ = execute_semijoin(limited)
        assert_equal(observed[].launches.load(), Int64(0))
