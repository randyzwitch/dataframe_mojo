"""Stable run merges for Metal sorts with a finite device allocation."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_true, assert_equal, assert_raises
from dataframe import Column, DataFrame, LazyFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.general_sort_reduce import execute_general_sort


# requires: metal
def test_metal_sort_runs_nulls_stability_and_prefix() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var keys = List[Int32]()
    var ids = List[Int64]()
    var valid = List[Bool]()
    for row in range(1033):
        keys.append(Int32(row % 7))
        ids.append(Int64(row))
        valid.append(row % 11 != 0)
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^, valid)),
            Series("id", Column[Int64](ids^)),
        ]
    ).slice(3, 1027)
    for descending in [False, True]:
        for last in [False, True]:
            var order = List[Int]()
            for group in range(8):
                for row in range(frame.height()):
                    var k = (row + 3) % 7
                    var rank = (6 - k if descending else k) + Int(not last)
                    if (row + 3) % 11 == 0:
                        rank = 7 if last else 0
                    if rank == group:
                        order.append(row)
            var expected = frame.take(order)
            for limit in [17, frame.height()]:
                var q = frame.lazy().sort(
                    ["k"],
                    descending=descending,
                    nulls_last=last,
                    maintain_order=True,
                )
                q._plan._nodes[1].set_sort_limit(limit)
                q._plan._device_memory_limit = 4096
                var obs = ArcPointer(DeviceObservation())
                q._plan._device_observation = obs
                var actual = execute_general_sort(q, True)[0].copy()
                assert_true(actual.equals(expected.slice(0, limit)))
                assert_true(actual.equals(q.collect(engine="cpu")))
                assert_true(obs[].completed_launches.load() > 8)
                assert_true(obs[].peak_reserved_bytes.load() <= 4096)
                assert_equal(
                    obs[].launches.load(), obs[].completed_launches.load()
                )


# requires: metal
def test_metal_sort_runs_float_nan_zero_and_tiny_preflight() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var nan = Float64(0) / Float64(0)
    var frame = DataFrame(
        [
            Series(
                "f",
                Column[Float64](
                    [nan, 0.0, 2.0, -0.0, -1.0, nan, 0.0, 2.0, -5.0]
                ),
            ),
            Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7, 8])),
        ]
    )
    var q = frame.lazy().sort(["f"], maintain_order=True)
    var obs = ArcPointer(DeviceObservation())
    q._plan._device_observation = obs
    q._plan._device_memory_limit = 1
    with assert_raises(contains="memory budget before submission"):
        _ = execute_general_sort(q, True)
    assert_equal(obs[].launches.load(), Int64(0))
    q._plan._device_memory_limit = 96
    var actual = execute_general_sort(q, False)[0].copy()
    var order: List[Int] = [8, 4, 1, 3, 6, 2, 7, 0, 5]
    assert_true(actual.equals(frame.take(order)))
    assert_true(actual.equals(q.collect(engine="cpu")))
    assert_true(obs[].peak_reserved_bytes.load() <= 96)


# requires: metal
def test_metal_sort_runs_two_nullable_int32_keys() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var a = List[Int32]()
    var b = List[Int32]()
    var va = List[Bool]()
    var vb = List[Bool]()
    var ids = List[Int64]()
    for i in range(1040):
        a.append(Int32(i % 3 - 1))
        b.append(Int32(i % 5 - 2))
        va.append(i % 7 != 0)
        vb.append(i % 11 != 0)
        ids.append(Int64(i))
    var frame = DataFrame(
        [
            Series("id", Column[Int64](ids^)),
            Series("a", Column[Int32](a^, va^)),
            Series("b", Column[Int32](b^, vb^)),
        ]
    ).slice(3, 1027)
    for reverse in [False, True]:
        var query = frame.lazy().sort(
            ["a", "b"],
            descending=[reverse, not reverse],
            nulls_last=[not reverse, reverse],
            maintain_order=True,
        )
        var expected = query.collect(engine="cpu")
        for limit in [1, 79, 201, frame.height()]:
            var direct = query.copy()
            direct._plan._nodes[1].set_sort_limit(limit)
            direct._plan._device_memory_limit = 4096
            var stats = ArcPointer(DeviceObservation())
            direct._plan._device_observation = stats
            var result = execute_general_sort(direct, True)
            assert_true(result[0].equals(expected.slice(0, limit)))
            assert_true(stats[].peak_reserved_bytes.load() <= 4096)
            assert_true(stats[].completed_launches.load() > 8)
            assert_equal(
                stats[].launches.load(), stats[].completed_launches.load()
            )
        var profile = query.head(201).profile(
            accelerator=MetalRuntime(memory_limit_bytes=4096)
        )
        assert_true(profile[0].equals(expected.slice(0, 201)))
        var used = False
        for row in range(profile[1].height()):
            if profile[1].item(row, "operator").string().startswith("TOP_K "):
                used = profile[1].item(row, "result_used").bool()
                assert_equal(
                    profile[1].item(row, "result_device").string(), "metal"
                )
                assert_true(
                    profile[1].item(row, "peak_reserved_bytes").int64() <= 4096
                )
        assert_true(used)


# requires: metal
def test_metal_sort_runs_two_key_budget_declines_before_submission() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("a", Column[Int32]([1, 0, 2])),
            Series("b", Column[Int32]([3, -1, 0])),
            Series("c", Column[Int64]([1, 2, 3])),
        ]
    )
    for second in [String("b"), "c"]:
        var query = frame.lazy().sort(["a", second.copy()], maintain_order=True)
        var stats = ArcPointer(DeviceObservation())
        query._plan._device_observation = stats
        query._plan._device_memory_limit = 24
        with assert_raises(contains="memory budget before submission"):
            _ = execute_general_sort(query, True)
        assert_equal(stats[].launches.load(), Int64(0))


@no_inline
def _check_limited_order(query: LazyFrame, budget: Int) raises:
    from dataframe_metal.metal import MetalRuntime

    var expected = query.collect(engine="cpu")
    var actual = query.profile(
        accelerator=MetalRuntime(memory_limit_bytes=budget)
    )
    assert_true(
        actual[0].equals(expected),
        actual[1].item(actual[1].height() - 1, "operator").string(),
    )
    var used = False
    for row in range(actual[1].height()):
        if (
            actual[1].item(row, "result_used").bool()
            and actual[1].item(row, "result_device").string() == "metal"
        ):
            var launches = actual[1].item(row, "gpu_launches").int64()
            assert_true(launches > 1)
            assert_equal(
                actual[1].item(row, "gpu_completed_launches").int64(), launches
            )
            var peak = actual[1].item(row, "peak_reserved_bytes").int64()
            assert_true(peak > 0 and peak <= Int64(budget))
            used = True
    assert_true(used)


# requires: metal
def test_metal_sort_runs_fragmented_boolean_and_float_keys() raises:
    from dataframe.storage.boolean import BoolColumn
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var nan = Float64(0) / Float64(0)
    var classes: List[Float64] = [nan, 0.0, -0.0, 2.0, -3.0, nan]
    var flags = List[Bool]()
    var valid = List[Bool]()
    var values = List[Float64]()
    var present = List[Bool]()
    var ids = List[Int32]()
    for i in range(264):
        flags.append(i % 5 < 2)
        valid.append(i % 11 != 0)
        values.append(classes[i % len(classes)])
        present.append(i % 7 != 0)
        ids.append(Int32(i))
    var a = Series("a", BoolColumn(flags^, valid^))
    var b = Series("b", Column[Float64](values^, present^))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [a.slice(3, 27), a.slice(30, 103), a.slice(133, 127)]
            ),
            Series._from_chunks([b.slice(5, 81), b.slice(86, 176)]),
            Series("id", Column[Int32](ids^)).slice(0, 257),
        ]
    )
    for reverse in [False, True]:
        var query = frame.lazy().sort(
            ["a", "b"],
            descending=[reverse, not reverse],
            nulls_last=[not reverse, reverse],
            maintain_order=True,
        )
        _check_limited_order(query, 1024)
        _check_limited_order(query.head(37), 1024)


# requires: metal
def test_metal_sort_runs_global_ranks_and_group_consumers() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var groups = List[Int32]()
    var values = List[Int32]()
    var valid = List[Bool]()
    for row in range(257):
        groups.append(Int32(row % 9))
        values.append(Int32(row * 37 % 23 - 11))
        valid.append(row % 17 != 0)
    var frame = DataFrame(
        [
            Series("g", Column[Int32](groups^)),
            Series("v", Column[Int32](values^, valid^)),
        ]
    )
    var x = col("v")
    # Quantile ranks and the last ordered row must refer to the global order.
    # 241 present rows place q between 8 and 9. Both the one-run
    # and merged results must reproduce CPU interpolation bit for bit.
    var quantiles = frame.lazy().select_exprs(
        [
            x.quantile(0.87, "linear").alias("q"),
            x.quantile(0.07, "midpoint").alias("p"),
            x.median().alias("med"),
        ]
    )
    _check_limited_order(quantiles, 1024)
    _check_limited_order(quantiles, 16384)
    _check_limited_order(frame.lazy().select(x.rank("ordinal")), 1024)
    _check_limited_order(frame.lazy().select(x.last("g")), 1024)
    _check_limited_order(frame.lazy().select(x.value_counts(sort=True)), 1024)
    _check_limited_order(
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg(x.quantile(0.25, "linear").alias("p")),
        1024,
    )
    _check_limited_order(
        frame.lazy().group_by("g", maintain_order=True).head(2), 1024
    )
    _check_limited_order(
        frame.lazy().group_by("g", maintain_order=True).tail(2), 1024
    )


# requires: metal
def test_metal_disk_merge_stability_and_prefixes() raises:
    from dataframe.storage.boolean import BoolColumn
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = 20017
    var nan = Float64(0) / Float64(0)
    var classes: List[Float64] = [nan, 0.0, -0.0, 2.0, -3.0, nan]
    var flags = List[Bool]()
    var valid = List[Bool]()
    var values = List[Float64]()
    var present = List[Bool]()
    var ids = List[Int32]()
    for i in range(n + 5):
        flags.append(i % 5 < 2)
        valid.append(i % 11 != 0)
        values.append(classes[i % len(classes)])
        present.append(i % 7 != 0)
        ids.append(Int32(i))
    var a = Series("a", BoolColumn(flags^, valid^))
    var b = Series("b", Column[Float64](values^, present^))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [a.slice(3, 27), a.slice(30, 8301), a.slice(8331, n - 8328)]
            ),
            Series._from_chunks([b.slice(5, 8111), b.slice(8116, n - 8111)]),
            Series("id", Column[Int32](ids^)).slice(0, n),
        ]
    )
    var query = frame.lazy().sort(
        ["a", "b"],
        descending=[True, False],
        nulls_last=[False, True],
        maintain_order=True,
    )
    var expected = query.collect(engine="cpu")
    for k in [n, 7001, 37]:
        var limited = query.copy()
        limited._plan._nodes[1].set_sort_limit(k)
        limited._plan._device_memory_limit = 32768
        var stats = ArcPointer(DeviceObservation())
        limited._plan._device_observation = stats
        var actual, times = execute_general_sort(limited, True)
        assert_true(actual.equals(expected.slice(0, k)))
        assert_true(stats[].peak_reserved_bytes.load() <= 32768)
        assert_true(stats[].completed_launches.load() > 1)
        if k == 37:
            assert_equal(times.sort_spill_bytes, 0)
        else:
            assert_true(times.sort_spill_bytes >= 4 * (n + k))
    _check_limited_order(query, 32768)
    _check_limited_order(
        frame.lazy().select(col("id").quantile(0.91, "linear")), 32768
    )


# requires: metal
def test_metal_disk_merge_rank_order_and_io() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.ticket_file import TicketFile
    from dataframe_metal.general_sort_plan import plan_general_sort
    from dataframe_metal.general_sort_reduce import _merge_spilled
    from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings

    _ = require_metal()
    var keys = Series("k", Column[Int32]([3, 1, 1, 2, 1, 0, 2]))
    var query = DataFrame([keys.copy()]).lazy().sort(["k"], maintain_order=True)
    var plan = plan_general_sort(query)
    var source = TicketFile()
    source.append(List[UInt32]([UInt32(1), UInt32(2), UInt32(0)]))
    source.append(List[UInt32]([UInt32(5), UInt32(4), UInt32(3)]))
    source.append(List[UInt32]([UInt32(6)]))
    var times = HandoffTimings()
    var selected = _merge_spilled(
        [keys.copy()], plan.value(), source^, 7, 3, 6, [5, 0, 3, 3, 1], times
    )
    assert_equal(
        selected,
        List[UInt32]([UInt32(6), UInt32(5), UInt32(4), UInt32(4), UInt32(1)]),
    )
    assert_equal(times.sort_spill_bytes, 4 * (7 + 7 + 6))
    var file = TicketFile()
    file.append(List[UInt32]([UInt32(2), UInt32(4), UInt32(6)]))
    file.finish()
    var buffer = List[UInt32](length=2, fill=0)
    file.read(1, buffer, 2)
    assert_equal(buffer, List[UInt32]([UInt32(4), UInt32(6)]))
    with assert_raises(contains="range"):
        file.read(2, buffer, 2)
    with assert_raises(contains="range"):
        file.read(0, buffer, 3)
    # Simulate truncation after writing the directory length.
    file.length += 1
    with assert_raises(contains="Short read"):
        file.read(2, buffer, 2)
