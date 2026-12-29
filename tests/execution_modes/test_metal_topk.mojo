"""Stable top-K over native numeric and temporal keys and independently chunked payloads."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, LazyFrame, Series, StringColumn
from dataframe_metal.topk_plan import MAX_TOPK, plan_topk, topk_layout_keys


def _bounded(
    frame: DataFrame, k: Int, descending: Bool, nulls_last: Bool, stable: Bool
) raises -> LazyFrame:
    var region = frame.lazy().sort(
        ["k"],
        descending=[descending],
        nulls_last=[nulls_last],
        maintain_order=stable,
    )
    region._plan._nodes[1].set_sort_limit(k)
    return region^


def test_topk_admits_only_stable_bounded_native_single_keys() raises:
    var frame = DataFrame([Series("k", Column[Int32]([2, 1]))])
    for k in [1, 32, MAX_TOPK]:
        assert_true(Bool(plan_topk(_bounded(frame, k, False, True, True))))
    for k in [0, -1, MAX_TOPK + 1]:
        assert_true(not plan_topk(_bounded(frame, k, False, True, True)))
    var required = _bounded(frame, 1, False, True, True)
    var allowed = _bounded(frame, 1, False, True, False)
    var required_plan = plan_topk(required)
    var allowed_plan = plan_topk(allowed)
    assert_true(required_plan.value().maintain_order)
    assert_true(not allowed_plan.value().maintain_order)
    var required_cost = topk_layout_keys(required, required_plan.value())
    var allowed_cost = topk_layout_keys(allowed, allowed_plan.value())
    comptime for i in range(2):
        assert_true(Bool(required_cost[i]) and Bool(allowed_cost[i]))
        assert_true(required_cost[i] != allowed_cost[i])
    var two = frame.with_column(Series("other", Column[Int32]([1, 2])))
    var extra = two.lazy().sort(["k", "other"], maintain_order=True)
    extra._plan._nodes[1].set_sort_limit(1)
    assert_true(not plan_topk(extra))
    var floats = DataFrame([Series("k", Column[Float32]([3, 2]))])
    assert_true(Bool(plan_topk(_bounded(floats, 1, False, True, True))))


def _fixture[D: DType](n: Int) raises -> DataFrame:
    var chunks = List[Series]()
    var ids = List[Int64]()
    var words = List[String]()
    var base = 0
    for end in [7, 19, n - 41, n]:
        var pad = 3 + (base % 5)
        var keys = List[Scalar[D]](length=pad, fill=0)
        var valid = List[Bool](length=pad, fill=True)
        for row in range(base, end):
            var value = Scalar[D]((row * 73) % 127 - 63)
            if row % 17 == 0:
                value = Scalar[D].min
            elif row % 19 == 0:
                value = Scalar[D].max
            elif row % 13 == 0:
                value = Scalar[D].max - 1
            elif row % 11 == 0:
                value = Scalar[D].min + 1
            keys.append(value)
            valid.append(row % 9 != 0)
            ids.append(Int64(row))
            words.append(String(row % 37))
        chunks.append(
            Series("k", Column[Scalar[D]](keys^, valid^)).slice(pad, end - base)
        )
        base = end
    return DataFrame(
        [
            Series._from_chunks(chunks),
            Series("payload", StringColumn(words)),
            Series("rowid", Column[Int64](ids^)),
        ]
    )


def _check[D: DType](n: Int) raises:
    from dataframe_metal.topk_reduce import execute_topk
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = _fixture[D](n)
    for k in [1, 32, 129, 1024]:
        for descending in [False, True]:
            for nulls_last in [False, True]:
                var cpu = (
                    frame.lazy()
                    .sort(
                        ["k"],
                        descending=[descending],
                        nulls_last=[nulls_last],
                        maintain_order=True,
                    )
                    .head(k)
                    .collect(engine="cpu")
                )
                var region = _bounded(frame, k, descending, nulls_last, True)
                var out = execute_topk(region, True)
                assert_true(out[0].equals(cpu))
                assert_equal(out[0].columns(), frame.columns())


# requires: metal
def test_metal_stable_topk_signed_widths_nulls_and_chunk_boundary_ties() raises:
    _check[DType.int32](41_013)
    _check[DType.int64](387)


# requires: metal
def test_metal_stable_topk_merge_ties_empty_and_pushed_offset() raises:
    from dataframe_metal.topk_reduce import execute_topk
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = _fixture[DType.int64](40_003)
    for nulls in [False, True]:
        var parts = List[Series]()
        for rows in [2001, 4, 37998]:
            parts.append(
                Series("k", Column[Int64]._repeated(Int64.min, rows, not nulls))
            )
        var constant = frame.with_column(Series._from_chunks(parts))
        var query = (
            constant.lazy()
            .sort(
                ["k"],
                descending=[True],
                nulls_last=[False],
                maintain_order=True,
            )
            .slice(7, 32)
        )
        var cpu = query.collect(engine="cpu")
        var metal = query.profile(accelerator=require_metal())
        assert_true(metal[0].equals(cpu))
        assert_true(cpu.equals(constant.slice(7, 32)))
        var completed = 0
        for i in range(metal[1].height()):
            if metal[1].item(i, "operator").string().startswith("TOP_K "):
                assert_true(metal[1].item(i, "result_used").bool())
                assert_equal(
                    metal[1].item(i, "result_device").string(), "metal"
                )
                var launches = metal[1].item(i, "gpu_launches").int64()
                assert_true(launches > 0)
                assert_equal(
                    metal[1].item(i, "gpu_completed_launches").int64(), launches
                )
                # The retained SORT selects offset+limit rows, followed by SLICE.
                assert_equal(metal[1].item(i, "download_bytes").int64(), 39 * 4)
                completed += 1
        assert_equal(completed, 1)
    var empty = frame.clear()
    assert_true(
        execute_topk(_bounded(empty, 32, False, True, True), True)[0].equals(
            empty
        )
    )


# requires: metal
def test_metal_topk_explicit_transfer_and_budget() raises:
    from std.testing import assert_raises
    from dataframe_metal.topk_reduce import execute_topk
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = _fixture[DType.int32](2073)
    var query = (
        frame.lazy()
        .sort(["k"], descending=[True], nulls_last=[False], maintain_order=True)
        .head(32)
    )
    var cpu = query.collect(engine="cpu")
    assert_true(
        execute_topk(_bounded(frame, 32, True, False, True), False)[0].equals(
            cpu
        )
    )
    with assert_raises(contains="memory budget before submission"):
        _ = query.collect(accelerator=MetalRuntime(memory_limit_bytes=1))


# requires: metal
def test_metal_stable_topk_retains_winners_across_workgroup_tiles() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.topk_reduce import execute_topk
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var k = 129
    # A single key allocation has 129 tiles of width 1024. Workgroup zero
    # must merge its first 1024 rows with the final, partially filled tile.
    var second = 128 * 1024
    var n = second + k
    var keys = List[Int32](length=n, fill=0)
    var ids = List[Int32](capacity=n)
    for row in range(n):
        ids.append(Int32(row))
    keys[37] = -4
    keys[13 * 1024] = -4
    for row in range(second, n):
        keys[row] = -3
    keys[second] = -5
    keys[second + 1] = -4
    keys[n - 1] = -5
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^)),
            Series("rowid", Column[Int32](ids^)),
        ]
    )
    var query = frame.lazy().sort(["k"], maintain_order=True).head(k)
    var cpu = query.collect(engine="cpu")
    var expected: List[Int32] = [
        Int32(second),
        Int32(n - 1),
        37,
        13 * 1024,
        Int32(second + 1),
    ]
    for i in range(2, k - 3):
        expected.append(Int32(second + i))
    assert_equal(len(expected), k)
    assert_equal(cpu.column("rowid").int32().to_list(), expected)
    assert_true(query.collect(accelerator=runtime).equals(cpu))

    var stats = ArcPointer(DeviceObservation())
    var region = _bounded(frame, k, False, False, True)
    region._plan._device_observation = stats
    var direct = execute_topk(region, True)
    assert_true(direct[0].equals(cpu))
    assert_true(stats[].launches.load() > 0)
    assert_equal(stats[].completed_launches.load(), stats[].launches.load())
    assert_equal(stats[].download_bytes.load(), Int64(4 * k))


def _check_default_tie_policy[D: DType]() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var n = 385
    var k = 75
    var keys = List[Scalar[D]](capacity=n)
    var valid = List[Bool](capacity=n)
    var ids = List[Int32](capacity=n)
    var domain: List[Scalar[D]] = [Scalar[D].min, -7, 0, 11, Scalar[D].max]
    for row in range(n):
        keys.append(domain[row % 5])
        valid.append(row % 17 != 0)
        ids.append(Int32(row))
    var frame = DataFrame(
        [
            Series("k", Column[Scalar[D]](keys^, valid^)),
            Series("rowid", Column[Int32](ids^)),
        ]
    )
    for descending in [False, True]:
        for nulls_last in [False, True]:
            # Enumerate the known value classes, taking each class's source
            # rows in encounter order. The final class crosses the K boundary.
            var winners = List[Int](capacity=k)
            for pos in range(6):
                var null_class = pos == (5 if nulls_last else 0)
                var index = pos if nulls_last else pos - 1
                var value_class = 4 - index if descending else index
                for row in range(n):
                    if len(winners) == k:
                        break
                    var missing = row % 17 == 0
                    if missing == null_class and (
                        missing or row % 5 == value_class
                    ):
                        winners.append(row)
            var expected = frame.take(winners)
            var query = (
                frame.lazy()
                .sort(["k"], descending=descending, nulls_last=nulls_last)
                .head(k)
            )
            var cpu = query.collect(engine="cpu")
            assert_true(cpu.select(["k"]).equals(expected.select(["k"])))
            var returned = List[Int](capacity=k)
            var seen = List[Bool](length=n, fill=False)
            for i in range(k):
                var row = Int(cpu.item(i, "rowid").int32())
                assert_true(0 <= row and row < n)
                assert_true(not seen[row])
                seen[row] = True
                returned.append(row)
            assert_true(cpu.equals(frame.take(returned)))
            var metal = query.profile(accelerator=runtime)
            assert_true(metal[0].equals(expected))
            var completed = 0
            for i in range(metal[1].height()):
                if metal[1].item(i, "operator").string().startswith("TOP_K "):
                    assert_true(metal[1].item(i, "result_used").bool())
                    assert_equal(
                        metal[1].item(i, "result_device").string(), "metal"
                    )
                    var launches = metal[1].item(i, "gpu_launches").int64()
                    assert_true(launches > 0)
                    assert_equal(
                        metal[1].item(i, "gpu_completed_launches").int64(),
                        launches,
                    )
                    completed += 1
            assert_equal(completed, 1)


# requires: metal
def test_metal_default_topk_signed_keys_and_unspecified_ties() raises:
    _check_default_tie_policy[DType.int32]()
    _check_default_tie_policy[DType.int64]()


def test_topk_keeps_filter_in_placement_identity() raises:
    from dataframe import col

    var frame = _fixture[DType.int32](317)
    var ordinary = _bounded(frame, 5, False, False, True)
    var filtered = (
        frame.lazy().filter(col("rowid") > 7).sort(["k"], maintain_order=True)
    )
    filtered._plan._nodes[2].set_sort_limit(5)
    var plan = plan_topk(filtered)
    assert_true(Bool(plan) and Bool(plan.value().selection))
    assert_true(
        topk_layout_keys(filtered, plan.value())[0]
        != topk_layout_keys(ordinary, plan_topk(ordinary).value())[0]
    )
    var unsupported = frame.lazy().filter(col("payload").is_null()).sort(["k"])
    unsupported._plan._nodes[2].set_sort_limit(5)
    assert_true(not plan_topk(unsupported))


# requires: metal
def test_metal_filtered_topk_reads_back_only_final_tickets() raises:
    from std.memory import ArcPointer
    from dataframe import col
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.topk_reduce import execute_topk
    from tests.support.metal_outcomes import require_metal

    from std.testing import assert_raises
    from dataframe_metal.metal import MetalRuntime

    _ = require_metal()
    var frame = _fixture[DType.int64](1027)
    var limited = (
        frame.lazy()
        .filter(col("rowid") < 900)
        .sort(["k"], maintain_order=True)
        .head(32)
    )
    with assert_raises(contains="memory budget before submission"):
        _ = limited.collect(accelerator=MetalRuntime(memory_limit_bytes=1))
    var recovered = limited.profile(engine="accel")
    assert_true(recovered[0].equals(limited.collect(engine="cpu")))
    var peak = Int64(0)
    for row in range(recovered[1].height()):
        peak = max(peak, recovered[1].item(row, "peak_reserved_bytes").int64())
    assert_true(peak > 0)
    for threshold in [-1, 0, 12, 1000]:
        for k in [1, 32, 129]:
            var filtered = frame.lazy().filter(col("rowid") < threshold)
            var query = filtered.sort(
                ["k"], descending=True, nulls_last=True, maintain_order=True
            )
            var expected = query.head(k).collect(engine="cpu")
            query._plan._nodes[2].set_sort_limit(k)
            for mapped in [True, False]:
                var observation = ArcPointer(DeviceObservation())
                query._plan._device_observation = observation
                var result = execute_topk(query, mapped)
                assert_true(result[0].equals(expected))
                assert_equal(observation[].download_bytes.load(), Int64(4 * k))
                assert_true(observation[].peak_reserved_bytes.load() > 0)
                assert_true(observation[].completed_launches.load() > 0)


# requires: metal
def test_metal_float32_topk_filtered_and_resident_uses_total_order() raises:
    from std.memory import bitcast, ArcPointer
    from dataframe import col
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.resident import ResidentFrame
    from dataframe_metal.topk_reduce import execute_topk

    var minus = bitcast[DType.float32](UInt32(0x80000000))
    var small = bitcast[DType.float32](UInt32(1))
    var na = bitcast[DType.float32](UInt32(0xFFC00001))
    var nb = bitcast[DType.float32](UInt32(0x7FC00007))
    var infinity = bitcast[DType.float32](UInt32(0x7F800000))
    var key = Series(
        "k",
        Column[Float32](
            [1, na, minus, 0, -1, infinity, small, nb, 5, -infinity],
            [True, True, True, True, True, True, True, True, False, True],
        ),
    ).slice(1, 9)
    var frame = DataFrame(
        [key^, Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7, 8]))]
    )
    var expected: List[Int] = [8, 3, 1, 2, 5, 4, 0, 6, 7]
    var descending: List[Int] = [7, 0, 6, 4, 5, 1, 2, 3, 8]
    for mapped in [True, False]:
        var table = ResidentFrame(frame, map_input=mapped)
        var before = table.transfers()[0]
        assert_equal(
            table.topk_indices("k", 9, descending=False, nulls_last=True),
            expected,
        )
        assert_equal(table.topk_indices("k", 9), descending)
        assert_equal(table.transfers()[0], before)
        var subset = table.filter(col("id") > 0)
        var want: List[Int] = [6, 4, 5, 1, 2]
        assert_equal(subset.topk_indices("k", 5, nulls_last=True), want)
        var query = (
            frame.lazy()
            .filter(col("id") > 0)
            .sort("k", descending=True, nulls_last=True, maintain_order=True)
        )
        query._plan._nodes[2].set_sort_limit(5)
        assert_true(Bool(plan_topk(query)))
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var got = execute_topk(query, mapped)[0].copy()
        assert_true(got.column("id").equals(frame.take(want).column("id")))
        assert_true(obs[].completed_launches.load() >= 2)
        assert_equal(
            bitcast[DType.uint32](got.column("k").float32().value(0)),
            UInt32(0x7FC00007),
        )
        assert_equal(
            bitcast[DType.uint32](got.column("k").float32().value(3)),
            UInt32(0x80000000),
        )


# requires: metal
def test_metal_filtered_topk_budget_replays_after_partial_ranking() raises:
    from std.memory import ArcPointer
    from dataframe import col
    from dataframe.execution_observation import DeviceObservation
    from dataframe.execution_settings import DEVICE_MEMORY_BUDGET_REASON
    from dataframe_metal.provider import run_pipeline
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    # The final chunk contributes the first valid minimum after the filter.
    # Equal keys in other chunks must retain their original row order.
    var frame = _fixture[DType.int64](1027)
    var ranked = (
        frame.lazy()
        .filter(col("rowid") >= 974)
        .sort(["k"], nulls_last=True, maintain_order=True)
    )
    var expected = ranked.head(32).collect(engine="cpu")
    # Offer the bounded sort region used by automatic placement directly to
    # its provider so the test does not depend on a machine cost profile.
    ranked._plan._nodes[2].set_sort_limit(32)
    var peak = 0
    for trial in range(3):
        var observed = ArcPointer(DeviceObservation())
        observed[].begin()
        ranked._plan._device_observation = observed
        # The filter mask is live while each independently owned sort chunk
        # is bound. Reject the last binding after earlier runs were queued.
        ranked._plan._device_memory_limit = peak - 1 if trial == 1 else -1
        var actual = run_pipeline(ranked, 0)
        assert_true(actual.equals(expected))
        var launches = observed[].launches.load()
        assert_true(launches > 1)
        assert_equal(observed[].completed_launches.load(), launches)
        if trial == 1:
            assert_equal(observed[].status, "cpu_fallback")
            assert_equal(observed[].reason, DEVICE_MEMORY_BUDGET_REASON)
            assert_equal(observed[].result_device, "cpu")
            assert_equal(observed[].download_bytes.load(), Int64(0))
        else:
            assert_equal(observed[].status, "completed")
            assert_equal(observed[].result_device, "metal")
            assert_equal(observed[].download_bytes.load(), Int64(4 * 32))
            assert_equal(observed[].waits.load(), Int64(1))
            peak = Int(observed[].peak_reserved_bytes.load())
            assert_true(peak > 1)


# requires: metal
def test_metal_topk_native_order_for_snapshots_and_scans() raises:
    from std.memory import bitcast
    from dataframe import DataType, col
    from dataframe_metal.resident import ResidentFrame
    from dataframe_metal.topk_reduce import execute_topk
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var high = UInt64(1) << 63
    var stamps = Series("k", Column[Int64]([99, -17, 0, 4, -17, 7, 3, 1, 2]))
    var n1 = bitcast[DType.float64](UInt64(0x7FF8000000000010))
    var n2 = bitcast[DType.float64](UInt64(0xFFF0000000000020))
    var tiny = bitcast[DType.float64](UInt64(1))
    var minus = bitcast[DType.float64](high)
    var neg16 = bitcast[DType.float16](UInt16(0x8000))
    var nan16 = bitcast[DType.float16](UInt16(0xFF80))
    for key in [
        Series("k", Column[Int8]([0, -128, 127, -1, 0, 127, 1, 5, -3])),
        Series("k", Column[Int16]([0, -32768, 32767, -1, 0, -32768, 1, 5, -3])),
        Series("k", Column[UInt8]([0, 128, 255, 0, 7, 255, 128, 127, 1])),
        Series(
            "k", Column[UInt16]([0, 32768, 65535, 0, 7, 65535, 32768, 32767, 1])
        ),
        Series(
            "k", Column[UInt32]([0, UInt32.max, 2, 1, 0, 1, UInt32.max, 6, 17])
        ),
        Series(
            "k",
            Column[UInt64](
                [0, high, high - 1, 0, UInt64.max, high, high + 1, 0, 1]
            ),
        ),
        Series("k", Column[Float16]([1, nan16, -1, neg16, 0, 7, -1, 3, nan16])),
        Series("k", Column[Float64]([1, n1, tiny, minus, 0, -tiny, n2, -1, 1])),
        stamps.with_dtype(DataType.DATE),
        stamps.with_dtype(DataType.datetime("ms", "UTC")),
        stamps.with_dtype(DataType.duration("us")),
    ]:
        var data = key.slice(1, 8)
        var id = Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7]))
        var frame = DataFrame([data.copy(), id.copy()])
        var chunked = DataFrame(
            [
                Series._from_chunks([data.slice(0, 3), data.slice(3, 5)]),
                id.copy(),
            ]
        )
        for mapped in [False, True]:
            var table = ResidentFrame(frame, map_input=mapped)
            for descending in [False, True]:
                var expected = (
                    frame.lazy()
                    .sort("k", descending=descending, maintain_order=True)
                    .head(7)
                    .collect(engine="cpu")
                )
                var before = table.transfers()[0]
                var ranked = table.topk("k", 7, descending=descending)
                assert_equal(table.transfers()[0], before)
                assert_true(ranked.equals(expected), key.dtype().name())
                var q = _bounded(chunked, 7, descending, False, True)
                assert_true(Bool(plan_topk(q)))
                assert_true(execute_topk(q, mapped)[0].equals(expected))
                var reduced = (
                    frame.lazy()
                    .filter(col("id") > 1)
                    .sort("k", descending=descending, maintain_order=True)
                    .head(1)
                    .collect(engine="cpu")
                )
                assert_true(
                    table.filter(col("id") > 1)
                    .topk("k", 1, descending=descending)
                    .equals(reduced)
                )
            if key.dtype() == DataType.FLOAT64:
                var out = table.topk("k", 8).column("k").float64()
                assert_equal(
                    bitcast[DType.uint64](out._get(0)),
                    bitcast[DType.uint64](n1),
                )
                assert_equal(
                    bitcast[DType.uint64](out._get(1)),
                    bitcast[DType.uint64](n2),
                )
                assert_equal(bitcast[DType.uint64](out._get(4)), high)


# requires: metal
def test_metal_resident_large_topk_keeps_original_tickets() raises:
    from dataframe import col
    from std.testing import assert_raises
    from dataframe_metal.resident import ResidentFrame
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.topk_reduce import execute_topk

    _ = require_metal()
    var data = List[Float64]()
    var mask = List[Bool]()
    var ids = List[Int32]()
    for row in range(4099):
        data.append(Float64((row * 131) % 31) - 16.0)
        mask.append(row % 17 != 0)
        ids.append(Int32(row))
    var frame = DataFrame(
        [
            Series("k", Column[Float64](data^, mask)),
            Series("id", Column[Int32](ids^)),
        ]
    ).slice(3, 4093)
    for mapped in [False, True]:
        var base = ResidentFrame(frame, map_input=mapped)
        var view = base.filter(col("id") > 80)
        var live = base.memory_info().live_reserved
        for k in [129, 512, 1024]:
            for last in [False, True]:
                var q = (
                    frame.lazy()
                    .filter(col("id") > 80)
                    .sort(
                        "k",
                        descending=last,
                        nulls_last=last,
                        maintain_order=True,
                    )
                )
                var expected = q.head(k).collect(engine="cpu")
                var before = view.transfers()
                var tickets = view.topk_indices(
                    "k", k, descending=last, nulls_last=last
                )
                assert_true(frame.take(tickets).equals(expected))
                assert_true(view.transfers()[0] - before[0] < 1024)
                assert_equal(view.transfers()[1] - before[1], 4 * k)
                assert_true(
                    view.topk(
                        "k", k, descending=last, nulls_last=last, columns=["id"]
                    ).equals(expected.select(["id"]))
                )
                q._plan._nodes[2].set_sort_limit(k)
                assert_true(execute_topk(q, mapped)[0].equals(expected))
                assert_equal(base.memory_info().live_reserved, live)
        with assert_raises(contains="1024"):
            _ = view.topk_indices("k", 1025)
        var few = base.filter(col("id") > 4070)
        var kept = few.topk_indices("k", 1024)
        assert_equal(len(kept), 25)
    var limited = ResidentFrame(frame, memory_limit_bytes=60000)
    var start = limited.transfers()
    var memory = limited.memory_info().live_reserved
    with assert_raises(contains="budget"):
        _ = limited.topk_indices("k", 1024)
    assert_equal(limited.memory_info().live_reserved, memory)
    assert_equal(limited.transfers()[2], start[2])
    assert_equal(len(limited.topk_indices("k", 1)), 1)


# requires: metal
def test_metal_filtered_double_topk_profile_uses_ranked_tickets() raises:
    from dataframe import col
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var ranked_measures = DataFrame(
        [
            Series("id", Column[Int32]([0, 1, 2, 3, 4])),
            Series("k", Column[Float64]([7, -0.0, 3.25, -2, 3.25])),
        ]
    )
    # The lazy optimizer pushes K into SORT and retains a final host
    # SLICE to apply any offset. Check placement of the ranking itself.
    var ordered = (
        ranked_measures.lazy()
        .filter(col("id") > 0)
        .sort("k", descending=True, maintain_order=True)
    )
    for offset in [0, 1]:
        var query = ordered.head(2) if offset == 0 else ordered.slice(offset, 2)
        var expected = query.collect(engine="cpu")
        var automatic = query.profile(engine="auto")
        assert_true(automatic[0].equals(expected))
        for i in range(automatic[1].height()):
            assert_equal(automatic[1].item(i, "gpu_launches").int64(), Int64(0))
        var result, report = query.profile(accelerator=runtime)
        assert_true(result.equals(expected))
        var ranked = 0
        for i in range(report.height()):
            if report.item(i, "operator").string().startswith("TOP_K "):
                assert_true(report.item(i, "result_used").bool())
                assert_equal(report.item(i, "result_device").string(), "metal")
                var submitted = report.item(i, "gpu_launches").int64()
                assert_true(submitted > 0)
                assert_equal(
                    report.item(i, "gpu_completed_launches").int64(), submitted
                )
                assert_equal(
                    report.item(i, "download_bytes").int64(),
                    Int64(4 * (offset + 2)),
                )
                ranked += 1
        assert_equal(ranked, 1)
