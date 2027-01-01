"""Native grouping over CPU selections with independent source owners."""

# contract-group: execution.backends
from std.memory import ArcPointer
from std.ffi import external_call
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Expr, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe.vector.selection_batches import SelectionBatch, SelectionBatches
from dataframe_metal.retained_placement import (
    execute_retained,
    retained_supports,
)
from dataframe_metal.selection_reduce import (
    selection_execute,
    selection_supports,
)
from tests.support.metal_outcomes import require_metal


def _outputs() -> List[Expr]:
    return [
        col("value").sum(min_count=1).alias("total"),
        col("value").count().alias("present"),
        col("value").mean().alias("average"),
        col("value").min().alias("smallest"),
        col("value").max().alias("largest"),
        col("value").len().alias("rows"),
        col("value").null_count().alias("missing"),
        col("floating").mean().alias("float_average"),
        col("floating").min().alias("float_min"),
        col("floating").max().alias("float_max"),
        col("floating").sum(min_count=1).alias("float_total"),
    ]


# requires: metal
def test_retained_group_uses_independent_duplicate_maps_and_first_rows() raises:
    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [99, 8, 7, 8, 5], [True, True, True, False, True]
                ),
            ),
            Series("j", Column[Int64]([99, 3, 9, 3, 3])),
            Series(
                "value",
                Column[Int64](
                    [900, 2, 3, 7, 11], [True, True, False, True, True]
                ),
            ),
            Series("floating", Column[Float32]([900, 1, 2, 4, 8])),
        ]
    )
    var batches = SelectionBatches(frame)
    for i in range(2):
        var batch = SelectionBatch()
        batch.morsel = i
        batch.columns = frame._columns.copy()
        batch.starts = [1, 1, 1, 1]
        batch.lists = [0, 1, 1, 0]
        if i == 0:
            var left: List[UInt32] = [2, 1, 0, 1, 0]
            var right: List[UInt32] = [0, 2, 0, 2, 1]
            batch.rows.append(left^)
            batch.rows.append(right^)
        else:
            var left: List[UInt32] = [2, 1, 1, 3]
            var right: List[UInt32] = [3, 2, 2, 0]
            batch.rows.append(left^)
            batch.rows.append(right^)
        batch.count = len(batch.rows[0])
        batches.append(batch^)
    batches.ready = True
    var names: List[String] = ["k", "j"]
    var expected = (
        batches.materialize()
        .group_by(names, maintain_order=True)
        .agg(_outputs())
    )
    var region = (
        batches.schema.lazy()
        .group_by(names, maintain_order=True)
        .agg(_outputs())
    )
    assert_true(selection_supports(region._plan))
    var obs = ArcPointer(DeviceObservation())
    region._plan._device_observation = obs
    var outcome = selection_execute(region._plan, batches)
    assert_true(Bool(outcome))
    var actual = outcome.take()
    assert_true(actual.equals(expected))
    assert_true(actual.item(0, "k").is_null())
    assert_equal(actual.item(0, "total").int64(), Int64(13))
    assert_equal(actual.item(1, "present").int64(), Int64(4))
    assert_true(obs[].completed_launches.load() > 0)
    var empty = SelectionBatches(frame)
    empty.ready = True
    var empty_obs = ArcPointer(DeviceObservation())
    empty_obs[].begin()
    region._plan._device_observation = empty_obs
    var empty_result = selection_execute(region._plan, empty)
    var zero = empty_result.take()
    empty_obs[].complete()
    assert_equal(empty_obs[].result_device, "host")
    assert_equal(empty_obs[].status, "no_device_work")
    assert_equal(empty_obs[].launches.load(), 0)
    assert_equal(empty_obs[].completed_launches.load(), 0)
    assert_true(
        zero.equals(
            frame.clear().group_by(names, maintain_order=True).agg(_outputs())
        )
    )


# requires: metal
def test_retained_group_join_preserves_multiplicity_and_budget_cpu_replay() raises:
    _ = require_metal()
    var left = DataFrame(
        [
            Series("id", Column[Int32]([2, 1, 2, 1, 3])),
            Series(
                "k",
                Column[Int32]([8, 7, 8, 7, 9], [False, True, True, True, True]),
            ),
        ]
    )
    var right = DataFrame(
        [
            Series("id", Column[Int32]([1, 2, 2, 1])),
            Series("j", Column[Int64]([4, 3, 9, 4])),
            Series("value", Column[Int64]([11, 13, 17, 19])),
            Series("floating", Column[Float32]([1, 2, 4, 8])),
        ]
    )
    var query = (
        left.lazy()
        .filter(col("id") < 3)
        .join(right.lazy(), on=["id"])
        .group_by(["k", "j"], maintain_order=True)
        .agg(_outputs())
    )
    assert_true(retained_supports(query))
    var expected = query.collect(engine="cpu")
    var actual = execute_retained(query, require_native=True)
    assert_true(actual.equals(expected))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="memory budget"):
        _ = execute_retained(query)
    assert_true(
        execute_retained(query, allow_budget_fallback=True).equals(expected)
    )


# requires: metal
def test_retained_group_retry_keeps_all_logical_groups() raises:
    _ = require_metal()
    comptime N = 4_301
    var keys = List[Int32](capacity=N)
    var reverse = List[UInt32](capacity=N)
    for i in range(N):
        keys.append(Int32(i))
        reverse.append(UInt32(N - 1 - i))
    var frame = DataFrame(
        [
            Series("k", Column[Int32](keys^)),
            Series("v", Column[Int64](List[Int64](length=N, fill=2))),
        ]
    )
    var batch = SelectionBatch()
    batch.count = N
    batch.columns = frame._columns.copy()
    batch.starts = [0, 0]
    batch.lists = [0, -1]
    batch.rows.append(reverse^)
    var batches = SelectionBatches(frame)
    batches.append(batch^)
    batches.ready = True
    var query = (
        batches.schema.lazy()
        .group_by("k", maintain_order=True)
        .agg([col("v").sum().alias("total"), col("v").count().alias("present")])
    )
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    var outcome = selection_execute(query._plan, batches)
    var actual = outcome.take()
    assert_equal(actual.height(), N)
    assert_equal(obs[].completed_launches.load(), 2)
    for row in range(N):
        assert_equal(actual.item(row, "k").int32(), Int32(N - 1 - row))
        assert_equal(actual.item(row, "total").int64(), Int64(2))
        assert_equal(actual.item(row, "present").int64(), Int64(1))


# requires: metal
def test_retained_group_constant_keys_do_not_expand_storage() raises:
    _ = require_metal()
    var length = Int(Int32.max) + 10
    var key = Column[Int32]._repeated(17, length, True)
    var other = Column[Int64]._repeated(0, length, False)
    var value = Column[Int64]._repeated(5, length, True)
    var frame = DataFrame(
        [
            Series("k", key.copy()),
            Series("j", other.copy()),
            Series("v", value^),
        ]
    )
    var batch = SelectionBatch()
    batch.columns = frame._columns.copy()
    batch.starts = [1, 1, 1]
    batch.lists = [0, 0, 0]
    batch.rows.append([UInt32(0), UInt32(Int32.max), UInt32(2)])
    batch.count = 3
    var batches = SelectionBatches(frame)
    batches.append(batch^)
    batches.ready = True
    var query = (
        batches.schema.lazy()
        .group_by(["k", "j"], maintain_order=True)
        .agg([col("v").sum().alias("total"), col("v").count().alias("present")])
    )
    var outcome = selection_execute(query._plan, batches)
    var actual = outcome.take()
    assert_equal(actual.height(), 1)
    assert_equal(actual.item(0, "k").int32(), Int32(17))
    assert_true(actual.item(0, "j").is_null())
    assert_equal(actual.item(0, "total").int64(), Int64(15))
    assert_equal(actual.item(0, "present").int64(), Int64(3))
    assert_true(not key._data[].repeat.value()[].is_filled())
    assert_true(not other._data[].repeat.value()[].is_filled())
    assert_true(not other._bits[].repeat.value()[].is_filled())


# requires: metal
def test_retained_group_constant_map_does_not_consume_budget() raises:
    _ = require_metal()
    comptime N = 777
    var frame = DataFrame([Series("k", Column[Int32]._repeated(3, 9, True))])
    var batch = SelectionBatch()
    batch.columns = frame._columns.copy()
    batch.starts = [0]
    batch.lists = [0]
    var rows = List[UInt32](capacity=N)
    for i in range(N):
        rows.append(UInt32(i % 9))
    batch.rows.append(rows^)
    batch.count = N
    var batches = SelectionBatches(frame)
    batches.append(batch^)
    batches.ready = True
    var region = (
        batches.schema.lazy()
        .group_by("k", maintain_order=True)
        .agg([col("k").sum().alias("total"), col("k").count().alias("present")])
    )
    # Two mapped pages for the shared singleton and its bitmap, 1,024 16-word state
    # bundles, and room for descriptors. The unused row map alone would
    # have added 8*N bytes to the reservation.
    var page = Int(external_call["getpagesize", Int32]())
    region._plan._device_memory_limit = 2 * page + 1024 * 16 * 4 + 512
    var obs = ArcPointer(DeviceObservation())
    region._plan._device_observation = obs
    var outcome = selection_execute(region._plan, batches)
    var result = outcome.take()
    assert_equal(result.height(), 1)
    assert_equal(result.item(0, "k").int32(), Int32(3))
    assert_equal(result.item(0, "total").int64(), Int64(3 * N))
    assert_equal(result.item(0, "present").int64(), Int64(N))
    assert_equal(obs[].upload_bytes.load(), Int64(64))
    assert_equal(obs[].completed_launches.load(), Int64(1))
