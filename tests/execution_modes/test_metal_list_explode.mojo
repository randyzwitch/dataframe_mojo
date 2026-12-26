"""Stable Metal explosion of one directly projected list or fixed array."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.list_explode import plan_list_explode, execute_list_explode
from tests.support.metal_outcomes import require_metal


def _sliced_lists() raises -> DataFrame:
    var valid = List[Bool](length=17, fill=True)
    valid[4] = False
    valid[13] = False
    var child = Series(
        "item",
        Column[Int32](
            [99, 90, 91, 1, 2, 3, 88, 89, 4, 5, 6, 7, 8, 9, 10, 98, 97],
            valid,
        ),
    ).slice(1, 16)
    # Physical values 88 and 89 belong to the invalid fourth parent.
    var lists = ListColumn([0, 2, 5, 5, 7, 8, 14, 16], child^, [UInt8(0x77)])
    return DataFrame([Series("x", lists^).slice(1, 5)])


# requires: metal
def test_metal_explode_flags_hidden_payload_child_bits_and_alias() raises:
    var runtime = require_metal()
    var frame = _sliced_lists()
    for empty in [False, True]:
        for keep in [False, True]:
            var x = col("x")
            var expr = x.explode(empty_as_null=empty, keep_nulls=keep)
            var via_list = x.list().explode(
                empty_as_null=empty, keep_nulls=keep
            )
            for projection in [expr^, via_list^]:
                var query = frame.lazy().select(projection.alias("v"))
                assert_true(Bool(plan_list_explode(query)))
                var expected = query.collect(engine="cpu")
                for mapped in [False, True]:
                    var actual = execute_list_explode(query, mapped)[0].copy()
                    assert_true(actual.equals(expected))
                    assert_equal(actual.height(), 10 + Int(empty) + Int(keep))
                    assert_true(actual.column("v").dtype() == DataType.INT32)
                    assert_equal(
                        actual.column("v").null_count(),
                        2 + Int(empty) + Int(keep),
                    )
                    assert_equal(actual.item(0, "v").int32(), Int32(1))
                    assert_true(actual.item(1, "v").is_null())
                    assert_equal(actual.item(2, "v").int32(), Int32(3))
                    assert_equal(
                        actual.item(3 + Int(empty) + Int(keep), "v").int32(),
                        Int32(4),
                    )
                    assert_equal(
                        actual.item(actual.height() - 1, "v").int32(), Int32(10)
                    )
    var query = frame.lazy().select(col("x").list().explode().alias("flat"))
    var profile = query.profile(accelerator=runtime)
    assert_true(profile[0].equals(query.collect(engine="cpu")))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() >= 4)


# requires: metal
def test_metal_explode_array_public_and_multi_tile_prefix() raises:
    var runtime = require_metal()
    var rows = List[Series]()
    var valid = List[Bool]()
    for row in range(521):
        rows.append(
            Series(
                "item",
                Column[Int64](
                    [Int64(row), Int64.min, Int64.max],
                    [True, row % 7 != 0, True],
                ),
            )
        )
        # A long gap between contributing parents spans two scan tiles.
        valid.append(row == 0 or row > 513)
    var arrays = Series(
        "a", ListColumn.from_lists(rows, DataType.INT64, valid)
    ).cast(DataType.array(DataType.INT64, 3))
    var frame = DataFrame([arrays^])
    for keep in [True, False]:
        var query = frame.lazy().select(
            col("a").arr().explode(keep_nulls=keep).alias("items")
        )
        assert_true(Bool(plan_list_explode(query)))
        var expected = query.collect(engine="cpu")
        assert_true(execute_list_explode(query, False)[0].equals(expected))
        var profile = query.profile(accelerator=runtime)
        assert_true(profile[0].equals(expected))
        assert_true(profile[0].column("items").dtype() == DataType.INT64)
        ref report = profile[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 4)


# requires: metal
def test_metal_explode_empty_input_zero_children_and_float_payload() raises:
    _ = require_metal()
    var child = Series("item", Column[Float32]([]))
    var lists = ListColumn([0, 0, 0, 0], child^, [UInt8(5)])
    var frame = DataFrame([Series("x", lists^)])
    for view in [frame.copy(), frame.clear()]:
        for empty in [True, False]:
            for keep in [True, False]:
                var query = view.lazy().select(
                    col("x").explode(empty_as_null=empty, keep_nulls=keep)
                )
                var actual = execute_list_explode(query)[0].copy()
                assert_true(actual.equals(query.collect(engine="cpu")))
                assert_true(actual.column("x").dtype() == DataType.FLOAT32)
    var values = Series(
        "item", Column[Float32]([1.25, -2.5, 0], [True, True, False])
    )
    var data = DataFrame([Series("x", ListColumn([0, 1, 3], values^))])
    var query = data.lazy().select(col("x").explode())
    assert_true(
        execute_list_explode(query)[0].equals(query.collect(engine="cpu"))
    )


# requires: metal
def test_metal_explode_rejects_small_budget_and_unsupported_shapes() raises:
    _ = require_metal()
    var frame = _sliced_lists()
    var xs = col("x")
    var limited = frame.lazy().select(xs.explode())
    var stats = ArcPointer(DeviceObservation())
    limited._plan._device_observation = stats
    limited._plan._device_memory_limit = 16
    with assert_raises(contains="budget"):
        _ = execute_list_explode(limited, False)
    assert_equal(stats[].launches.load(), Int64(0))
    var composed = frame.lazy().select(xs.list().reverse().explode())
    assert_false(Bool(plan_list_explode(composed)))
    var multi = frame.lazy().select_exprs([xs.explode(), xs.alias("other")])
    assert_false(Bool(plan_list_explode(multi)))
    var scalar = DataFrame([Series("x", Column[Int32]([1, 2]))])
    assert_false(Bool(plan_list_explode(scalar.lazy().select(xs.explode()))))
    var doubles = Series("item", Column[Float64]([2.5]))
    var unsupported = DataFrame([Series("x", ListColumn([0, 1], doubles^))])
    assert_false(
        Bool(plan_list_explode(unsupported.lazy().select(xs.explode())))
    )
    var chunks = frame.column("x").append(frame.column("x"))
    var fragmented = DataFrame([chunks^])
    assert_false(
        Bool(plan_list_explode(fragmented.lazy().select(xs.explode())))
    )


# requires: metal
def test_metal_frame_explode_repeats_payload_in_parent_order() raises:
    from dataframe import StringColumn

    var runtime = require_metal()
    var ids = Series("id", Column[Int64]([9, 4, 3, 8, 1]))
    var frame = DataFrame(
        [
            ids.slice(0, 2).append(ids.slice(2, 3)),
            _sliced_lists().column("x"),
            Series(
                "label",
                StringColumn(
                    ["a", "empty", "null", "d", "e"],
                    [True, True, True, False, True],
                ),
            ),
        ]
    )
    for empty in [False, True]:
        for keep in [False, True]:
            var query = frame.lazy().explode(
                "x", empty_as_null=empty, keep_nulls=keep
            )
            assert_true(Bool(plan_list_explode(query)))
            var expected = query.collect(engine="cpu")
            var actual = execute_list_explode(query, False)[0].copy()
            assert_equal(actual.columns(), frame.columns())
            assert_true(actual.equals(expected))
            assert_equal(actual.height(), 10 + Int(empty) + Int(keep))
            assert_equal(actual.item(2, "id").int64(), Int64(9))
            if empty:
                assert_equal(actual.item(3, "label").string(), "empty")
            if keep:
                assert_equal(
                    actual.item(3 + Int(empty), "label").string(), "null"
                )
            assert_true(
                actual.item(actual.height() - 1, "label").string() == "e"
            )
            var profile = query.profile(accelerator=runtime)
            assert_true(profile[0].equals(expected))
            ref report = profile[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(
                report.item(last, "gpu_completed_launches").int64() >= 4
            )
            # Scan status + total, Int32 child, child validity and one
            # UInt32 parent per output, independent of the payload width.
            assert_equal(
                report.item(last, "download_bytes").int64(),
                Int64(12 + 9 * actual.height()),
            )


# requires: metal
def test_metal_frame_explode_zero_output_budget_and_declines() raises:
    _ = require_metal()
    var child = Series("item", Column[Int32]([]))
    var frame = DataFrame(
        [
            Series("x", ListColumn([0, 0, 0], child^, [UInt8(1)])),
            Series("id", Column[Int32]([1, 2])),
        ]
    )
    for source in [frame.copy(), frame.clear()]:
        var empty = source.lazy().explode(
            "x", empty_as_null=False, keep_nulls=False
        )
        assert_true(Bool(plan_list_explode(empty)))
        assert_true(
            execute_list_explode(empty)[0].equals(empty.collect(engine="cpu"))
        )
    var limited = frame.lazy().explode("x")
    limited._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_list_explode(limited)
    assert_false(Bool(plan_list_explode(frame.lazy().explode(["x", "id"]))))
    assert_false(Bool(plan_list_explode(frame.lazy().explode("id"))))
    var unrelated = frame.lazy().filter(col("id") > 1).explode("x")
    assert_false(Bool(plan_list_explode(unrelated)))
