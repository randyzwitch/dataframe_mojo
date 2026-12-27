# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)


# requires: metal
def test_metal_int32_list_extrema_nulls_ties_empty_and_arrays() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows: List[Series] = [
        Series("item", Column[Int32]([8, 2, 2])),
        Series("item", Column[Int32](List[Int32]())),
        Series("item", Column[Int32]([5, 7])),
        Series("item", Column[Int32]([0, 0], [False, False])),
        Series("item", Column[Int32]([-4, 9, -4])),
    ]
    var lists = Series(
        "x",
        ListColumn.from_lists(
            rows,
            DataType.INT32,
            [True, True, False, True, True],
        ),
    )
    var frame = DataFrame([lists^])
    var expressions = [
        col("x").list().min().alias("min"),
        col("x").list().max().alias("max"),
        col("x").list().arg_min().alias("arg_min"),
        col("x").list().arg_max().alias("arg_max"),
    ]
    var names = ["min", "max", "arg_min", "arg_max"]
    for i in range(len(expressions)):
        var query = frame.lazy().select(expressions[i])
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_equal(actual.item(0, names[i]).is_null(), False)
        assert_equal(actual.item(1, names[i]).is_null(), True)
        assert_equal(actual.item(2, names[i]).is_null(), True)
        assert_equal(actual.item(3, names[i]).is_null(), True)
        assert_equal(actual.item(4, names[i]).is_null(), False)
        if names[i] == "min":
            assert_equal(actual.item(0, names[i]).int32(), Int32(2))
            assert_equal(actual.item(4, names[i]).int32(), Int32(-4))
        elif names[i] == "max":
            assert_equal(actual.item(0, names[i]).int32(), Int32(8))
            assert_equal(actual.item(4, names[i]).int32(), Int32(9))
        elif names[i] == "arg_min":
            assert_equal(actual.item(0, names[i]).uint32(), UInt32(1))
            assert_equal(actual.item(4, names[i]).uint32(), UInt32(0))
        else:
            assert_equal(actual.item(0, names[i]).uint32(), UInt32(0))
            assert_equal(actual.item(4, names[i]).uint32(), UInt32(1))

    var fixed_rows: List[Series] = [
        Series("item", Column[Int32]([8, 2, 2])),
        Series("item", Column[Int32]([5, 7, 6])),
        Series("item", Column[Int32]([1, 1, 9])),
    ]
    var fixed = Series(
        "a",
        ListColumn.from_lists(fixed_rows, DataType.INT32, [True, False, True]),
    ).cast(DataType.array(DataType.INT32, 3))
    var fixed_frame = DataFrame([fixed^])
    for expr in [
        col("a").arr().min().alias("minimum"),
        col("a").arr().arg_max().alias("position"),
    ]:
        var query = fixed_frame.lazy().select(expr)
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_int32_list_extrema_splits_large_child_scans() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows = List[Series]()
    for row in range(3300):
        var values = List[Int32]()
        for item in range(20):
            values.append(Int32((row + item) % 13))
        rows.append(Series("item", Column[Int32](values^)))
    var frame = DataFrame(
        [Series("x", ListColumn.from_lists(rows, DataType.INT32))]
    )
    var query = frame.lazy().select(col("x").list().arg_min().alias("arg_min"))
    var observation = ArcPointer(DeviceObservation())
    query._plan._device_observation = observation
    var actual = execute_list_position(query)[0].copy()
    assert_true(observation[].completed_launches.load() > 1)
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_equal(actual.item(0, "arg_min").uint32(), UInt32(0))
    assert_equal(actual.item(3299, "arg_min").uint32(), UInt32(3))

    var bounded = frame.lazy().select(
        col("x").list().arg_min().alias("arg_min")
    )
    observation = ArcPointer(DeviceObservation())
    bounded._plan._device_observation = observation
    bounded._plan._device_memory_limit = 16384
    assert_true(execute_list_position(bounded)[0].equals(actual))
    assert_true(observation[].peak_reserved_bytes.load() <= 16384)
    var reject = frame.lazy().select(col("x").list().max())
    observation = ArcPointer(DeviceObservation())
    reject._plan._device_observation = observation
    reject._plan._device_memory_limit = 64
    with assert_raises(contains="budget"):
        _ = execute_list_position(reject)
    assert_equal(observation[].launches.load(), Int64(0))
