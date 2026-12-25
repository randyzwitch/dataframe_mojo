# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, Series, StringColumn, col
from dataframe_metal.text_lengths import execute_text_length, plan_text_length


# requires: metal
def test_metal_text_length_codepoints_bytes_alias_and_null_slice() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "text",
        StringColumn(
            ["ignore", "", "a", "é", "🙂", "aé🙂"],
            [True, True, True, True, True, False],
        ),
    ).slice(1, 5)
    var frame = DataFrame(
        [Series._from_chunks([source.slice(0, 2), source.slice(2, 3)])]
    )
    var chars_query = frame.lazy().select(
        col("text").str().len_chars().alias("characters")
    )
    var bytes_query = frame.lazy().select(
        col("text").str().len_bytes().alias("bytes")
    )
    assert_true(Bool(plan_text_length(chars_query)))
    assert_true(Bool(plan_text_length(bytes_query)))
    var obs = ArcPointer(DeviceObservation())
    bytes_query._plan._device_observation = obs
    var chars = execute_text_length(chars_query)[0].copy()
    var bytes = execute_text_length(bytes_query)[0].copy()
    assert_true(chars.equals(chars_query.collect(engine="cpu")))
    assert_true(bytes.equals(bytes_query.collect(engine="cpu")))
    assert_equal(obs[].completed_launches.load(), Int64(2))
    assert_equal(obs[].upload_bytes.load(), Int64(7 * 8))

    chars_query._plan._device_memory_limit = 48
    var bounded_observation = ArcPointer(DeviceObservation())
    chars_query._plan._device_observation = bounded_observation
    var bounded = execute_text_length(chars_query)[0].copy()
    assert_true(bounded.equals(chars))
    assert_true(bounded_observation[].peak_reserved_bytes.load() <= 48)
    assert_true(bounded.equals(chars_query.collect(engine="cpu")))
    assert_true(bounded_observation[].completed_launches.load() > 2)
    var valid: List[Bool] = [True, True, True, True, False]
    assert_true(
        chars.column("characters").equals(
            Series("characters", Column[Int64]([0, 1, 1, 1, 0], valid))
        )
    )
    assert_true(
        bytes.column("bytes").equals(
            Series("bytes", Column[Int64]([0, 1, 2, 4, 0], valid))
        )
    )
    chars_query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_text_length(chars_query)


# requires: metal
def test_metal_binary_size_bytes_preserves_dtype_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var binary = StringColumn.from_bytes(
        [[0, 255, 65], [], [128, 129], [1, 2, 3, 4]],
        [True, True, False, True],
    )
    var frame = DataFrame(
        [Series("payload", binary^).with_dtype(DataType.BINARY)]
    )
    var query = frame.lazy().select(
        col("payload").bin().size("b").alias("nbytes")
    )
    assert_true(Bool(plan_text_length(query)))
    var actual = execute_text_length(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(actual.column("nbytes").dtype() == DataType.UINT32)
    assert_true(
        actual.column("nbytes").equals(
            Series(
                "nbytes",
                Column[UInt32]([3, 0, 0, 4], [True, True, False, True]),
            )
        )
    )
    assert_true(
        not plan_text_length(
            frame.lazy().select(col("payload").bin().size("kb"))
        )
    )


# requires: metal
def test_metal_binary_get_sliced_windows_signed_indices_and_bounds() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var binary = StringColumn.from_bytes(
        [[17], [0, 255, 65], [], [128, 129], [], [255], [42]],
        [True, True, False, True, True, True, True],
    )
    var source = Series("payload", binary^).with_dtype(DataType.BINARY)
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 3), source.slice(4, 2)])]
    )
    for index in [0, 1, 3, -1, -2, -3, Int.min, Int.max]:
        var query = frame.lazy().select(
            col("payload").bin().get(index, null_on_oob=True).alias("byte")
        )
        assert_true(Bool(plan_text_length(query)))
        query._plan._device_memory_limit = 40
        var observation = ArcPointer(DeviceObservation())
        query._plan._device_observation = observation
        var result = execute_text_length(query)[0].copy()
        assert_true(result.column("byte").dtype() == DataType.UINT8)
        assert_true(result.equals(query.collect(engine="cpu")))
        assert_equal(observation[].completed_launches.load(), Int64(5))
        assert_true(observation[].peak_reserved_bytes.load() <= 40)

    # An empty null row must not fault, while a valid empty row must.
    var strict = (
        frame.slice(0, 3)
        .lazy()
        .select(col("payload").bin().get(-1).alias("last"))
    )
    var last = execute_text_length(strict)[0].copy()
    assert_true(last.equals(strict.collect(engine="cpu")))
    assert_true(
        last.column("last").equals(
            Series("last", Column[UInt8]([65, 0, 129], [True, False, True]))
        )
    )
    var fault = frame.lazy().select(col("payload").bin().get(0))
    with assert_raises(contains="bin.get index is out of bounds"):
        _ = execute_text_length(fault)
    with assert_raises(contains="bin.get index is out of bounds"):
        _ = fault.collect(engine="cpu")
    fault._plan._device_memory_limit = 34
    var rejected = ArcPointer(DeviceObservation())
    fault._plan._device_observation = rejected
    with assert_raises(contains="budget"):
        _ = execute_text_length(fault)
    assert_equal(rejected[].completed_launches.load(), Int64(0))
