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
    var routed = chars_query.profile(accelerator=require_metal())
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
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
