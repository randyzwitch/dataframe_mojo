"""Frame gathers use both materialized inputs and preserve nullable payloads."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_raises
from dataframe import DataFrame, Column, Series, StringColumn
from dataframe_metal.gather_values import (
    accepts_frame_gather,
    execute_frame_gather,
)
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_frame_gather_repeated_rows_nulls_and_profile() raises:
    var frame = DataFrame(
        [
            Series(
                "a", Column[Int32]([0, 11, 12, 13], [True, True, False, True])
            ),
            Series("b", Column[Float32]([0, 1, 2, 3])),
        ]
    ).slice(1, 3)
    var picks = DataFrame(
        [
            Series(
                "i",
                Column[Int32](
                    [0, -1, 1, 0, 99, -3, 9],
                    [True, True, True, True, False, True, True],
                ),
            )
        ]
    ).slice(1, 6)
    var query = frame.lazy().gather(picks.lazy(), null_on_oob=True)
    assert_true(accepts_frame_gather(query))
    var expected = DataFrame(
        [
            Series(
                "a",
                Column[Int32](
                    [13, 0, 11, 0, 11, 0],
                    [True, False, True, False, True, False],
                ),
            ),
            Series(
                "b",
                Column[Float32](
                    [3, 2, 1, 0, 1, 0], [True, True, True, False, True, False]
                ),
            ),
        ]
    )
    assert_true(query.collect(engine="cpu").equals(expected))
    for mapped in [False, True]:
        assert_true(execute_frame_gather(query, mapped)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    assert_true(
        routed[1].item(routed[1].height() - 1, "result_device").string()
        == "metal"
    )
    var literal = frame.lazy().gather([-1, 0, 0])
    assert_true(
        literal.collect(accelerator=require_metal()).equals(
            literal.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_frame_gather_strict_and_empty_indices() raises:
    var frame = DataFrame([Series("a", Column[Int64]([5, 7]))])
    var picks = DataFrame([Series("i", Column[Int64]([1, -3, 4]))])
    var query = frame.lazy().gather(picks.lazy())
    with assert_raises(
        contains="gather index -3 is out of bounds for height 2"
    ):
        _ = execute_frame_gather(query, False)
    with assert_raises(
        contains="gather index -3 is out of bounds for height 2"
    ):
        _ = query.collect(accelerator=require_metal())
    var empty = picks.slice(0, 0)
    assert_true(
        execute_frame_gather(frame.lazy().gather(empty.lazy()))[0].equals(
            frame.slice(0, 0)
        )
    )
    var text = DataFrame([Series("v", StringColumn(["a", "b"]))])
    assert_false(accepts_frame_gather(text.lazy().gather(picks.lazy())))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_frame_gather(query, False)
