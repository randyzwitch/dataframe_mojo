"""Direct integer means over dictionary keys share wide sums and valid counts."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from dataframe_metal.dictionary_group import (
    execute_dictionary_group,
    plan_dictionary_group,
)
from .test_metal_dictionary_group import _coded_key


def test_dictionary_integer_means_share_state_and_preserve_precision() raises:
    for domain in [4, 300]:
        var labels = List[String]()
        for i in range(domain):
            labels.append("k" + String(i))
        var key = _coded_key(
            "a",
            labels,
            [1, 2, 1, 0, 3, 0, 1, 2],
            [True, True, True, False, True, False, True, True],
        )
        var other = _coded_key(
            "b",
            labels,
            [1, 0, 1, 2, 1, 2, 1, 0],
            List[Bool](length=8, fill=True),
        )
        var first = Series(
            "v", Column[Int64]([0, Int64.MAX, Int64.MAX, 2, Int64.MIN])
        )
        var second = Series(
            "v",
            Column[Int64](
                [0, 0, Int64.MIN, Int64.MIN, Int64.MAX],
                [True, False, True, True, True],
            ),
        )
        var frame = DataFrame(
            [
                key^,
                other^,
                Series._from_chunks([first.slice(1, 4), second.slice(1, 4)]),
                Series("n", Column[Int32]([3, Int32.MAX, 3, -5, -9, -7, 9, 4])),
                Series("f", Column[Float32](List[Float32](length=8, fill=1))),
            ]
        )
        var key_sets: List[List[String]] = [["a"], ["a", "b"]]
        for keys in key_sets:
            var grouped = frame.lazy().group_by(keys, maintain_order=True)
            assert_false(
                Bool(plan_dictionary_group(grouped.agg([col("f").mean()])))
            )
            var only = grouped.agg([col("v").mean().alias("avg")])
            var mixed = grouped.agg(
                [
                    col("v").mean().alias("avg"),
                    col("n").sum(min_count=3).alias("total"),
                    col("v").sum(min_count=3).alias("wide_total"),
                    col("v").count().alias("valid"),
                    col("n").mean().alias("avg32"),
                    col("v").mean().alias("again"),
                    col("a").len().alias("rows"),
                ]
            )
            for query in [only.copy(), mixed.copy()]:
                var selected = plan_dictionary_group(query)
                assert_true(Bool(selected))
                assert_equal(
                    selected.value().dense_dictionary(frame.height()),
                    domain == 4 or len(keys) == 1,
                )
                comptime if METAL_TARGET:
                    var expected = query.collect(engine="cpu")
                    var averages = expected.column("avg")
                    assert_equal(averages.dtype(), DataType.FLOAT64)
                    assert_equal(averages.get(0).float64(), Float64(1) / 3)
                    assert_equal(averages.get(1).float64(), Float64(Int64.MAX))
                    assert_equal(averages.get(2).float64(), Float64(Int64.MIN))
                    assert_true(averages.get(3).is_null())
                    for wrap in [False, True]:
                        var observation = ArcPointer(DeviceObservation())
                        var forced = query.copy()
                        forced._plan._device_observation = observation
                        var actual = execute_dictionary_group(
                            forced, selected.value(), wrap
                        )
                        assert_true(actual[0].equals(expected))
                        assert_true(observation[].completed_launches.load() > 0)
                        if wrap:
                            assert_equal(
                                observation[].upload_bytes.load(), Int64(0)
                            )
                            assert_equal(
                                observation[].download_bytes.load(), Int64(0)
                            )
            comptime if METAL_TARGET:
                var overflow = grouped.agg(
                    [col("v").mean().alias("avg"), col("v").sum().alias("s")]
                )
                with assert_raises(contains="int64 expression sum overflow"):
                    _ = execute_dictionary_group(
                        overflow, plan_dictionary_group(overflow).value(), True
                    )


def test_dictionary_integer_mean_empty_schema() raises:
    var frame = DataFrame(
        [
            _coded_key("k", ["one"], List[UInt32](), List[Bool]()),
            Series("v", Column[Int32](List[Int32]())),
        ]
    )
    var query = frame.lazy().group_by("k").agg([col("v").mean().alias("avg")])
    var matched = plan_dictionary_group(query)
    assert_true(Bool(matched))
    comptime if METAL_TARGET:
        var actual = execute_dictionary_group(query, matched.value(), True)
        assert_true(actual[0].equals(query.collect(engine="cpu")))
        assert_equal(actual[0].column("avg").dtype(), DataType.FLOAT64)
        assert_equal(actual[0].height(), 0)
