"""Signed Int32 extrema in fused and standalone dictionary group reductions."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from dataframe_metal.dictionary_group import (
    execute_dictionary_group,
    plan_dictionary_group,
)
from .test_metal_dictionary_group import _coded_key


def test_dictionary_extrema_signed_endpoints_nulls_aliases_and_independent_spans() raises:
    for domain in [3, 300]:
        var labels = List[String]()
        for i in range(domain):
            labels.append("k" + String(i))
        var left = _coded_key(
            "a",
            labels,
            [1, 1, 0, 0, 1, 1, 0, 2],
            [True, True, False, True, True, True, False, True],
        )
        var right = _coded_key(
            "b",
            labels,
            [0, 0, 0, 1, 0, 1, 0, 1],
            [True, True, False, True, True, True, False, True],
        )
        var head = Series(
            "v",
            Column[Int32](
                [0, Int32.MIN, Int32.MAX, 44, 21],
                [True, True, True, False, True],
            ),
        )
        var tail = Series(
            "v",
            Column[Int32](
                [0, -23, Int32.MAX, -9, Int32.MIN],
                [True, True, True, False, True],
            ),
        )
        var frame = DataFrame(
            [
                left^,
                right^,
                Series._from_chunks([head.slice(1, 4), tail.slice(1, 4)]),
                Series("w", Column[Int32]([4, 3, 2, 1, 0, -1, -2, -3])),
                Series("i64", Column[Int64](List[Int64](length=8, fill=1))),
                Series("f32", Column[Float32](List[Float32](length=8, fill=1))),
            ]
        )
        var domains: List[List[String]] = [["a"], ["a", "b"]]
        for keys in domains:
            var grouped = frame.lazy().group_by(keys, maintain_order=True)
            assert_false(
                Bool(plan_dictionary_group(grouped.agg([col("i64").min()])))
            )
            assert_false(
                Bool(plan_dictionary_group(grouped.agg([col("f32").max()])))
            )
            var fused = grouped.agg(
                [
                    col("v").max().alias("upper"),
                    col("w").min().alias("w_lower"),
                    col("v").sum(min_count=1).alias("total"),
                    col("v").min().alias("lower"),
                    col("v").count().alias("n"),
                    col("v").min().alias("lower_again"),
                    col("a").len().alias("rows"),
                ]
            )
            for query in [
                grouped.agg([col("v").min().alias("single_min")]),
                grouped.agg([col("v").max().alias("single_max")]),
                fused.copy(),
            ]:
                var matched = plan_dictionary_group(query)
                assert_true(Bool(matched))
                assert_equal(
                    matched.value().dense_dictionary(frame.height()),
                    domain == 3 or len(keys) == 1,
                )
                comptime if METAL_TARGET:
                    var expected = query.collect(engine="cpu")
                    for wrap in [False, True]:
                        var observation = ArcPointer(DeviceObservation())
                        var forced = query.copy()
                        forced._plan._device_observation = observation
                        var result = execute_dictionary_group(
                            forced, matched.value(), wrap
                        )
                        assert_true(result[0].equals(expected))
                        assert_true(observation[].completed_launches.load() > 0)
                        if wrap:
                            assert_equal(
                                observation[].upload_bytes.load(), Int64(0)
                            )
                            assert_equal(
                                observation[].download_bytes.load(), Int64(0)
                            )
                    assert_equal(
                        expected._columns[len(keys)].dtype(), DataType.INT32
                    )
                    assert_true(expected._columns[len(keys)].get(1).is_null())


def test_dictionary_extrema_empty_group_schema() raises:
    var frame = DataFrame(
        [
            _coded_key("a", ["k"], List[UInt32](), List[Bool]()),
            Series("v", Column[Int32](List[Int32]())),
        ]
    )
    var query = (
        frame.lazy()
        .group_by("a")
        .agg([col("v").min().alias("lo"), col("v").max().alias("hi")])
    )
    var matched = plan_dictionary_group(query)
    assert_true(Bool(matched))
    comptime if METAL_TARGET:
        var result = execute_dictionary_group(query, matched.value(), True)
        assert_true(result[0].equals(query.collect(engine="cpu")))
        assert_equal(result[0].column("lo").dtype(), DataType.INT32)
        assert_equal(result[0].height(), 0)
