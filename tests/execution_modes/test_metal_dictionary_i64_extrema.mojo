"""Coherent signed Int64 dictionary extrema across ordered GPU dispatches."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe.expr import MIN
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from dataframe_metal.dictionary_group import (
    execute_dictionary_group,
    plan_dictionary_group,
)
from dataframe_metal.dictionary_pair_reduce import execute_dictionary_sum
from dataframe_metal.dictionary_projection import project_dictionary
from dataframe_metal.group_layout import GENERAL_GROUP_LIMIT
from dataframe_metal.multi_plan import ReductionOutput
from .test_metal_dictionary_group import _coded_key
from .test_metal_sparse_dictionary_capacity import _capacity_chunk


def test_dictionary_i64_extrema_cross_word_ties_and_independent_spans() raises:
    var unit = Int64(1) << 32
    var data: List[Int64] = [
        2 * unit + 9,
        unit - 1,
        2 * unit + 3,
        -3 * unit + 7,
        -3 * unit + 2,
        -unit,
        Int64.MIN,
        Int64.MAX,
        Int64.MAX,
        0,
        Int64.MIN,
        15,
    ]
    # Winners for key 0 sit in different spans. Its largest unsigned low
    # word belongs to a losing high word for both min and max.
    var head = Series(
        "v", Column[Int64]([41, data[0], data[1], data[2], data[3]])
    )
    var mid = Series(
        "v", Column[Int64]([41, 42, data[4], data[5], data[6], data[7]])
    )
    var tail = Series(
        "v",
        Column[Int64](
            [41, data[8], data[9], data[10], data[11]],
            [True, True, False, True, False],
        ),
    )
    var values = Series._from_chunks(
        [head.slice(1, 4), mid.slice(2, 4), tail.slice(1, 4)]
    )
    var aux = Series(
        "w",
        Column[Int64](
            [0, 1, 2, -2, 4, 5, -1, 7, 8, -9, 10, 11, 12],
            [
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                False,
                True,
                True,
                True,
                True,
                True,
            ],
        ),
    )
    for domain in [5, 300]:
        var labels = List[String]()
        for i in range(domain):
            labels.append("k" + String(i))
        var key = _coded_key(
            "a",
            labels,
            [0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 4, 3],
            [
                True,
                True,
                True,
                True,
                True,
                True,
                False,
                False,
                True,
                True,
                True,
                True,
            ],
        )
        var other = _coded_key(
            "b",
            labels,
            [0, 0, 0, 0, 0, 0, 1, 1, 2, 3, 4, 3],
            [
                True,
                True,
                True,
                True,
                True,
                True,
                False,
                False,
                True,
                True,
                True,
                True,
            ],
        )
        var frame = DataFrame(
            [
                key^,
                other^,
                values.copy(),
                aux.slice(1, 12),
                Series(
                    "x",
                    Column[Int32]([1, -1, 3, -4, 5, 6, 7, 8, 9, 10, 11, 12]),
                ),
            ]
        )
        var domains: List[List[String]] = [["a"], ["a", "b"]]
        for keys in domains:
            var grouped = frame.lazy().group_by(keys, maintain_order=True)
            for query in [
                grouped.agg([col("v").min().alias("lo")]),
                grouped.agg([col("v").max().alias("hi")]),
                grouped.agg(
                    [
                        col("v").min().alias("lo"),
                        col("v").max().alias("hi"),
                        col("w").max().alias("w_hi"),
                        col("w").sum().alias("w_sum"),
                        col("v").min().alias("lo_again"),
                        col("x").min().alias("x_lo"),
                        col("v").count().alias("n"),
                        col("a").len().alias("rows"),
                    ]
                ),
            ]:
                var plan = plan_dictionary_group(query)
                assert_true(Bool(plan))
                assert_equal(
                    plan.value().dense_dictionary(frame.height()),
                    len(keys) == 1 or domain == 5,
                )
                comptime if METAL_TARGET:
                    var expected = query.collect(engine="cpu")
                    for wrap in [False, True]:
                        var obs = ArcPointer(DeviceObservation())
                        var forced = query.copy()
                        forced._plan._device_observation = obs
                        var result = execute_dictionary_group(
                            forced, plan.value(), wrap
                        )
                        assert_true(result[0].equals(expected))
                        var output = result[0]._columns[len(keys)].copy()
                        var min_first = output.name() == "lo"
                        assert_equal(output.dtype(), DataType.INT64)
                        assert_equal(
                            output.get(0).int64(),
                            -3 * unit + 2 if min_first else 2 * unit + 9,
                        )
                        assert_equal(
                            output.get(1).int64(),
                            Int64.MIN if min_first else Int64.MAX,
                        )
                        assert_equal(output.get(2).int64(), Int64.MAX)
                        assert_true(output.get(3).is_null())
                        assert_equal(output.get(4).int64(), Int64.MIN)
                        assert_true(obs[].completed_launches.load() >= 2)
                        if wrap:
                            assert_equal(obs[].upload_bytes.load(), Int64(0))
                            assert_equal(obs[].download_bytes.load(), Int64(0))


# requires: metal
def test_dictionary_i64_extrema_capacity_including_null_tuple() raises:
    comptime if METAL_TARGET:
        var frame = _capacity_chunk(False).vstack(_capacity_chunk(True))
        var keys: List[String] = ["a", "b"]
        var query = (
            frame.lazy()
            .group_by(keys, maintain_order=True)
            .agg(
                [col("delta").min().alias("lo"), col("delta").max().alias("hi")]
            )
        )
        var plan = project_dictionary(keys, frame, query._plan._nodes[1].exprs)
        var output = ReductionOutput(0, "lo", MIN, 0)
        var result = execute_dictionary_sum[False, True, True](
            frame, output, None, 256, 256, True, plan.copy()
        )
        assert_equal(result[0].height(), GENERAL_GROUP_LIMIT)
        assert_true(result[0].equals(query.collect(engine="cpu")))
        var extra = DataFrame(
            [
                Series("a", Column[Int32]([255])),
                Series("b", Column[Int32]([255])),
                Series("delta", Column[Int64]([17])),
            ]
        )
        with assert_raises(contains="grouped reduction exceeded 65536 groups"):
            _ = execute_dictionary_sum[False, True, True](
                frame.vstack(extra), output, None, 256, 256, True, plan^
            )


def test_dictionary_i64_extrema_empty_schema() raises:
    var frame = DataFrame(
        [
            _coded_key("k", ["a"], List[UInt32](), List[Bool]()),
            Series("v", Column[Int64](List[Int64]())),
        ]
    )
    var query = (
        frame.lazy()
        .group_by("k")
        .agg([col("v").min().alias("lo"), col("v").max().alias("hi")])
    )
    var plan = plan_dictionary_group(query)
    assert_true(Bool(plan))
    comptime if METAL_TARGET:
        var result = execute_dictionary_group(query, plan.value(), True)
        assert_true(result[0].equals(query.collect(engine="cpu")))
        assert_equal(result[0].column("lo").dtype(), DataType.INT64)
        assert_equal(result[0].column("hi").dtype(), DataType.INT64)
