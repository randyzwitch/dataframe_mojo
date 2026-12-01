"""IEEE Float32 min and max over one or two dictionary-backed keys."""
# contract-group: execution.backends
from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from dataframe_metal.dictionary_group import (
    execute_dictionary_group,
    plan_dictionary_group,
)
from .test_metal_dictionary_group import _coded_key


def _frame(domain: Int) raises -> DataFrame:
    var values: List[List[UInt32]] = [
        [0x7FC0_0001, 0x8000_0000, 0, 0x7FC0_0002],
        [0, 0x8000_0000, 0xFFC0_0012, 0x8000_0000],
        [0xFFC0_0001, 0x7FC0_0020, 0x7F80_0001, 0xFFC0_0300],
        [0, 1, 2, 3],
        [1, 0x8000_0001, 2, 0x8000_0002],
        [0x7FC0_0100, 0x7F80_0000, 0xFF80_0000, 1],
        [0x7FC0_0000, 0x4040_0000, 0xC000_0000, 0x8000_0000],
        [0x8000_0000, 0, 0x4000_0000, 0x7FC0_0123],
    ]
    var a = List[UInt32]()
    var b = List[UInt32]()
    var key_valid = List[Bool]()
    var right_valid = List[Bool]()
    var parts = List[Series]()
    var count = len(values)
    for batch in range(4):
        # Separate owners and different validity bit offsets in each span.
        var prefix = 1 + batch
        var nums = List[Float32](length=prefix, fill=0)
        var mask = List[Bool](length=prefix, fill=False)
        for g in range(count):
            a.append(UInt32(g))
            b.append(UInt32(count - 1 - g))
            key_valid.append(g != count - 1)
            right_valid.append(g != count - 1 and g != 1)
            nums.append(bitcast[DType.float32](values[g][batch]))
            mask.append(g != 3 and not (g == 0 and batch == 0))
        parts.append(
            Series("v", Column[Float32](nums^, mask)).slice(prefix, count)
        )
    var labels = List[String]()
    for i in range(domain):
        labels.append("k" + String(i))
    return DataFrame(
        [
            _coded_key("a", labels, a^, key_valid),
            _coded_key("b", labels, b^, right_valid),
            Series._from_chunks(parts),
            Series("w", Column[Int64](List[Int64](length=4 * count, fill=2))),
        ]
    )


def test_dictionary_float_extrema_ieee_results_and_aliases() raises:
    for size in [8, 300]:
        var frame = _frame(size)
        var domains: List[List[String]] = [["a"], ["a", "b"]]
        for keys in domains:
            var grouped = frame.lazy().group_by(keys, maintain_order=True)
            assert_false(
                Bool(plan_dictionary_group(grouped.agg([col("v").sum()])))
            )
            assert_false(
                Bool(plan_dictionary_group(grouped.agg([col("v").mean()])))
            )
            for query in [
                grouped.agg([col("v").min().alias("lo")]),
                grouped.agg([col("v").max().alias("hi")]),
                grouped.agg(
                    [
                        col("v").max().alias("hi"),
                        col("v").min().alias("lo"),
                        col("v").min().alias("lo_again"),
                        col("w").max().alias("wide"),
                        col("v").count().alias("n"),
                        col("a").len().alias("rows"),
                    ]
                ),
            ]:
                var plan = plan_dictionary_group(query)
                assert_true(Bool(plan))
                assert_equal(
                    plan.value().dense_dictionary(frame.height()),
                    len(keys) == 1 or size == 8,
                )
                comptime if METAL_TARGET:
                    var cpu = query.collect(engine="cpu")
                    for wrap in [False, True]:
                        var obs = ArcPointer(DeviceObservation())
                        var observed = query.copy()
                        observed._plan._device_observation = obs
                        var actual = execute_dictionary_group(
                            observed, plan.value(), wrap
                        )
                        ref result = actual[0]
                        assert_equal(result.height(), 8)
                        for name in result.columns():
                            var column = result.column(name)
                            if column.dtype() != DataType.FLOAT32:
                                assert_true(column.equals(cpu.column(name)))
                                continue
                            var found = column.float32()
                            var want = cpu.column(name).float32()
                            for g in range(8):
                                assert_equal(found.is_null(g), want.is_null(g))
                                if not want.is_null(g):
                                    # Bitwise comparison also checks NaN canonicalization
                                    # and the sign of a tied zero.
                                    assert_equal(
                                        bitcast[DType.uint32](found.value(g)),
                                        bitcast[DType.uint32](want.value(g)),
                                    )
                            assert_equal(
                                bitcast[DType.uint32](found.value(0)),
                                UInt32(0x8000_0000),
                            )
                            assert_equal(
                                bitcast[DType.uint32](found.value(1)), UInt32(0)
                            )
                            assert_true(found.is_null(3))
                            assert_equal(
                                bitcast[DType.uint32](found.value(4)),
                                UInt32(2) if name
                                == "hi" else UInt32(0x8000_0002),
                            )
                        assert_true(obs[].completed_launches.load() > 0)
                        if wrap:
                            assert_equal(obs[].upload_bytes.load(), Int64(0))
                            assert_equal(obs[].download_bytes.load(), Int64(0))


def test_dictionary_float_extrema_empty_result_types() raises:
    var frame = DataFrame(
        [
            _coded_key("k", ["a"], List[UInt32](), List[Bool]()),
            Series("v", Column[Float32](List[Float32]())),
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
        var answer = execute_dictionary_group(query, plan.value(), True)
        assert_equal(answer[0].height(), 0)
        assert_equal(answer[0].column("lo").dtype(), DataType.FLOAT32)
        assert_equal(answer[0].column("hi").dtype(), DataType.FLOAT32)
