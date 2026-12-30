"""Float32 sums and numeric value programs over dictionary string keys."""
# contract-group: execution.backends
from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import Column, DataFrame, LazyFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from dataframe_metal.dictionary_group import plan_dictionary_group
from dataframe_metal.dictionary_numeric import (
    execute_dictionary_numeric,
    plan_dictionary_numeric,
)
from .test_metal_dictionary_group import _coded_key


def _mixed() raises -> DataFrame:
    var left = _coded_key("k", ["a", "b"], [1, 0, 0], [True, False, True])
    var right = _coded_key("k", ["b", "a"], [0, 1, 1], [True, False, True])
    var k = Series._from_chunks([left^, right^])
    return DataFrame(
        [
            k^,
            _coded_key(
                "j",
                ["x", "y"],
                [0, 1, 0, 0, 1, 0],
                [True, True, False, True, True, False],
            ),
            Series(
                "v",
                Column[Float32](
                    [0.25, 3, -1, 1.25, 9, -2],
                    [True, False, True, True, False, True],
                ),
            ),
            Series("w", Column[Int64]([1, 7, -2, -2, 2, 3])),
        ]
    )


def _verify(query: LazyFrame) raises:
    var plan = plan_dictionary_numeric(query)
    assert_true(Bool(plan))
    assert_false(Bool(plan_dictionary_group(query)))
    assert_true(plan.value().identity().startswith("dictionary_numeric:v1:"))
    comptime if METAL_TARGET:
        var cpu = query.collect(engine="cpu")
        for wrap in [False, True]:
            var observed = query.copy()
            var stats = ArcPointer(DeviceObservation())
            observed._plan._device_observation = stats
            var result = execute_dictionary_numeric(
                observed, plan.value(), wrap
            )
            assert_true(result[0].equals(cpu))
            assert_true(stats[].completed_launches.load() > 0)


def test_dictionary_numeric_direct_derived_nulls_order_and_local_codes() raises:
    var frame = _mixed()
    var variants: List[List[String]] = [["k"], ["k", "j"]]
    for keys in variants:
        var grouped = frame.lazy().group_by(keys, maintain_order=True)
        _verify(grouped.agg(col("k").null_count().alias("missing_key")))
        _verify(
            grouped.agg(
                [
                    col("v").null_count().alias("missing_value"),
                    col("k").null_count().alias("missing_key"),
                    col("k").count().alias("valid_key"),
                    col("v").len().alias("n"),
                ]
            )
        )
        _verify(
            grouped.agg(
                [
                    col("v").sum().alias("sum"),
                    col("v").sum(min_count=2).alias("two"),
                    col("v").mean().alias("avg"),
                    col("k").count().alias("valid_k"),
                    col("k").len().alias("rows"),
                ]
            )
        )
        var expr = (col("w") + 1) * 2
        var f = col("v") * 0.5
        _verify(
            frame.lazy()
            .filter(col("w") > 1)
            .group_by(keys, maintain_order=True)
            .agg(
                [
                    expr.sum().alias("net"),
                    expr.mean().alias("avg"),
                    f.sum().alias("half_sum"),
                    f.mean().alias("half_avg"),
                    f.count().alias("present"),
                    f.max().alias("peak"),
                ]
            )
        )
    var invalid = frame.lazy().group_by("k").agg((col("k") + 1).sum())
    assert_false(Bool(plan_dictionary_numeric(invalid)))
    var bad_filter = (
        frame.lazy().filter(col("k") > 0).group_by("k").agg(col("v").mean())
    )
    assert_false(Bool(plan_dictionary_numeric(bad_filter)))


# requires: metal
def test_dictionary_numeric_replays_original_float_and_checked_expression_faults() raises:
    from tests.support.metal_outcomes import require_metal, same_outcome

    var runtime = require_metal()
    for bits in [UInt32(0x7FC0_0017), UInt32(0x7F80_0000), UInt32(0x6F80_0000)]:
        var big = bitcast[DType.float32](bits)
        var frame = DataFrame(
            [
                _coded_key("k", ["q"], [0, 0, 0], [True, True, True]),
                Series("v", Column[Float32]([big, 1, -big])),
                Series("w", Column[Int32]([Int32.max, 1, 1])),
            ]
        )
        var query = frame.lazy().group_by("k").agg(col("v").mean().alias("m"))
        var plan = plan_dictionary_numeric(query)
        assert_true(Bool(plan))
        with assert_raises(contains="Mojo GPU data fault"):
            _ = execute_dictionary_numeric(query, plan.value(), True)
        var cpu = query.collect(engine="cpu").column("m").float64()
        var profiled = query.profile(accelerator=runtime)
        var reasons = profiled[1].column("fallback_reason").string()
        var adjudicated = False
        for i in range(profiled[1].height()):
            adjudicated = adjudicated or (
                reasons.is_valid(i)
                and reasons.value(i) == "data_fault_adjudication"
            )
        assert_true(adjudicated)
        var actual = profiled[0].column("m").float64()
        assert_equal(
            bitcast[DType.uint64](actual.value(0)),
            bitcast[DType.uint64](cpu.value(0)),
        )
        var checked = frame.lazy().group_by("k").agg((col("w") + 1).sum())
        same_outcome(checked)


def test_dictionary_numeric_map_budget_counts_both_copies_before_allocation() raises:
    from dataframe_metal.dictionary_numeric_metadata import (
        DICTIONARY_MAP_WORDS,
        map_word_count,
    )

    assert_equal(map_word_count(900_000_000, 0, 0), 0)
    var words = map_word_count(3, 11, DICTIONARY_MAP_WORDS)
    assert_equal(words, 14)
    var remaining = DICTIONARY_MAP_WORDS - words
    assert_equal(map_word_count(1, 2 * (remaining - 4), remaining), remaining)
    assert_equal(map_word_count(1, 2 * (remaining - 4) + 1, remaining), -1)
    assert_equal(map_word_count(Int.max, Int.max, remaining), -1)


def test_dictionary_numeric_map_rejects_before_materializing_large_code_arrays() raises:
    from dataframe_metal.dictionary_domain import (
        group_dictionary_domain,
        map_storage_bytes,
    )

    var source = _mixed().column("k")
    assert_false(Bool(group_dictionary_domain(source, map_budget=1)))
    var allowed = group_dictionary_domain(source, map_budget=4096)
    assert_true(Bool(allowed))
    assert_true(Bool(allowed.value()[1]))
    var used = map_storage_bytes(allowed.value()[1].value()[])
    assert_true(used > 0)
    assert_false(Bool(group_dictionary_domain(source, map_budget=used - 1)))
    assert_true(Bool(group_dictionary_domain(source, map_budget=used)))


def test_dictionary_numeric_packed_descriptor_and_table_boundaries() raises:
    from dataframe.storage.dictionary_domain import DictionaryCodeMap
    from dataframe_metal.dictionary_numeric_metadata import (
        map_extent_fits,
        pack_dictionary_maps,
    )

    comptime LIMIT = 1 << 30
    assert_true(map_extent_fits(LIMIT - 1, 1))
    assert_false(map_extent_fits(LIMIT - 1, 2))
    assert_false(map_extent_fits(Int.max, 1))
    var mapping = DictionaryCodeMap()
    mapping.ends = [1]
    mapping.descriptors = [(UInt64(1) << 32) | 1]
    mapping.values = [0]
    var maps: List[ArcPointer[DictionaryCodeMap]] = [
        ArcPointer(mapping^),
        ArcPointer(DictionaryCodeMap()),
    ]
    var words = List[UInt64](length=48, fill=0)
    var low = (UInt64(1) << 34) - 1
    words[12] = low
    # Even an unmapped key must be checked before allocating or changing any
    # word of the first, mapped key.
    words[13] = UInt64(1) << 34
    var capacity = words.capacity()
    with assert_raises(contains="exceeds 34 bits"):
        pack_dictionary_maps(words, maps)
    assert_equal(len(words), 48)
    assert_equal(words.capacity(), capacity)
    assert_equal(words[12], low)
    words[13] = 0
    pack_dictionary_maps(words, maps)
    assert_equal(words[12] & low, low)
    assert_equal(words[12] >> 34, UInt64(48))
    assert_equal(words[13], UInt64(0))
