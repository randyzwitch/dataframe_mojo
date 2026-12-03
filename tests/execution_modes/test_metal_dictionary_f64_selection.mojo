"""Binary64 extrema across independently encoded dictionary string keys."""
# contract-group: execution.backends
from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.dictionary_selection import (
    execute_dictionary_selection,
    plan_dictionary_selection,
)
from tests.support.metal_outcomes import require_metal
from .test_metal_dictionary_ordered_distinct import _frame
from .test_metal_float64_selection import _chunks, _same
from .test_metal_group_keys import _check_wide_key_profile


# requires: metal
def test_metal_dictionary_f64_min_max_retains_windows_and_winner_bits() raises:
    var runtime = require_metal()
    var negzero = bitcast[DType.float64](UInt64(1) << 63)
    var nan = bitcast[DType.float64](UInt64(0x7FF8_0000_0000_00B1))
    var adjacent = bitcast[DType.float64](UInt64(0x3FF0_0000_0000_0001))
    var next_value = bitcast[DType.float64](UInt64(0x3FF0_0000_0000_0002))
    var values: List[Float64] = [
        8,
        negzero,
        adjacent,
        nan,
        0,
        1,
        8,
        nan,
        12,
        next_value,
    ]
    var valid = List[Bool](length=len(values), fill=True)
    valid[6] = False
    var frame = _frame().with_column(
        _chunks[DType.float64]("wide", values, valid, 3)
    )
    for pair in [False, True]:
        var keys: List[String] = ["k"]
        var k: List[String] = ["γ", "β", "", ""]
        var kvalid: List[Bool] = [True, True, False, True]
        var present: List[Bool] = [True, True, True, False]
        var lo: List[Float64] = [negzero, 1, 12, 0]
        var hi: List[Float64] = [negzero, next_value, 12, 0]
        if pair:
            keys.append("j")
            k.append("β")
            kvalid.append(True)
            present.append(True)
            hi[1] = adjacent
            lo.append(next_value)
            hi.append(next_value)
        var columns: List[Series] = [Series("k", Column[String](k^, kvalid))]
        if pair:
            columns.append(
                Series(
                    "j",
                    Column[String](
                        ["y", "x", "x", "", "y"],
                        [True, True, True, False, True],
                    ),
                )
            )
        columns.append(Series("lo", Column[Float64](lo^, present)))
        columns.append(Series("hi", Column[Float64](hi^, present)))
        var expected = DataFrame(columns^)
        var grouped = (
            frame.lazy()
            .filter(col("p") > 0)
            .group_by(keys, maintain_order=True)
        )
        var query = grouped.agg(
            [col("wide").min().alias("lo"), col("wide").max().alias("hi")]
        )
        var offered = plan_dictionary_selection(query)
        assert_true(Bool(offered))
        assert_true(
            ":retained_dictionary_windows:v1" in offered.value().identity()
        )
        assert_false(
            Bool(plan_dictionary_selection(grouped.agg(col("v").max())))
        )
        _same(query.collect(engine="cpu"), expected)
        for retained in [False, True]:
            var observed = query.copy()
            var stats = ArcPointer(DeviceObservation())
            observed._plan._device_observation = stats
            _same(
                execute_dictionary_selection(
                    observed, offered.value(), retained
                )[0],
                expected,
            )
            assert_true(stats[].completed_launches.load() > 0)
            assert_equal(
                stats[].completed_launches.load(), stats[].launches.load()
            )
            assert_equal(stats[].upload_bytes.load() == 0, retained)
        var prof = query.profile(accelerator=runtime)
        _same(prof[0], expected)
        _check_wide_key_profile(prof[1])
        for row in range(prof[1].height()):
            if prof[1].item(row, "operator").string().startswith("GROUP_BY "):
                assert_equal(
                    prof[1].item(row, "upload_bytes").int64(), Int64(0)
                )
