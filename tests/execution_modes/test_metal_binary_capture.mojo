"""Calibration charges resident joins as one sink and records only completed device work."""
# contract-group: execution.lifecycle
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe.planning.device_placement import plan_pipeline_cuts
from dataframe_metal.calibration import pipeline_key
from dataframe_metal.calibration_capture import _check, _direct_sample, capture


def test_metal_calibration_only_folds_the_resident_scan_child() raises:
    var probe = DataFrame([Series("k", Column[Int32]([1, 2, 3]))])
    var build = DataFrame([Series("k", Column[Int32]([1, 1]))])
    var query = probe.lazy().join(build.lazy(), on="k", how="semi")
    var optimized = query._optimized()
    var cuts = plan_pipeline_cuts(optimized._plan)
    assert_equal(len(cuts), 2)
    assert_equal(pipeline_key(query), cuts[1].key)
    var derived = build.lazy().group_by("k").agg([col("k").count().alias("n")])
    var extra = probe.lazy().join(derived, on="k", how="inner")
    with assert_raises(contains="one supported pipeline"):
        _ = pipeline_key(extra)


# requires: metal
def test_metal_calibration_empty_build_does_not_become_a_gpu_sample() raises:
    var probe = DataFrame([Series("k", Column[Int32]([1, 2, 3]))])
    var build = probe.clear()
    var query = probe.lazy().join(build.lazy(), on="k", how="anti")
    with assert_raises(contains="No completed native Metal calibration work"):
        _ = _direct_sample(query, False)
    var record = capture(query, probe, 3)
    assert_true('"status":"skipped"' in record)
    assert_true(
        '"direct_gpu":true' not in record and '"accel_ns":' not in record
    )


def test_metal_calibration_unordered_group_keys_preserve_exact_values_and_inputs() raises:
    var keys: List[Int32] = [1, 33, 1, -2]
    var key_ok: List[Bool] = [True, False, True, True]
    var sub: List[Int64] = [5, 5, 77, 5]
    var sub_ok: List[Bool] = [True, True, False, True]
    var totals: List[Int64] = [15, -8, 2, 39]
    var expected = DataFrame(
        [
            Series("g", Column[Int32](keys^, key_ok)),
            Series("j", Column[Int64](sub^, sub_ok)),
            Series("total", Column[Int64](totals^)),
        ]
    )
    var rows: List[Int] = [2, 3, 1, 0]
    var actual = expected.take(rows)
    var group_keys: List[String] = ["g", "j"]
    with assert_raises(contains="differs from independent reference"):
        _check(actual, expected)
    _check(actual, expected, group_keys)
    var incorrect: List[Int64] = [2, 39, -9, 15]
    var wrong = actual.with_column(Series("total", Column[Int64](incorrect^)))
    with assert_raises(contains="integer answer differs"):
        _check(wrong, expected, group_keys)
    assert_true(actual.equals(expected.take(rows)))
    assert_true(actual.item(0, "j").is_null())
    assert_equal(expected.item(0, "total").int64(), Int64(15))
    assert_equal(expected.item(1, "total").int64(), Int64(-8))
