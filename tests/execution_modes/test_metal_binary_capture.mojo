"""Calibration charges resident joins as one sink and records only completed device work."""
# contract-group: execution.lifecycle
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Series, col
from dataframe.planning.device_placement import plan_pipeline_cuts
from dataframe_metal.calibration import pipeline_key
from dataframe_metal.calibration_capture import _direct_sample, capture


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
