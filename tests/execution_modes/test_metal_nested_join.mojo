"""Nested UTF-8 joins preserve nulls, slices and empty elements."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false, assert_raises
from dataframe import DataFrame, DataType, ListColumn, Series, StringColumn, col
from dataframe_metal.nested_join import execute_nested_join
from dataframe_metal.nested_join_plan import plan_nested_join
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_nested_join() raises:
    var runtime = require_metal()
    var rows: List[Series] = [
        Series("item", StringColumn(["ignore", "prefix", "row"])),
        Series("item", StringColumn(["", "null", "é"], [True, False, True])),
        Series("item", StringColumn(["🙂", "", "x"])),
        Series("item", StringColumn(["a", "b", "c"])),
        Series("item", StringColumn(List[String]())),
        Series("item", StringColumn(["null"], [False])),
    ]
    var source = Series(
        "xs",
        ListColumn.from_lists(
            rows, DataType.STRING, [True, True, True, False, True, True]
        ),
    )
    var frame = DataFrame([source.slice(1, 5)])
    var array = DataFrame(
        [source.slice(1, 3).cast(DataType.array(DataType.STRING, 3))]
    )
    for skip in [True, False]:
        for query in [
            frame.lazy().select(
                col("xs").list().join("🍎", skip).alias("joined")
            ),
            array.lazy().select(col("xs").arr().join("", skip).alias("joined")),
        ]:
            assert_true(Bool(plan_nested_join(query)))
            var expected = query.collect(engine="cpu")
            var actual = execute_nested_join(query)[0].copy()
            assert_true(actual.equals(expected))
            var profile = query.profile(accelerator=runtime)
            assert_true(profile[0].equals(expected))
            ref report = profile[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
            var tiny = query.copy()
            tiny._plan._device_memory_limit = 1
            with assert_raises(contains="budget"):
                _ = execute_nested_join(tiny)
    var empty = DataFrame([source.slice(0, 0)])
    var query = empty.lazy().select(col("xs").list().join(","))
    assert_true(
        query.collect(accelerator=runtime).equals(query.collect(engine="cpu"))
    )
    var wide = String("x") * 257
    var fallback = frame.lazy().select(col("xs").list().join(wide))
    assert_false(Bool(plan_nested_join(fallback)))
    assert_true(fallback.collect().equals(fallback.collect(engine="cpu")))
