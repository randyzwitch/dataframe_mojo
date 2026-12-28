# contract-group: execution.backends
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    ListColumn,
    Series,
    col,
)
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)


# requires: metal
def test_metal_float_contains() raises:
    from tests.support.metal_outcomes import require_metal
    from std.memory import bitcast

    var runtime = require_metal()
    var nan = bitcast[DType.float64](UInt64(0x7FF8000000000001))
    var rows: List[Series] = [
        Series("item", Column[Float64]([-0.0, nan])),
        Series("item", Column[Float64]([1.5, 0.0], [True, False])),
        Series("item", Column[Float64]([1.5, 0.0])),
    ]
    var source = Series(
        "x", ListColumn.from_lists(rows, DataType.FLOAT64, [True, True, False])
    )
    for arrays in [False, True]:
        var data = source.copy()
        if arrays:
            data = source.cast(DataType.array(DataType.FLOAT64, 2))
        var frame = DataFrame([data^])
        for target in [Float64(0), Float64(1.5), nan]:
            var expr = col("x").list().contains(target)
            if arrays:
                expr = col("x").arr().contains(target)
            var query = frame.lazy().select(expr.alias("has"))
            assert_true(Bool(plan_list_position(query)))
            var direct = execute_list_position(query)[0].copy()
            assert_equal(direct.item(0, "has").bool(), target == 0)
            assert_equal(direct.item(1, "has").bool(), target == 1.5)
            assert_true(direct.item(2, "has").is_null())
            var expected = query.collect(engine="cpu")
            assert_true(direct.equals(expected))
            var routed = query.profile(accelerator=runtime)
            assert_true(routed[0].equals(expected))
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
            assert_true(query.profile(engine="auto")[0].equals(expected))
            var limited = query.copy()
            limited._plan._device_memory_limit = 1
            var refused = False
            try:
                _ = execute_list_position(limited)
            except:
                refused = True
            assert_true(refused)
        var blank = frame.slice(0, 0)
        var empty = blank.lazy().select(
            col("x")
            .arr()
            .contains(Float64(0))
            .alias("has") if arrays else col("x")
            .list()
            .contains(Float64(0))
            .alias("has")
        )
        assert_true(
            execute_list_position(empty)[0].column("has").dtype()
            == DataType.BOOL
        )


def test_metal_float_contains_declines_other_children() raises:
    var rows: List[Series] = [Series("item", Column[Int32]([1]))]
    var frame = DataFrame(
        [Series("x", ListColumn.from_lists(rows, DataType.INT32, [True]))]
    )
    var query = frame.lazy().select(col("x").list().contains(Float64(1)))
    assert_true(not Bool(plan_list_position(query)))
