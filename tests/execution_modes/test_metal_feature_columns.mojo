"""Mixed features use their original sources and reject partial coverage."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_false
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    StringColumn,
    col,
)
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.feature_columns import supports_features, execute_features


# requires: metal
def test_metal_mixed_feature_columns_read_original_fields() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x", Column[Float32]([1, 4, 9, 16], [True, True, False, True])
            ),
            Series(
                "s",
                StringColumn(
                    ["é", "a", "hello", ""], [True, False, True, True]
                ),
            ),
            Series("day", Column[Int64]([0, 1, 2, 3])).with_dtype(
                DataType.DATE
            ),
        ]
    )
    var features: List[Expr] = [
        col("x").sqrt().alias("x"),
        col("s").str().len_bytes().alias("size"),
        col("x").alias("original"),
        col("day").dt().year().alias("year"),
        col("s").str().starts_with("h").alias("flag"),
    ]
    for query in [
        frame.lazy().select_exprs(features),
        frame.lazy().with_columns(features),
    ]:
        assert_true(supports_features(query))
        var observed = ArcPointer(DeviceObservation())
        var q = query.copy()
        q._plan._device_observation = observed
        var actual = execute_features(q, False)[0].copy()
        assert_true(observed[].completed_launches.load() >= 4)
        assert_equal(actual.item(3, "x").float32(), Float32(4))
        assert_equal(actual.item(3, "original").float32(), Float32(16))
        assert_true(actual.item(2, "x").is_null())
        assert_true(actual.item(1, "size").is_null())
        assert_equal(actual.item(0, "size").int64(), Int64(2))
        assert_true(actual.item(2, "flag").bool())
        assert_equal(actual.item(0, "year").int64(), Int64(1970))
        var cpu = query.collect(engine="cpu")
        assert_true(actual.equals(cpu))
        var profiled = query.profile(accelerator=runtime)
        assert_true(profiled[0].equals(cpu))
        ref report = profiled[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 4)
    assert_false(
        supports_features(frame.lazy().select_exprs([col("x"), col("s")]))
    )
    assert_false(
        supports_features(
            frame.lazy().select_exprs([col("x").sqrt(), col("x").exp()])
        )
    )
    assert_false(
        supports_features(
            frame.lazy().select_exprs([col("x").sqrt(), col("day").count()])
        )
    )
    assert_false(
        supports_features(
            frame.lazy().select_exprs(
                [col("x").sqrt(), col("s").str().contains(".*")]
            )
        )
    )
