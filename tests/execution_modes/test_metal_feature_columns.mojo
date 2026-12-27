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
    for pattern in [".*", "^(é|h).*"]:
        var query = frame.lazy().select_exprs(
            [col("x").sqrt(), col("s").str().contains(pattern)]
        )
        assert_true(supports_features(query))
        var profile = query.profile(accelerator=runtime)
        assert_true(profile[0].equals(query.collect(engine="cpu")))
        var last = profile[1].height() - 1
        assert_equal(profile[1].item(last, "result_device").string(), "metal")
        assert_true(
            profile[1].item(last, "gpu_completed_launches").int64() >= 2
        )
    assert_false(
        supports_features(
            frame.lazy().select_exprs(
                [col("x").sqrt(), col("s").str().contains("(ab){40}")]
            )
        )
    )


# requires: metal
def test_metal_float64_siblings_preserve_input_and_budget() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()

    var runtime = MetalRuntime(memory_limit_bytes=256)
    var source = Series(
        "x",
        Column[Float64]([0.5, -2, 3, 4, 5], [True, True, False, True, True]),
    )
    var frame = DataFrame(
        [
            Series._from_chunks([source.slice(0, 2), source.slice(2, 3)]),
            Series(
                "y",
                Column[Float64](
                    [2, 3, 4, 5, 6], [True, False, True, True, True]
                ),
            ),
            Series("name", StringColumn(["ABC", "İ", "έ", "雪", ""])),
        ]
    )
    var x = col("x")
    var y = col("y")
    var features: List[Expr] = [
        (x + y).alias("x"),
        x.alias("original"),
        (x * y).alias("product"),
        ((x + y) > 0).alias("positive"),
        x.cast(DataType.FLOAT32).alias("f"),
        col("name").str().to_lowercase().alias("label"),
    ]
    for query in [
        frame.lazy().select_exprs(features),
        frame.lazy().with_columns(features),
    ]:
        assert_true(supports_features(query))
        var q = query.copy()
        q._plan._device_memory_limit = 256
        var cpu = q.collect(engine="cpu")
        var direct = execute_features(q, False)[0].copy()
        assert_true(direct.equals(cpu))
        assert_equal(direct.item(0, "original").float64(), Float64(0.5))
        assert_equal(direct.item(0, "product").float64(), Float64(1))
        assert_true(direct.item(1, "x").is_null())
        assert_false(direct.item(1, "f").is_null())
        var observed = q.profile(accelerator=runtime)
        assert_true(observed[0].equals(cpu))
        var last = observed[1].height() - 1
        assert_equal(observed[1].item(last, "result_device").string(), "metal")
        assert_true(
            observed[1].item(last, "gpu_completed_launches").int64() >= 5
        )
    assert_false(
        supports_features(
            frame.lazy().with_columns(
                [(x + y).alias("sum"), (x + y).log().alias("log_sum")]
            )
        )
    )
