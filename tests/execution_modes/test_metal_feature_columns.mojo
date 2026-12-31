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
    for pattern in [".*", "^(é|h).*", "(ab){40}", "(ab|cd){40}", "(a|cd){129}"]:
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
                [col("x").sqrt(), col("s").str().contains("(a|aa){257}")]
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


# requires: metal
def test_metal_window_features_preserve_sources_and_routing() raises:
    from std.testing import assert_raises
    from dataframe_metal.handoff import region_key
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [1, 2, 3, 4, 5, 6], [True, True, False, True, True, True]
                ),
            ),
            Series("s", StringColumn(["abc", "猫", "d", "", "a", "ab"])),
            Series("d", Column[Int64]([0, 1, 1, 2, 3, 5])).with_dtype(
                DataType.DATE
            ),
            Series("p", Column[Float64]([8, 7, 6, 5, 4, 3])),
            Series("w", Column[Float32]([1, 1, 1, 1, 1, 1])),
        ]
    )
    var x = col("x")
    var p = col("p")
    var w = col("w")
    var features: List[Expr] = [
        x.shift(1).alias("x"),
        x.alias("original"),
        x.shift(-1).alias("lead"),
        x.rolling_mean(3, 1).alias("average"),
        x.rolling_sum_by("d", "2d", "both").alias("total"),
        p.rolling_min(2, 1).alias("minimum"),
        p.rolling_rank(3, "dense", min_samples=1).alias("rank"),
        p.rolling_median_by("d", "2d").alias("median"),
        col("s").str().len_bytes().alias("bytes"),
        x.interpolate("nearest").alias("filled"),
        w.ewm_mean(alpha=0.5, adjust=False).alias("decay"),
        w.ewm_mean_by("d", "1d").alias("time_decay"),
    ]
    for query in [
        frame.lazy().select_exprs(features),
        frame.lazy().with_columns(features),
    ]:
        assert_true(supports_features(query))
        var cpu = query.collect(engine="cpu")
        var direct = execute_features(query, False)[0].copy()
        assert_true(direct.equals(cpu))
        assert_true(direct.item(0, "x").is_null())
        assert_equal(direct.item(0, "original").int32(), Int32(1))
        assert_equal(direct.item(1, "lead").is_null(), True)
        assert_equal(direct.item(1, "total").int64(), Int64(3))
        var profile = query.profile(accelerator=runtime)
        assert_true(profile[0].equals(cpu))
        var last = profile[1].height() - 1
        assert_equal(profile[1].item(last, "result_device").string(), "metal")
        assert_true(
            profile[1].item(last, "gpu_completed_launches").int64() >= 11
        )
        # An explicit runtime enforces its budget. A failed request must
        # not leave the limit or a partial output on the original query.
        with assert_raises(contains="memory budget before submission"):
            _ = query.profile(accelerator=MetalRuntime(memory_limit_bytes=1))
        var automatic = query.profile(engine="auto")
        assert_true(automatic[0].equals(cpu))
        var retry = query.profile(accelerator=runtime)
        assert_true(retry[0].equals(cpu))
        assert_equal(
            retry[1].item(retry[1].height() - 1, "result_device").string(),
            "metal",
        )
    var lag = frame.lazy().select_exprs(
        [x.shift(1).alias("previous"), x.rolling_mean(2, 1).alias("mean")]
    )
    var longer = frame.lazy().select_exprs(
        [x.shift(1).alias("previous"), x.rolling_mean(4, 1).alias("mean")]
    )
    assert_true(region_key(lag) != region_key(longer))
    assert_false(
        supports_features(
            frame.lazy().select_exprs(
                [
                    x.rolling_sum(2, 1).alias("sum"),
                    x.rolling_mean(2, 1).alias("avg"),
                ]
            )
        )
    )
    assert_false(
        supports_features(
            frame.lazy().select_exprs(
                [x.shift(1).alias("v"), p.rolling_min(3, 1).alias("v")]
            )
        )
    )
    assert_false(
        supports_features(
            frame.lazy().select_exprs(
                [
                    x.shift(1).alias("v"),
                    x.rolling_mean(2, weights=[1, 2]).alias("weighted"),
                ]
            )
        )
    )
    assert_false(
        supports_features(
            frame.lazy().select_exprs(
                [x.shift(1).alias("v"), x.sum().alias("sum")]
            )
        )
    )
