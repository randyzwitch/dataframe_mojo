"""Direct Metal materialization for integer and Boolean horizontal fields."""
# contract-group: execution.backends
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from std.testing import assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Series,
    col,
    sum_horizontal,
    min_horizontal,
    max_horizontal,
    any_horizontal,
    all_horizontal,
    mean_horizontal,
)
from dataframe_metal.horizontal_fields import (
    execute_horizontal_fields,
    supports_horizontal,
)


from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_horizontal_integer_fields_match_cpu_null_policies() raises:
    var source = DataFrame(
        [
            Series(
                "a", Column[Int32]([4, 8, 2, 9], [True, False, True, False])
            ),
            Series(
                "b", Column[Int32]([3, 5, 7, 1], [True, True, False, False])
            ),
            Series("x", Column[Int64]([11, -4, 9, 3])),
            Series(
                "y", Column[Int64]([2, 7, -8, 6], [True, True, False, True])
            ),
            Series(
                "p",
                Column[Bool](
                    [True, False, False, False], [True, True, False, False]
                ),
            ),
            Series(
                "q",
                Column[Bool](
                    [False, False, True, False], [True, False, True, False]
                ),
            ),
        ]
    )
    var query = source.lazy().select_exprs(
        [
            min_horizontal([col("a"), col("b")]).alias("lo"),
            max_horizontal([col("a"), col("b")]).alias("hi"),
            sum_horizontal([col("a"), col("b")]).alias("sum"),
            sum_horizontal([col("a"), col("b")], ignore_nulls=False).alias(
                "strict"
            ),
            mean_horizontal([col("a"), col("b")]).alias("mean"),
            mean_horizontal([col("a"), col("b")], ignore_nulls=False).alias(
                "mean_strict"
            ),
            min_horizontal([col("x"), col("y")]).alias("wide_lo"),
            max_horizontal([col("x"), col("y")]).alias("wide_hi"),
            sum_horizontal([col("x"), col("y")]).alias("wide_sum"),
            any_horizontal([col("p"), col("q")]).alias("any"),
            all_horizontal([col("p"), col("q")]).alias("all"),
            any_horizontal([col("p"), col("q")], ignore_nulls=True).alias(
                "any_ignore"
            ),
            all_horizontal([col("p"), col("q")], ignore_nulls=True).alias(
                "all_ignore"
            ),
        ]
    )
    var routed = query.profile(accelerator=require_metal())
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var expected = DataFrame(
        [
            Series(
                "lo", Column[Int32]([3, 5, 2, 0], [True, True, True, False])
            ),
            Series(
                "hi", Column[Int32]([4, 5, 2, 0], [True, True, True, False])
            ),
            Series("sum", Column[Int32]([7, 5, 2, 0])),
            Series(
                "strict",
                Column[Int32]([7, 0, 0, 0], [True, False, False, False]),
            ),
            Series(
                "mean",
                Column[Float64](
                    [3.5, 5.0, 2.0, 0.0], [True, True, True, False]
                ),
            ),
            Series(
                "mean_strict",
                Column[Float64](
                    [3.5, 0.0, 0.0, 0.0], [True, False, False, False]
                ),
            ),
            Series("wide_lo", Column[Int64]([2, -4, 9, 3])),
            Series("wide_hi", Column[Int64]([11, 7, 9, 6])),
            Series("wide_sum", Column[Int64]([13, 3, 9, 9])),
            Series(
                "any",
                Column[Bool](
                    [True, False, True, False], [True, False, True, False]
                ),
            ),
            Series(
                "all",
                Column[Bool](
                    [False, False, False, False], [True, True, False, False]
                ),
            ),
            Series("any_ignore", Column[Bool]([True, False, True, False])),
            Series("all_ignore", Column[Bool]([False, False, True, True])),
        ]
    )
    assert_true(expected.equals(query.collect(engine="cpu")))
    for mapped in [True, False]:
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        var actual = execute_horizontal_fields(query, mapped)
        assert_true(actual[0].equals(expected))
        assert_true(obs[].completed_launches.load() == 13)


# requires: metal
def test_metal_horizontal_integer_sum_overflow_and_unsupported_shapes() raises:
    var overflow = DataFrame(
        [
            Series("a", Column[Int32]([Int32.max])),
            Series("b", Column[Int32]([1])),
        ]
    )
    with assert_raises(contains="overflow"):
        _ = execute_horizontal_fields(
            overflow.lazy().select(sum_horizontal([col("a"), col("b")]))
        )
    var low = DataFrame(
        [
            Series("x", Column[Int64]([Int64.min])),
            Series("y", Column[Int64]([-1])),
        ]
    )
    with assert_raises(contains="overflow"):
        _ = execute_horizontal_fields(
            low.lazy().select(sum_horizontal([col("x"), col("y")]))
        )
    var mixed = DataFrame(
        [
            Series("a", Column[Int32]([1])),
            Series("b", Column[Int64]([2])),
        ]
    )
    with assert_raises(contains="same-width"):
        _ = execute_horizontal_fields(
            mixed.lazy().select(sum_horizontal([col("a"), col("b")]))
        )


# requires: metal
def test_metal_horizontal_int32_mean_exact_halves_extremes_and_empty() raises:
    _ = require_metal()
    var source = DataFrame(
        [
            Series(
                "a",
                Column[Int32]([Int32.min, Int32.max, Int32.min, 7, 0]),
            ),
            Series(
                "b",
                Column[Int32]([Int32.min, Int32.max, Int32.max, 8, 0]),
            ),
        ]
    )
    var query = source.lazy().select(
        mean_horizontal([col("a"), col("b")]).alias("mean")
    )
    var expected = DataFrame(
        [
            Series(
                "mean",
                Column[Float64](
                    [
                        -2147483648.0,
                        2147483647.0,
                        -0.5,
                        7.5,
                        0.0,
                    ]
                ),
            )
        ]
    )
    var actual = execute_horizontal_fields(query)[0].copy()
    assert_true(actual.equals(expected))
    assert_true(actual.equals(query.collect(engine="cpu")))

    var empty_source = DataFrame(
        [
            Series("a", Column[Int32](List[Int32]())),
            Series("b", Column[Int32](List[Int32]())),
        ]
    )
    var empty_query = empty_source.lazy().select(
        mean_horizontal([col("a"), col("b")]).alias("mean")
    )
    var empty_actual = execute_horizontal_fields(empty_query)[0].copy()
    assert_true(empty_actual.column("mean").dtype() == DataType.FLOAT64)
    assert_true(empty_actual.equals(empty_query.collect(engine="cpu")))


# requires: metal
def test_metal_horizontal_mean_does_not_accept_int64() raises:
    var source = DataFrame(
        [
            Series("a", Column[Int64]([1, 2])),
            Series("b", Column[Int64]([3, 4])),
        ]
    )
    var query = source.lazy().select(
        mean_horizontal([col("a"), col("b")]).alias("mean")
    )
    assert_true(not Bool(supports_horizontal(query)))
