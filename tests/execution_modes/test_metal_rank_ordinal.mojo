"""Direct Metal handoff tests for ungrouped ranks."""
# contract-group: execution.backends
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from std.testing import assert_false, assert_true, assert_equal
from dataframe import Column, DataFrame, Series, col
from dataframe_metal.rank_ordinal import plan_rank_ordinal, execute_rank_ordinal


# requires: metal
def test_metal_ordinal_rank_stable_nulls_and_direction() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [7, 2, 7, 4, 2, 0, 9],
                    [True, True, True, False, True, True, True],
                ),
            )
        ]
    )
    for descending in [False, True]:
        var expression = col("x").rank("ordinal", descending).alias("r")
        var query = frame.lazy().select(expression)
        assert_true(Bool(plan_rank_ordinal(query)))
        var values: List[Int64] = [4, 2, 5, 0, 3, 1, 6]
        if descending:
            values = [2, 4, 3, 0, 5, 6, 1]
        var expected = DataFrame(
            [
                Series(
                    "r",
                    Column[Int64](
                        values^, [True, True, True, False, True, True, True]
                    ),
                )
            ]
        )
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        for mapped in [False, True]:
            var actual = execute_rank_ordinal(query, mapped)
            assert_true(actual[0].equals(expected))
        assert_true(obs[].completed_launches.load() > 0)
        assert_true(query.collect(engine="cpu").equals(expected))


# requires: metal
def test_metal_ordinal_rank_declines_unknown_methods_and_expression_trees() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 1, 2]))])
    assert_false(
        Bool(plan_rank_ordinal(frame.lazy().select(col("x").rank("invalid"))))
    )
    assert_false(
        Bool(
            plan_rank_ordinal(
                frame.lazy().select((col("x") + 1).rank("ordinal"))
            )
        )
    )


# requires: metal
def test_metal_direct_sort_and_arg_sort_preserve_null_modes() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [7, 2, 7, 4, 2, 0, 9],
                    [True, True, True, False, True, True, True],
                ),
            )
        ]
    )
    for descending in [False, True]:
        for nulls_last in [False, True]:
            for positions in [False, True]:
                var expression = (
                    col("x")
                    .arg_sort(descending, nulls_last) if positions else col("x")
                    .sort(descending, nulls_last)
                )
                var query = frame.lazy().select(expression.alias("out"))
                assert_true(Bool(plan_rank_ordinal(query)))
                var order: List[Int] = [5, 1, 4, 0, 2, 6]
                if descending:
                    order = [6, 0, 2, 1, 4, 5]
                if nulls_last:
                    order.append(3)
                else:
                    order.insert(0, 3)
                var expected = frame.column("x").take(order).rename("out")
                if positions:
                    var ids = List[Int64]()
                    for row in order:
                        ids.append(Int64(row))
                    expected = Series("out", Column[Int64](ids^))
                var obs = ArcPointer(DeviceObservation())
                query._plan._device_observation = obs
                var actual = execute_rank_ordinal(query, False)[0].copy()
                assert_true(actual.column("out").equals(expected))
                assert_true(obs[].completed_launches.load() > 0)
                assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_tied_ranks_average_dense_min_max_nan_and_zero() raises:
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var a = bitcast[DType.float32](UInt32(0x7FC00011))
    var b = bitcast[DType.float32](UInt32(0xFFC00123))
    var z = bitcast[DType.float32](UInt32(0x80000000))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("x", Column[Float32]([a, z, 4])),
                    Series(
                        "x",
                        Column[Float32](
                            [0, b, 0, -1], [True, True, False, True]
                        ),
                    ),
                ]
            )
        ]
    )
    var valid: List[Bool] = [True, True, True, True, True, False, True]
    for method in ["average", "min", "max", "dense"]:
        for desc in [False, True]:
            var query = frame.lazy().select(
                col("x").rank(method, desc).alias("r")
            )
            var actual = execute_rank_ordinal(query, desc)[0].copy()
            assert_true(actual.equals(query.collect(engine="cpu")))
            if method == "average":
                var means: List[Float64] = [5.5, 2.5, 4, 2.5, 5.5, 0, 1]
                if desc:
                    means = [1.5, 4.5, 3, 4.5, 1.5, 0, 6]
                assert_true(
                    actual.column("r").equals(
                        Series("r", Column[Float64](means^, valid))
                    )
                )
            else:
                var ranks: List[Int64] = [4, 2, 3, 2, 4, 0, 1]
                if desc:
                    ranks = [1, 3, 2, 3, 1, 0, 4]
                if method == "min":
                    ranks = [5, 2, 4, 2, 5, 0, 1]
                    if desc:
                        ranks = [1, 4, 3, 4, 1, 0, 6]
                if method == "max":
                    ranks = [6, 3, 4, 3, 6, 0, 1]
                    if desc:
                        ranks = [2, 5, 3, 5, 2, 0, 6]
                assert_true(
                    actual.column("r").equals(
                        Series("r", Column[Int64](ranks^, valid))
                    )
                )


# requires: metal
def test_metal_rank_ordinal_distinct_masks_match_cpu_and_known_flags() raises:
    from dataframe import Expr
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [1, 2, 1, 3, 2, 0, 4, 0],
                    [True, True, True, True, True, False, True, False],
                ),
            )
        ]
    )
    var expressions: List[Expr] = [
        col("x").is_duplicated().alias("duplicated"),
        col("x").is_unique().alias("unique"),
        col("x").is_first_distinct().alias("first"),
        col("x").is_last_distinct().alias("last"),
    ]
    var expected: List[List[Bool]] = [
        [True, True, True, False, True, True, False, True],
        [False, False, False, True, False, False, True, False],
        [True, True, False, True, False, True, True, False],
        [False, False, True, True, True, False, True, True],
    ]
    for operation in range(len(expressions)):
        var query = frame.lazy().select(expressions[operation])
        assert_true(Bool(plan_rank_ordinal(query)))
        var actual = execute_rank_ordinal(query, operation % 2 == 0)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        for row in range(frame.height()):
            assert_equal(
                actual.item(row, expressions[operation]._name).bool(),
                expected[operation][row],
            )


# requires: metal
def test_metal_rank_ordinal_distinct_float_nan_zero_and_null_equality() raises:
    from std.memory import bitcast
    from dataframe import Expr
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var raw: List[UInt32] = [
        0x00000000,
        0x80000000,
        0x7FC00001,
        0x7FC00002,
        0x3F800000,
        0,
        0x7FC00003,
        0,
    ]
    var values = List[Float32]()
    for bits in raw:
        values.append(bitcast[DType.float32](bits))
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    values^,
                    [True, True, True, True, True, False, True, False],
                ),
            )
        ]
    )
    var expressions: List[Expr] = [
        col("x").is_duplicated().alias("duplicated"),
        col("x").is_unique().alias("unique"),
        col("x").is_first_distinct().alias("first"),
        col("x").is_last_distinct().alias("last"),
    ]
    var expected: List[List[Bool]] = [
        [True, True, True, True, False, True, True, True],
        [False, False, False, False, True, False, False, False],
        [True, False, True, False, True, True, False, False],
        [False, True, False, False, True, False, True, True],
    ]
    for operation in range(len(expressions)):
        var query = frame.lazy().select(expressions[operation])
        assert_true(Bool(plan_rank_ordinal(query)))
        var actual = execute_rank_ordinal(query, operation % 2 == 1)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        for row in range(frame.height()):
            assert_equal(
                actual.item(row, expressions[operation]._name).bool(),
                expected[operation][row],
            )


# requires: metal
def test_metal_frame_duplicate_masks_multiple_keys_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe import lit

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [1, 2, 1, 1, 0, 0, 2],
                    [True, True, True, True, False, False, True],
                ),
            ),
            Series("y", Column[Int64]([9, 3, 9, 4, 4, 4, 5])),
        ]
    )
    var one = List[String](["x"])
    var both = List[String](["x", "y"])
    for keys in [one^, both^]:
        for duplicate in [True, False]:
            var query = (
                frame.lazy()
                .is_duplicated(keys) if duplicate else frame.lazy()
                .is_unique(keys)
            )
            assert_true(Bool(plan_rank_ordinal(query)))
            var cpu = query.collect(engine="cpu")
            assert_true(execute_rank_ordinal(query, duplicate)[0].equals(cpu))
            var routed = query.profile(accelerator=runtime)
            assert_true(routed[0].equals(cpu))
            ref report = routed[1]
            var i = report.height() - 1
            assert_true(report.item(i, "result_device").string() == "metal")
            assert_true(report.item(i, "result_used").bool())
            assert_true(report.item(i, "gpu_completed_launches").int64() > 0)
    var other = frame.lazy().select(col("x").len().over("x") > lit(Int64(2)))
    assert_false(Bool(plan_rank_ordinal(other)))
    var ordered = frame.lazy().select(
        col("x").len().over("x", order_by="y") == lit(Int64(1))
    )
    assert_false(Bool(plan_rank_ordinal(ordered)))
