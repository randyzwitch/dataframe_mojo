"""Direct Metal fixed Float32 array metric parity."""
# contract-group: execution.backends
from std.testing import assert_false, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe import (
    array_inner_product,
    array_distance,
    array_cosine_similarity,
)
from dataframe_metal.array_metrics_plan import plan_array_metrics
from dataframe_metal.array_metrics import execute_array_metrics


def _fixed(
    name: String, var values: List[Float32], valid: List[Bool]
) raises -> Series:
    var offsets = List[Int64]()
    var bits = List[UInt8](length=(len(valid) + 7) // 8, fill=0)
    for row in range(len(valid) + 1):
        offsets.append(Int64(row * 3))
    for row in range(len(valid)):
        if valid[row]:
            bits[row // 8] |= UInt8(1) << UInt8(row % 8)
    var child = Series("item", Column[Float32](values^))
    return Series(name.copy(), ListColumn(offsets^, child^, bits^)).cast(
        DataType.array(DataType.FLOAT32, 3)
    )


# requires: metal
def test_metal_array_metrics_fixed_float32_null_rows_and_slice() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var valid: List[Bool] = [True, True, False, True, True]
    var frame = DataFrame(
        [
            _fixed(
                "a",
                [1, 2, 3, 1, 0, 0, 5, 6, 7, -1, 0, 1, 3, 4, 5],
                valid.copy(),
            ),
            _fixed(
                "b",
                [4, 5, 6, 1, 2, 3, 9, 8, 7, 1, 0, -1, 3, 4, 5],
                valid.copy(),
            ),
        ]
    )
    for sliced in [False, True]:
        var source = frame.copy() if not sliced else frame.slice(1, 4)
        for kind in [0, 1, 2]:
            var expression = (
                array_inner_product(col("a"), col("b")) if kind
                == 0 else array_distance(col("a"), col("b")) if kind
                == 1 else array_cosine_similarity(col("a"), col("b"))
            ).alias("m")
            var query = source.lazy().select(expression)
            assert_true(Bool(plan_array_metrics(query)))
            var expected = query.collect(engine="cpu")
            for mapped in [True, False]:
                var actual = execute_array_metrics(query, mapped)[0].column("m")
                var want = expected.column("m")
                assert_true(actual.dtype() == DataType.FLOAT32)
                for i in range(source.height()):
                    assert_true(
                        actual.float32().is_valid(i)
                        == want.float32().is_valid(i)
                    )
                    if want.float32().is_valid(i):
                        var target = want.float32().value(i)
                        assert_true(
                            abs(actual.float32().value(i) - target)
                            <= Float32(3e-6) * max(Float32(1), abs(target))
                        )
            var routed = query.profile(accelerator=runtime)
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var zero = DataFrame(
        [_fixed("a", [0, 0, 0], [True]), _fixed("b", [1, 2, 3], [True])]
    )
    var invalid = zero.lazy().select(
        array_cosine_similarity(col("a"), col("b"))
    )
    with assert_raises(contains="checked CPU"):
        _ = execute_array_metrics(invalid)
    assert_true(
        invalid.collect(accelerator=runtime).equals(
            invalid.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_array_metrics_declines_float64_and_nullable_children() raises:
    var values: List[Float32] = [1, 2, 3, 4, 5, 6]
    var offsets: List[Int64] = [0, 3, 6]
    var child = Series(
        "item", Column[Float32](values^, [True, False, True, True, True, True])
    )
    var nullable = Series("a", ListColumn(offsets.copy(), child.copy())).cast(
        DataType.array(DataType.FLOAT32, 3)
    )
    var other = Series("b", ListColumn(offsets^, child^)).cast(
        DataType.array(DataType.FLOAT32, 3)
    )
    var q = (
        DataFrame([nullable^, other^])
        .lazy()
        .select(array_inner_product(col("a"), col("b")))
    )
    assert_false(Bool(plan_array_metrics(q)))
    var wide = DataFrame(
        [
            Series(
                "a",
                ListColumn([0, 3], Series("item", Column[Float64]([1, 2, 3]))),
            ).cast(DataType.array(DataType.FLOAT64, 3)),
            Series(
                "b",
                ListColumn([0, 3], Series("item", Column[Float64]([1, 2, 3]))),
            ).cast(DataType.array(DataType.FLOAT64, 3)),
        ]
    )
    assert_false(
        Bool(
            plan_array_metrics(
                wide.lazy().select(array_distance(col("a"), col("b")))
            )
        )
    )


# requires: metal
def test_metal_uniform_list_metrics_and_ragged_decline() raises:
    from dataframe import (
        list_distance,
        list_cosine_similarity,
        list_inner_product,
        Expr,
    )
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var a = Series(
        "a",
        ListColumn(
            [0, 2, 4, 6], Series("item", Column[Float32]([1, 0, 0, 1, 1, 0]))
        ),
    )
    var b = Series(
        "b",
        ListColumn(
            [0, 2, 4, 6], Series("item", Column[Float32]([0, 1, 0, -1, 1, 0]))
        ),
    )
    var source = DataFrame([a.copy(), b^])
    var exprs: List[Expr] = [
        list_inner_product(col("a"), col("b")),
        list_distance(col("a"), col("b")),
        list_cosine_similarity(col("a"), col("b")),
    ]
    for expr in exprs:
        var q = source.lazy().select(expr.alias("value"))
        assert_true(Bool(plan_array_metrics(q)))
        var cpu = q.collect(engine="cpu")
        assert_true(execute_array_metrics(q)[0].equals(cpu))
        var profile = q.profile(accelerator=runtime)
        assert_true(profile[0].equals(cpu))
        ref report = profile[1]
        var i = report.height() - 1
        assert_true(report.item(i, "result_device").string() == "metal")
        assert_true(report.item(i, "result_used").bool())
        assert_true(report.item(i, "gpu_completed_launches").int64() > 0)
    var ragged = Series(
        "b",
        ListColumn(
            [0, 2, 3, 6], Series("item", Column[Float32]([1, 0, 0, 1, 1, 0]))
        ),
    )
    var mixed = DataFrame([a^, ragged^])
    assert_false(Bool(plan_array_metrics(mixed.lazy().select(exprs[0]))))


# requires: metal
def test_metal_list_positions_ragged_nullable_sliced_and_array_bounds() raises:
    from dataframe_metal.list_positions import (
        execute_list_position,
        plan_list_position,
    )
    from dataframe.execution_observation import DeviceObservation
    from dataframe.execution_settings import DEVICE_MEMORY_BUDGET_ERROR
    from std.memory import ArcPointer
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var child = Series(
        "item",
        Column[Int32](
            [10, 11, 12, 13, 14, 15, 16, 17],
            [True, True, False, True, True, True, True, True],
        ),
    )
    var data = Series(
        "x", ListColumn([0, 1, 3, 3, 4, 5, 8], child.copy(), [55])
    )
    var frame = DataFrame(
        [Series._from_chunks([data.slice(1, 3), data.slice(4, 2)])]
    )
    var xs = col("x").list()
    var exprs = [
        xs.len(),
        xs.first(),
        xs.last(),
        xs.get(1),
        xs.get(-2),
        xs.get(Int.min),
    ]
    var picks: List[List[Int]] = [
        [1, -1, -1, 4, 5],
        [2, -1, -1, 4, 7],
        [2, -1, -1, -1, 6],
        [1, -1, -1, -1, 6],
        [-1, -1, -1, -1, -1],
    ]
    for i in range(len(exprs)):
        var q = frame.lazy().select(exprs[i].alias("out"))
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        q._plan._device_memory_limit = 56
        var actual = execute_list_position(q)
        var expected = Series(
            "out",
            Column[Int64]([2, 0, 0, 1, 3], [True, True, False, True, True]),
        )
        if i:
            expected = child.take_or_null(picks[i - 1]).rename("out")
        assert_true(actual[0].equals(DataFrame([expected^])))
        assert_true(actual[0].equals(q.collect(engine="cpu")))
        assert_true(obs[].completed_launches.load() == 3)
        assert_true(obs[].peak_reserved_bytes.load() <= 56)
    var tiny = frame.lazy().select(xs.len())
    tiny._plan._device_memory_limit = 31
    with assert_raises(contains=DEVICE_MEMORY_BUDGET_ERROR):
        _ = execute_list_position(tiny)
    var empty = frame.clear()
    assert_true(
        execute_list_position(empty.lazy().select(xs.last()))[0]
        .column("x")
        .dtype()
        == DataType.INT32
    )
    var fixed = DataFrame(
        [
            Series("x", ListColumn([0, 2, 4, 6, 8], child.copy())).cast(
                DataType.array(DataType.INT32, 2)
            )
        ]
    )
    var array = col("x").arr()
    for expr in [
        array.len(),
        array.first(),
        array.last(),
        array.get(1),
        array.get(-2),
        array.get(2, null_on_oob=True),
    ]:
        var q = fixed.lazy().select(expr)
        assert_true(Bool(plan_list_position(q)))
        var actual = execute_list_position(q)
        assert_true(actual[0].equals(q.collect(engine="cpu")))
        assert_true(actual[0].height() == 4)
    assert_false(Bool(plan_list_position(fixed.lazy().select(array.get(2)))))
    assert_false(Bool(plan_list_position(frame.lazy().select(array.first()))))


# requires: metal
def test_metal_list_and_array_boolean_truth_reductions() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.list_positions import (
        execute_list_position,
        plan_list_position,
    )
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var list_values = Series(
        "item",
        Column[Bool](
            [True, False, True, False, False, True],
            [True, False, True, True, False, True],
        ),
    )
    var list_source = DataFrame(
        [
            Series(
                "items",
                ListColumn(
                    [0, 2, 2, 4, 5, 6],
                    list_values^,
                    [15],
                ),
            )
        ]
    )
    var cases = [False, True]
    for sliced in cases:
        var frame = list_source.slice(1, 4) if sliced else list_source.copy()
        for reduce_all in cases:
            var expression = (
                col("items")
                .list()
                .all() if reduce_all else col("items")
                .list()
                .any()
            )
            var query = frame.lazy().select(expression.alias("truth"))
            assert_true(Bool(plan_list_position(query)))
            var observation = ArcPointer(DeviceObservation())
            query._plan._device_observation = observation
            var actual = execute_list_position(query)[0].copy()
            var expected = query.collect(engine="cpu")
            assert_true(actual.equals(expected))
            if not sliced:
                var values: List[Bool] = [
                    True,
                    True,
                    False,
                    True,
                    False,
                ] if reduce_all else [True, False, True, False, False]
                var valid: List[Bool] = [True, True, True, True, False]
                assert_true(
                    actual.column("truth").equals(
                        Series("truth", Column[Bool](values^, valid^))
                    )
                )
                assert_true(observation[].completed_launches.load() == 1)
                var bounded = ArcPointer(DeviceObservation())
                query._plan._device_observation = bounded
                query._plan._device_memory_limit = 20
                assert_true(execute_list_position(query)[0].equals(actual))
                assert_true(bounded[].completed_launches.load() == 4)
                assert_true(bounded[].peak_reserved_bytes.load() <= 20)
                var failed = ArcPointer(DeviceObservation())
                query._plan._device_observation = failed
                query._plan._device_memory_limit = 19
                with assert_raises(contains="budget"):
                    _ = execute_list_position(query)
                assert_true(failed[].completed_launches.load() == 0)

    var fixed = DataFrame(
        [
            Series(
                "items",
                ListColumn(
                    [0, 2, 4, 6],
                    Series(
                        "item",
                        Column[Bool](
                            [True, False, False, True, False, True],
                            [True, False, True, True, True, True],
                        ),
                    ),
                ),
            ).cast(DataType.array(DataType.BOOL, 2))
        ]
    )
    for reduce_all in cases:
        var expression = (
            col("items").arr().all() if reduce_all else col("items").arr().any()
        )
        var query = fixed.lazy().select(expression.alias("truth"))
        assert_true(Bool(plan_list_position(query)))
        var actual = execute_list_position(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
    var empty = fixed.clear()
    var empty_query = empty.lazy().select(
        col("items").arr().any().alias("truth")
    )
    var empty_actual = execute_list_position(empty_query)[0].copy()
    assert_true(empty_actual.column("truth").dtype() == DataType.BOOL)
    assert_true(empty_actual.equals(empty_query.collect(engine="cpu")))


# requires: metal
def test_metal_array_dot_int32_float32_nulls_and_slices() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.array_dot_plan import plan_array_dot
    from dataframe_metal.array_dot import execute_array_dot

    _ = require_metal()
    var ints_a: List[Series] = [
        Series("item", Column[Int32]([1, 2, 3])),
        Series("item", Column[Int32]([9, 8, 7])),
        Series("item", Column[Int32]([4, 5, 6])),
        Series("item", Column[Int32]([0, 0, 0])),
    ]
    var ints_b: List[Series] = [
        Series("item", Column[Int32]([4, 5, 6], [True, False, True])),
        Series("item", Column[Int32]([1, 1, 1])),
        Series("item", Column[Int32]([7, 8, 9])),
        Series("item", Column[Int32]([3, 2, 1])),
    ]
    var int_frame = DataFrame(
        [
            Series(
                "a",
                ListColumn.from_lists(
                    ints_a, DataType.INT32, [True, False, True, True]
                ),
            ).cast(DataType.array(DataType.INT32, 3)),
            Series(
                "b",
                ListColumn.from_lists(
                    ints_b, DataType.INT32, [True, True, True, True]
                ),
            ).cast(DataType.array(DataType.INT32, 3)),
        ]
    )
    var int_query = int_frame.lazy().select(
        col("a").arr().dot(col("b")).alias("dot")
    )
    assert_true(Bool(plan_array_dot(int_query)))
    var int_expected = int_query.collect(engine="cpu")
    for mapped in [True, False]:
        var int_actual = execute_array_dot(int_query, mapped)[0].copy()
        assert_true(int_actual.column("dot").dtype() == DataType.INT64)
        assert_true(int_actual.equals(int_expected))
    var float_rows_a: List[Series] = [
        Series("item", Column[Float32]([1, 2, 3])),
        Series("item", Column[Float32]([2, 4, 8])),
        Series("item", Column[Float32]([3, 5, 7])),
        Series("item", Column[Float32]([0, 0, 0])),
    ]
    var float_rows_b: List[Series] = [
        Series("item", Column[Float32]([4, 5, 6], [True, False, True])),
        Series("item", Column[Float32]([1, 1, 1])),
        Series("item", Column[Float32]([7, 8, 9])),
        Series("item", Column[Float32]([3, 2, 1])),
    ]
    var float_frame = DataFrame(
        [
            Series(
                "a",
                ListColumn.from_lists(
                    float_rows_a, DataType.FLOAT32, [True, False, True, True]
                ),
            ).cast(DataType.array(DataType.FLOAT32, 3)),
            Series(
                "b",
                ListColumn.from_lists(
                    float_rows_b, DataType.FLOAT32, [True, True, True, True]
                ),
            ).cast(DataType.array(DataType.FLOAT32, 3)),
        ]
    )
    var float_query = float_frame.lazy().select(
        col("a").arr().dot(col("b")).alias("dot")
    )
    assert_true(Bool(plan_array_dot(float_query)))
    var float_expected = float_query.collect(engine="cpu")
    for mapped in [True, False]:
        var float_actual = execute_array_dot(float_query, mapped)[0].copy()
        assert_true(float_actual.column("dot").dtype() == DataType.FLOAT32)
        assert_true(float_actual.equals(float_expected))
    var sliced = (
        int_frame.slice(1, 3)
        .lazy()
        .select(col("a").arr().dot(col("b")).alias("dot"))
    )
    sliced._plan._device_memory_limit = 96
    assert_true(execute_array_dot(sliced)[0].equals(int_expected.slice(1, 3)))
    var empty = (
        float_frame.clear()
        .lazy()
        .select(col("a").arr().dot(col("b")).alias("dot"))
    )
    assert_true(execute_array_dot(empty)[0].equals(float_expected.clear()))


# requires: metal
def test_metal_array_dot_checked_integer_and_unsupported_width() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.array_dot_plan import plan_array_dot
    from dataframe_metal.array_dot import execute_array_dot

    _ = require_metal()
    var vector = Series(
        "a", ListColumn([0, 2], Series("v", Column[Int32]([50000, 2])))
    ).cast(DataType.array(DataType.INT32, 2))
    var short = Series(
        "b", ListColumn([0, 1], Series("v", Column[Int32]([1])))
    ).cast(DataType.array(DataType.INT32, 1))
    var frame = DataFrame([vector^, short^])
    var a = col("a").arr()
    var query = frame.lazy().select(a.dot(col("a")))
    assert_true(Bool(plan_array_dot(query)))
    with assert_raises(contains="checked CPU"):
        _ = execute_array_dot(query)
    assert_false(Bool(plan_array_dot(frame.lazy().select(a.dot(col("b"))))))
