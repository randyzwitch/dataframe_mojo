"""Native fixed-row prefix scans over independent integer and validity owners."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.sys import size_of
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import Column, DataFrame, Expr, LazyFrame, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.accelerator.gpu.target import METAL_TARGET
from dataframe_metal.row_rolling_plan import (
    plan_row_rolling,
    row_rolling_layout_keys,
)
from dataframe_metal.row_rolling_reduce import execute_row_rolling


def _part(start: Int, rows: Int) raises -> Series:
    var vals = List[Int64]()
    var valid = List[Bool]()
    vals.append(0)
    valid.append(False)
    for i in range(start, start + rows):
        vals.append(Int64(i % 19) - 9)
        valid.append(i % 17 != 0)
    return Series("x", Column[Int64](vals^, valid)).slice(1, rows)


def _assert_device(
    q: LazyFrame, expected: DataFrame, copied_bytes: Bool
) raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var plan = plan_row_rolling(q)
    assert_true(Bool(plan))
    comptime if METAL_TARGET:
        for mapped in [True, False]:
            var stats = ArcPointer(DeviceObservation())
            var observed = q.copy()
            observed._plan._device_observation = stats
            var out = execute_row_rolling(observed, mapped)
            assert_true(out[0].equals(expected))
            if expected.height():
                assert_true(stats[].launches.load() > 0)
                assert_equal(
                    stats[].launches.load(), stats[].completed_launches.load()
                )
                assert_equal(
                    stats[].upload_bytes.load() > 0, not mapped and copied_bytes
                )
                assert_true(stats[].download_bytes.load() > 0)
            else:
                assert_equal(stats[].launches.load(), Int64(0))


# requires: metal
def test_metal_row_rolling_tiles_owners_aliases_and_untouched_payload() raises:
    # More than 128^2 rows needs carries from two levels of prefix tiles.
    var n = 16413
    var x = Series._from_chunks(
        [_part(0, 125), _part(125, 329), _part(454, n - 454)]
    )
    var f = DataFrame(
        [x.copy(), Series("id", Column[Int32](List[Int32](length=n, fill=7)))]
    )
    var outputs: List[Expr] = [
        col("x").rolling_sum(260, 0).alias("x"),
        col("x").rolling_mean(130, 63, center=True).alias("m"),
    ]
    var q = f.lazy().with_columns(outputs)
    var expected = q.collect(engine="cpu")
    assert_true(expected.column("x").dtype() == f.column("x").dtype())
    assert_equal(expected.item(136, "id").int32(), Int32(7))
    for row in [0, 1, 63, 125, 126, 128, 453, 454, 16383, 16384, n - 1]:
        var total = Int64(0)
        var count = 0
        for j in range(max(0, row - 259), row + 1):
            if j % 17 != 0:
                total += Int64(j % 19) - 9
                count += 1
        assert_equal(expected.item(row, "x").is_null(), count == 0)
        if count:
            assert_equal(expected.item(row, "x").int64(), total)
        total = 0
        count = 0
        for j in range(max(0, row - 65), min(n, row + 65)):
            if j % 17 != 0:
                total += Int64(j % 19) - 9
                count += 1
        assert_equal(expected.item(row, "m").is_null(), count < 63)
        if count >= 63:
            assert_equal(
                expected.item(row, "m").float64(),
                Float64(total) / Float64(count),
            )
    _assert_device(q, expected, True)
    var empty = f.slice(0, 0).lazy().with_columns(outputs)
    _assert_device(empty, empty.collect(engine="cpu"), False)


# requires: metal
def test_metal_row_rolling_integer_geometry_and_rejections() raises:
    var big = Int64(1) << 60
    var frame = DataFrame([Series("x", Column[Int64]([big, 1, -big]))])
    var q = frame.lazy().select_exprs(
        [
            col("x").alias("source"),
            col("x").rolling_mean(3).alias("m"),
        ]
    )
    var out = q.collect(engine="cpu")
    assert_equal(out.item(2, "m").float64(), Float64(1) / Float64(3))
    _assert_device(q, out, True)
    var centered = frame.lazy().select(col("x").rolling_mean(3, center=True))
    var trailing = frame.lazy().select(col("x").rolling_mean(3))
    assert_false(
        row_rolling_layout_keys(centered, plan_row_rolling(centered).value())[0]
        == row_rolling_layout_keys(
            trailing, plan_row_rolling(trailing).value()
        )[0]
    )
    assert_false(
        Bool(
            plan_row_rolling(
                frame.lazy().select(col("x").rolling_mean(2, weights=[1, 2]))
            )
        )
    )
    assert_false(
        Bool(
            plan_row_rolling(
                frame.lazy().select(col("x").rolling_sum(2).over("x"))
            )
        )
    )
    var unsigned = DataFrame([Series("u", Column[UInt64]([UInt64.max, 0]))])
    var sum = unsigned.lazy().select(col("u").rolling_sum(2, 1))
    _assert_device(sum, sum.collect(engine="cpu"), True)
    comptime if METAL_TARGET:
        var fail = unsigned.lazy().select(col("u").rolling_mean(8, 8))
        with assert_raises(contains="uint64 window sum overflow"):
            _ = execute_row_rolling(fail)
        var signed = DataFrame(
            [Series("v", Column[Int64]([Int64.max, Int64.max]))]
        )
        var wide_mean = signed.lazy().select(col("v").rolling_mean(2))
        _assert_device(wide_mean, wide_mean.collect(engine="cpu"), True)
        with assert_raises(contains="Int64 expression sum overflow"):
            _ = execute_row_rolling(
                signed.lazy().select(col("v").rolling_sum(2))
            )


# requires: metal
def test_metal_row_rolling_native_integer_widths_and_nullable_unsigned() raises:
    from dataframe_metal.row_rolling_plan import ROW_INTEGER_TYPES

    comptime for k in range(len(ROW_INTEGER_TYPES)):
        comptime D = ROW_INTEGER_TYPES[k]
        var f = DataFrame(
            [
                Series._from_chunks(
                    [
                        Series("v", Column[Scalar[D]]([9, 3, 12])).slice(1, 2),
                        Series(
                            "v",
                            Column[Scalar[D]]([9, 15, 6], [True, False, True]),
                        ).slice(1, 2),
                    ]
                )
            ]
        )
        var q = f.lazy().select_exprs(
            [
                col("v").rolling_sum(2, 1).alias("s"),
                col("v").rolling_mean(2, 1).alias("m"),
            ]
        )
        var out = q.collect(engine="cpu")
        comptime R = DType.int64 if size_of[Scalar[D]]() <= 4 else D
        assert_equal(out.item(1, "s").numeric[R](), Scalar[R](15))
        assert_equal(out.item(1, "m").float64(), Float64(7.5))
        _assert_device(q, out, True)
    var masked = DataFrame(
        [Series("v", Column[UInt64]([UInt64.max, 4, 8], [False, True, True]))]
    )
    var q = masked.lazy().select(col("v").rolling_mean(3, 1))
    var expected = DataFrame(
        [Series("v", Column[Float64]([0, 4, 6], [False, True, True]))]
    )
    assert_true(q.collect(engine="cpu").equals(expected))
    _assert_device(q, expected, True)


# requires: metal
def test_metal_row_rolling_public_projection_completes_on_device() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame([Series._from_chunks([_part(0, 15), _part(15, 25)])])
    var q = frame.lazy().select_exprs(
        [
            col("x").rolling_mean(8, 2, center=True).alias("m"),
            col("x").rolling_sum(5, 1).alias("s"),
        ]
    )
    var expected = q.collect(engine="cpu")
    assert_true(q.collect(accelerator=runtime).equals(expected))
    var profile = q.profile(accelerator=runtime)
    assert_true(profile[0].equals(expected))
    var found = False
    ref stages = profile[1]
    for row in range(stages.height()):
        if (
            stages.item(row, "result_used").bool()
            and stages.item(row, "gpu_launches").int64() > 0
        ):
            assert_equal(stages.item(row, "result_device").string(), "metal")
            assert_equal(
                stages.item(row, "device_status").string(), "completed"
            )
            assert_equal(
                stages.item(row, "gpu_launches").int64(),
                stages.item(row, "gpu_completed_launches").int64(),
            )
            assert_equal(stages.item(row, "fallback_reason").string(), "")
            found = True
    assert_true(found)


def test_metal_row_rolling_rejects_repeating_storage_without_expansion() raises:
    var n = 8193
    var compact = Column[Int64]._repeated(Int64(17), n, False)
    var f = DataFrame([Series("x", compact.copy())])
    var q = f.lazy().select(col("x").rolling_sum(2))
    var one = DataFrame([_part(0, n)]).lazy().select(col("x").rolling_sum(2))
    var many = (
        DataFrame([Series._from_chunks([_part(0, 17), _part(17, n - 17)])])
        .lazy()
        .select(col("x").rolling_sum(2))
    )
    var plain_plan = plan_row_rolling(one)
    var multi_plan = plan_row_rolling(many)
    assert_true(Bool(plain_plan))
    assert_true(Bool(multi_plan))
    assert_false(
        row_rolling_layout_keys(one, plain_plan.value())[1]
        == row_rolling_layout_keys(many, multi_plan.value())[1]
    )
    assert_false(Bool(plan_row_rolling(q)))
    assert_equal(row_rolling_layout_keys(q, plain_plan.value())[0], "")
    assert_false(compact._data[].repeat.value()[].is_filled())
    assert_false(compact._bits[].repeat.value()[].is_filled())


# requires: metal
def test_metal_row_rolling_scan_projection_and_failure() raises:
    var f = DataFrame(
        [_part(0, 7), Series("hidden", Column[Int32]([9, 9, 9, 9, 9, 9, 9]))]
    )
    var q = f.lazy().with_columns(col("x").rolling_sum(2, 1).alias("s"))
    q._plan._nodes[0].set_scan_projection(["x"])
    var expected = (
        f.select(["x"])
        .lazy()
        .with_columns(col("x").rolling_sum(2, 1).alias("s"))
        .collect(engine="cpu")
    )
    _assert_device(q, expected, True)
    q._plan._nodes[0].source_failure = "failed test source"
    assert_false(Bool(plan_row_rolling(q)))


# requires: metal
def test_metal_row_rolling_budgets_only_a_tile_of_result_staging() raises:
    comptime if METAL_TARGET:
        var rows = 4_103
        var source = DataFrame([_part(0, rows)])
        var query = source.lazy().select_exprs(
            [
                col("x").rolling_sum(259, 3).alias("sum"),
                col("x").rolling_mean(261, 11, center=True).alias("mean"),
            ]
        )
        var expected = query.collect(engine="cpu")
        var stats = ArcPointer(DeviceObservation())
        query._plan._device_observation = stats
        # Prefix levels need rows + 33 + 1 states. After the copied input,
        # its validity and the dummy binding, leave exactly 257 result rows.
        var prefix = (rows + 33 + 1) * 16
        var input = rows * 8 + (rows + 1 + 7) // 8
        query._plan._device_memory_limit = prefix + input + 1 + 257 * 16
        var actual, _ = execute_row_rolling(query, False)
        assert_true(actual.equals(expected))
        assert_equal(stats[].download_bytes.load(), Int64(rows * 16 * 2))
        assert_true(stats[].completed_launches.load() > 2)


# requires: metal
def test_metal_rolling_batch_tail_and_single_tile_budget() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([_part(0, 65539)])
    var outputs: List[Expr] = [
        col("x").rolling_sum(2).alias("a"),
        col("x").rolling_mean(3, 1, center=True).alias("b"),
        col("x").rolling_sum(4).alias("c"),
        col("x").rolling_mean(5).alias("d"),
        col("x").rolling_sum(6).alias("e"),
    ]
    var q = frame.lazy().select_exprs(outputs)
    var expected = q.collect(engine="cpu")
    comptime if METAL_TARGET:
        var single = frame.lazy().select_exprs([outputs[0].copy()])
        var stats = ArcPointer(DeviceObservation())
        single._plan._device_observation = stats
        _ = execute_row_rolling(single, False)
        var budget = Int(stats[].peak_reserved_bytes.load())
        for tight in [False, True]:
            var observed = ArcPointer(DeviceObservation())
            q._plan._device_observation = observed
            if tight:
                q._plan._device_memory_limit = budget
            var result = execute_row_rolling(q, False)
            assert_true(result[0].equals(expected))
            # One copy wait, then two tiles for each batch of four or one.
            assert_equal(observed[].waits.load(), Int64(11 if tight else 5))


# requires: metal
def test_metal_cumulative_integer_windows_share_nullable_prefixes() raises:
    from tests.support.metal_outcomes import require_metal, same_outcome

    var runtime = require_metal()
    var frame = DataFrame(
        [Series._from_chunks([_part(0, 129), _part(129, 16387)])]
    )
    var exprs: List[Expr] = [
        col("x").cum_sum().alias("prefix"),
        col("x").cum_sum(True).alias("suffix"),
        col("x").cum_count().alias("n"),
        col("x").cum_count(True).alias("rn"),
        col("x").rolling_mean(7, 1).alias("avg"),
    ]
    var q = frame.lazy().select_exprs(exprs)
    var expected = q.collect(engine="cpu")
    _assert_device(q, expected, True)
    assert_true(q.collect(accelerator=runtime).equals(expected))
    var empty = frame.clear().lazy().select_exprs(exprs)
    _assert_device(empty, empty.collect(engine="cpu"), False)
    comptime types: Array[DType, 5] = [
        DType.int8,
        DType.uint16,
        DType.int32,
        DType.uint32,
        DType.uint64,
    ]
    comptime for k in range(len(types)):
        comptime D = types[k]
        var values = Column[Scalar[D]](
            [Scalar[D](3), 0, 5, 7, 1], [True, False, True, True, True]
        )
        var small = DataFrame([Series("x", values^)]).lazy().select_exprs(exprs)
        _assert_device(small, small.collect(engine="cpu"), True)
    var overflow = DataFrame([Series("x", Column[Int32]([Int32.max, 1, -1]))])
    same_outcome(overflow.lazy().select(col("x").cum_sum()))


# requires: metal
def test_metal_cumulative_extrema_tiled_carries_nulls_and_reverse() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = List[Int32]()
    var valid = List[Bool]()
    # More than 128 tiles exercises the recursive carry pass.
    for i in range(16522):
        values.append(Int32((i * 19) % 41) - 20)
        valid.append(i % 17 != 0 and not (128 <= i < 512))
    values[101] = Int32.min
    values[16450] = Int32.max
    var frame = DataFrame([Series("x", Column[Int32](values^, valid))])
    var observed = ArcPointer(DeviceObservation())
    for reverse in [False, True]:
        for maximum in [False, True]:
            var expression = (
                col("x")
                .cum_max(reverse) if maximum else col("x")
                .cum_min(reverse)
            )
            var query = frame.lazy().select(expression.alias("out"))
            var expected = query.collect(engine="cpu")
            query._plan._device_observation = observed
            var actual, _ = execute_row_rolling(query, False)
            assert_true(actual.equals(expected))
    var wide = DataFrame(
        [
            Series("x", Column[Int64]([Int64.min, -1, 4, Int64.max])),
            Series("y", Column[Int32]([0, 1, 2, 3])),
        ]
    )
    var augmented = wide.lazy().with_columns(
        col("x").cum_max(True).alias("feature")
    )
    assert_true(
        execute_row_rolling(augmented, True)[0].equals(
            augmented.collect(engine="cpu")
        )
    )
    assert_true(observed[].launches.load() >= 16)
    assert_equal(
        observed[].launches.load(), observed[].completed_launches.load()
    )


# requires: metal
def test_metal_directional_fill_sliced_chunk_limits_and_payloads() raises:
    from dataframe import StringColumn
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var valid = List[Bool]()
    var values = List[Float64]()
    var n = 16522
    for i in range(n):
        values.append(Float64(i) + 0.000000000001)
        valid.append(i in [2, 125, 512, 16386, 16518])
    var data = Series("x", Column[Float64](values^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    data.slice(0, 127),
                    data.slice(127, 16384),
                    data.slice(16511, 11),
                ]
            )
        ]
    )
    for reverse in [False, True]:
        for limit in [-1, 0, 2, 500]:
            var expr = (
                col("x")
                .backward_fill(limit) if reverse else col("x")
                .forward_fill(limit)
            )
            var query = frame.lazy().select(expr.alias("result"))
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            var actual = execute_row_rolling(query)[0].copy()
            var picks = List[Int](length=n, fill=-1)
            var last = -1
            for i in range(n):
                var row = n - 1 - i if reverse else i
                if valid[row]:
                    last = row
                if last >= 0 and (limit < 0 or abs(row - last) <= limit):
                    picks[row] = last
            var expected = DataFrame(
                [data.take_or_null(picks).rename("result")]
            )
            assert_true(actual.equals(expected))
            assert_true(actual.equals(query.collect(engine="cpu")))
            assert_true(obs[].completed_launches.load() >= 5)
            assert_equal(obs[].upload_bytes.load(), Int64((n + 7) // 8))
            assert_equal(obs[].download_bytes.load(), Int64(n * 4))
    from dataframe.execution_settings import DEVICE_MEMORY_BUDGET_ERROR

    var tiny = frame.lazy().select(col("x").forward_fill())
    var constrained = ArcPointer(DeviceObservation())
    tiny._plan._device_observation = constrained
    tiny._plan._device_memory_limit = 32
    with assert_raises(contains=DEVICE_MEMORY_BUDGET_ERROR):
        _ = execute_row_rolling(tiny)
    assert_equal(constrained[].launches.load(), Int64(0))
    var text = Series(
        "s",
        StringColumn(
            ["skip", "", "雪", "", "", "a", ""],
            [True, False, True, False, False, True, False],
        ),
    ).slice(1, 6)
    var table = DataFrame(
        [
            text.copy(),
            Series(
                "v",
                Column[Int32](
                    [0, 1, 2, 3, 4, 5], [False, True, False, False, True, False]
                ),
            ),
        ]
    )
    var expected = table.take([0, 1, 1, 3, 4, 4])
    var fwd = table.lazy().fill_null(strategy="forward", limit=1)
    assert_true(execute_row_rolling(fwd)[0].equals(expected))
    assert_true(fwd.collect(engine="cpu").equals(expected))
    var routed = fwd.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var q = table.lazy().with_columns(
        col("s").fill_null(strategy="backward", limit=1)
    )
    var actual = execute_row_rolling(q)[0].copy()
    assert_true(actual.equals(q.collect(engine="cpu")))
    assert_true(
        actual.equals(
            DataFrame([text.take([1, 1, 2, 4, 4, 5]), table.column("v")])
        )
    )
    var empty = table.clear()
    assert_true(
        execute_row_rolling(empty.lazy().select(col("s").forward_fill()))[
            0
        ].height()
        == 0
    )
    assert_false(Bool(plan_row_rolling(table.lazy().fill_null(strategy="min"))))
    assert_false(
        Bool(
            plan_row_rolling(table.lazy().select((col("v") + 1).forward_fill()))
        )
    )


# requires: metal
def test_metal_short_int32_rolling_variance_std_match_cpu() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = Series(
        "x",
        Column[Int32](
            [
                100000000,
                100000001,
                100000004,
                100000008,
                100000009,
                Int32.max,
                Int32.min,
                100000003,
            ],
            [True, True, False, True, True, True, True, True],
        ),
    )
    var frame = DataFrame([values^])
    for center in [False, True]:
        var names = ["var", "std"]
        var expressions = [
            col("x").rolling_var(4, 2, 1, center=center).alias("var"),
            col("x").rolling_std(4, 2, 1, center=center).alias("std"),
        ]
        for k in range(len(expressions)):
            var name = names[k]
            var one = frame.lazy().select(expressions[k])
            var plan = plan_row_rolling(one)
            assert_true(Bool(plan))
            var actual = execute_row_rolling(one)[0].copy()
            var expected = one.collect(engine="cpu")
            for row in range(frame.height()):
                assert_equal(
                    actual.item(row, name).is_null(),
                    expected.item(row, name).is_null(),
                )
                if not expected.item(row, name).is_null():
                    var difference = abs(
                        actual.item(row, name).float64()
                        - expected.item(row, name).float64()
                    )
                    assert_true(
                        difference
                        <= 1e-10
                        * max(
                            Float64(1),
                            abs(expected.item(row, name).float64()),
                        )
                    )
        var rejected = frame.lazy().select(col("x").rolling_var(129))
        assert_false(Bool(plan_row_rolling(rejected)))
        var weighted = frame.lazy().select(
            col("x").rolling_std(4, weights=[1, 1, 1, 1])
        )
        assert_false(Bool(plan_row_rolling(weighted)))

    var budgeted = frame.lazy().select(col("x").rolling_var(4))
    var observation = ArcPointer(DeviceObservation())
    budgeted._plan._device_observation = observation
    budgeted._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_row_rolling(budgeted)
    assert_equal(observation[].launches.load(), Int64(0))


# requires: metal
def test_metal_rolling_variance_carries_and_bounded_output() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var n = 271
    var values = List[Int32](capacity=n)
    for i in range(n):
        values.append(Int32.min if i % 2 == 0 else Int32.max)
    var frame = DataFrame([Series("x", Column[Int32](values^))])
    var q = frame.lazy().select(col("x").rolling_var(128, 128, 0))
    var observation = ArcPointer(DeviceObservation())
    q._plan._device_observation = observation
    q._plan._device_memory_limit = 4096
    var result = execute_row_rolling(q, False)[0].copy()
    var out = result.column("x")
    assert_equal(out.null_count(), 127)
    for row in range(127, n):
        assert_equal(out.float64().value(row), Float64(2147483647.5) ** 2)
    assert_true(observation[].completed_launches.load() > 1)
    assert_true(observation[].peak_reserved_bytes.load() <= 4096)
    assert_true(result.equals(q.collect(engine="cpu")))


# requires: metal
def test_metal_rolling_float_tree_order_chunks_and_tiles() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime
    from dataframe import DataType
    from std.memory import bitcast

    var runtime = require_metal()
    var wide = List[Float64]()
    var valid = List[Bool]()
    for i in range(620):
        # Nonassociative terms make a naive left fold or a prefix
        # subtraction disagree with the CPU's 16-row segment tree.
        var v = Float64((i % 13) - 7) / Float64(3)
        if i % 29 == 2:
            v = 1e25
        if i % 29 == 8:
            v = -1e25
        if i % 41 == 9:
            v = bitcast[DType.float64](UInt64(1))
        wide.append(v)
        valid.append(i % 11 != 7 and i >= 12)
    var data = Series("d", Column[Float64](wide^, valid))
    var d = Series._from_chunks(
        [data.slice(3, 48), data.slice(51, 223), data.slice(274, 337)]
    )
    var f = d.cast(DataType.FLOAT32).rename("f")
    var frame = DataFrame([d.copy(), f.copy()])
    var outputs: List[Expr] = [
        col("f").rolling_sum(16, 1).alias("s"),
        col("d").rolling_mean(33, 8, center=True).alias("m"),
        col("f").rolling_mean(128, 42, center=True).alias("mf"),
        col("d").rolling_sum(255, 2).alias("sd"),
        col("d").rolling_mean(7).alias("strict"),
    ]
    var q = frame.lazy().with_columns(outputs)
    var plan = plan_row_rolling(q)
    assert_true(Bool(plan))
    assert_equal(row_rolling_layout_keys(q, plan.value())[0], String())
    var expected = q.collect(engine="cpu")
    assert_equal(expected.column("s").dtype(), DataType.FLOAT32)
    assert_equal(expected.column("mf").dtype(), DataType.FLOAT64)
    assert_true(expected.item(0, "s").is_null())
    var direct = execute_row_rolling(q, False)
    assert_equal(direct[0].columns(), expected.columns())
    for name in expected.columns():
        assert_true(
            direct[0].select([name]).equals(expected.select([name])), name
        )
    assert_true(direct[0].equals(expected))
    var result = q.profile(accelerator=MetalRuntime(memory_limit_bytes=12288))
    assert_true(result[0].equals(expected))
    var end = result[1].height() - 1
    assert_equal(result[1].item(end, "result_device").string(), "metal")
    assert_true(result[1].item(end, "peak_reserved_bytes").int64() <= 12288)
    assert_true(result[1].item(end, "gpu_completed_launches").int64() > 10)
    var limited = q.copy()
    var observed = ArcPointer(DeviceObservation())
    limited._plan._device_observation = observed
    limited._plan._device_memory_limit = 8191
    with assert_raises(contains="budget"):
        _ = execute_row_rolling(limited)
    assert_equal(observed[].launches.load(), Int64(0))
    var empty = frame.clear().lazy().with_columns(outputs)
    assert_true(
        execute_row_rolling(empty)[0].equals(empty.collect(engine="cpu"))
    )
    for expr in [
        col("d").rolling_mean(3, weights=[1, 2, 3]),
        col("f").rolling_var(5),
    ]:
        assert_false(Bool(plan_row_rolling(frame.lazy().select(expr))))
    var inf = Float64(1) / Float64(0)
    var special = DataFrame(
        [
            Series(
                "d",
                Column[Float64](
                    [0, -inf, inf, 1, Float64(FloatLiteral.nan), -0.0, 3]
                ),
            )
        ]
    )
    var special_q = special.lazy().select_exprs(
        [
            col("d").rolling_mean(2, 1).alias("avg"),
            col("d").rolling_sum(2, 1).alias("total"),
        ]
    )
    var special_result = special_q.profile(accelerator=runtime)
    assert_true(special_result[0].equals(special_q.collect(engine="cpu")))
    assert_equal(
        special_result[1]
        .item(special_result[1].height() - 1, "result_device")
        .string(),
        "metal",
    )


# requires: metal
def test_metal_wide_fixed_measurements_share_trees() raises:
    from dataframe import DataType
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal
    from std.memory import bitcast

    _ = require_metal()
    var values = List[Float64]()
    var valid = List[Bool]()
    for i in range(5014):
        var x = Float64(i % 17 - 8) / Float64(7)
        if i % 53 == 1:
            x = 1e28
        elif i % 53 == 9:
            x = -1e28
        elif i % 37 == 11:
            x = bitcast[DType.float64](UInt64(1))
        values.append(x)
        valid.append(i > 70 and i % 13 != 0)
    var data = Series("d", Column[Float64](values^, valid))
    var sliced = Series._from_chunks(
        [data.slice(3, 257), data.slice(260, 3971), data.slice(4231, 775)]
    )
    var frame = DataFrame(
        [sliced.copy(), sliced.cast(DataType.FLOAT32).rename("f")]
    )
    var d = col("d")
    var outputs: List[Expr] = [
        d.rolling_sum(4096, 0, center=True).alias("total"),
        col("f").rolling_mean(257, 1).alias("trailing"),
        d.rolling_mean(4096, 122, center=True).alias("average"),
        d.rolling_sum(4096, center=True).alias("strict"),
        col("f").rolling_sum(256, 1, center=True).alias("second"),
        d.rolling_sum(8999, 4).alias("longer"),
        d.rolling_mean(8999).alias("incomplete"),
    ]
    var query = frame.lazy().with_columns(outputs)
    var expected = query.collect(engine="cpu")
    assert_true(expected.item(0, "longer").is_null())
    assert_equal(expected.column("incomplete").null_count(), frame.height())
    var profile = query.profile(
        accelerator=MetalRuntime(memory_limit_bytes=186000)
    )
    assert_true(profile[0].equals(expected))
    var last = profile[1].height() - 1
    assert_equal(profile[1].item(last, "result_device").string(), "metal")
    assert_true(profile[1].item(last, "peak_reserved_bytes").int64() <= 186000)
    assert_true(profile[1].item(last, "gpu_completed_launches").int64() > 20)
    # Two measures and two thresholds share the same tree, readback and
    # upload even when the tile boundaries cut through complete nodes.
    var together = frame.lazy().select_exprs(
        [outputs[0].copy(), outputs[2].copy(), outputs[3].copy()]
    )
    var one = frame.lazy().select(outputs[0])
    var single = ArcPointer(DeviceObservation())
    var multiple = ArcPointer(DeviceObservation())
    one._plan._device_observation = single
    together._plan._device_observation = multiple
    one._plan._device_memory_limit = 156000
    together._plan._device_memory_limit = 156000
    _ = execute_row_rolling(one)
    assert_true(
        execute_row_rolling(together)[0].equals(together.collect(engine="cpu"))
    )
    assert_true(single[].completed_launches.load() > 4)
    assert_equal(
        single[].completed_launches.load(), multiple[].completed_launches.load()
    )
    assert_equal(
        single[].download_bytes.load(), multiple[].download_bytes.load()
    )
    assert_equal(multiple[].download_bytes.load(), Int64(16 * frame.height()))
    # The first measure fits. The second needs one 256-row frame, 16
    # first-level nodes and one second-level node, plus one packed output.
    var refused = frame.lazy().select_exprs(
        [d.rolling_mean(3).alias("simple"), d.rolling_sum(256).alias("too_big")]
    )
    var failed = ArcPointer(DeviceObservation())
    refused._plan._device_observation = failed
    refused._plan._device_memory_limit = 32 * 256 + 16 * 17 + 48 - 1
    with assert_raises(contains="budget"):
        _ = execute_row_rolling(refused)
    assert_equal(failed[].launches.load(), Int64(0))


# requires: metal
def test_metal_half_fixed_measurements_keep_dtype_and_empty_rules() raises:
    from dataframe import DataType
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var values = List[Float16]()
    var present = List[Bool]()
    for i in range(841):
        values.append(Float16(i % 43 - 21) * Float16(0.125))
        present.append(i > 300 and i % 19 != 0)
    var samples = Series("h", Column[Float16](values^, present))
    var x = col("h")
    var frame = DataFrame(
        [Series._from_chunks([samples.slice(7, 252), samples.slice(259, 577)])]
    )
    var outputs: List[Expr] = [
        x.rolling_sum(3, 0).alias("short"),
        x.rolling_mean(12, 1, center=True).alias("narrow"),
        x.rolling_sum(256, 0).alias("total"),
        x.rolling_mean(256, 0).alias("avg"),
        x.rolling_sum(513, 200, center=True).alias("middle"),
        x.rolling_mean(999, 1, center=True).alias("long"),
    ]
    for source in [frame.copy(), frame.clear()]:
        var q = source.lazy().select_exprs(outputs)
        var expected = q.collect(engine="cpu")
        var actual = q.collect(accelerator=runtime)
        assert_true(actual.equals(expected))
        assert_equal(actual.column("short").dtype(), DataType.FLOAT16)
        assert_equal(actual.column("total").dtype(), DataType.FLOAT16)
        assert_equal(actual.column("avg").dtype(), DataType.FLOAT64)
        if source.height():
            assert_true(actual.item(0, "total").is_null())
            assert_true(actual.item(0, "avg").is_null())
            assert_true(Bool(plan_row_rolling(q)))
            assert_true(execute_row_rolling(q)[0].equals(expected))
