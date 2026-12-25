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
