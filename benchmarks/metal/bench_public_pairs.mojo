"""Paired reductions through public CPU, forced and automatic plans and explicit Metal snapshots.

Build against the Metal provider and run with DATAFRAME_THREADS=4. The fixed
fixture sizes bound every centered product below the signed Int64 limit.
"""
from std.math import isnan, nan, sqrt
from std.testing import assert_equal, assert_raises, assert_true
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, Expr, Series, col, corr, cov
from dataframe.parallel import configured_workers
from dataframe_metal.resident import ResidentFrame


def _metrics() -> List[Expr]:
    return [
        corr(col("x"), col("y")).alias("pearson"),
        cov(col("x"), col("y")).alias("sample"),
    ]


def _check(result: DataFrame, r: Float64, c: Float64) raises:
    assert_equal(result.height(), 1)
    assert_true(abs(result.item(0, "pearson").float64() - r) <= 1e-10)
    assert_true(abs(result.item(0, "sample").float64() - c) <= 1e-8)


def _check_fallback(frame: DataFrame, missing: Bool) raises:
    var plan = frame.lazy().select_exprs(_metrics())
    var observed = plan.profile(engine="accel")
    var fallback = False
    ref report = observed[1]
    for row in range(report.height()):
        if (
            report.item(row, "result_used").bool()
            and report.item(row, "device_status").string() == "cpu_fallback"
        ):
            assert_equal(report.item(row, "result_device").string(), "cpu")
            assert_equal(report.item(row, "gpu_launches").int64(), Int64(0))
            assert_equal(
                report.item(row, "fallback_reason").string(),
                "unsupported_operator_or_dtype",
            )
            fallback = True
    assert_true(fallback)
    for result in [
        observed[0].copy(),
        plan.collect(engine="cpu"),
        plan.collect(engine="auto"),
    ]:
        if missing:
            assert_true(isnan(result.item(0, "pearson").float64()))
            assert_true(isnan(result.item(0, "sample").float64()))
        else:
            _check(result, -1, -1)


def _fallbacks() raises:
    for scale in [Float64(1e-300), 1e-100, 1.0, 1e100, 1e300]:
        var opposite = Float64(1) / scale
        var frame = DataFrame(
            [
                Series("x", Column[Float64]([-scale, 0, scale])),
                Series("y", Column[Float64]([opposite, 0, -opposite])),
            ]
        )
        with assert_raises():
            _ = ResidentFrame(frame)
        _check_fallback(frame, False)
    var invalid = DataFrame(
        [
            Series("x", Column[Float32]([1, nan[DType.float32](), 3])),
            Series("y", Column[Float32]([3, 2, 1])),
        ]
    )
    var snapshot = ResidentFrame(invalid)
    with assert_raises():
        _ = snapshot.select(_metrics())
    _check_fallback(invalid, True)
    print("checked public CPU fallback for unequal scales and NaN")


def _compare(rows: Int, filtered: Bool) raises:
    var xs = List[Int32](capacity=rows)
    var ys = List[Int32](capacity=rows)
    var xv = List[Bool](capacity=rows)
    var yv = List[Bool](capacity=rows)
    var n = Int64(0)
    var sx = Int64(0)
    var sy = Int64(0)
    var xx = Int64(0)
    var yy = Int64(0)
    var xy = Int64(0)
    for i in range(rows):
        var x = Int64(i % 256) - 128
        var y = Int64((i * 17) % 255) - 126
        xs.append(x.cast[DType.int32]())
        ys.append(y.cast[DType.int32]())
        xv.append(i % 11 != 0)
        yv.append(i % 13 != 0)
        if xv[i] and yv[i] and (not filtered or x >= 0):
            n += 1
            sx += x
            sy += y
            xx += x * x
            yy += y * y
            xy += x * y
    var numerator = Float64(n * xy - sx * sy)
    var r = numerator / sqrt(
        Float64(n * xx - sx * sx) * Float64(n * yy - sy * sy)
    )
    var c = numerator / Float64(n * (n - 1))
    var frame = DataFrame(
        [
            Series("x", Column[Int32](xs^, xv)),
            Series("y", Column[Int32](ys^, yv)),
        ]
    )
    var exprs = _metrics()
    var base = frame.lazy()
    var query = (
        base.filter(col("x") >= 0) if filtered else base.copy()
    ).select_exprs(exprs)
    # An eligible filter alone must not count as a successful pair reduction.
    # The direct Int32 kernel returns nine Int64 words per partial.
    var forced = query.profile(engine="accel")
    _check(forced[0], r, c)
    ref report = forced[1]
    var selected = False
    for row in range(report.height()):
        if (
            report.item(row, "result_used").bool()
            and report.item(row, "result_device").string() == "metal"
        ):
            var completed = report.item(row, "gpu_completed_launches").int64()
            assert_true(completed > 0)
            assert_equal(report.item(row, "gpu_launches").int64(), completed)
            assert_equal(
                report.item(row, "device_status").string(), "completed"
            )
            var downloads = report.item(row, "download_bytes").int64()
            if downloads == Int64(min(1024, (rows + 255) // 256) * 9 * 8):
                selected = True
                print(
                    "forced",
                    rows,
                    filtered,
                    completed,
                    report.item(row, "upload_bytes").int64(),
                    downloads,
                    report.item(row, "peak_reserved_bytes").int64(),
                )
    assert_true(selected)
    var auto_profile = query.profile(engine="auto")
    _check(auto_profile[0], r, c)
    for i in range(auto_profile[1].height()):
        assert_equal(auto_profile[1].item(i, "gpu_launches").int64(), Int64(0))
    var started = perf_counter_ns()
    var table = ResidentFrame(frame)
    var setup = perf_counter_ns() - started
    print("setup", rows, filtered, setup, table.transfers()[0])
    var engines: List[String] = ["cpu", "accel", "auto", "resident"]
    # Warm each path once, then rotate each through every position twice.
    for trial in range(9):
        for slot in range(4):
            ref engine = engines[(trial + slot) % 4]
            var before = table.transfers()
            var result: DataFrame
            started = perf_counter_ns()
            if engine != "resident":
                result = query.collect(engine=engine)
            elif filtered:
                result = table.filter(col("x") >= 0).select(exprs)
            else:
                result = table.select(exprs)
            var elapsed = perf_counter_ns() - started
            var after = table.transfers()
            _check(result, r, c)
            assert_equal(after[3] - before[3], 1 if engine == "resident" else 0)
            print(
                "sample",
                rows,
                filtered,
                trial,
                engine,
                elapsed,
                after[0] - before[0],
                after[1] - before[1],
                after[3] - before[3],
            )


def main() raises:
    print("workers", configured_workers())
    _fallbacks()
    for size in [65536, 1048576]:
        for filtered in [False, True]:
            _compare(size, filtered)
