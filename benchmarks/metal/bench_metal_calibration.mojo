"""Capture identified, independently checked placement samples as JSONL.

Run with the packaged provider being calibrated. Optional arguments: number
of repetitions (>=3), then three or more row counts. Defaults: five repeats
at 50M, 75M and 100M rows. Progress/errors go to stderr via the runtime;
stdout contains only capture records for
benchmarks/tools/apple/metal_calibration.py.
"""
from std.sys import argv
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, Expr, LazyFrame, Series, col
from dataframe_metal.calibration_capture import _check, capture
from dataframe_metal.calibration import calibration_status, identity_json
from dataframe_metal.metal import MetalRuntime
from dataframe.json.value import json_quote
from std.utils.numerics import inf
from std.math import nan


def _classification(rows: Int, nulls: Bool) raises -> DataFrame:
    var f = List[Float32](capacity=rows)
    var i = List[Int32](capacity=rows)
    var fv = List[Bool](capacity=rows if nulls else 0)
    var iv = List[Bool](capacity=rows if nulls else 0)
    for row in range(rows):
        if row % 8 == 2:
            f.append(inf[DType.float32]())
        elif row % 8 == 3:
            f.append(-inf[DType.float32]())
        elif row % 8 == 4:
            f.append(nan[DType.float32]())
        else:
            f.append(Float32(row % 16 - 8) / 4)
        i.append(Int32(row % 16 - 8))
        if nulls:
            fv.append(row % 16 != 7)
            iv.append(row % 8 != 1)
    if nulls:
        return DataFrame(
            [
                Series("f", Column[Float32](f^, fv)),
                Series("i", Column[Int32](i^, iv)),
            ]
        )
    return DataFrame(
        [Series("f", Column[Float32](f^)), Series("i", Column[Int32](i^))]
    )


def _table(rows: Int, nulls: Bool) raises -> DataFrame:
    var a = List[Float32](capacity=rows)
    var b = List[Float32](capacity=rows)
    var d = List[Float32](capacity=rows)
    var i = List[Int32](capacity=rows)
    var p = List[Int32](capacity=rows)
    var av = List[Bool](capacity=rows if nulls else 0)
    var bv = List[Bool](capacity=rows if nulls else 0)
    var dv = List[Bool](capacity=rows if nulls else 0)
    var pv = List[Bool](capacity=rows if nulls else 0)
    for row in range(rows):
        a.append(Float32(row % 16 - 8) / 4)
        b.append(Float32((row * 3) % 8 - 4) / 2)
        d.append(Float32((row * 5) % 32 - 16) / 8)
        i.append(Int32(row % 16 - 8))
        p.append(Int32(row % 4))
        if nulls:
            av.append(row % 8 != 1)
            bv.append(row % 16 != 3)
            dv.append(row % 32 != 7)
            pv.append(row % 16 != 5)
    if nulls:
        return DataFrame(
            [
                Series("a", Column[Float32](a^, av)),
                Series("b", Column[Float32](b^, bv)),
                Series("d", Column[Float32](d^, dv)),
                Series("i", Column[Int32](i^, av)),
                Series("p", Column[Int32](p^, pv)),
            ]
        )
    return DataFrame(
        [
            Series("a", Column[Float32](a^)),
            Series("b", Column[Float32](b^)),
            Series("d", Column[Float32](d^)),
            Series("i", Column[Int32](i^)),
            Series("p", Column[Int32](p^)),
        ]
    )


def _chunks(frame: DataFrame, count: Int) raises -> DataFrame:
    if count == 1:
        return frame.copy()
    var columns = List[Series]()
    for name in frame.columns():
        var parts = List[Series]()
        for i in range(count):
            var first = frame.height() * i // count
            var last = frame.height() * (i + 1) // count
            parts.append(frame.column(name).slice(first, last - first))
        columns.append(Series._from_chunks(parts))
    return DataFrame(columns^)


def _reference(rows: Int, nulls: Bool, mode: Int) raises -> DataFrame:
    if mode == 11:
        var finite_sum = Int64(0)
        for row in range(16):
            if row % 8 in [2, 3, 4] or (nulls and (row == 7 or row % 8 == 1)):
                continue
            var weight = Int64(rows // 16 + Int(row < rows % 16))
            finite_sum += Int64(row - 8) * weight
        return DataFrame([Series("sum", Column[Int64]([finite_sum]))])
    # A period covers all values, predicates and independent null masks.
    var integer = Int64(0)
    var count = Int64(0)
    var sales = Float64(0)
    var discount = Float64(0)
    var quantity_count = Int64(0)
    var sales_count = Int64(0)
    var low = Int32.max
    var high = Int32.min
    var product_low = Float32.max_finite
    var product_high = -Float32.max_finite
    for row in range(32):
        var weight = Int64(rows // 32 + Int(row < rows % 32))
        var p = row % 4 != 0 and (not nulls or row % 16 != 5)
        var a = row % 16 > 8 and (not nulls or row % 8 != 1)
        var selected = p and a if mode == 9 else (p or a if mode == 10 else p)
        if not selected:
            continue
        if not nulls or row % 8 != 1:
            if weight:
                low = min(low, Int32(row % 16 - 8))
                high = max(high, Int32(row % 16 - 8))
            integer += Int64(row % 16 - 8) * weight
            count += weight
            if not nulls or row % 16 != 3:
                if weight:
                    var product = (
                        Float32(row % 16 - 8)
                        / 4
                        * (Float32((row * 3) % 8 - 4) / 2)
                    )
                    product_low = min(product_low, product)
                    product_high = max(product_high, product)
                sales_count += weight
                sales += (
                    (Float64(row % 16 - 8) / 4)
                    * (Float64((row * 3) % 8 - 4) / 2)
                    * Float64(weight)
                )
        if not nulls or row % 32 != 7:
            discount += Float64((row * 5) % 32 - 16) / 8 * Float64(weight)
        if not nulls or row % 16 != 3:
            quantity_count += weight
    if mode == 5:
        return DataFrame(
            [
                Series("sum", Column[Int64]([integer])),
                Series("count", Column[Int64]([count])),
                Series(
                    "mean", Column[Float64]([Float64(integer) / Float64(count)])
                ),
                Series("min", Column[Int32]([low])),
                Series("max", Column[Int32]([high])),
            ]
        )
    if mode == 6 or mode == 9 or mode == 10:
        return DataFrame(
            [
                Series("sum", Column[Float32]([Float32(Float64(integer) / 4)])),
                Series("count", Column[Int64]([count])),
                Series(
                    "mean",
                    Column[Float64]([Float64(integer) / Float64(4 * count)]),
                ),
                Series("min", Column[Float32]([Float32(low) / 4])),
                Series("max", Column[Float32]([Float32(high) / 4])),
            ]
        )
    if mode == 8:
        return DataFrame(
            [
                Series("min", Column[Float32]([product_low])),
                Series("max", Column[Float32]([product_high])),
            ]
        )
    if mode == 7:
        return DataFrame(
            [
                Series("min", Column[Int32]([low])),
                Series("max", Column[Float32]([Float32(high) / 4])),
                Series("sales", Column[Float32]([Float32(sales)])),
                Series("count", Column[Int64]([sales_count])),
                Series("mean", Column[Float64]([sales / Float64(sales_count)])),
            ]
        )
    if mode == 0:
        return DataFrame([Series("sum", Column[Int64]([integer]))])
    if mode == 1:
        return DataFrame(
            [
                Series("sum", Column[Int64]([integer])),
                Series("count", Column[Int64]([count])),
                Series(
                    "mean", Column[Float64]([Float64(integer) / Float64(count)])
                ),
            ]
        )
    if mode == 3:
        return DataFrame(
            [
                Series("integer", Column[Int64]([integer])),
                Series("sum", Column[Float32]([Float32(Float64(integer) / 4)])),
                Series("count", Column[Int64]([count])),
                Series(
                    "mean",
                    Column[Float64]([Float64(integer) / Float64(4 * count)]),
                ),
            ]
        )
    if mode == 4:
        return DataFrame(
            [
                Series("sales", Column[Float32]([Float32(sales)])),
                Series("count", Column[Int64]([sales_count])),
                Series("mean", Column[Float64]([sales / Float64(sales_count)])),
                Series("discount", Column[Float32]([Float32(discount)])),
            ]
        )
    return DataFrame(
        [
            Series("sales", Column[Float32]([Float32(sales)])),
            Series("discount", Column[Float32]([Float32(discount)])),
            Series("count", Column[Int64]([quantity_count])),
        ]
    )


def _expressions(mode: Int) -> List[Expr]:
    if mode == 5 or mode == 6 or mode == 9 or mode == 10:
        var value = col("i" if mode == 5 else "a")
        return [
            value.sum().alias("sum"),
            value.count().alias("count"),
            value.mean().alias("mean"),
            value.min().alias("min"),
            value.max().alias("max"),
        ]
    if mode == 8:
        var value = col("a") * col("b")
        return [value.min().alias("min"), value.max().alias("max")]
    if mode == 7:
        var value = col("a") * col("b")
        return [
            col("i").min().alias("min"),
            col("a").max().alias("max"),
            value.sum().alias("sales"),
            value.count().alias("count"),
            value.mean().alias("mean"),
        ]
    if mode == 0:
        return [col("i").sum().alias("sum")]
    if mode == 1:
        return [
            col("i").sum().alias("sum"),
            col("i").count().alias("count"),
            col("i").mean().alias("mean"),
        ]
    if mode == 3:
        return [
            col("i").sum().alias("integer"),
            col("a").sum().alias("sum"),
            col("a").count().alias("count"),
            col("a").mean().alias("mean"),
        ]
    if mode == 4:
        var value = col("a") * col("b")
        return [
            value.sum().alias("sales"),
            value.count().alias("count"),
            value.mean().alias("mean"),
            col("d").sum().alias("discount"),
        ]
    return [
        (col("a") * col("b")).sum().alias("sales"),
        col("d").sum().alias("discount"),
        col("b").count().alias("count"),
    ]


def _query(frame: DataFrame, mode: Int) raises -> LazyFrame:
    var offered = frame.lazy()
    if mode == 11:
        return offered.filter(col("f").is_finite()).select(
            col("i").sum().alias("sum")
        )
    if mode == 9:
        offered = offered.filter((col("p") > 0) & (col("a") > 0))
    elif mode == 10:
        offered = offered.filter((col("p") > 0) | (col("a") > 0))
    else:
        offered = offered.filter(col("p") > 0)
    return offered.select_exprs(_expressions(mode))


def run(repetitions: Int, sizes: List[Int]) raises:
    if len(sizes) < 3 or repetitions < 3:
        raise Error("Measure at least three sizes and three repetitions")
    for rows in sizes:
        if rows < 32 or rows > 100_000_000:
            raise Error(
                "Built-in calibration corpus supports 32 through 100M rows; use capture() for other workloads"
            )
        for nulls in [False, True]:
            var base = _table(rows, nulls)
            for chunks in [1, 8]:
                var frame = _chunks(base, chunks)
                for mode in range(11):
                    var plan = _query(frame, mode)
                    print(
                        capture(
                            plan,
                            _reference(rows, nulls, mode),
                            repetitions,
                            Bool((mode + chunks) % 2),
                        )
                    )


def audit(sizes: List[Int]) raises:
    """Audit actual automatic collection and its placement.

    Set DATAFRAME_HANDOFF_CALIBRATION and DATAFRAME_METAL_PLACEMENT_TRACE
    externally. Completed launch counts distinguish native work from CPU
    adjudication; profile(engine="auto") follows the same placement policy.
    """
    print('{"calibration_status":' + json_quote(calibration_status()) + "}")
    for rows in sizes:
        if rows < 32 or rows > 100_000_000:
            raise Error("Audit corpus supports 32 through 100M rows")
        for nulls in [False, True]:
            var base = _table(rows, nulls)
            for chunks in [1, 8]:
                var frame = _chunks(base, chunks)
                for mode in range(11):
                    var plan = _query(frame, mode)
                    var explanation = plan.explain(engine="auto")
                    var result = plan.collect(engine="auto")
                    if not result.equals(_reference(rows, nulls, mode)):
                        raise Error(
                            "Automatic collection differs from scalar oracle"
                        )
                    print(
                        '{"rows":'
                        + String(rows)
                        + ',"nulls":'
                        + ("true" if nulls else "false")
                        + ',"chunks":'
                        + String(chunks)
                        + ',"mode":'
                        + String(mode)
                        + ',"verified":true,"explain":'
                        + json_quote(explanation)
                        + "}"
                    )


def _measure(
    plan: LazyFrame, expected: DataFrame, engine: String, repetitions: Int
) raises:
    if engine not in ["cpu", "materialized", "metal", "auto"]:
        raise Error("Unknown timing engine")
    for rep in range(repetitions):
        var start = Int(perf_counter_ns())
        var result: DataFrame
        if engine == "metal":
            result = plan.collect(accelerator=MetalRuntime())
        elif engine == "auto":
            result = plan.collect(engine="auto")
        else:
            result = plan.collect(engine="cpu", streaming=engine == "cpu")
        var elapsed = Int(perf_counter_ns()) - start
        _check(result, expected)
        print(
            '{"rep":'
            + String(rep)
            + ',"verified":true,"ns":'
            + String(elapsed)
            + "}"
        )


def _profile(
    plan: LazyFrame, expected: DataFrame, engine: String, repetitions: Int
) raises:
    if engine not in ["auto", "metal"]:
        raise Error("Unknown profiling engine")
    for rep in range(repetitions):
        var start = Int(perf_counter_ns())
        var result = plan.profile(engine="auto") if engine == "auto" else (
            plan.profile(accelerator=MetalRuntime())
        )
        var elapsed = Int(perf_counter_ns()) - start
        _check(result[0], expected)
        ref profile = result[1]
        var operators = List[String]()
        for row in range(profile.height()):
            var launches = profile.item(row, "gpu_launches").int64()
            var completed = profile.item(row, "gpu_completed_launches").int64()
            var device = profile.item(row, "result_device").string()
            var status = profile.item(row, "device_status").string()
            if launches != completed or (
                device == "metal" and (completed == 0 or status != "completed")
            ):
                raise Error(
                    "Incomplete GPU execution in Metal calibration audit"
                )
            operators.append(
                '{"operator":'
                + json_quote(profile.item(row, "operator").string())
                + ',"executor":'
                + json_quote(profile.item(row, "executor").string())
                + ',"device":'
                + json_quote(device)
                + ',"status":'
                + json_quote(status)
                + ',"reason":'
                + json_quote(profile.item(row, "fallback_reason").string())
                + ',"launches":'
                + String(launches)
                + ',"completed":'
                + String(completed)
                + "}"
            )
        print(
            '{"rep":'
            + String(rep)
            + ',"verified":true,"ns":'
            + String(elapsed)
            + ',"operators":['
            + String(",").join(operators)
            + "]}"
        )


def main() raises:
    var args = argv()
    if len(args) > 1 and String(args[1]) in ["capture", "measure", "profile"]:
        var command = String(args[1])
        if len(args) != (7 if command == "capture" else 8):
            raise Error(
                "Expected capture ROWS NULLS CHUNKS MODE REPS or "
                "measure|profile ROWS NULLS CHUNKS MODE REPS ENGINE"
            )
        var rows = Int(String(args[2]))
        var nulls = Int(String(args[3]))
        var chunks = Int(String(args[4]))
        var mode = Int(String(args[5]))
        var repetitions = Int(String(args[6]))
        if (
            rows < 32
            or rows > 100_000_000
            or nulls < 0
            or nulls > 1
            or chunks not in [1, 8]
            or mode < 0
            or mode >= 12
            or repetitions < (3 if command == "capture" else 1)
        ):
            raise Error("Invalid single-case Metal calibration arguments")
        var base = _classification(rows, Bool(nulls)) if mode == 11 else _table(
            rows, Bool(nulls)
        )
        var frame = _chunks(base, chunks)
        var plan = _query(frame, mode)
        var expected = _reference(rows, Bool(nulls), mode)
        if command == "capture":
            print(
                capture(plan, expected, repetitions, Bool((mode + chunks) % 2))
            )
        else:
            var engine = String(args[7])
            if command == "measure":
                try:
                    _measure(plan, expected, engine, repetitions)
                except error:
                    if engine != "materialized":
                        raise error^
                    print(
                        '{"materialized_error":'
                        + json_quote(String(error))
                        + "}"
                    )
            else:
                _profile(plan, expected, engine, repetitions)
                print(
                    '{"calibration_status":'
                    + json_quote(calibration_status())
                    + "}"
                )
            # Hardware and power introspection runs after all timed collects.
            print('{"identity":' + identity_json() + "}")
        return
    if len(args) > 1 and String(args[1]) == "audit":
        var sizes = List[Int]()
        for i in range(2, len(args)):
            sizes.append(Int(String(args[i])))
        if not sizes:
            raise Error("Usage: metal-calibration audit ROWS [ROWS ...]")
        audit(sizes)
        return
    var repetitions = Int(String(args[1])) if len(args) > 1 else 5
    var sizes = List[Int]()
    for i in range(2, len(args)):
        sizes.append(Int(String(args[i])))
    if not sizes:
        sizes = [50_000_000, 75_000_000, 100_000_000]
    run(repetitions, sizes)
