"""Profile representative public queries and distinguish fallback from a used GPU result."""
from std.sys import argv
from std.memory import bitcast
from std.collections import Dict
from dataframe.storage.nested import StructColumn
from dataframe import concat_list, list
from dataframe import (
    Expr,
    max_horizontal,
    any_horizontal,
    all_horizontal,
    coalesce,
    list_distance,
    list_inner_product,
    list_cosine_similarity,
    array_distance,
    array_inner_product,
    array_cosine_similarity,
    field,
    as_struct,
    format,
    grouping,
    grouping_id,
    element,
    arctan2,
    Column,
    ListColumn,
    DataFrame,
    DataType,
    Series,
    StringColumn,
    LazyFrame,
    col,
    lit,
    corr,
    rolling_corr,
    rolling_cov,
    date,
    duration,
    when,
    time,
    datetime,
    int_range,
    concat_str,
    business_day_count,
    cov,
    mean_horizontal,
    sum_horizontal,
    min_horizontal,
)
from dataframe.row_expressions import len as row_len
from dataframe.dtype import CategoricalDictionary
from dataframe_metal.metal import MetalRuntime


def check(
    label: String,
    query: LazyFrame,
    gpu: Bool = True,
    *,
    nonstreaming_budget: Int = -1,
) -> Int:
    # Every case has one terminal output. A launch on an input node alone
    # cannot establish placement of the operation under examination.
    try:
        var streaming = nonstreaming_budget < 0
        var expected = query.collect(engine="cpu", streaming=streaming)
        var automatic = query.profile(engine="auto", streaming=streaming)
        var result = query.profile(
            accelerator=MetalRuntime(memory_limit_bytes=nonstreaming_budget),
            streaming=streaming,
        )
        var same = expected.equals(automatic[0]) and expected.equals(result[0])
        if label in [
            "exp",
            "log",
            "sqrt",
            "sin",
            "cos",
            "tanh",
            "log1p",
            "degrees",
            "radians",
            "log10",
            "arbitrary_base",
            "other_base",
            "decimal_base",
            "log_near_one",
            "log_below_one",
            "tangent",
            "cotangent",
            "cube_root",
            "arcsin",
            "arccos",
            "arctan",
            "two_angles",
            "sinh",
            "cosh",
            "arcsinh",
            "arccosh",
            "arctanh",
        ]:
            var cpu = expected.column("x")
            var gpu = result[0].column("x")
            same = (
                expected.equals(automatic[0])
                and len(cpu) == len(gpu)
                and cpu.dtype() == gpu.dtype()
                and gpu.null_count() == 0
            )
            if not same:
                return 1
            for i in range(len(cpu)):
                var want = cpu.float32().value(i)
                var got = gpu.float32().value(i)
                if want != got:
                    same &= (
                        abs(want - got)
                        <= Float32(3e-6) * max(Float32(1), abs(want))
                        and abs(want) <= Float32.max_finite
                    )
        if label in [
            "double_log",
            "double_log2",
            "double_log10",
            "double_log_base",
            "double_log1p",
            "double_log_abs",
            "double_log_neg",
            "double_log_abs_input",
        ]:
            var want = expected.column("d").float64()
            var got = result[0].column("d").float64()
            same = expected.equals(automatic[0]) and len(want) == len(got)
            if not same:
                return 1
            for i in range(len(want)):
                var a = bitcast[DType.uint64](want.value(i))
                var b = bitcast[DType.uint64](got.value(i))
                same &= got.is_valid(i) and (
                    a == b if a == 0 else max(a, b) - min(a, b) <= 2
                )
        if label in [
            "level_rollup",
            "level_cube",
            "level_sets",
            "tuple_semi",
            "tuple_anti",
            "signed_short_semi",
            "plain_utf8_membership",
        ]:
            var by = expected.columns()
            var ordered = expected.sort(by)
            same = ordered.equals(automatic[0].sort(by)) and ordered.equals(
                result[0].sort(by)
            )
        if label == "cross_pairs" or label == "cross_suffix":
            # The public cross join leaves pair order unspecified. Sorting
            # all fields preserves each pair and its multiplicity.
            var fields = expected.columns()
            var canonical = expected.sort(fields)
            same = canonical.equals(
                automatic[0].sort(fields)
            ) and canonical.equals(result[0].sort(fields))
            if not same:
                print(
                    "mismatched cross inputs",
                    label,
                    expected.height(),
                    automatic[0].height(),
                    result[0].height(),
                )
                for value in [
                    expected.copy(),
                    automatic[0].copy(),
                    result[0].copy(),
                ]:
                    for name in value.columns():
                        var data = String()
                        for row in range(value.height()):
                            var item = value.item(row, name)
                            data += " null" if item.is_null() else " " + String(
                                item.int32()
                            )
                        print(label, name, data)
        var auto_launches = Int64(0)
        for i in range(automatic[1].height()):
            auto_launches += automatic[1].item(i, "gpu_launches").int64()
        ref report = result[1]
        var root = Int64(-1)
        for i in range(report.height()):
            root = max(root, report.item(i, "node").int64())
        var reached = False
        var fallback = False
        for i in range(report.height()):
            if (
                report.item(i, "node").int64() != root
                or not report.item(i, "result_used").bool()
            ):
                continue
            var device = report.item(i, "result_device").string()
            var status = report.item(i, "device_status").string()
            var submitted = report.item(i, "gpu_launches").int64()
            var completed = report.item(i, "gpu_completed_launches").int64()
            var reason = report.item(i, "fallback_reason").string()
            if label == "bounded_grouped_join" and device == "metal":
                same &= (
                    report.item(i, "algorithm").string()
                    == "handoff join aggregation"
                )
            reached |= (
                device == "metal"
                and status == "completed"
                and completed > 0
                and completed == submitted
            )
            fallback |= (
                device == "cpu"
                and submitted == 0
                and completed == 0
                and status in ["cpu_fallback", "cpu"]
            )
            print(
                label,
                same,
                auto_launches,
                device,
                status,
                submitted,
                completed,
                reason,
            )
        var strict = len(argv()) > 1
        var accepted = reached if gpu else fallback
        if not strict and gpu:
            accepted |= fallback
        return Int(
            not (same and accepted and (not strict or auto_launches == 0))
        )
    except error:
        print(label, "error", String(error))
        return 1


def check_features() raises -> Int:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([4, 1, 3, 7, 5], [True, False, True, True, True]),
            ),
            Series(
                "v",
                Column[Float32](
                    [-1, 2, -3, 4, 1], [True, False, True, True, True]
                ),
            ),
        ]
    )
    var fails = 0
    fails += check(
        "quantile", frame.lazy().select(col("x").quantile(0.75).alias("q"))
    )
    fails += check("median", frame.lazy().select(col("v").median()))
    fails += check(
        "projection", frame.lazy().select((col("v") * 2.0).abs().alias("z"))
    )
    fails += check("lag", frame.lazy().select(col("x").shift(1).alias("lag")))
    fails += check("lead", frame.lazy().shift(-1))
    fails += check(
        "finite",
        frame.lazy().filter(col("v").is_finite()).select(col("x").sum()),
    )
    fails += check("prefix", frame.lazy().select(col("x").cum_sum()))
    var text = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["école", "a", "élan", ""], [True, True, False, True]
                ),
            )
        ]
    )
    fails += check(
        "raw_text", text.lazy().filter(col("s").str().starts_with("é"))
    )
    var labels = CategoricalDictionary()
    labels.append("élan")
    labels.append("beta")
    var key = Series("k", Column[UInt32]([0, 1, 0, 1])).with_dtype(
        DataType.categorical(labels^)
    )
    var codes = DataFrame([key^])
    fails += check(
        "categorical", codes.lazy().filter(col("k").cat().starts_with("é"))
    )
    var dtype = DataType.datetime("ms", "UTC")
    var times = DataFrame(
        [
            Series(
                "t", Column[Int64]([4, 2, 0, -2], [True, True, False, True])
            ).with_dtype(dtype)
        ]
    )
    fails += check(
        "temporal_filter", times.lazy().filter(col("t") >= lit(Int64(1), dtype))
    )
    fails += check("temporal_order", times.lazy().sort("t"))
    var dbl = DataFrame([Series("d", Column[Float64]([1, 2, 3]))])
    var doubles = DataFrame(
        [
            Series("a", Column[Float64]([1.5, -2.5, 1e100, 1.0e-200, -0.0])),
            Series(
                "b",
                Column[Float64](
                    [-1.5, 2.5, -1e100, -0.25, 1.0],
                    [True, False, True, True, True],
                ),
            ),
        ]
    )
    var da = col("a")
    var db = col("b")
    var sales = DataFrame(
        [
            Series("a", Column[Float64]([1.5, 2.25, 3.0, 0.25])),
            Series(
                "b",
                Column[Float64](
                    [1.0, 2.0, 4.0, 0.5], [True, True, False, True]
                ),
            ),
        ]
    )
    fails += check(
        "double_price_summary",
        sales.lazy().select_exprs(
            [
                da.min().alias("min_price"),
                da.max().alias("max_price"),
                da.sum().alias("total"),
                db.null_count().alias("missing"),
                db.mean().alias("avg"),
                db.arg_min().alias("first"),
            ]
        ),
    )
    fails += check(
        "double_filtered_extrema",
        sales.lazy()
        .filter(da > 0.5)
        .select_exprs(
            [
                (da * db).min().alias("smallest"),
                (da * db).arg_max().alias("largest_at"),
                (da * db).len().alias("selected"),
                (da * db).null_count().alias("missing"),
            ]
        ),
    )
    fails += check(
        "double_nan_extrema",
        doubles.lazy().select_exprs(
            [
                (da / da).nan_min().alias("propagate"),
                (da / da).max().alias("skip"),
                (da / da).arg_min().alias("first"),
            ]
        ),
    )
    fails += check(
        "double_filtered_nulls",
        sales.lazy().filter(db > 0.0).select((da - db).null_count()),
    )
    fails += check("double_product_sum", sales.lazy().select((da * db).sum()))
    fails += check(
        "double_filtered_weight",
        sales.lazy()
        .filter(db > 0.5)
        .select_exprs(
            [(da * db).sum().alias("weighted"), db.sum().alias("weight")]
        ),
    )
    fails += check(
        "double_filtered_mean",
        sales.lazy().filter((da - db).abs() < 1.0).select((da + db).mean()),
    )
    fails += check("double_add", doubles.lazy().select(da + db))
    fails += check("double_sub", doubles.lazy().select(da - db))
    fails += check(
        "double_scale",
        doubles.lazy().select(((da - 1.25) / 0.5).alias("standard")),
    )
    fails += check(
        "double_contrast",
        doubles.lazy().select(((da - db) / (da + db)).alias("ratio")),
    )
    fails += check(
        "double_distance",
        doubles.lazy().select((da * 2.0 + db * 0.25).abs().alias("dist")),
    )
    fails += check(
        "double_near",
        doubles.lazy().select(((da - db).abs() <= 3.0).alias("near")),
    )
    fails += check("double_threshold", doubles.lazy().select((da / db) > 1.0))
    fails += check(
        "double_compare", doubles.lazy().select(da.abs() == db.abs())
    )
    fails += check("double_close", doubles.lazy().select(da.is_close(db)))
    fails += check(
        "double_close_magnitude",
        doubles.lazy().select(
            da.abs().is_close(db.abs(), abs_tol=0.125, nans_equal=True)
        ),
    )
    fails += check(
        "double_filter", doubles.lazy().filter((da - db).abs() <= 3.0)
    )
    fails += check(
        "double_filter_close",
        doubles.lazy().filter(da.abs().is_close(db.abs())),
    )
    fails += check("double_nan", doubles.lazy().select((da / da).is_nan()))
    fails += check("double_not_nan", doubles.lazy().select(db.is_not_nan()))
    fails += check(
        "double_finite", doubles.lazy().select((db / da).is_finite())
    )
    fails += check(
        "double_infinite", doubles.lazy().select((da / (da + db)).is_infinite())
    )
    fails += check(
        "double_keep_finite", doubles.lazy().filter((db / da).is_finite())
    )
    fails += check("double_keep_nan", doubles.lazy().filter((da / da).is_nan()))
    fails += check(
        "double_features",
        doubles.lazy().with_columns(
            [
                (da + db).alias("a"),
                da.alias("original_a"),
                (da * db).alias("product"),
                (da + db).is_finite().alias("finite"),
                da.cast(DataType.FLOAT32).alias("f"),
            ]
        ),
    )
    fails += check("double_sqrt", doubles.lazy().select(da.sqrt()))
    fails += check(
        "double_distance_norm",
        doubles.lazy().select((da * da + db * db).sqrt()),
    )
    fails += check(
        "double_sqrt_filter", doubles.lazy().filter(da.sqrt().is_finite())
    )
    fails += check("double_multiply", doubles.lazy().select(da * db))
    fails += check("double_divide", doubles.lazy().select(da / db))
    fails += check("double_neg", doubles.lazy().select(-da))
    fails += check("double_abs", doubles.lazy().select(da.abs()))
    fails += check("double_sign", doubles.lazy().select(da.sign()))
    fails += check("double_floor", doubles.lazy().select(da.floor()))
    fails += check("double_ceil", doubles.lazy().select(da.ceil()))
    fails += check("double_round", doubles.lazy().select(da.round()))
    fails += check("double_truncate", doubles.lazy().select(da.truncate()))
    fails += check("double_log", dbl.lazy().select(col("d").log()))
    fails += check("double_log2", dbl.lazy().select(col("d").log(2.0)))
    fails += check("double_log10", dbl.lazy().select(col("d").log10()))
    fails += check("double_log_base", dbl.lazy().select(col("d").log(3.0)))
    fails += check("double_log1p", dbl.lazy().select(col("d").log1p()))
    fails += check(
        "double_log_abs",
        dbl.lazy().select(col("d").log(10.0).abs()),
    )
    fails += check("double_log_neg", dbl.lazy().select(-col("d").log1p()))
    fails += check(
        "double_log_abs_input", dbl.lazy().select((-col("d")).abs().log(3.0))
    )
    fails += check(
        "double_log_floor_cpu",
        dbl.lazy().select(col("d").log(10.0).floor()),
        False,
    )
    return fails


def check_analytics() raises -> Int:
    var fails = 0
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([4, 1, 4, 7, 5], [True, False, True, True, True]),
            ),
            Series("y", Column[Int32]([4, 7, 4, 1, 3])),
        ]
    )
    var p: List[Expr] = [
        corr(col("x"), col("y")).alias("r"),
        cov(col("x"), col("y")).alias("c"),
    ]
    fails += check("pairs", frame.lazy().filter(col("x") > 4).select_exprs(p))
    fails += check(
        "covariance", frame.lazy().select(cov(col("x"), col("y"), ddof=0))
    )
    fails += check(
        "ordinal", frame.lazy().select(col("x").rank("ordinal", True))
    )
    fails += check(
        "position", frame.lazy().select(col("x").arg_sort(True, True))
    )
    fails += check("sort", frame.lazy().select(col("x").sort(False, True)))
    var text = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["école", "a", "élan", ""], [True, True, False, True]
                ),
            )
        ]
    )
    fails += check("characters", text.lazy().select(col("s").str().len_chars()))
    fails += check("bytes", text.lazy().select(col("s").str().len_bytes()))
    var binary = DataFrame([text.column("s").with_dtype(DataType.BINARY)])
    fails += check("binary", binary.lazy().select(col("s").bin().size()))
    var dates = DataFrame(
        [Series("d", Column[Int64]([-1, 0, 11016])).with_dtype(DataType.DATE)]
    )
    fails += check("quarter", dates.lazy().select(col("d").dt().quarter()))
    var tm = DataFrame(
        [
            Series("t", Column[Int64]([-1, 0, 3661000])).with_dtype(
                DataType.datetime("ms")
            )
        ]
    )
    fails += check("hour", tm.lazy().select(col("t").dt().hour()))
    var l = DataFrame([Series("k", Column[Int32]([1, 2, 3]))])
    var r = DataFrame([Series("k", Column[Int32]([2, 3, 4]))])
    var words = DataFrame([Series("word", StringColumn(["é", "東京", "", "é"]))])
    var lookup = DataFrame(
        [
            Series("word", StringColumn(["", "é"])),
            Series("n", Column[Int32]([1, 2])),
        ]
    )
    fails += check(
        "plain_utf8_join",
        words.lazy().join(lookup.lazy(), on=["word"], how="left"),
    )
    fails += check(
        "plain_utf8_membership",
        words.lazy().join(lookup.lazy(), on=["word"], how="semi"),
    )
    var small_left = DataFrame(
        [
            Series("k", Column[Int8]([-128, -1, 0, 127])),
            Series("b", Column[Int16]([-32768, -1, -1, 32767])),
            Series("v", Column[Int32]([1, 2, 3, 4])),
        ]
    )
    var small_right = DataFrame(
        [
            Series("k", Column[Int8]([-1, 127, -128])),
            Series("b", Column[Int16]([-1, 32767, -32768])),
            Series("w", Column[Int32]([2, 3, 4])),
        ]
    )
    fails += check(
        "signed_byte_join",
        small_left.lazy().join(small_right.lazy(), on=["k"], how="left"),
    )
    fails += check(
        "signed_short_join",
        small_left.lazy().join(small_right.lazy(), on=["b"], how="inner"),
    )
    fails += check(
        "signed_tuple_join",
        small_left.lazy().join(small_right.lazy(), on=["k", "b"], how="inner"),
    )
    fails += check(
        "tuple_semi",
        small_left.lazy().join(small_right.lazy(), on=["k", "b"], how="semi"),
    )
    fails += check(
        "tuple_anti",
        small_left.lazy().join(small_right.lazy(), on=["k", "b"], how="anti"),
    )
    fails += check(
        "signed_short_semi",
        small_left.lazy().join(small_right.lazy(), on=["b"], how="semi"),
    )
    fails += check(
        "signed_tuple_group",
        small_left.lazy()
        .group_by(["k", "b"], maintain_order=True)
        .agg(col("v").sum()),
    )
    fails += check("coalesced", l.lazy().join(r.lazy(), on=["k"], how="full"))

    var times = DataFrame([Series("t", Column[Int32]([0, 1, 3, 4]))])
    var timed = DataFrame(
        [
            Series("t", Column[Int32]([1, 2, 2, 3])),
            Series("v", Column[Int32]([4, 7, 9, 10])),
        ]
    )
    var floating_left = DataFrame(
        [Series("k", Column[Float64]([0, 1.25, -2, 0.25]))]
    )
    var floating_right = DataFrame(
        [
            Series("k", Column[Float64]([1.5, -2, 0.5])),
            Series("id", Column[Int32]([9, 8, 7])),
        ]
    )
    fails += check(
        "asof_floating_nearest",
        floating_left.lazy().join_asof(
            floating_right.lazy(),
            on="k",
            strategy="nearest",
            tolerance=Float64(0.25),
        ),
    )
    var large_ticks = DataFrame(
        [Series("k", Column[UInt64]([0, UInt64.max - 1]))]
    )
    var ticks_right = DataFrame(
        [
            Series("k", Column[UInt64]([0, UInt64.max])),
            Series("id", Column[Int32]([7, 9])),
        ]
    )
    fails += check(
        "asof_unsigned_forward",
        large_ticks.lazy().join_asof(
            ticks_right.lazy(), on="k", strategy="forward", tolerance=1
        ),
    )
    fails += check("asof", times.lazy().join_asof(timed.lazy(), on="t"))
    fails += check(
        "asof_forward",
        times.lazy().join_asof(
            timed.lazy(), on="t", strategy="forward", allow_exact_matches=False
        ),
    )
    var quotes = DataFrame(
        [
            Series("t", Column[Int32]([4, 1, 1, 0], [True, True, True, False])),
            Series("symbol", StringColumn(["α", "β", "α", "β"])).cast(
                DataType.CATEGORICAL
            ),
            Series("venue", Column[Int64]([1, 2, 1, 2])),
            Series("lot", Column[Int32]([2, 1, 2, 1])),
            Series("value", Column[Int32]([10, 20, 30, 40])),
        ]
    )
    var trades = DataFrame(
        [
            times.column("t"),
            Series("symbol", StringColumn(["β", "α", "α", "β"])),
            Series("venue", Column[Int64]([2, 1, 1, 2])),
            Series("lot", Column[Int32]([1, 2, 2, 1])),
        ]
    )
    fails += check(
        "asof_mixed_groups",
        trades.lazy().join_asof(
            quotes.lazy(),
            on="t",
            by=["symbol", "venue", "lot"],
            strategy="nearest",
        ),
    )
    fails += check(
        "asof_categorical",
        trades.lazy().join_asof(
            quotes.lazy(), on="t", by=["symbol"], strategy="backward"
        ),
    )
    fails += check(
        "asof_missing_clock",
        times.lazy().join_asof(quotes.lazy(), on="t", strategy="nearest"),
    )
    fails += check(
        "asof_unsorted",
        times.lazy().join_asof(
            timed.take([3, 1, 0, 2]).lazy(), on="t", strategy="forward"
        ),
    )
    fails += check(
        "bits", frame.lazy().select(col("y").bitwise_leading_zeros())
    )
    fails += check(
        "horizontal",
        frame.lazy().select_exprs(
            [
                sum_horizontal([col("x"), col("y")]).alias("xys"),
                min_horizontal([col("x"), col("y")]).alias("lo"),
            ]
        ),
    )
    fails += check(
        "wide",
        frame.lazy().select_exprs(
            [col("x").quantile(0.75).alias("q"), col("y").median().alias("m")]
        ),
    )
    fails += check("trailing", frame.lazy().select(col("x").rolling_max(3, 1)))
    fails += check(
        "centered", frame.lazy().select(col("x").rolling_min(4, 2, center=True))
    )
    return fails


def empty_parity(label: String, query: LazyFrame) -> Int:
    try:
        var expected = query.collect(engine="cpu")
        var result = query.profile(accelerator=MetalRuntime())
        var same = expected.equals(result[0])
        for i in range(result[1].height()):
            same &= result[1].item(i, "gpu_launches").int64() == 0
        print("empty", label, same)
        return Int(not same)
    except error:
        print("empty error", label, String(error))
        return 1


def empty_queries() raises -> Int:
    var frame = DataFrame(
        [
            Series("x", Column[Int32]([1, 2, 3])),
            Series("y", Column[Int32]([4, 7, 2])),
            Series("f", Column[Float32]([1, 2, 3])),
            Series("s", StringColumn(["a", "b", "c"])),
            Series("d", Column[Int64]([1, 2, 3])).with_dtype(DataType.DATE),
        ]
    ).clear()
    var fails = 0
    fails += empty_parity("lag", frame.lazy().select(col("x").shift(1)))
    fails += empty_parity(
        "length", frame.lazy().select(col("s").str().len_bytes())
    )
    fails += empty_parity("date", frame.lazy().select(col("d").dt().year()))
    fails += empty_parity(
        "projection", frame.lazy().select((col("f") * 2.0).abs())
    )
    fails += empty_parity(
        "bits", frame.lazy().select(col("y").bitwise_count_zeros())
    )
    fails += empty_parity(
        "fields", frame.lazy().select(sum_horizontal([col("x"), col("y")]))
    )
    fails += empty_parity("pair", frame.lazy().select(cov(col("x"), col("y"))))
    fails += empty_parity(
        "rolling", frame.lazy().select(col("x").rolling_max(3))
    )
    return fails


def check_more() raises -> Int:
    var fails = 0
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32]([1, 1, 0, 4, 2], [True, True, False, True, True]),
            ),
            Series("y", Column[Int32]([1, 2, 3, 4, 5])),
        ]
    )
    var text = DataFrame(
        [
            Series(
                "s",
                StringColumn(["é", "ee", "ok", ""], [True, True, False, True]),
            )
        ]
    )
    var right = DataFrame(
        [
            Series("x", Column[Int32]([0, 2, 2, 6])),
            Series("y", Column[Int32]([1, 2, 3, 4])),
        ]
    )
    var floats = DataFrame([Series("x", Column[Float32]([0, 1, 4, 9]))])
    fails += check("average", frame.lazy().select(col("x").rank("average")))
    fails += check(
        "string_flag", text.lazy().select(col("s").str().starts_with("é"))
    )
    fails += check(
        "nearest",
        frame.lazy().join_asof(
            right.lazy(), on="x", strategy="nearest", tolerance=2
        ),
    )
    fails += check(
        "tolerance", frame.lazy().join_asof(right.lazy(), on="x", tolerance=0)
    )
    fails += check("diff", frame.lazy().select(col("x").diff(1)))
    fails += check("cum_min", frame.lazy().select(col("x").cum_min()))
    fails += check(
        "cum_max",
        frame.lazy().with_columns([col("x").cum_max(True).alias("m")]),
    )
    fails += check("unique", frame.lazy().select(col("x").is_unique()))
    fails += check("dupes", frame.lazy().select(col("x").is_duplicated()))
    fails += check(
        "first_distinct", frame.lazy().select(col("x").is_first_distinct())
    )
    fails += check(
        "last_distinct", frame.lazy().select(col("x").is_last_distinct())
    )
    fails += check("sqrt", floats.lazy().select(col("x").sqrt()))
    fails += check("exp", floats.lazy().select(col("x").exp()))
    fails += check("log", floats.lazy().select(col("x").log()))
    fails += check("ordered", frame.lazy().select(col("x").last()))
    fails += check("distinct", frame.lazy().select(col("x").n_unique()))
    fails += check("moments", frame.lazy().select(col("y").var(1)))
    fails += check(
        "grouped",
        frame.lazy()
        .group_by("x", maintain_order=True)
        .agg([col("y").sum().alias("total")]),
    )
    fails += check(
        "grouped_distinct",
        frame.lazy()
        .group_by("x", maintain_order=True)
        .agg([col("y").n_unique().alias("count")]),
    )
    var bools = DataFrame(
        [
            Series(
                "b",
                Column[Bool](
                    [True, False, True, False], [True, True, False, True]
                ),
            ),
        ]
    )
    fails += check("logical", bools.lazy().select(col("b").any()))
    fails += check(
        "ignore_null_shift",
        frame.lazy().select(col("x").shift(1, ignore_nulls=True)),
    )
    fails += check(
        "arbitrary_base",
        floats.lazy().select(col("x").log(2.0)),
    )
    return fails


def check_ordered_rows() raises -> Int:
    var frame = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [3, 1, 3, 4, 0, 1, 5, 5],
                    [True, True, True, False, False, True, True, True],
                ),
            ),
            Series(
                "p",
                Column[Int64](
                    [1, 2, 3, 4, 5, 6, 7, 8],
                    [True, False, True, True, True, True, True, False],
                ),
            ),
            Series(
                "s",
                StringColumn(
                    ["é", "b", "雪", "", "ab", "c", "aa", "x"],
                    [True, True, False, True, True, True, True, True],
                ),
            ),
        ]
    )
    var fails = 0
    var p = col("p")
    var k = col("k")
    var s = col("s")
    var labels: List[String] = ["雪", "c", "aa"]
    fails += check("set_utf8", frame.lazy().filter(s.is_in(labels)))
    fails += check("order_utf8", frame.lazy().select(s < "c"))
    fails += check("literal_utf8", frame.lazy().select(s.eq_missing("é")))
    fails += check("sort_by", frame.lazy().select(s.sort_by("k")))
    fails += check("top_by", frame.lazy().select(p.top_k_by("k", 2)))
    fails += check(
        "bottom_by", frame.lazy().select(s.bottom_k_by(["k", "p"], 3))
    )
    fails += check("top", frame.lazy().select(p.top_k(4)))
    fails += check("bottom", frame.lazy().select(p.bottom_k(4)))
    fails += check("min_by", frame.lazy().select(p.min_by("k")))
    fails += check("max_by", frame.lazy().select(s.max_by("k")))
    fails += check("first_order", frame.lazy().select(p.first("k")))
    fails += check(
        "last_order", frame.lazy().select(p.last("k", ignore_nulls=True))
    )
    fails += check("forward", frame.lazy().select(s.forward_fill()))
    fails += check("backward", frame.lazy().with_columns(k.backward_fill(2)))
    fails += check(
        "frame_fill", frame.lazy().fill_null(strategy="forward", limit=1)
    )
    fails += check(
        "frame_backward",
        frame.lazy().fill_null(strategy="backward", limit=2, subset=["k"]),
    )
    fails += check(
        "frame_mean",
        frame.lazy().fill_null(strategy="mean", subset=["k"]),
    )
    fails += check(
        "dedup_strings",
        frame.lazy().unique(["s"], maintain_order=True),
    )
    fails += check(
        "dedup", frame.lazy().unique(["k"], keep="last", maintain_order=True)
    )
    fails += check("unique_values", frame.lazy().select(k.unique()))
    fails += check("counts", frame.lazy().select(k.unique_counts()))
    fails += check("mode", frame.lazy().select(k.mode()))
    return fails


def check_calendar_and_lists() raises -> Int:
    var fails = 0
    var dt = col("t").dt()
    var times = DataFrame(
        [
            Series(
                "t",
                Column[Int64](
                    [-1, 0, 124000, 1609459200000], [True, True, False, True]
                ),
            ).with_dtype(DataType.datetime("ms"))
        ]
    )
    fails += check("part_day", times.lazy().select(dt.day()))
    fails += check("part_month", times.lazy().select(dt.month()))
    fails += check("part_minute", times.lazy().select(dt.minute()))
    fails += check("part_second", times.lazy().select(dt.second()))
    fails += check("part_weekday", times.lazy().select(dt.weekday()))
    fails += check("iso_year", times.lazy().select(dt.iso_year()))
    fails += check("week", times.lazy().select(dt.week()))
    fails += check("century", times.lazy().select(dt.century()))
    fails += check("millennium", times.lazy().select(dt.millennium()))
    fails += check("ordinal_day", times.lazy().select(dt.ordinal_day()))
    fails += check("month_length", times.lazy().select(dt.days_in_month()))
    fails += check("leap", times.lazy().select(dt.is_leap_year()))
    fails += check("microsecond", times.lazy().select(dt.microsecond()))
    fails += check("millisecond", times.lazy().select(dt.millisecond()))
    fails += check("nanosecond", times.lazy().select(dt.nanosecond()))
    fails += check("timestamp_date", times.lazy().select(dt.date()))
    fails += check("time", times.lazy().select(dt.time()))
    var bytes = DataFrame(
        [
            Series(
                "b",
                StringColumn.from_bytes(
                    [[0, 255], [1, 2, 3], [], [255, 0, 255]],
                    [True, True, False, True],
                ),
            ).with_dtype(DataType.BINARY)
        ]
    )
    var pattern: List[UInt8] = [0, 255]
    var b = col("b").bin()
    fails += check("binary_prefix", bytes.lazy().select(b.starts_with(pattern)))
    fails += check("binary_suffix", bytes.lazy().filter(b.ends_with(pattern)))
    fails += check("binary_contains", bytes.lazy().select(b.contains(pattern)))
    var lists = DataFrame(
        [
            Series(
                "x",
                ListColumn(
                    [0, 2, 2, 3, 6],
                    Series("item", Column[Int32]([1, 2, 3, 4, 5, 6])),
                ),
            )
        ]
    )
    var fixed = DataFrame(
        [
            Series(
                "x",
                ListColumn(
                    [0, 2, 4, 6],
                    Series("item", Column[Int32]([1, 2, 3, 4, 5, 6])),
                ),
            ).cast(DataType.array(DataType.INT32, 2))
        ]
    )
    var xs = col("x").list()
    var arr = col("x").arr()
    fails += check("length", lists.lazy().select(xs.len()))
    fails += check("get", lists.lazy().select(xs.get(-2)))
    fails += check("first", lists.lazy().select(xs.first()))
    fails += check("last", lists.lazy().select(xs.last()))
    fails += check("fixed_len", fixed.lazy().select(arr.len()))
    fails += check("fixed_get", fixed.lazy().select(arr.get(0)))
    fails += check("fixed_first", fixed.lazy().select(arr.first()))
    fails += check("fixed_last", fixed.lazy().select(arr.last()))
    var labels = CategoricalDictionary()
    labels.append("élan")
    labels.append("雪")
    var codes = DataFrame(
        [
            Series("k", Column[UInt32]([1, 0, 0, 1])).with_dtype(
                DataType.categorical(labels^)
            )
        ]
    )
    fails += check(
        "category_slice", codes.lazy().select(col("k").cat().slice(0, 2))
    )
    fails += check(
        "present_categories",
        codes.lazy().select(col("k").cat().get_categories()),
    )
    fails += check("cat_chars", codes.lazy().select(col("k").cat().len_chars()))
    fails += check("cat_bytes", codes.lazy().select(col("k").cat().len_bytes()))
    return fails


def check_transforms() raises -> Int:
    var fails = 0
    var x = col("x")
    var ints = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [2, 1, 1, 4, -1, 3], [True, True, True, True, False, True]
                ),
            )
        ]
    )
    fails += check("peak_max", ints.lazy().select(x.peak_max()))
    fails += check("peak_min", ints.lazy().select(x.peak_min()))
    fails += check(
        "rolling_median",
        ints.lazy().select(x.rolling_median(4, 1, center=True)),
    )
    fails += check(
        "rolling_quantile",
        ints.lazy().select(x.rolling_quantile(0.25, "linear", 3, 1)),
    )
    fails += check(
        "rolling_rank",
        ints.lazy().select(x.rolling_rank(4, "average", min_samples=1)),
    )
    fails += check(
        "rolling_dense",
        ints.lazy().select(x.rolling_rank(4, "dense", min_samples=1)),
    )
    fails += check(
        "wide_window",
        ints.lazy().select(x.rolling_median(17, 1)),
    )
    var f = DataFrame([Series("x", Column[Float32]([0, 0.0000001, 1, 4, 8]))])
    fails += check("sin", f.lazy().select(x.sin()))
    fails += check("cos", f.lazy().select(x.cos()))
    fails += check("tanh", f.lazy().select(x.tanh()))
    fails += check("log1p", f.lazy().select(x.log1p()))
    var text = DataFrame(
        [
            Series(
                "x",
                StringColumn(
                    ["aB", "09", "?!", "", "none"],
                    [True, True, True, True, False],
                ),
            )
        ]
    )
    fails += check("upper", text.lazy().select(x.str().to_uppercase()))
    fails += check("lower", text.lazy().select(x.str().to_lowercase()))
    var unicode_text = DataFrame([Series("x", StringColumn(["Río", "雪"]))])
    fails += check(
        "unicode_case",
        unicode_text.lazy().select(x.str().to_lowercase()),
    )
    var elapsed = DataFrame(
        [
            Series(
                "x",
                Column[Int64](
                    [-90001999, -1, 1, 3600100, 7000123],
                    [True, True, True, True, False],
                ),
            ).with_dtype(DataType.duration("ms"))
        ]
    )
    var dt = x.dt()
    fails += check("duration_days", elapsed.lazy().select(dt.total_days()))
    fails += check("duration_hours", elapsed.lazy().select(dt.total_hours()))
    fails += check(
        "duration_minutes", elapsed.lazy().select(dt.total_minutes())
    )
    fails += check(
        "duration_seconds", elapsed.lazy().select(dt.total_seconds())
    )
    fails += check(
        "duration_ms", elapsed.lazy().select(dt.total_milliseconds())
    )
    fails += check(
        "duration_us", elapsed.lazy().select(dt.total_microseconds())
    )
    fails += check("duration_unit", elapsed.lazy().select(dt.total("seconds")))
    fails += check("duration_ns", elapsed.lazy().select(dt.total_nanoseconds()))
    return fails


def check_integer_and_date() raises -> Int:
    var fails = 0
    var x = col("x")
    var ints = DataFrame(
        [
            Series(
                "x",
                Column[Int8](
                    [-128, -1, 1, 0, 127], [True, True, True, False, True]
                ),
            )
        ]
    )
    fails += check("shift_left", ints.lazy().select(x.shift_left(lit(1))))
    fails += check("shift_right", ints.lazy().select(x.shift_right(lit(1))))
    fails += check("mask_and", ints.lazy().select(x & lit(15)))
    fails += check("mask_or", ints.lazy().select(lit(3) | x))
    fails += check("mask_xor", ints.lazy().select(x.xor(lit(7))))
    fails += check("complement", ints.lazy().select(~x))
    fails += check("reduce_and", ints.lazy().select(x.bitwise_and()))
    fails += check("reduce_or", ints.lazy().select(x.bitwise_or()))
    fails += check("reduce_xor", ints.lazy().select(x.bitwise_xor()))
    var pair = DataFrame(
        [
            Series(
                "x", Column[Int32]([-2, 5, 7, 8], [True, True, False, False])
            ),
            Series(
                "y", Column[Int32]([1, 4, 3, 6], [True, False, True, False])
            ),
        ]
    )
    fails += check("has_nulls", pair.lazy().select(x.has_nulls()))
    fails += check(
        "mean_pair", pair.lazy().select(mean_horizontal([x.copy(), col("y")]))
    )
    fails += check(
        "mean_strict",
        pair.lazy().select(
            mean_horizontal([x.copy(), col("y")], ignore_nulls=False)
        ),
    )
    var dates = DataFrame(
        [
            Series("x", Column[Int64]([-1, 0, 11016, 19782])).with_dtype(
                DataType.DATE
            )
        ]
    )
    var ticks = DataFrame(
        [
            Series(
                "x", Column[Int64]([-1, 0, 12345678912, 1709123456123])
            ).with_dtype(DataType.datetime("ms"))
        ]
    )
    fails += check(
        "date_month_start", dates.lazy().select(x.dt().month_start())
    )
    fails += check("date_month_end", dates.lazy().select(x.dt().month_end()))
    fails += check(
        "time_month_start", ticks.lazy().select(x.dt().month_start())
    )
    fails += check("time_month_end", ticks.lazy().select(x.dt().month_end()))
    return fails


def check_ticks_and_nested() raises -> Int:
    var fails = 0
    var x = col("x")
    var f = DataFrame([Series("x", Column[Float32]([0, 0.25, 1, 2, 10]))])
    fails += check("degrees", f.lazy().select(x.degrees()))
    fails += check("radians", f.lazy().select(x.radians()))
    fails += check("log10", f.lazy().select(x.log10()))
    fails += check("decimal_base", f.lazy().select(x.log(10.0)))
    var d = DataFrame(
        [Series("x", Column[Int64]([-1, 0, 10957])).with_dtype(DataType.DATE)]
    )
    var t = DataFrame(
        [
            Series("x", Column[Int64]([-1001, -1, 0, 1500])).with_dtype(
                DataType.datetime("ms", "+05:30")
            )
        ]
    )
    fails += check("date_epoch", d.lazy().select(x.dt().epoch("s")))
    fails += check("date_timestamp", d.lazy().select(x.dt().timestamp("ns")))
    fails += check("zoned_days", t.lazy().select(x.dt().epoch("d")))
    fails += check("zoned_epoch", t.lazy().select(x.dt().epoch("s")))
    fails += check("zoned_timestamp", t.lazy().select(x.dt().timestamp("us")))
    fails += check(
        "already_zoned",
        t.lazy().select(x.dt().replace_time_zone("America/New_York")),
    )
    var ny_source = DataFrame(
        [
            Series(
                "x", Column[Int64]([1730611800000, 1730615400000])
            ).with_dtype(DataType.datetime("ms", "America/New_York"))
        ]
    )
    fails += check(
        "zoned_truncate_hour", ny_source.lazy().select(x.dt().truncate("1h"))
    )
    fails += check(
        "zoned_round_day", ny_source.lazy().select(x.dt().round("1d"))
    )
    fails += check(
        "zoned_round_quarter", ny_source.lazy().select(x.dt().round("1q"))
    )
    fails += check("zoned_local_hour", ny_source.lazy().select(x.dt().hour()))
    fails += check("zoned_local_date", ny_source.lazy().select(x.dt().date()))
    fails += check(
        "zoned_month_start", ny_source.lazy().select(x.dt().month_start())
    )
    fails += check(
        "zoned_month_end", ny_source.lazy().select(x.dt().month_end())
    )
    fails += check("zoned_iso_week", ny_source.lazy().select(x.dt().week()))
    fails += check(
        "drop_zone", ny_source.lazy().select(x.dt().replace_time_zone(""))
    )
    fails += check(
        "reinterpret_fold",
        ny_source.lazy().select(
            x.dt().replace_time_zone("America/New_York", "latest")
        ),
    )
    fails += check(
        "retag_cpu", t.lazy().select(x.dt().with_time_unit("us")), False
    )
    var binary = DataFrame(
        [
            Series(
                "x",
                StringColumn.from_bytes(
                    [[0, 255], [], [127, 0], []], [True, True, True, False]
                ),
            ).with_dtype(DataType.BINARY)
        ]
    )
    fails += check(
        "binary_byte", binary.lazy().select(x.bin().get(-1, null_on_oob=True))
    )
    var values = Series(
        "item",
        Column[Bool](
            [True, False, False, True, True, True],
            [True, False, True, True, True, True],
        ),
    )
    var lists = DataFrame(
        [Series("x", ListColumn([0, 2, 2, 4, 6], values.copy()))]
    )
    var fixed = DataFrame(
        [
            Series("x", ListColumn([0, 2, 4, 6], values^)).cast(
                DataType.array(DataType.BOOL, 2)
            )
        ]
    )
    fails += check(
        "bool_contains", lists.lazy().select(x.list().contains(True))
    )
    fails += check("bool_members", fixed.lazy().select(x.arr().contains(False)))
    fails += check(
        "bool_matches", lists.lazy().select(x.list().count_matches(lit(True)))
    )
    fails += check("list_any", lists.lazy().select(x.list().any()))
    fails += check("list_all", lists.lazy().select(x.list().all()))
    fails += check("array_any", fixed.lazy().select(x.arr().any()))
    fails += check("array_all", fixed.lazy().select(x.arr().all()))
    return fails


def check_partitions() raises -> Int:
    var fails = 0
    var x = col("x")
    var f = DataFrame([Series("x", Column[Float32]([-1, -0.5, 0, 0.25, 1]))])
    fails += check("tangent", f.lazy().select(x.tan()))
    fails += check("arcsin", f.lazy().select(x.arcsin()))
    fails += check("arccos", f.lazy().select(x.arccos()))
    fails += check("arctan", f.lazy().select(x.arctan()))
    var times = DataFrame(
        [
            Series("g", Column[Int32]([2, 1, 2, 2, 1])),
            Series("x", Column[Int32]([1, 2, 3, 4, 5])),
            Series("t", Column[Int32]([1, 2, 1, 0, 1])),
        ]
    )
    var labels = DataFrame(
        [
            Series("g", Column[Int32]([1, 2, 1, 2])),
            Series("x", Column[Int32]([2, 1, 5, 3])),
            Series("y", Column[Int32]([1, 2, 3, 4])),
        ]
    )
    fails += check(
        "by_backward", times.lazy().join_asof(labels.lazy(), on="x", by="g")
    )
    fails += check(
        "by_forward",
        times.lazy().join_asof(
            labels.lazy(), on="x", by=["g"], strategy="forward", tolerance=2
        ),
    )
    fails += check(
        "by_nearest",
        times.lazy().join_asof(
            labels.lazy(),
            on="x",
            by="g",
            strategy="nearest",
            tolerance=2.0,
            allow_exact_matches=False,
        ),
    )
    fails += check("row_var", times.lazy().select(x.rolling_var(3)))
    fails += check(
        "row_std", times.lazy().select(x.rolling_std(3, 3, 1, center=True))
    )
    fails += check("partition_len", times.lazy().select(x.len().over("g")))
    fails += check("partition_count", times.lazy().select(x.count().over("g")))
    fails += check(
        "partition_cum",
        times.lazy().select(x.cum_count().over("g", order_by="t")),
    )
    fails += check(
        "partition_reverse", times.lazy().select(x.cum_count(True).over("g"))
    )
    fails += check(
        "partition_first",
        times.lazy().select(x.first(ignore_nulls=True).over("g", order_by="t")),
    )
    fails += check(
        "partition_last", times.lazy().select(x.last().over(["g", "t"]))
    )
    fails += check("group_head", times.lazy().group_by("g").head(1))
    fails += check("group_tail", times.lazy().group_by("g").tail(2))
    var child = Series(
        "item",
        Column[Int32](
            [4, 2, 2, -1, 0, 8], [True, True, True, True, False, True]
        ),
    )
    var lists = DataFrame(
        [Series("x", ListColumn([0, 3, 3, 4, 6], child.copy()))]
    )
    var fixed = DataFrame(
        [
            Series("x", ListColumn([0, 3, 6], child^)).cast(
                DataType.array(DataType.INT32, 3)
            )
        ]
    )
    fails += check("list_min", lists.lazy().select(x.list().min()))
    fails += check("list_max", lists.lazy().select(x.list().max()))
    fails += check("list_argmin", lists.lazy().select(x.list().arg_min()))
    fails += check("list_argmax", lists.lazy().select(x.list().arg_max()))
    fails += check("arr_min", fixed.lazy().select(x.arr().min()))
    fails += check("arr_max", fixed.lazy().select(x.arr().max()))
    fails += check("arr_argmin", fixed.lazy().select(x.arr().arg_min()))
    fails += check("arr_argmax", fixed.lazy().select(x.arr().arg_max()))
    fails += check("array_sum", fixed.lazy().select(x.arr().sum()))
    fails += check("array_mean", fixed.lazy().select(x.arr().mean()))
    fails += check("list_sum", lists.lazy().select(x.list().sum()))
    fails += check("list_mean", lists.lazy().select(x.list().mean()))
    var text = DataFrame(
        [
            Series("s", StringColumn(["éab", "abab", "ab", ""])),
            Series("x", Column[Float32]([1, 4, 9, 16])),
        ]
    )
    var s = col("s").str()
    fails += check(
        "find_literal", text.lazy().select(s.find("ab", literal=True))
    )
    fails += check(
        "count_literal", text.lazy().select(s.count_matches("ab", literal=True))
    )
    fails += check(
        "empty_pattern", text.lazy().select(s.count_matches("", literal=True))
    )
    fails += check("sinh", f.lazy().select(x.sinh()))
    fails += check("cosh", f.lazy().select(x.cosh()))
    fails += check("arcsinh", f.lazy().select(x.arcsinh()))
    var positive = DataFrame([Series("x", Column[Float32]([1, 1.25, 2, 10]))])
    fails += check("arccosh", positive.lazy().select(x.arccosh()))
    fails += check("arctanh", f.lazy().select(x.arctanh()))
    fails += check(
        "literal_set", text.lazy().select(s.contains_any(["ab", "é", ""]))
    )
    fails += check(
        "literal_set_filter",
        text.lazy().filter(
            s.contains_any(["B", "É"], ascii_case_insensitive=True)
        ),
    )
    var weeks = DataFrame(
        [
            Series("x", Column[Int64]([-10, -1, 0, 3, 4, 8])).with_dtype(
                DataType.DATE
            )
        ]
    )
    var buckets = DataFrame(
        [
            Series(
                "x", Column[Int64]([-900001, -1, 0, 450000, 900000])
            ).with_dtype(DataType.datetime("ms"))
        ]
    )
    fails += check("date_truncate", weeks.lazy().select(x.dt().truncate("1w")))
    fails += check("date_round_month", weeks.lazy().select(x.dt().round("1mo")))
    fails += check(
        "time_round_quarter", buckets.lazy().select(x.dt().round("1q"))
    )
    fails += check("date_round", weeks.lazy().select(x.dt().round("1w")))
    fails += check(
        "time_truncate", buckets.lazy().select(x.dt().truncate("15m"))
    )
    fails += check("time_round", buckets.lazy().select(x.dt().round("15m")))
    fails += check(
        "calendar_bucket",
        weeks.lazy().select(x.dt().truncate("1mo")),
    )
    fails += check(
        "list_contains", lists.lazy().select(x.list().contains(lit(Int32(2))))
    )
    fails += check(
        "list_matches",
        lists.lazy().select(x.list().count_matches(lit(Int32(2)))),
    )
    fails += check(
        "arr_contains", fixed.lazy().select(x.arr().contains(lit(Int32(2))))
    )
    fails += check(
        "arr_matches", fixed.lazy().select(x.arr().count_matches(lit(Int32(2))))
    )
    fails += check("utf8_slice", text.lazy().select(s.slice(-3, 2)))
    fails += check("utf8_head", text.lazy().select(s.head(2)))
    fails += check("utf8_tail", text.lazy().select(s.tail(1)))
    var blob = DataFrame([text.column("s").with_dtype(DataType.BINARY)])
    fails += check("byte_slice", blob.lazy().select(col("s").bin().slice(1, 1)))
    fails += check("byte_head", blob.lazy().select(col("s").bin().head(2)))
    fails += check("byte_tail", blob.lazy().select(col("s").bin().tail(1)))
    fails += check("reverse_frame", times.lazy().reverse())
    fails += check("reverse_expr", times.lazy().select(x.reverse()))
    var subset = times.lazy().filter(x > 1)
    fails += check("preview_head", subset.head(2))
    fails += check("preview_limit", subset.limit(2))
    fails += check("preview_tail", subset.tail(2))
    fails += check("preview_slice", subset.slice(-3, 2))
    fails += check("preview_stride", subset.gather_every(2, 1))
    fails += check(
        "replace_small",
        times.lazy().select(
            x.replace([lit(Int64(2)), lit(Int64(3))], [lit(Int64(-7))])
        ),
    )
    fails += check(
        "replace_default",
        times.lazy().select(
            x.replace_strict(
                [lit(Int64(2))],
                [lit(Int64(42))],
                default=lit(Int64(-1)),
                return_dtype=DataType.INT32,
            )
        ),
    )
    fails += check(
        "rolling_correlation",
        times.lazy().select(rolling_corr("x", "x", window_size=3)),
    )
    fails += check(
        "rolling_covariance",
        times.lazy().select(rolling_cov("x", "x", window_size=3)),
    )
    fails += check(
        "rolling_pair",
        times.lazy().select(rolling_cov("x", "x", window_size=129)),
    )
    var seq = DataFrame(
        [
            Series(
                "x",
                ListColumn(
                    [0, 3, 6],
                    Series("items", Column[Int32]([1, 2, 3, -3, -2, -1])),
                ),
            )
        ]
    )
    var array_seq = DataFrame(
        [seq.column("x").cast(DataType.array(DataType.INT32, 3))]
    )
    fails += check("list_variance", seq.lazy().select(x.list().var()))
    fails += check("list_sd", seq.lazy().select(x.list().std()))
    fails += check("array_variance", array_seq.lazy().select(x.arr().var()))
    fails += check("array_sd", array_seq.lazy().select(x.arr().std()))
    fails += check("frame_cardinality", times.lazy().n_unique())
    fails += check("key_cardinality", times.lazy().n_unique(["g", "t"]))
    var labels_by_market = DataFrame(
        [
            Series("city", StringColumn(["東京", "Paris", "東京", "", "Paris"])),
            Series("bucket", StringColumn(["a", "b", "a", "b", "a"])),
            times.column("x"),
        ]
    )
    fails += check(
        "plain_group_total",
        labels_by_market.lazy()
        .group_by("city", maintain_order=True)
        .agg([x.sum()]),
    )
    fails += check(
        "plain_group_pairs",
        labels_by_market.lazy()
        .group_by(["city", "bucket"], maintain_order=True)
        .agg([x.sum().alias("total"), x.count().alias("n")]),
    )
    var grouped = DataFrame([times.column("g"), times.column("x")])
    fails += check(
        "group_median",
        grouped.lazy().group_by("g", maintain_order=True).median(),
    )
    fails += check(
        "group_quantile",
        grouped.lazy()
        .group_by("g", maintain_order=True)
        .quantile(0.35, "linear"),
    )
    fails += check("run_ids", times.lazy().select(col("g").rle_id()))
    fails += check("run_values", times.lazy().select(col("g").rle()))
    fails += check(
        "run_features",
        times.lazy().with_columns(col("g").rle_id().alias("run")),
    )
    fails += check("strip", text.lazy().select(s.strip_chars("aé")))
    fails += check("strip_start", text.lazy().select(s.strip_chars_start()))
    fails += check("strip_end", text.lazy().select(s.strip_chars_end()))
    fails += check("strip_prefix", text.lazy().select(s.strip_prefix("a")))
    fails += check("strip_suffix", text.lazy().select(s.strip_suffix("é")))
    fails += check("text_hex", text.lazy().select(s.encode("hex")))
    fails += check(
        "binary_hex", blob.lazy().select(col("s").bin().encode("hex"))
    )
    var hexrows = DataFrame(
        [Series("s", StringColumn(["FF", "4142", "", "9", "xx"]))]
    )
    var hexbytes = DataFrame([hexrows.column("s").with_dtype(DataType.BINARY)])
    fails += check(
        "text_unhex", hexrows.lazy().select(s.decode("hex", strict=False))
    )
    fails += check(
        "binary_unhex",
        hexbytes.lazy().select(col("s").bin().decode("hex", strict=False)),
    )
    fails += check(
        "base64",
        text.lazy().select(s.encode("base64")),
    )
    var encoded_rows = DataFrame(
        [Series("s", StringColumn(["AA==", " Zm9v\n", "!", "", "/w=="]))]
    )
    var encoded_bytes = DataFrame(
        [encoded_rows.column("s").with_dtype(DataType.BINARY)]
    )
    fails += check(
        "text_unbase64",
        encoded_rows.lazy().select(s.decode("base64", strict=False)),
    )
    fails += check(
        "binary_unbase64",
        encoded_bytes.lazy().select(
            col("s").bin().decode("base64", strict=False)
        ),
    )
    fails += check("array_dot", array_seq.lazy().select(x.arr().dot(x)))
    var arr_f32 = DataFrame(
        [array_seq.column("x").cast(DataType.array(DataType.FLOAT32, 3))]
    )
    fails += check("float_dot", arr_f32.lazy().select(x.arr().dot(x)))
    fails += check("scalar_reverse", text.lazy().select(s.reverse()))
    fails += check(
        "replace_limited", text.lazy().select(s.replace("ab", "x", n=1))
    )
    fails += check(
        "replace_every", text.lazy().select(s.replace_all("ab", "é"))
    )
    fails += check("count_values", times.lazy().select(col("g").value_counts()))
    fails += check(
        "count_ranked", times.lazy().select(col("g").value_counts(sort=True))
    )
    fails += check(
        "count_fraction",
        times.lazy().select(col("g").value_counts(sort=True, normalize=True)),
    )
    fails += check(
        "insert_many", times.lazy().select(x.search_sorted(col("g"), "right"))
    )
    fails += check(
        "insert_one",
        times.lazy().select(x.search_sorted(lit(Int64(4)), "left")),
    )
    var dates = DataFrame(
        [
            Series("a", Column[Int64]([-5, 0, 19726, 19730])).with_dtype(
                DataType.DATE
            ),
            Series("b", Column[Int64]([5, -4, 19733, 19730])).with_dtype(
                DataType.DATE
            ),
        ]
    )
    fails += check(
        "working_days", dates.lazy().select(col("a").dt().is_business_day())
    )
    fails += check(
        "working_span",
        dates.lazy().select(
            business_day_count(col("a"), col("b"), holidays=["2024-01-08"])
        ),
    )
    fails += check(
        "hist_edges",
        times.lazy().select(
            x.hist([1.0, 3.0, 4.5, 5.0], include_breakpoint=True)
        ),
    )
    fails += check("hist_uniform", times.lazy().select(x.hist(bin_count=4)))
    fails += check(
        "interval_cut",
        times.lazy().select(x.cut([1.0, 2.5], include_breaks=True)),
    )
    fails += check(
        "interval_labels",
        times.lazy().select(
            x.bin_intervals([1.0, 2.5], labels=["cold", "warm", "hot"])
        ),
    )
    fails += check(
        "interval_indices",
        times.lazy().select(x.bin_intervals([1.0, 2.5], labels=False)),
    )
    fails += check("list_reverse", seq.lazy().select(x.list().reverse()))
    fails += check("array_reverse", array_seq.lazy().select(x.arr().reverse()))
    var point_keys = List[Int64]()
    var probe_keys = List[Int64]()
    for i in range(96):
        if i < 64:
            point_keys.append(Int64(i // 3))
        probe_keys.append(Int64((i * 7) % 53))
    var points = DataFrame([Series("p", Column[Int64](point_keys^))])
    var probes = DataFrame([Series("v", Column[Int64](probe_keys^))])
    fails += check(
        "range_points",
        points.lazy().join_where(probes.lazy(), [col("p") < col("v")]),
    )
    fails += check(
        "range_probes",
        probes.lazy().join_where(points.lazy(), [col("v") >= col("p")]),
    )
    var size_codes = DataFrame(
        [
            Series("c", Column[UInt8]([2, 1, 0, 1])).with_dtype(
                DataType.enum(["L", "M", "S"])
            )
        ]
    )
    fails += check(
        "category_codes",
        size_codes.lazy().select(col("c").cat().physical() < lit(Int64(2))),
    )
    var observations = DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 1, 2, 4])).with_dtype(
                DataType.DATE
            ),
            times.column("x"),
        ]
    )
    var trailing_features: List[Expr] = [
        x.shift(1).alias("x"),
        x.alias("original"),
        x.rolling_mean(3, 1).alias("mean"),
        x.rolling_sum_by("t", "2d", "both").alias("total"),
        x.rolling_max(2, 1).alias("high"),
    ]
    fails += check(
        "trailing_features", observations.lazy().select_exprs(trailing_features)
    )
    fails += check(
        "append_trailing_features",
        observations.lazy().with_columns(trailing_features),
    )
    var quotes_window = DataFrame(
        [
            observations.column("t"),
            Series(
                "x",
                Column[Float64](
                    [0.125, 1.5, 1.5, -2, 7], [True, True, True, False, True]
                ),
            ),
            Series("y", Column[UInt64]([UInt64.max, 4, 3, 4, 2])),
            Series("z", Column[Float32]([1.125, 1.375, -2, 6, 1.375])),
        ]
    )
    var ny = DataFrame(
        [
            Series(
                "t",
                Column[Int64](
                    [
                        1710000000000,
                        1710001800000,
                        1710003600000,
                        1710007200000,
                        1710086400000,
                    ]
                ),
            ).with_dtype(DataType.datetime("ms", "America/New_York")),
            observations.column("x"),
        ]
    )
    fails += check("local_day", ny.lazy().select(x.rolling_sum_by("t", "1d")))
    fails += check(
        "elapsed_day", ny.lazy().select(x.rolling_sum_by("t", "24h"))
    )
    fails += check(
        "local_month", ny.lazy().select(x.rolling_median_by("t", "1mo"))
    )
    fails += check(
        "double_window_min", quotes_window.lazy().select(x.rolling_min(3, 1))
    )
    fails += check(
        "float_window_max",
        quotes_window.lazy().select(col("z").rolling_max(4, 1, center=True)),
    )
    fails += check(
        "double_clock_min",
        quotes_window.lazy().select(x.rolling_min_by("t", "2d", "both", 1)),
    )
    fails += check(
        "wide_clock_max",
        quotes_window.lazy().select(col("y").rolling_max_by("t", "3d")),
    )
    fails += check(
        "double_window_median",
        quotes_window.lazy().select(x.rolling_median(3, 1)),
    )
    fails += check(
        "float_window_quantile",
        quotes_window.lazy().select(
            col("z").rolling_quantile(0.35, "linear", 4, 1, center=True)
        ),
    )
    fails += check(
        "wide_window_rank",
        quotes_window.lazy().select(
            col("y").rolling_rank(4, "dense", min_samples=1)
        ),
    )
    fails += check(
        "seeded_window_rank",
        quotes_window.lazy().select(
            x.rolling_rank(5, "random", seed=42, min_samples=1)
        ),
    )
    fails += check(
        "double_clock_quantile",
        quotes_window.lazy().select(
            x.rolling_quantile_by("t", "3d", 0.75, "midpoint")
        ),
    )
    fails += check(
        "float_clock_rank",
        quotes_window.lazy().select(
            col("z").rolling_rank_by("t", "3d", "average")
        ),
    )
    fails += check(
        "seeded_clock_rank",
        observations.lazy().select(
            x.rolling_rank_by("t", "2d", "random", seed=42)
        ),
    )
    fails += check(
        "double_time_sum",
        quotes_window.lazy().select(x.rolling_sum_by("t", "2d", "both", 0)),
    )
    fails += check(
        "double_time_mean",
        quotes_window.lazy().select(x.rolling_mean_by("t", "1mo", "right", 1)),
    )
    var mixed_clock = quotes_window.take([3, 0, 2, 1, 4])
    fails += check(
        "unordered_time_features",
        mixed_clock.lazy().with_columns(
            [
                x.rolling_mean_by("t", "2d").alias("avg"),
                x.rolling_sum_by("t", "2d").alias("total"),
            ]
        ),
    )
    fails += check(
        "time_sum", observations.lazy().select(x.rolling_sum_by("t", "2d"))
    )
    fails += check(
        "time_mean",
        observations.lazy().select(x.rolling_mean_by(col("t"), "2d", "both")),
    )
    fails += check(
        "monthly",
        observations.lazy().select(x.rolling_sum_by("t", "1mo")),
    )
    fails += check(
        "monthly_variance",
        observations.lazy().select(x.rolling_var_by("t", "1mo")),
    )
    fails += check(
        "quarterly_mean",
        observations.lazy().select(x.rolling_mean_by("t", "1q")),
    )
    fails += check(
        "quarterly_low",
        quotes_window.lazy().select(x.rolling_min_by("t", "1q")),
    )
    fails += check(
        "annual_median",
        quotes_window.lazy().select(x.rolling_median_by("t", "1y")),
    )
    fails += check(
        "monthly_rank",
        observations.lazy().select(x.rolling_rank_by("t", "1mo", "min")),
    )
    fails += check("row_index", times.lazy().with_row_index("id", offset=7))
    var gapped = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [1, 0, 0, 7, 0], [True, False, False, True, False]
                ),
            )
        ]
    )
    fails += check(
        "nearest_points", gapped.lazy().select(x.interpolate("nearest"))
    )
    fails += check(
        "linear_points", gapped.lazy().select(x.interpolate("linear"))
    )
    fails += check("cube_root", f.lazy().select(x.cbrt()))
    var arcs = DataFrame([Series("x", Column[Float32]([-1, -0.5, 0.5, 1]))])
    fails += check("cotangent", arcs.lazy().select(x.cot()))
    fails += check("cast_column", times.lazy().select(x.cast(DataType.FLOAT32)))
    var cast_types = Dict[String, DataType]()
    cast_types["x"] = DataType.INT64
    fails += check("cast_frame", times.lazy().cast(cast_types))
    fails += check(
        "cast_to_double", times.lazy().select(x.cast(DataType.FLOAT64))
    )
    var measures = DataFrame(
        [
            Series(
                "value",
                Column[Float64](
                    [1.25, -2, 2.5, 4.75], [True, False, True, True]
                ),
            ),
        ]
    )
    var measure = col("value")
    fails += check("double_total", measures.lazy().select(measure.sum()))
    fails += check("double_mean", measures.lazy().select(measure.mean()))
    fails += check(
        "double_bundle",
        measures.lazy().select_exprs(
            [
                measure.sum(min_count=4).alias("missing"),
                measure.sum().alias("sum"),
                measure.mean().alias("mean"),
                measure.count().alias("n"),
            ]
        ),
    )
    var wide_features = DataFrame(
        [Series("x", Column[Float64]([1e100, -1.25, 0, 9.5]))]
    )
    fails += check(
        "cast_from_double",
        wide_features.lazy().select_exprs(
            [
                x.cast(DataType.FLOAT32).alias("f"),
                x.cast(DataType.INT64, strict=False).alias("i"),
            ]
        ),
    )
    fails += check(
        "time_min", observations.lazy().select(x.rolling_min_by("t", "2d"))
    )
    fails += check(
        "time_max",
        observations.lazy().select(x.rolling_max_by(col("t"), "2d", "both")),
    )
    fails += check("pad_start", text.lazy().select(s.pad_start(5, "🙂")))
    fails += check("pad_end", text.lazy().select(s.pad_end(4, "é")))
    fails += check("pad_zero", text.lazy().select(s.zfill(4)))
    fails += check("gather_column", times.lazy().select(x.gather(col("t"))))
    var numbers = DataFrame(
        [
            Series(
                "s", StringColumn(["-17", "+543", "9223372036854775807", "02"])
            )
        ]
    )
    fails += check(
        "parse_integer", numbers.lazy().select(col("s").str().to_integer())
    )
    fails += check(
        "parse_hex", text.lazy().select(s.to_integer(base=16, strict=False))
    )
    fails += check(
        "time_variance", observations.lazy().select(x.rolling_var_by("t", "2d"))
    )
    fails += check(
        "time_deviation",
        observations.lazy().select(x.rolling_std_by("t", "2d")),
    )
    fails += check("list_slice", seq.lazy().select(x.list().slice(-2, 2)))
    fails += check("list_head", seq.lazy().select(x.list().head(2)))
    fails += check("list_tail", seq.lazy().select(x.list().tail(1)))
    fails += check("list_stride", seq.lazy().select(x.list().gather_every(2)))
    fails += check(
        "literal_indices", times.lazy().select(x.gather([-1, 1, 0, 1]))
    )
    fails += check("scalar_index", times.lazy().select(x.get(-1)))
    fails += check(
        "time_median",
        observations.lazy().select(x.rolling_median_by("t", "2d")),
    )
    fails += check(
        "time_quantile",
        observations.lazy().select(
            x.rolling_quantile_by("t", "2d", 0.75, "linear")
        ),
    )
    var clock_ticks = List[Int64]()
    var clock_samples = List[Int32]()
    for i in range(317):
        clock_ticks.append(Int64(i // 11))
        clock_samples.append(Int32((i * i) % 17))
    var crowded = DataFrame(
        [
            Series("t", Column[Int64](clock_ticks^)).with_dtype(DataType.DATE),
            Series("x", Column[Int32](clock_samples^)),
        ]
    )
    fails += check(
        "indexed_time_median",
        crowded.lazy().select(x.rolling_median_by("t", "5d")),
    )
    fails += check(
        "indexed_time_quantile",
        crowded.lazy().select(
            x.rolling_quantile_by("t", "5d", 0.375, "linear", "none")
        ),
    )
    fails += check(
        "indexed_time_dense",
        crowded.lazy().select(x.rolling_rank_by("t", "5d", "dense")),
    )
    fails += check(
        "indexed_time_average",
        crowded.lazy().select(
            x.rolling_rank_by("t", "5d", "average", closed="both")
        ),
    )
    var day_text = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    [
                        "0000-01-01",
                        "-0400-02-29",
                        "2000-02-29",
                        "2024-03-31",
                        "10000-01-01",
                    ]
                ),
            )
        ]
    )
    fails += check("date_iso", day_text.lazy().select(col("s").str().to_date()))
    fails += check(
        "date_lenient", text.lazy().select(s.strptime("date", "", False))
    )
    fails += check("integer_power", times.lazy().select(x.pow(3)))
    fails += check(
        "literal_power", times.lazy().select((2**x).alias("raised"))
    )
    fails += check("column_power", times.lazy().select(x ** col("t")))
    fails += check("frame_gather", times.lazy().gather([-1, 1, 0, 1]))
    var pick_rows = DataFrame([Series("indices", Column[Int32]([-1, 2, 8, 0]))])
    fails += check(
        "frame_gather_null",
        times.lazy().gather(pick_rows.lazy(), null_on_oob=True),
    )
    fails += check("expr_filter", times.lazy().select(x.filter(col("g") == 2)))
    fails += check("expr_drop_nulls", times.lazy().select(x.drop_nulls()))
    fails += check("expr_drop_nans", f.lazy().select(x.drop_nans()))
    fails += check("expr_head", times.lazy().select(x.head(2)))
    fails += check("expr_tail", times.lazy().select(x.tail(3)))
    fails += check("expr_slice", times.lazy().select(x.slice(-3, 2)))
    fails += check(
        "expr_filtered_tail", times.lazy().filter(x > 1).select(x.tail(2))
    )
    var clock_text = DataFrame(
        [
            Series(
                "s",
                StringColumn(["12:34", "00:01:00.234", "23:59:59.123456789"]),
            )
        ]
    )
    fails += check("parse_time", clock_text.lazy().select(s.to_time()))
    fails += check(
        "clock_lenient", text.lazy().select(s.strptime("time", "", False))
    )
    fails += check("int_product", times.lazy().select(x.product()))
    fails += check("frame_product", times.lazy().product())
    fails += check("running_product", times.lazy().select(x.cum_prod()))
    fails += check(
        "reverse_product", times.lazy().select(x.cum_prod(reverse=True))
    )
    fails += check(
        "time_rank",
        observations.lazy().select(x.rolling_rank_by("t", "2d", "dense")),
    )
    fails += check(
        "time_rank_avg",
        observations.lazy().select(x.rolling_rank_by("t", "2d", "average")),
    )
    fails += check("list_compact", seq.lazy().select(x.list().drop_nulls()))
    fails += check("list_shift", seq.lazy().select(x.list().shift(-1)))
    fails += check("like_codepoint", text.lazy().select(s.like("_ab")))
    fails += check("like_percent", text.lazy().select(s.like("%ab%")))
    fails += check(
        "scalar_left_shift", times.lazy().select((2 << x).alias("left"))
    )
    fails += check(
        "scalar_right_shift", times.lazy().select(((-2) >> x).alias("right"))
    )
    fails += check("list_distinct", seq.lazy().select(x.list().n_unique()))
    fails += check(
        "array_distinct", array_seq.lazy().select(x.arr().n_unique())
    )
    fails += check("filtered_drop", times.lazy().filter(x > 2).drop(["x", "t"]))
    var renames = Dict[String, String]()
    renames["x"] = "measurement"
    fails += check(
        "filtered_rename", times.lazy().filter(x > 2).rename(renames)
    )
    fails += check("sample_seeded", times.lazy().select(x.sample(n=3, seed=7)))
    fails += check(
        "sample_repeated",
        times.lazy().select(x.sample(n=8, with_replacement=True, seed=7)),
    )
    fails += check(
        "sample_fraction",
        times.lazy().select(x.sample(fraction=0.6, shuffle=True, seed=21)),
    )
    fails += check("seeded_shuffle", f.lazy().select(x.shuffle(seed=132)))
    var stamp_text = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    [
                        "2024-02-29T12:34:56.123456789Z",
                        "1960-01-01",
                        "2024-01-01 01:00+01:00",
                        "10000-01-01T00:00",
                    ]
                ),
            )
        ]
    )
    fails += check("datetime_iso", stamp_text.lazy().select(s.to_datetime()))
    fails += check(
        "datetime_lenient",
        text.lazy().select(s.strptime("datetime[us]", "", False)),
    )
    fails += check("nan_min", f.lazy().select(x.nan_min()))
    fails += check("nan_max", f.lazy().select(x.nan_max()))

    fails += check("list_order", seq.lazy().select(x.list().sort(True, True)))
    fails += check("array_order", array_seq.lazy().select(x.arr().sort()))
    fails += check(
        "datetime_millis", stamp_text.lazy().select(s.to_datetime(unit="ms"))
    )
    fails += check(
        "datetime_nanos",
        stamp_text.lazy().select(s.strptime("datetime[ns]", "", False)),
    )
    var recodes = DataFrame(
        [
            Series(
                "code",
                StringColumn(["CA", "NY", "TX", ""], [True, True, True, False]),
            )
        ]
    )
    fails += check(
        "string_fill", recodes.lazy().select(col("code").fill_null("missing"))
    )
    fails += check(
        "string_mapping",
        recodes.lazy().select(col("code").replace(["CA"], ["California"])),
    )
    fails += check(
        "string_strict",
        recodes.lazy().select(
            col("code").replace_strict(
                ["CA", "NY"], ["California", "New York"], default="Other"
            )
        ),
    )
    var run_left = DataFrame(
        [
            Series("k", Column[Int32]([0, 1, 3, 3], [False, True, True, True])),
            Series("v", Column[Int32]([10, 11, 13, 14])),
        ]
    )
    var run_right = DataFrame(
        [
            Series("k", Column[Int32]([0, 1, 2, 3], [False, True, True, True])),
            Series("v", Column[Int32]([20, 21, 22, 23])),
        ]
    )
    fails += check(
        "sorted_merge", run_left.lazy().merge_sorted(run_right.lazy(), "k")
    )
    fails += check(
        "close_int32", times.lazy().select(x.is_close(col("g"), abs_tol=1))
    )
    fails += check("close_float32", f.lazy().select(x.is_close(x)))
    fails += check(
        "format_dates", dates.lazy().select(col("a").dt().strftime("%Y/%m/%d"))
    )
    fails += check(
        "format_ordinal",
        dates.lazy().select(col("b").dt().to_string("%Y-%j %u")),
    )
    fails += check("high_by_two", times.lazy().select(x.max_by(["g", "t"])))
    fails += check(
        "low_by_two", times.lazy().select(x.min_by([col("g"), col("t")]))
    )
    fails += check("array_shift", array_seq.lazy().select(x.arr().shift(-1)))
    fails += check("list_diff", seq.lazy().select(x.list().diff(1)))
    var calendar_parts = DataFrame(
        [
            Series("yr", Column[Int32]([2000, 1900, -5, 2020])),
            Series("mo", Column[Int32]([2, 3, 1, 12])),
            Series("dy", Column[Int32]([29, 1, 1, 31])),
        ]
    )
    fails += check(
        "construct_date",
        calendar_parts.lazy().select(date(col("yr"), col("mo"), col("dy"))),
    )
    fails += check(
        "cross_pairs", run_left.lazy().join(run_right.lazy(), how="cross")
    )
    fails += check(
        "cross_suffix",
        run_left.lazy().join(run_right.lazy(), how="cross", suffix="_rhs"),
    )
    fails += check("pct_change", times.lazy().select(x.pct_change()))
    fails += check("pct_lead", times.lazy().select(x.pct_change(-2)))
    fails += check("median_list", seq.lazy().select(x.list().median()))
    fails += check("median_array", array_seq.lazy().select(x.arr().median()))
    fails += check(
        "enum_categories",
        size_codes.lazy().select(col("c").cat().get_categories()),
    )
    var singles = DataFrame(
        [
            Series(
                "x",
                ListColumn([0, 1, 1, 2], Series("item", Column[Int32]([4, 8]))),
            )
        ]
    )
    fails += check(
        "list_item",
        singles.lazy().select(col("x").list().item(allow_empty=True)),
    )
    var encoder = Dict[String, Int]()
    encoder["abab"] = -7
    encoder["ab"] = 23
    fails += check(
        "label_codes",
        text.lazy().select(
            col("s").replace_strict(encoder, default=lit(Int64(-1)))
        ),
    )
    fails += check(
        "construct_time", times.lazy().select(time(x, col("g"), col("t")))
    )
    fails += check(
        "construct_datetime",
        times.lazy().select(datetime(2024, col("g"), x, hour=col("t"))),
    )
    fails += check(
        "construct_ns",
        times.lazy().select(
            datetime(1999, col("g"), x, microsecond=x, time_unit="ns")
        ),
    )
    fails += check(
        "shift_text", text.lazy().select(col("s").shift(-1, "missing"))
    )
    fails += check(
        "shift_text_default", text.lazy().select(col("s").shift("missing"))
    )
    var pair_text = DataFrame(
        [
            text.column("s"),
            Series(
                "z",
                StringColumn(["a", "b", "", "c"], [False, True, True, True]),
            ),
        ]
    )
    fails += check(
        "concat_pair",
        pair_text.lazy().select(
            concat_str([col("s"), col("z")], separator="|")
        ),
    )
    fails += check(
        "concat_ignore",
        pair_text.lazy().select(
            concat_str("s", "z", separator="|", ignore_nulls=True)
        ),
    )
    fails += check("list_expand", seq.lazy().select(x.list().explode()))
    fails += check("array_expand", array_seq.lazy().select(x.arr().explode()))
    fails += check("expr_expand", singles.lazy().select(x.explode()))
    fails += check(
        "ordered_positions", times.lazy().with_row_index("i", -3, order_by="t")
    )
    fails += check(
        "ordered_positions_multi",
        times.lazy().with_row_index(order_by=["g", "t"]),
    )
    fails += check(
        "ordered_range",
        times.lazy().select(int_range(row_len()).over(order_by=["t", "g"])),
    )
    fails += check(
        "ordered_unique_last",
        times.lazy().unique(
            ["g"], keep="last", order_by="t", maintain_order=True
        ),
    )
    fails += check(
        "ordered_unique_first",
        times.lazy().unique(
            ["g"], keep="first", order_by=["x", "t"], maintain_order=True
        ),
    )
    var counters = DataFrame([Series("x", Column[UInt32]([1, 2, 3, 4, 5]))])
    var small_counts = DataFrame([Series("x", Column[Int8]([1, 2, 3, 4, 5]))])
    fails += check("counter_skew", counters.lazy().select(x.skew()))
    fails += check(
        "counter_rolling_kurtosis",
        counters.lazy().select(x.rolling_kurtosis(3, center=True)),
    )
    fails += check("small_kurtosis", small_counts.lazy().select(x.kurtosis()))
    fails += check(
        "small_rolling_skew", small_counts.lazy().select(x.rolling_skew(3))
    )
    fails += check("integer_skew", times.lazy().select(x.skew()))
    fails += check("integer_kurtosis", times.lazy().select(x.kurtosis()))
    fails += check(
        "make_duration",
        times.lazy().select(duration(seconds=x, milliseconds=col("t"))),
    )
    fails += check(
        "make_nanoseconds",
        times.lazy().select(
            duration(days=col("g"), nanoseconds=x, time_unit="ns")
        ),
    )
    fails += check(
        "label_if",
        times.lazy().select(when(x > 2).then("high").otherwise("low")),
    )
    var flags_text = DataFrame(
        [
            Series(
                "flag", Column[Bool]([True, False, False], [True, True, False])
            )
        ]
    )
    fails += check(
        "label_bool",
        flags_text.lazy().select(when(col("flag")).then("ok").otherwise("")),
    )
    fails += check("fill_frame", pair_text.lazy().fill_null("missing"))
    fails += check("fill_subset", pair_text.lazy().fill_null("missing", ["z"]))
    fails += check(
        "fill_selector", pair_text.lazy().fill_null("unknown", col("z"))
    )
    fails += check("rolling_skew", times.lazy().select(x.rolling_skew(3)))
    fails += check(
        "rolling_kurtosis",
        times.lazy().select(x.rolling_kurtosis(3, center=True)),
    )
    fails += check("unpivot", times.lazy().unpivot(["x", "t"], index=["g"]))
    fails += check(
        "unpivot_selected", times.lazy().unpivot(col("t"), index=["g"])
    )
    fails += check(
        "list_unique_values",
        seq.lazy().select(x.list().unique(maintain_order=True)),
    )
    fails += check(
        "array_unique_values", array_seq.lazy().select(x.arr().unique())
    )
    var with_payload = DataFrame(
        [seq.column("x"), Series("row", Column[Int32]([3, 7]))]
    )
    fails += check("explode_frame", with_payload.lazy().explode("x"))
    fails += check(
        "explode_no_empty",
        with_payload.lazy().explode(
            ["x"], empty_as_null=False, keep_nulls=False
        ),
    )
    var curve = DataFrame(
        [
            Series("t", Column[Int64]([0, 1, 4, 7])),
            Series(
                "x", Column[Int32]([0, 0, 10, 0], [True, False, True, False])
            ),
        ]
    )
    fails += check(
        "interpolate_on", curve.lazy().select(x.interpolate_by(col("t")))
    )
    var legends = Dict[Int, String]()
    legends[1] = "one"
    legends[3] = "three"
    fails += check(
        "label_numbers",
        times.lazy().select(
            x.replace_strict(legends, default="other").alias("label")
        ),
    )
    fails += check(
        "label_repeat",
        times.lazy().select(
            x.replace_strict([lit(1), lit(3)], ["odd"], default="other").alias(
                "label"
            )
        ),
    )
    var sort_budget = times.lazy().sort(["t"], maintain_order=True)
    sort_budget._plan._device_memory_limit = 64
    fails += check("sort_batched", sort_budget)
    fails += check("repeat_counts", times.lazy().select(x.repeat_by("t")))
    fails += check("repeat_literal", times.lazy().select(x.repeat_by(lit(3))))
    fails += check(
        "rolling_totals", observations.lazy().rolling("t", "2d").agg(x.sum())
    )
    fails += check(
        "rolling_forward",
        observations.lazy()
        .rolling("t", "2d", offset="0d", closed="left")
        .agg(x.sum()),
    )
    fails += check(
        "rolling_shifted_expr",
        observations.lazy().select(x.mean().rolling("t", "2d", offset="-1d")),
    )
    fails += check(
        "rolling_unsorted",
        observations.take([2, 0, 1, 4, 3])
        .lazy()
        .rolling("t", "2d", offset="1d", closed="both")
        .agg(x.max()),
    )
    fails += check(
        "rolling_frame",
        observations.lazy()
        .rolling("t", "2d", closed="both", group_by=None)
        .agg(x.mean().alias("avg"), x.min().alias("lo"), x.max().alias("hi")),
    )
    fails += check(
        "rolling_expression",
        observations.lazy().select(x.mean().rolling("t", "2d")),
    )
    fails += check(
        "rolling_expr_col",
        observations.lazy().select(
            x.sum().rolling(col("t"), "2d").alias("totals")
        ),
    )
    fails += check(
        "split_literal", pair_text.lazy().select(col("s").str().split("a"))
    )
    fails += check(
        "move_date", observations.lazy().select(col("t").dt().offset_by("2d"))
    )
    fails += check("set_union", seq.lazy().select(x.list().set_union(x)))
    fails += check(
        "set_intersection", seq.lazy().select(x.list().set_intersection(x))
    )
    fails += check(
        "set_difference", seq.lazy().select(x.list().set_difference(x))
    )
    fails += check(
        "set_symmetric", seq.lazy().select(x.list().set_symmetric_difference(x))
    )
    var sorted_words = DataFrame(
        [
            Series("s", StringColumn(["", "a", "a", "c"])),
            Series("v", StringColumn(["x", "a", "b", "c"])),
        ]
    )
    fails += check(
        "insert_utf8",
        sorted_words.lazy().select(col("s").search_sorted("a", "right")),
    )
    fails += check(
        "insert_texts",
        sorted_words.lazy().select(col("s").search_sorted(col("v"), "left")),
    )
    var nested_text = DataFrame(
        [
            Series(
                "x",
                ListColumn(
                    [0, 2, 4],
                    Series(
                        "item",
                        StringColumn(
                            ["a", "b", "a", "c"], [True, False, True, True]
                        ),
                    ),
                ),
            )
        ]
    )
    var fixed_text = DataFrame(
        [nested_text.column("x").cast(DataType.array(DataType.STRING, 2))]
    )
    fails += check("join_nested", nested_text.lazy().select(x.list().join(",")))
    fails += check(
        "join_arrays", fixed_text.lazy().select(x.arr().join("-", False))
    )
    fails += check(
        "has_word", nested_text.lazy().select(x.list().contains(lit("a")))
    )
    fails += check(
        "word_count", fixed_text.lazy().select(x.arr().count_matches(lit("a")))
    )
    fails += check("row_list_pair", times.lazy().select(list("x", "t")))
    fails += check("row_list_nested", seq.lazy().select(list(x, x)))
    fails += check("list_concat", seq.lazy().select(x.list().concat(x)))
    fails += check(
        "scalar_concat", times.lazy().select(concat_list([x.copy(), col("t")]))
    )
    var dense_clock = List[Int64]()
    var dense_values = List[Int32]()
    for row in range(4097):
        dense_clock.append(Int64(row // 4096))
        dense_values.append(Int32(row))
    var dense_bucket = DataFrame(
        [
            Series("t", Column[Int64](dense_clock^)).with_dtype(DataType.DATE),
            Series("x", Column[Int32](dense_values^)),
        ]
    )
    fails += check(
        "bucket_dense",
        dense_bucket.lazy().group_by_dynamic("t", "2d").agg(x.sum()),
    )
    var wide_windows = DataFrame(
        [
            observations.column("t"),
            Series(
                "amount",
                Column[Int64]([Int64.max, Int64.max, Int64.min, Int64.min, 17]),
            ),
        ]
    )
    fails += check(
        "rolling_int64_mean",
        wide_windows.lazy()
        .rolling("t", "2d", offset="0d")
        .agg(col("amount").mean()),
    )
    fails += check(
        "dynamic_int64_sum",
        wide_windows.lazy()
        .group_by_dynamic("t", "1y")
        .agg(col("amount").sum()),
    )
    fails += check(
        "rolling_arg_min",
        observations.lazy().select(x.arg_min().rolling("t", "2d")),
    )
    fails += check(
        "dynamic_arg_max",
        wide_windows.lazy()
        .group_by_dynamic("t", "2d")
        .agg(col("amount").arg_max()),
    )
    fails += check(
        "rolling_null_count",
        observations.lazy().select(x.null_count().rolling("t", "2d")),
    )
    fails += check(
        "dynamic_valid_counts",
        wide_windows.lazy()
        .group_by_dynamic("t", "2d")
        .agg(
            [
                col("amount").count().alias("valid"),
                col("amount").len().alias("rows"),
                col("amount").null_count().alias("missing"),
            ]
        ),
    )
    var bool_windows = DataFrame(
        [
            observations.column("t"),
            Series(
                "ok",
                Column[Bool](
                    [True, False, True, True, False],
                    [True, True, False, True, False],
                ),
            ),
        ]
    )
    var ok_flag = col("ok")
    fails += check(
        "rolling_bool",
        bool_windows.lazy()
        .rolling("t", "2d", offset="-1d")
        .agg(
            [
                ok_flag.any(False).alias("any_ok"),
                ok_flag.all(False).alias("all_ok"),
                ok_flag.sum().alias("n"),
            ]
        ),
    )
    fails += check(
        "dynamic_bool",
        bool_windows.lazy()
        .group_by_dynamic("t", "2d")
        .agg(
            [
                ok_flag.mean().alias("rate"),
                ok_flag.min().alias("lo"),
                ok_flag.max().alias("hi"),
            ]
        ),
    )
    var dense_ticks = List[Int64]()
    var dense_amounts = List[Int64]()
    var dense_flags = List[Bool]()
    for i in range(257):
        dense_ticks.append(Int64(i))
        dense_amounts.append(Int64(i - 131) * 4294967297)
        dense_flags.append(i % 3 == 0)
    var dense_windows = DataFrame(
        [
            Series("t", Column[Int64](dense_ticks^)).with_dtype(DataType.DATE),
            Series("a", Column[Int64](dense_amounts^)),
            Series("ok", Column[Bool](dense_flags^)),
        ]
    )
    fails += check(
        "rolling_prefix",
        dense_windows.lazy()
        .rolling("t", "64d")
        .agg(
            [
                col("a").count().alias("valid"),
                col("ok").any(False).alias("hit"),
                col("a").sum().alias("total"),
            ]
        ),
    )
    fails += check(
        "dynamic_prefix",
        dense_windows.lazy()
        .group_by_dynamic("t", "1d", period="64d")
        .agg(
            [
                col("a").mean().alias("avg"),
                col("ok").sum().alias("yes"),
            ]
        ),
    )
    fails += check(
        "rolling_shared_extrema",
        dense_windows.lazy()
        .rolling("t", "192d")
        .agg(
            [
                col("a").arg_min().alias("first"),
                col("a").min().alias("low"),
                col("ok").any(False).alias("seen"),
            ]
        ),
    )
    fails += check(
        "dynamic_shared_extrema",
        dense_windows.lazy()
        .group_by_dynamic("t", "1d", period="192d")
        .agg(
            [
                col("t").arg_max().alias("last"),
                col("t").max().alias("latest"),
                col("a").mean().alias("avg"),
            ]
        ),
    )
    var narrow_time = DataFrame(
        [
            bool_windows.column("t"),
            bool_windows.column("ok"),
            Series("u8", Column[UInt8]([255, 0, 128, 7, 129])),
            Series("u32", Column[UInt32]([UInt32.max, 0, 1, 2, UInt32.max])),
            Series("i16", Column[Int16]([Int16.min, 1, 0, 2, Int16.max])),
        ]
    )
    fails += check(
        "rolling_narrow_time",
        narrow_time.lazy()
        .rolling("t", "3d")
        .agg(
            [
                col("u8").sum().alias("bytes"),
                col("ok").sum().alias("yes"),
                col("i16").min().alias("least"),
                col("u32").max().alias("highest"),
            ]
        ),
    )
    fails += check(
        "dynamic_narrow_time",
        narrow_time.lazy()
        .group_by_dynamic("t", "2d")
        .agg(
            [
                col("u32").sum().alias("total"),
                col("i16").mean().alias("mean"),
                col("u8").arg_max().alias("peak"),
            ]
        ),
    )
    var unsigned_time = DataFrame(
        [
            bool_windows.column("t"),
            Series("u", Column[UInt64]([0, UInt64.max, 0, 0, 0])),
        ]
    )
    fails += check(
        "rolling_uint64_time",
        unsigned_time.lazy()
        .rolling("t", "3d")
        .agg(
            [
                col("u").min().alias("low"),
                col("u").max().alias("high"),
                col("u").arg_max().alias("first"),
            ]
        ),
    )
    fails += check(
        "dynamic_uint64_time",
        unsigned_time.lazy()
        .group_by_dynamic("t", "1d", period="4d")
        .agg(
            [
                col("u").sum().alias("s"),
                col("u").mean().alias("avg"),
            ]
        ),
    )
    var zoned_observations = DataFrame(
        [
            Series(
                "t",
                Column[Int64](
                    [
                        1710046800000,
                        1710054000000,
                        1710129599999,
                        1710129600000,
                        1710129600001,
                    ]
                ),
            ).with_dtype(DataType.datetime("ms", "America/New_York")),
            observations.column("x"),
        ]
    )
    fails += check(
        "bucket_zoned_extrema",
        zoned_observations.lazy()
        .group_by_dynamic("t", "1d", period="2d")
        .agg(
            [
                col("t").min().alias("earliest"),
                col("t").max().alias("latest"),
                x.sum().alias("total"),
            ]
        ),
    )
    fails += check(
        "bucket_rolling_months",
        observations.lazy()
        .group_by_dynamic("t", "1mo", period="2mo")
        .agg(x.sum()),
    )
    fails += check(
        "bucket_rolling_days",
        zoned_observations.lazy()
        .group_by_dynamic("t", "1d", period="2d", label="right")
        .agg(x.mean()),
    )
    fails += check(
        "bucket_overlap",
        observations.lazy()
        .group_by_dynamic("t", "1d", period="3d")
        .agg(x.sum()),
    )
    fails += check(
        "bucket_right",
        observations.lazy()
        .group_by_dynamic("t", "2d", closed="right", label="right")
        .agg(x.min()),
    )
    fails += check(
        "bucket_first",
        observations.lazy()
        .group_by_dynamic("t", "2d", offset="-1d", label="datapoint")
        .agg(x.mean()),
    )
    fails += check(
        "bucket_elapsed_day",
        zoned_observations.lazy().group_by_dynamic("t", "24h").agg(x.sum()),
    )
    fails += check(
        "bucket_elapsed_hour",
        zoned_observations.lazy().group_by_dynamic("t", "1h").agg(x.mean()),
    )
    fails += check(
        "bucket_zoned_day",
        zoned_observations.lazy().group_by_dynamic("t", "1d").agg(x.sum()),
    )
    fails += check(
        "bucket_calendar_month",
        observations.lazy().group_by_dynamic("t", "1mo").agg(x.mean()),
    )
    fails += check(
        "bucket_sum",
        observations.lazy().group_by_dynamic("t", "2d").agg(x.sum()),
    )
    fails += check(
        "bucket_min",
        observations.lazy().group_by_dynamic("t", "2d").agg(x.min()),
    )
    var doubles_list = DataFrame(
        [
            Series(
                "x",
                ListColumn(
                    [0, 2, 4],
                    Series("item", Column[Float64]([-0.0, 1.0, 1.5, 2.0])),
                ),
            )
        ]
    )
    fails += check(
        "has_float", doubles_list.lazy().select(x.list().contains(Float64(1.5)))
    )
    var mask_bytes: List[UInt8] = [5]
    var objects = DataFrame(
        [
            Series(
                "s",
                StructColumn(
                    [Series("x", Column[Int32]([1, 2, 3]))], mask_bytes^
                ),
            )
        ]
    )
    fails += check(
        "struct_field",
        objects.lazy().select(col("s").struct().field("x").alias("v")),
    )
    fails += check(
        "extend_values",
        times.lazy().select(x.extend_constant(lit(Int64(42)), 3)),
    )
    fails += check("entropy_norm", times.lazy().select(x.entropy(2.0)))
    fails += check(
        "entropy_raw",
        times.lazy().select(x.entropy(normalize=False)),
    )
    fails += check(
        "gather_child", seq.lazy().select(x.list().gather([-1, 1, 0]))
    )
    fails += check(
        "replace_words",
        sorted_words.lazy().select(
            col("s").str().replace_many(["a", "c"], ["xy", ""])
        ),
    )
    fails += check(
        "replace_left",
        sorted_words.lazy().select(
            col("s").str().replace_many(["a", "c"], "A", leftmost=True)
        ),
    )
    var vec = DataFrame(
        [
            Series("x", Column[Float32]([1.0, -1.0, 2.0, -3.0])),
            Series("y", Column[Float32]([2.0, -2.0, -1.0, 1.0])),
        ]
    )
    fails += check(
        "two_angles", vec.lazy().select(arctan2(x, col("y")).alias("x"))
    )
    fails += check("ewm_sum", vec.lazy().select(x.ewm_sum(alpha=0.5)))
    fails += check(
        "ewm_mean", vec.lazy().select(x.ewm_mean(alpha=0.5, adjust=False))
    )
    fails += check(
        "pivot_first",
        times.lazy().pivot(
            "t",
            ["0", "1", "2"],
            index=["g"],
            values="x",
            aggregate_function="first",
        ),
    )
    fails += check(
        "list_eval", seq.lazy().select(x.list().eval(element() > lit(Int64(0))))
    )
    fails += check(
        "list_filter",
        seq.lazy().select(x.list().filter(element() > lit(Int64(1)))),
    )
    fails += check("list_agg", seq.lazy().select(x.list().agg(element().sum())))
    fails += check(
        "escape_text", pair_text.lazy().select(col("s").str().escape_regex())
    )
    fails += check(
        "named_elements",
        seq.lazy().select(x.list().to_struct(["first", "second"])),
    )
    fails += check(
        "named_array_elements",
        array_seq.lazy().select(x.arr().to_struct(["head", "next", "third"])),
    )
    var grid = DataFrame(
        [
            Series("day", Column[Int64]([-1, 1, 4])).with_dtype(DataType.DATE),
            Series("x", Column[Int32]([2, 3, 4])),
        ]
    )
    fails += check("daily_grid", grid.lazy().upsample("day", every="1d"))
    var stamps = DataFrame(
        [
            grid.column("day"),
            Series(
                "clock", Column[Int64]([0, 123456789, 43200000000000])
            ).with_dtype(DataType.TIME),
        ]
    )
    fails += check(
        "date_combine",
        stamps.lazy().select(col("day").dt().combine(col("clock"))),
    )
    fails += check(
        "date_combine_ns",
        stamps.lazy().select(col("day").dt().combine(col("clock"), "ns")),
    )
    var level_names: List[String] = ["g", "t"]
    var roll_values: List[Expr] = [
        x.sum(),
        grouping("g").alias("total_g"),
        grouping_id(level_names).alias("level"),
    ]
    fails += check(
        "level_rollup",
        times.lazy().group_by_rollup(level_names).agg(roll_values),
    )
    fails += check(
        "level_cube", times.lazy().group_by_cube(level_names).agg(roll_values)
    )
    var level_sets: List[List[String]] = [
        level_names.copy(),
        [String("g")],
        List[String](),
    ]
    fails += check(
        "level_sets",
        times.lazy().group_by_grouping_sets(level_sets).agg(x.count()),
    )
    fails += check(
        "hll_int", times.lazy().select(x.approx_n_unique().alias("estimate"))
    )
    fails += check("hash_int", times.lazy().select(x.hash(-7).alias("hashed")))
    fails += check(
        "format_pair",
        pair_text.lazy().select(
            format("<{}:{}>", col("s"), col("z")).alias("name")
        ),
    )
    fails += check(
        "format_list",
        pair_text.lazy().select(format("{}/{}", [col("s"), col("z")])),
    )
    var patch_rows = times.slice(1, 3)
    fails += check("update_position", times.lazy().update(patch_rows.lazy()))
    fails += check(
        "update_position_nulls",
        times.lazy().update(patch_rows.lazy(), include_nulls=True),
    )
    fails += check(
        "split_fields",
        text.lazy().select(col("s").str().split_exact("a", 2, inclusive=True)),
    )
    fails += check(
        "split_remainder", text.lazy().select(col("s").str().splitn("a", 2))
    )
    fails += check(
        "title_ascii", sorted_words.lazy().select(col("s").str().to_titlecase())
    )
    fails += check("ewm_variance", vec.lazy().select(x.ewm_var(alpha=0.5)))
    fails += check(
        "ewm_deviation", vec.lazy().select(x.ewm_std(alpha=0.5, bias=True))
    )
    fails += check("list_draws", seq.lazy().select(x.list().sample(2, seed=42)))
    fails += check("int_quantiles", times.lazy().select(x.qcut([0.25, 0.75])))
    fails += check(
        "join_all_strings", text.lazy().select(col("s").str().join(".."))
    )
    var group_clock = DataFrame(
        [times.column("g"), observations.column("t"), times.column("x")]
    )
    fails += check(
        "keyed_trailing",
        group_clock.lazy().rolling("t", "2d", group_by="g").agg(x.sum()),
    )
    fails += check(
        "keyed_tumbling",
        group_clock.lazy()
        .group_by_dynamic("t", "2d", group_by="g")
        .agg(x.max()),
    )
    var calendar_offset = DataFrame(
        [grid.column("day"), Series("n", Column[Int64]([-4, 0, 7]))]
    )
    fails += check(
        "weekday_offset",
        calendar_offset.lazy().select(
            col("day").dt().add_business_days(col("n"), roll="forward")
        ),
    )
    var object_mask: List[UInt8] = [5]
    var many_fields = DataFrame(
        [
            Series(
                "s",
                StructColumn(
                    [
                        Series("u", Column[Int32]([1, 2, 3])),
                        Series("v", Column[Int32]([5, 6, 7])),
                    ],
                    object_mask^,
                ),
            )
        ]
    )
    fails += check(
        "multi_fields",
        many_fields.lazy().select(col("s").struct().field(["v", "u"])),
    )
    fails += check(
        "struct_unpack", many_fields.lazy().select(col("s").struct().unnest())
    )
    fails += check(
        "extend_utf8", text.lazy().select(col("s").extend_constant("!", 2))
    )
    fails += check(
        "extract_literal", text.lazy().select(col("s").str().extract("ab", 0))
    )
    fails += check(
        "regex_replace_first", text.lazy().select(s.replace("a+", "X"))
    )
    fails += check(
        "regex_replace_all",
        text.lazy().select(s.replace_all("(a)(b)", "$2$1$2")),
    )
    fails += check(
        "regex_replace_named",
        text.lazy().select(s.replace_all("(?P<key>é)?(ab)", "<$key:$2>")),
    )
    fails += check(
        "regex_replace_empty", text.lazy().select(s.replace_all("a*", "$$$0"))
    )
    fails += check(
        "regex_replace_literal_empty",
        text.lazy().select(s.replace_all("", "$0")),
    )
    fails += check(
        "regex_match_list", text.lazy().select(s.extract_all("(ab|é)+"))
    )
    fails += check(
        "regex_empty_matches", text.lazy().select(s.extract_all("a*"))
    )
    fails += check(
        "regex_split", text.lazy().select(s.split("[ab]+", literal=False))
    )
    fails += check(
        "regex_split_inclusive",
        text.lazy().select(s.split("(ab)", inclusive=True, literal=False)),
    )
    fails += check(
        "regex_split_scalars", text.lazy().select(s.split("", literal=False))
    )
    fails += check(
        "split_multibyte", text.lazy().select(s.split("é", inclusive=True))
    )
    fails += check(
        "regex_capture_whole", text.lazy().select(s.extract("(?:é|a)+b", 0))
    )
    fails += check(
        "regex_capture_optional", text.lazy().select(s.extract("^(é)?(a+)"))
    )
    fails += check(
        "regex_capture_repeated", text.lazy().select(s.extract("((a)|(b))+", 3))
    )
    fails += check(
        "regex_capture_named",
        text.lazy().select(s.extract_groups("^(?P<accent>é)?(ab)+$")),
    )
    fails += check(
        "extract_matches", text.lazy().select(col("s").str().extract_all("ab"))
    )
    var small_grid = DataFrame(
        [
            grid.column("day"),
            Series("g", Column[Int32]([1, 2, 1])),
            grid.column("x"),
        ]
    )
    fails += check(
        "daily_by_key",
        small_grid.lazy().upsample(
            "day", every="1d", group_by="g", maintain_order=True
        ),
    )
    var dated_vec = DataFrame(
        [
            vec.column("x"),
            Series("t", Column[Int64]([0, 1, 3, 3])).with_dtype(DataType.DATE),
        ]
    )
    fails += check(
        "dated_mean", dated_vec.lazy().select(x.ewm_mean_by("t", "2d"))
    )
    fails += check(
        "dated_sum", dated_vec.lazy().select(x.ewm_sum_by(col("t"), "2d"))
    )
    var event_clock = DataFrame(
        [
            vec.column("x"),
            Series(
                "t",
                Column[Int64](
                    [1730615400000, 1730611800000, 1730611800000, 1730617200000]
                ),
            ).with_dtype(DataType.datetime("ms", "America/New_York")),
        ]
    )
    fails += check(
        "event_mean", event_clock.lazy().select(x.ewm_mean_by("t", "1h"))
    )
    fails += check(
        "event_sum", event_clock.lazy().select(x.ewm_sum_by(col("t"), "1h"))
    )
    fails += check(
        "replace_day",
        grid.lazy().select(col("day").dt().replace(day=lit(Int64(7)))),
    )
    fails += check(
        "encode_record",
        many_fields.lazy().select(col("s").struct().json_encode()),
    )
    var prices = DataFrame(
        [Series("s", StringColumn(["1.2", "-4", "0.55", "5.0"]))]
    )
    fails += check(
        "parse_prices", prices.lazy().select(col("s").str().to_decimal(scale=2))
    )
    var patch_left = DataFrame([times.column("g"), times.column("x")])
    var patch_right = DataFrame(
        [Series("g", Column[Int32]([1, 2])), Series("x", Column[Int32]([8, 9]))]
    )
    fails += check(
        "update_keys", patch_left.lazy().update(patch_right.lazy(), on="g")
    )
    var patch_named = DataFrame(
        [patch_right.column("g").rename("id"), patch_right.column("x")]
    )
    fails += check(
        "update_named",
        patch_left.lazy().update(
            patch_named.lazy(), left_on=["g"], right_on=["id"]
        ),
    )
    fails += check("frame_unpack", many_fields.lazy().unnest("s"))
    var packed_math = as_struct(
        [x.abs().alias("magnitude"), (x * 2.0).alias("scaled")]
    )
    fails += check("pack_struct", vec.lazy().select(packed_math))
    fails += check(
        "rename_struct",
        vec.lazy().select(packed_math.struct().rename_fields(["a", "b"])),
    )
    fails += check(
        "update_struct",
        many_fields.lazy().select(
            col("s")
            .struct()
            .with_fields([(field("u") + lit(Int32(1))).alias("u")])
        ),
    )
    fails += check(
        "digest_quartile", times.lazy().select(x.approx_quantile(0.25))
    )
    fails += check("list_width", seq.lazy().select(x.list().to_array(3)))
    var json_numbers = DataFrame(
        [Series("s", StringColumn(["1", "-12", "4", "0"]))]
    )
    fails += check(
        "json_integer",
        json_numbers.lazy().select(col("s").str().json_decode(DataType.INT64)),
    )
    var small_ints = DataFrame([times.column("x")])
    var wide_ints = DataFrame([Series("x", Column[Int64]([11, 12]))])
    fails += check("concat_widen", small_ints.lazy().concat(wide_ints.lazy()))
    fails += check(
        "capture_literal", text.lazy().select(s.extract_groups("a(b)"))
    )
    var local_clock = DataFrame(
        [
            Series("x", Column[Int64]([-1, 1, 2])).with_dtype(
                DataType.datetime("ms")
            )
        ]
    )
    fails += check(
        "localize_offset",
        local_clock.lazy().select(x.dt().replace_time_zone("+05:30")),
    )
    var records = DataFrame(
        [Series("s", StringColumn(['{"v":12}', "{}", '{"v":"ok"}']))]
    )
    fails += check(
        "json_member", records.lazy().select(s.json_path_match("$.v"))
    )
    fails += check("normalize_latin", text.lazy().select(s.normalize("NFD")))
    fails += check(
        "digest_blocks",
        DataFrame(
            [Series("x", Column[Int32](List[Int32](length=801, fill=11)))]
        )
        .lazy()
        .select(x.approx_quantile(0.9)),
    )
    fails += check(
        "shift_two",
        DataFrame(
            [
                Series(
                    "x",
                    Column[Int32](
                        [1, 2, 3, 4, 5], [True, False, True, True, False]
                    ),
                )
            ]
        )
        .lazy()
        .select(x.shift(2, ignore_nulls=True)),
    )
    fails += check(
        "other_base",
        DataFrame([Series("x", Column[Float32]([0.25, 1.0, 2.0, 9.0, 1024.0]))])
        .lazy()
        .select(x.log(3.0)),
    )
    fails += check(
        "long_order",
        times.lazy().select(x.rolling_median(65, 1)),
    )
    fails += check(
        "large_cov",
        times.lazy().select(
            rolling_cov("x", "x", window_size=1025, min_samples=2)
        ),
    )
    fails += check(
        "two_months",
        grid.lazy().select(col("day").dt().truncate("2mo")),
    )
    fails += check(
        "other_nfd",
        DataFrame([Series("x", StringColumn(["É雪"]))])
        .lazy()
        .select(x.str().normalize("NFD")),
    )
    var ax = List[Int32](length=1024, fill=Int32.max)
    var ay = List[Int32](length=1024, fill=Int32.min)
    ax[0] -= 1024
    ay[0] += 1024
    var offsets = DataFrame(
        [Series("x", Column[Int32](ax^)), Series("y", Column[Int32](ay^))]
    )
    fails += check(
        "indexed_median", offsets.lazy().select(x.rolling_median(256, 1))
    )
    fails += check(
        "indexed_quantile",
        offsets.lazy().select(
            x.rolling_quantile(0.375, "linear", 769, 2, center=True)
        ),
    )
    fails += check(
        "indexed_rank",
        offsets.lazy().select(x.rolling_rank(769, "average", min_samples=2)),
    )
    fails += check("wide_min", offsets.lazy().select(x.rolling_min(129, 1)))
    fails += check(
        "wide_max", offsets.lazy().select(x.rolling_max(511, 1, center=True))
    )
    fails += check(
        "indexed_dense_rank",
        offsets.lazy().select(x.rolling_rank(256, "dense", min_samples=1)),
    )
    var wide_keys = DataFrame(
        [Series("x", Column[UInt64]([UInt64.max, 0, 1, 2]))]
    )
    fails += check(
        "wide_unsigned",
        wide_keys.lazy().select(x.rolling_max(4096, 1, center=True)),
    )
    var samples = List[Int32]()
    var observed = List[Bool]()
    for row in range(4097):
        samples.append(Int32(row))
        observed.append(row < 33 or row > 4060)
    var tall = DataFrame([Series("x", Column[Int32](samples^, observed))])
    fails += check(
        "shift_cross_block", tall.lazy().select(x.shift(2, ignore_nulls=True))
    )
    fails += check(
        "lead_cross_block", tall.lazy().select(x.shift(-2, ignore_nulls=True))
    )
    fails += check(
        "offset_cov",
        offsets.lazy().select(rolling_cov("x", "y", window_size=1024)),
    )
    var near = DataFrame([Series("x", Column[Float32]([0.25, 1, 2, 3, 4]))])
    fails += check("log_near_one", near.lazy().select(x.log(1.0625)))
    fails += check(
        "log_below_one", near.lazy().select(x.log(0.9999999403953552))
    )
    fails += check(
        "rounded_log_base",
        DataFrame([Series("x", Column[Float32]([2, 3, 4]))])
        .lazy()
        .select(x.log(1.000000001)),
    )
    fails += check("canonical_compose", text.lazy().select(s.normalize("NFC")))
    var decomposed = DataFrame(
        [Series("s", StringColumn(["é", "Å", "ñİ雪"]))]
    )
    fails += check(
        "latin_compose", decomposed.lazy().select(s.normalize("NFC"))
    )
    var combining = DataFrame(
        [Series("s", StringColumn(["á̀", "Ế", "ë́", "Ǚ", "Ḉ"]))]
    )
    fails += check(
        "combining_marks",
        combining.lazy().select(s.normalize("NFC")),
    )
    var grouped_labels = DataFrame(
        [
            labels.column("g"),
            labels.column("x"),
            Series("t", Column[Int32]([2, 1, 1, 0])),
            labels.column("y"),
        ]
    )
    fails += check(
        "asof_two_keys",
        times.lazy().join_asof(grouped_labels.lazy(), on="x", by=["g", "t"]),
    )
    fails += check(
        "two_key_sort",
        times.lazy().sort(
            ["g", "x"],
            descending=[False, True],
            nulls_last=[True, False],
            maintain_order=True,
        ),
    )
    var expands = DataFrame([Series("s", StringColumn(["İ"]))])
    fails += check("expanding_lower", expands.lazy().select(s.to_lowercase()))
    fails += check("dotted_nfd", expands.lazy().select(s.normalize("NFD")))
    var sigma = DataFrame(
        [Series("s", StringColumn(["ΟΣ", "ΣΑ", "İΣ", "Ήλιος", "ЩЁЛК", "Юлия"]))]
    )
    fails += check(
        "greek_cyrillic_lower", sigma.lazy().select(s.to_lowercase())
    )
    var extended = DataFrame(
        [Series("s", StringColumn(["Ὸ", "Ѡ", "KẞȺ", "𐐀İ🙂", "AΣ́"]))]
    )
    var upper_cases = DataFrame(
        [Series("s", StringColumn(["ßﬃ", "ΐ", "𐐨", "雪", "café"]))]
    )
    fails += check("unicode_upper", upper_cases.lazy().select(s.to_uppercase()))
    fails += check("unicode_lower", extended.lazy().select(s.to_lowercase()))
    fails += check("regex_ascii_class", text.lazy().select(s.find("[a-z]+b")))
    fails += check(
        "regex_class_runs", text.lazy().select(s.count_matches("[ab]+"))
    )
    fails += check(
        "regex_class_filter", text.lazy().filter(s.contains("^[a-z]+$"))
    )
    fails += check(
        "regex_class_unicode",
        text.lazy().select(s.contains("[éa]+")),
    )
    fails += check(
        "regex_script_find", sigma.lazy().select(s.find("\\p{Greek}+"))
    )
    fails += check(
        "regex_class_emoji",
        extended.lazy().select(s.count_matches("[^🙂]{1,3}?")),
    )
    fails += check(
        "regex_unicode_filter", text.lazy().filter(s.contains("^[éa]+"))
    )
    fails += check(
        "regex_unicode_sum",
        text.lazy().filter(s.contains("[é]+")).select(x.sum()),
    )
    fails += check(
        "regex_nullable_repeat",
        text.lazy().select(s.contains("[éa]*")),
    )
    fails += check(
        "regex_word_boundary", text.lazy().select(s.find("\\b[a-z]+\\b"))
    )
    fails += check(
        "regex_empty_count", text.lazy().select(s.count_matches("a*"))
    )
    fails += check(
        "regex_priority", text.lazy().select(s.count_matches("ab|a"))
    )
    fails += check(
        "regex_capture_filter", text.lazy().filter(s.contains("^(é|a).*b$"))
    )
    fails += check(
        "regex_program_summary",
        text.lazy().filter(s.contains("^(é|a).*b$")).select(x.sum()),
    )
    var row_text = DataFrame(
        [
            Series(
                "body",
                StringColumn(
                    ["αβ", "abba", "xy", "", "null"],
                    [True, True, True, True, False],
                ),
            ),
            Series(
                "part",
                StringColumn(
                    ["α", "a", "y", "", "n"], [True, True, False, True, True]
                ),
            ),
        ]
    )
    var body_text = col("body").str()
    var part_text = col("part")
    fails += check(
        "row_prefix",
        row_text.lazy().select(body_text.starts_with(part_text)),
    )
    fails += check(
        "row_suffix",
        row_text.lazy().select(body_text.ends_with(part_text)),
    )
    fails += check(
        "row_contains",
        row_text.lazy().select(body_text.contains(part_text, literal=True)),
    )
    fails += check(
        "row_contains_filter",
        row_text.lazy().filter(body_text.contains(part_text, literal=True)),
    )
    fails += check(
        "row_regex",
        row_text.lazy().select(body_text.contains(part_text)),
    )
    fails += check(
        "row_regex_filter",
        row_text.lazy().filter(
            body_text.contains(part_text, strict=False).not_()
        ),
    )
    fails += check(
        "row_replace",
        row_text.lazy().select(body_text.replace("b", part_text, literal=True)),
    )
    fails += check(
        "row_replace_all",
        row_text.lazy().select(
            body_text.replace_all("b", part_text, literal=True)
        ),
    )
    fails += check(
        "row_regex_replace",
        row_text.lazy().select(body_text.replace_all("a+", part_text)),
    )
    fails += check(
        "row_regex_template",
        row_text.lazy().select(body_text.replace("([a-z])", part_text)),
    )
    fails += check(
        "regex_fixed_repeat",
        text.lazy().select(s.contains("(ab){40}")),
    )
    fails += check(
        "regex_repeat_choice",
        text.lazy().select(s.contains("(ab|cd){40}")),
    )
    fails += check(
        "regex_variable_choice",
        text.lazy().select(s.contains("(a|cd){40}")),
    )
    fails += check(
        "regex_priority_choice",
        text.lazy().select(s.count_matches("(aa|a){40}")),
    )
    fails += check(
        "regex_long_variable",
        text.lazy().select(s.contains("(a|cd){129}")),
    )
    fails += check("regex_long_literal", text.lazy().select(s.find("a{257}")))
    fails += check(
        "regex_long_fixed", text.lazy().select(s.count_matches("(ab|cd){257}"))
    )
    fails += check(
        "regex_long_priority", text.lazy().select(s.contains("(aa|a){256}"))
    )
    fails += check(
        "regex_large_program_cpu",
        text.lazy().select(s.contains("(a|aa){257}")),
        False,
    )
    fails += check(
        "regex_filter_summary",
        text.lazy()
        .filter(s.contains("^[a-z]+$"))
        .select_exprs(
            [
                x.sum().alias("total"),
                x.count().alias("n"),
                x.mean().alias("avg"),
            ]
        ),
    )
    fails += check(
        "literal_filter_max",
        text.lazy().filter(s.ends_with("ab")).select(x.max()),
    )
    fails += check("regex_repeat", text.lazy().select(s.find("a+")))
    fails += check(
        "regex_count_runs", text.lazy().select(s.count_matches("a+"))
    )
    fails += check("regex_contains_dot", text.lazy().select(s.contains("a.")))
    fails += check(
        "regex_group_runs", text.lazy().select(s.count_matches("(?:ab)+"))
    )
    fails += check("regex_group_find", text.lazy().select(s.find("(a)+")))
    fails += check(
        "named_zone",
        local_clock.lazy().select(x.dt().replace_time_zone("America/New_York")),
    )
    var dst_clock = DataFrame(
        [
            Series(
                "x", Column[Int64]([1710037800123, 1730597400456])
            ).with_dtype(DataType.datetime("ms"))
        ]
    )
    fails += check(
        "dst_fold",
        dst_clock.lazy().select(
            x.dt().replace_time_zone("America/New_York", "latest", "null")
        ),
    )
    fails += check(
        "regex",
        text.lazy().select(s.find("a.")),
    )
    var features: List[Expr] = [
        x.sqrt().alias("x"),
        s.len_chars().alias("width"),
        x.alias("original"),
    ]
    fails += check("mixed_features", text.lazy().select_exprs(features))
    fails += check("append_features", text.lazy().with_columns(features))
    fails += check(
        "filled_expr", times.lazy().select(x.shift(-1, lit(Int32(-7))))
    )
    fails += check("filled_lag", times.lazy().shift(1, fill_value=lit(0)))
    return fails


def check_public_forms() raises -> Int:
    """Exercise the public spelling as well as the operation it lowers to."""
    var fails = 0
    var nums = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [-4, 0, 2, 7, 5], [True, False, True, True, True]
                ),
            ),
            Series(
                "y",
                Column[Int32](
                    [-4, 1, 0, 6, 5], [True, True, False, True, True]
                ),
            ),
        ]
    )
    var x = col("x")
    var y = col("y")
    var rows = nums.lazy()
    fails += check("typed_int_bound", rows.filter(x > lit(Int32(0))))
    var bounds = DataFrame(
        [
            Series("i64", Column[Int64]([-2, 0, 3])),
            Series("f32", Column[Float32]([0, 0.1, 0.5])),
        ]
    ).lazy()
    fails += check(
        "typed_long_bound", bounds.filter(lit(Int64(0)) <= col("i64"))
    )
    fails += check(
        "typed_float_bound", bounds.filter(col("f32") > lit(Float32(0.1)))
    )
    fails += check("api_named_eq", rows.filter(x.eq(y)))
    fails += check("api_named_ne", rows.filter(x.ne(y)))
    fails += check("api_named_ne_missing", rows.filter(x.ne_missing(y)))
    fails += check("api_named_and", rows.filter((x > 0).and_(y < 6)))
    fails += check("api_named_or", rows.filter((x < 0).or_(y > 4)))
    fails += check("api_named_not", rows.filter((x < 0).not_()))
    fails += check("api_non_null", rows.filter(x.is_not_null()))
    fails += check("api_between_both", rows.filter(x.is_between(2, 5)))
    fails += check("api_between_left", rows.filter(x.is_between(2, 5, "left")))
    fails += check(
        "api_between_right", rows.filter(x.is_between(2, 5, "right"))
    )
    fails += check("api_between_none", rows.filter(x.is_between(2, 5, "none")))
    fails += check("api_pick_any", rows.select(x.any_value()))
    fails += check(
        "api_pick_valid", rows.select(x.any_value(ignore_nulls=True))
    )
    fails += check("api_clip_both", rows.select(x.clip(-1, 4).sum()))
    fails += check("api_clip_lower", rows.select(x.clip(lower_bound=0).sum()))
    fails += check("api_clip_upper", rows.select(x.clip(upper_bound=4).sum()))
    fails += check("api_clip_min", rows.select(x.clip_min(0).sum()))
    fails += check("api_clip_max", rows.select(x.clip_max(4).sum()))
    fails += check("api_coalesce_args", rows.select(coalesce(x, y).sum()))
    fails += check("api_coalesce_names", rows.select(coalesce("x", "y").sum()))
    fails += check(
        "api_coalesce_list", rows.select(coalesce([x.copy(), y.copy()]).sum())
    )
    fails += check(
        "api_implicit_null", rows.select(when(x > 0).then(y).end().sum())
    )
    fails += check("api_bits_ones", rows.select(x.bitwise_count_ones()))
    fails += check("api_bits_leading", rows.select(x.bitwise_leading_ones()))
    fails += check("api_bits_trailing", rows.select(x.bitwise_trailing_ones()))
    fails += check(
        "api_bits_low_zeros", rows.select(x.bitwise_trailing_zeros())
    )
    fails += check("api_row_sum", rows.select(x.rolling_sum(3, 1)))
    fails += check("api_row_mean", rows.select(x.rolling_mean(3, 1)))
    var readings = DataFrame(
        [
            Series(
                "f",
                Column[Float32](
                    [2, 1, 4, 5, 3], [True, False, True, True, True]
                ),
            ),
            Series("d", Column[Float64]([1e22, 1, -1e22, 3, 2])),
        ]
    )
    fails += check(
        "rolling_float_sum_alias",
        readings.lazy().select(col("f").rolling_sum(3, 1).alias("total")),
    )
    var wide_samples = List[Float16]()
    for row in range(521):
        wide_samples.append(Float16(row % 37 - 18) * Float16(0.25))
    var wide_wave = DataFrame([Series("h", Column[Float16](wide_samples^))])
    fails += check(
        "rolling_wide_half",
        wide_wave.lazy().select_exprs(
            [
                col("h").rolling_sum(256, 1, center=True).alias("s"),
                col("h").rolling_mean(256, 19, center=True).alias("m"),
            ]
        ),
    )
    fails += check(
        "rolling_wide_double",
        readings.lazy().select(col("d").rolling_mean(4096, 1)),
    )
    fails += check(
        "rolling_float_mean",
        readings.lazy().select(col("f").rolling_mean(4, 2, center=True)),
    )
    fails += check(
        "rolling_double_sum", readings.lazy().select(col("d").rolling_sum(3, 1))
    )
    fails += check("api_horizontal_max", rows.select(max_horizontal(x, y)))
    var flags = DataFrame(
        [
            Series(
                "p",
                Column[Bool](
                    [True, True, False, False], [True, False, True, False]
                ),
            ),
            Series(
                "q",
                Column[Bool](
                    [True, False, True, False], [True, True, False, False]
                ),
            ),
        ]
    )
    fails += check(
        "api_horizontal_any", flags.lazy().select(any_horizontal("p", "q"))
    )
    fails += check(
        "api_horizontal_all",
        flags.lazy().select(all_horizontal("p", "q", ignore_nulls=True)),
    )
    var floats = DataFrame(
        [
            Series(
                "v",
                Column[Float32](
                    [bitcast[DType.float32](UInt32(0x7FC00000)), 1, -2, 3],
                    [True, False, True, True],
                ),
            ),
        ]
    )
    fails += check(
        "api_nan_expr", floats.lazy().select(col("v").fill_nan(2).sum())
    )
    fails += check("api_nan_scalar_frame", floats.lazy().fill_nan(2.0))
    fails += check("api_nan_expr_frame", floats.lazy().fill_nan(lit(2)))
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
    var lists = DataFrame([a.copy(), b.copy()])
    var dtype = DataType.array(DataType.FLOAT32, 2)
    var fixed = DataFrame([a.cast(dtype), b.cast(dtype)])
    var left = col("a")
    var right = col("b")
    fails += check(
        "api_list_dot", lists.lazy().select(list_inner_product(left, right))
    )
    fails += check(
        "api_list_dist", lists.lazy().select(list_distance(left, right))
    )
    fails += check(
        "api_list_cos", lists.lazy().select(list_cosine_similarity(left, right))
    )
    fails += check(
        "api_array_dot", fixed.lazy().select(array_inner_product(left, right))
    )
    fails += check(
        "api_array_dist", fixed.lazy().select(array_distance(left, right))
    )
    fails += check(
        "api_array_cos",
        fixed.lazy().select(array_cosine_similarity(left, right)),
    )
    return fails


def check_validity() raises -> Int:
    var validity: List[Bool] = [True, False, True, True, False]
    var frame = DataFrame(
        [
            Series("item", StringColumn(["aa", "", "bb", "", "x"], validity)),
            Series(
                "code",
                Column[UInt64](
                    [1, 0, UInt64.max, 3, 5], [True, True, False, True, False]
                ),
            ),
        ]
    )
    var counts: List[Expr] = [
        col("code").len().alias("n"),
        col("item").count().alias("present"),
        col("code").null_count().alias("missing"),
        col("item").has_nulls().alias("gap"),
    ]
    var fails = check("validity_direct", frame.lazy().select_exprs(counts))
    var a = col("item").is_null()
    var b = col("code").is_not_null()
    fails += check(
        "validity_mixed", frame.lazy().filter(a | ~b).select_exprs(counts)
    )
    fails += check(
        "validity_chained",
        frame.lazy().filter(~(a & b)).filter(a | b).select_exprs(counts),
    )
    var nested = DataFrame(
        [
            Series("detail", StructColumn([frame.column("code")], [19])),
            Series(
                "items",
                ListColumn([0, 1, 2, 3, 4, 5], frame.column("item"), [13]),
            ),
        ]
    )
    fails += check(
        "validity_parents",
        nested.lazy()
        .filter(col("detail").is_null())
        .select(col("items").null_count()),
    )
    var prefix = col("item").str().starts_with("a")
    fails += check(
        "text_validity", frame.lazy().filter(prefix).select_exprs(counts)
    )
    fails += check(
        "text_validity_or",
        frame.lazy().filter(~(prefix & b)).select_exprs(counts),
    )
    fails += check(
        "text_validity_regex",
        frame.lazy()
        .filter(a | col("item").str().contains("^(aa|bb)$"))
        .select_exprs(counts),
    )
    var scored = frame.with_column(
        Series("score", Column[Int32]([1, -1, 5, 0, 4], validity))
    )
    var eligible = col("score") > 0
    fails += check(
        "predicate_validity",
        scored.lazy().filter(eligible).select_exprs(counts),
    )
    fails += check(
        "predicate_validity_mixed",
        scored.lazy().filter(~(eligible & b)).select_exprs(counts),
    )
    fails += check(
        "predicate_validity_range",
        scored.lazy()
        .filter(eligible)
        .filter(col("score") < 5)
        .select_exprs(counts),
    )
    fails += check(
        "mixed_validity_and",
        scored.lazy().filter(prefix & eligible).select_exprs(counts),
    )
    fails += check(
        "mixed_validity_chain",
        scored.lazy()
        .filter(~(eligible | prefix))
        .filter(b | a)
        .select_exprs(counts),
    )
    fails += check(
        "mixed_validity_regex",
        scored.lazy()
        .filter((eligible & prefix) | col("item").str().contains("^(aa|bb)$"))
        .select_exprs(counts),
    )
    var measures: List[Expr] = [
        col("score").sum().alias("total"),
        col("score").mean().alias("average"),
        col("score").min().alias("lowest"),
        col("score").max().alias("highest"),
        col("score").null_count().alias("missing"),
    ]
    fails += check(
        "mixed_sum",
        scored.lazy().filter(prefix & eligible).select_exprs(measures),
    )
    fails += check(
        "mixed_sum_chain",
        scored.lazy()
        .filter(eligible | a)
        .filter(~(prefix & b))
        .select_exprs(measures),
    )
    fails += check(
        "mixed_sum_wide_null", scored.lazy().filter(~b).select_exprs(measures)
    )
    fails += check(
        "mixed_sum_regex",
        scored.lazy()
        .filter(prefix | col("item").str().contains("^bb$"))
        .select_exprs(measures),
    )
    var pairs = frame.with_column(
        Series("x", Column[Int32]([1, 2, 3, 4, 5]))
    ).with_column(Series("y", Column[Int32]([10, 8, 6, 4, 2])))
    var stats: List[Expr] = [
        corr(col("x"), col("y")).alias("r"),
        cov(col("x"), col("y"), ddof=0).alias("c"),
    ]
    fails += check(
        "pair_text",
        pairs.lazy()
        .filter(col("item").str().contains("^(aa|bb)$"))
        .select_exprs(stats),
    )
    fails += check(
        "pair_mixed",
        pairs.lazy().filter(prefix | (col("x") == 5)).select_exprs(stats),
    )
    fails += check(
        "pair_chained",
        pairs.lazy().filter(~b).filter(col("x") > 1).select_exprs(stats),
    )
    var moments: List[Expr] = [
        col("x").var(0).alias("population"),
        col("x").std(0).alias("spread"),
        col("y").var(1).alias("sample"),
        col("x").sum().alias("total"),
    ]
    fails += check(
        "moment_text",
        pairs.lazy()
        .filter(col("item").str().contains("^(aa|bb)$"))
        .select_exprs(moments),
    )
    fails += check(
        "moment_mixed",
        pairs.lazy().filter(prefix | (col("x") == 5)).select_exprs(moments),
    )
    fails += check(
        "moment_wide_null", pairs.lazy().filter(~b).select_exprs(moments)
    )
    return fails


def check_group_budgets() raises -> Int:
    # At 8 KiB the ordinary table does not fit. Repeated keys must
    # remain in the same partition across input pages.
    var keys = List[Int32]()
    var values = List[Int64]()
    var valid = List[Bool]()
    for i in range(339):
        keys.append(Int32(112 - i % 113))
        values.append((Int64(i % 3 - 1) << 38) + Int64(i))
        valid.append(i % 113 != 4 and i % 7 != 0)
    var left = DataFrame(
        [
            Series("id", Column[Int32](List[Int32](length=len(keys), fill=1))),
            Series("k", Column[Int32](keys^)),
            Series("v", Column[Int64](values^, valid)),
        ]
    )
    var summaries: List[Expr] = [
        col("v").mean().alias("avg"),
        col("v").min().alias("lo"),
        col("v").max().alias("hi"),
        col("v").count().alias("present"),
        col("v").len().alias("rows"),
        col("v").null_count().alias("v_missing"),
    ]
    var fails = check(
        "bounded_direct_groups",
        left.lazy().group_by("k", maintain_order=True).agg(summaries),
        nonstreaming_budget=8192,
    )
    fails += check(
        "filtered_group_missing",
        left.lazy()
        .filter(col("k") < 10)
        .group_by("k", maintain_order=True)
        .agg(
            [
                col("v").count().alias("present"),
                col("v").null_count().alias("missing"),
            ]
        ),
    )
    # Repeated build keys force more than one page of pairs. Check the
    # terminal algorithm as well as the device to catch a materialized join.
    var right = DataFrame(
        [
            Series("id", Column[Int32]([1, 1, 1])),
            Series("x", Column[Float32]([-2, 7, 8], [True, False, True])),
        ]
    )
    summaries.append(col("x").null_count().alias("missing"))
    summaries.append(col("x").mean().alias("x_mean"))
    fails += check(
        "bounded_grouped_join",
        left.lazy()
        .join(right.lazy(), on=["id"])
        .group_by("id", maintain_order=True)
        .agg(summaries),
        nonstreaming_budget=16384,
    )
    return fails


def run_audit() raises:
    var args = argv()
    if len(args) > 2 or (len(args) == 2 and String(args[1]) != "--strict"):
        raise Error("Expected no arguments or --strict")
    print(
        "case parity auto_launches forced_device status submitted completed fallback_reason"
    )
    var failures = check_features()
    failures += check_group_budgets()
    failures += check_validity()
    failures += check_analytics()
    failures += check_more()
    failures += check_ordered_rows()
    failures += check_calendar_and_lists()
    failures += check_transforms()
    failures += check_integer_and_date()
    failures += check_ticks_and_nested()
    failures += check_partitions()
    failures += check_public_forms()
    failures += empty_queries()
    if failures:
        raise Error("Metal routing audit failures", failures)


def main() raises:
    run_audit()
