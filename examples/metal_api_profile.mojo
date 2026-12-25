"""Profile representative public queries and distinguish fallback from a used GPU result."""
from std.sys import argv
from dataframe import (
    Expr,
    Column,
    DataFrame,
    DataType,
    Series,
    StringColumn,
    LazyFrame,
    col,
    lit,
    corr,
    cov,
    sum_horizontal,
    min_horizontal,
)
from dataframe.dtype import CategoricalDictionary
from dataframe_metal.metal import MetalRuntime


def check(label: String, query: LazyFrame, gpu: Bool = True) -> Int:
    # Every case has one terminal output. A launch on an input node alone
    # cannot establish placement of the operation under examination.
    try:
        var expected = query.collect(engine="cpu")
        var automatic = query.profile(engine="auto")
        var result = query.profile(accelerator=MetalRuntime())
        var same = expected.equals(automatic[0]) and expected.equals(result[0])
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
    fails += check("unsupported", dbl.lazy().select(col("d").log()), False)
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
    fails += check("coalesced", l.lazy().join(r.lazy(), on=["k"], how="full"))

    var times = DataFrame([Series("t", Column[Int32]([0, 1, 3, 4]))])
    var timed = DataFrame(
        [
            Series("t", Column[Int32]([1, 2, 2, 3])),
            Series("v", Column[Int32]([4, 7, 9, 10])),
        ]
    )
    fails += check("asof", times.lazy().join_asof(timed.lazy(), on="t"))
    fails += check(
        "asof_forward",
        times.lazy().join_asof(
            timed.lazy(), on="t", strategy="forward", allow_exact_matches=False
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


def run_audit() raises:
    var args = argv()
    if len(args) > 2 or (len(args) == 2 and String(args[1]) != "--strict"):
        raise Error("Expected no arguments or --strict")
    print(
        "case parity auto_launches forced_device status submitted completed fallback_reason"
    )
    var failures = check_features()
    failures += check_analytics()
    if failures:
        raise Error("Metal routing audit failures", failures)


def main() raises:
    run_audit()
