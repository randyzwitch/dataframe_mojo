"""Binary64 selection and equality across independently owned, sliced inputs."""
# contract-group: execution.backends
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Expr, Series, col
from dataframe_metal.accelerator.gpu.distinct_value import distinct_canonical
from dataframe_metal.accelerator.gpu.ordered_value import ordered_better
from tests.support.metal_outcomes import require_metal


def test_float64_selection_codes_keep_nan_zero_subnormal_and_both_words() raises:
    var raw: List[UInt64] = [
        0xFFF0_0000_0000_0000,
        0x8000_0000_0000_0001,
        0x8000_0000_0000_0000,
        0,
        1,
        0x3FF0_0000_0000_0000,
        0x3FF0_0000_0000_0001,
        0x4000_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0x7FF0_0000_0000_0011,
        0xFFF8_0000_0000_0077,
    ]
    for i in range(len(raw)):
        for j in range(len(raw)):
            var equal = (
                i == j or (2 <= i <= 3 and 2 <= j <= 3) or (i >= 9 and j >= 9)
            )
            assert_equal(
                distinct_canonical(raw[i], 4) == distinct_canonical(raw[j], 4),
                equal,
            )
            for early in [False, True]:
                for minimum in [False, True]:
                    var expected = early if equal else (
                        False if i
                        >= 9 else (
                            True if j >= 9 else (i < j if minimum else i > j)
                        )
                    )
                    assert_equal(
                        ordered_better(
                            raw[i],
                            UInt32(0 if early else 2),
                            raw[j],
                            1,
                            4,
                            minimum,
                        ),
                        expected,
                    )


def _chunks[
    D: DType
](
    name: String, data: List[Scalar[D]], valid: List[Bool], cut: Int
) raises -> Series:
    var chunks = List[Series]()
    for part in range(2):
        var start = 0 if part == 0 else cut
        var end = cut if part == 0 else len(data)
        var padding = 3 + part
        var values = List[Scalar[D]](length=padding, fill=0)
        var bits = List[Bool](length=padding, fill=False)
        for i in range(start, end):
            values.append(data[i])
            bits.append(valid[i])
        var column = Column[Scalar[D]](values^, bits)
        chunks.append(Series(name.copy(), column.slice(padding, end - start)))
    return Series._from_chunks(chunks)


def _same(actual: DataFrame, expected: DataFrame) raises:
    assert_equal(actual.columns(), expected.columns())
    assert_equal(actual.height(), expected.height())
    for name in actual.columns():
        var a = actual.column(name)
        var b = expected.column(name)
        assert_equal(a.dtype(), b.dtype())
        if a.dtype() != DataType.FLOAT64:
            assert_true(a.equals(b))
            continue
        for row in range(actual.height()):
            var x = actual.item(row, name)
            var y = expected.item(row, name)
            assert_equal(x.is_null(), y.is_null())
            if not x.is_null():
                assert_equal(
                    bitcast[DType.uint64](x.float64()),
                    bitcast[DType.uint64](y.float64()),
                )


# requires: metal
def test_metal_float64_selection_preserves_winners_and_classes() raises:
    var runtime = require_metal()
    var words: List[UInt64] = [
        0x7FF0_0000_0000_0011,
        0x8000_0000_0000_0000,
        0x3FF0_0000_0000_0001,
        0,
        0,
        0xFFF8_0000_0000_0077,
        0x3FF0_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0x8000_0000_0000_0001,
        0,
        0xFFF0_0000_0000_0000,
        1,
        1,
        0x8000_0000_0000_0000,
        0x3FF0_0000_0000_0000,
    ]
    var values = List[Float64]()
    for v in words:
        values.append(bitcast[DType.float64](v))
    var keys: List[Int32] = [3, 1, 4, 2, 1, 3, 4, 5, 5, 1, 5, 5, 5, 1, 4]
    var valid = List[Bool](length=len(keys), fill=True)
    valid[3] = False
    valid[9] = False
    var kvalid = List[Bool](length=len(keys), fill=True)
    kvalid[7] = False
    kvalid[10] = False
    var frame = DataFrame(
        [
            _chunks[DType.int32]("k", keys, kvalid, 8),
            _chunks[DType.float64]("f", values, valid, 5),
        ]
    )
    for f in [frame.copy(), frame.rechunk()]:
        for grouped in [False, True]:
            for shape in range(3):
                var outs = List[Expr]()
                if shape == 0:
                    outs.extend(
                        [
                            col("f").min().alias("lo"),
                            col("f").max().alias("hi"),
                            col("f").arg_min().alias("imin"),
                            col("f").arg_max().alias("imax"),
                        ]
                    )
                elif shape == 1:
                    outs.extend(
                        [
                            col("f").first().alias("start"),
                            col("f").last().alias("end"),
                            col("f").drop_nulls().first().alias("nonnull"),
                            col("f").drop_nulls().arg_min().alias("imin"),
                        ]
                    )
                else:
                    outs.extend(
                        [
                            col("f").n_unique().alias("count"),
                            col("f").drop_nulls().n_unique().alias("valid"),
                        ]
                    )
                var q = (
                    f.lazy()
                    .group_by("k", maintain_order=True)
                    .agg(outs) if grouped else f.lazy()
                    .select_exprs(outs)
                )
                var cpu = q.collect(engine="cpu")
                _same(q.collect(accelerator=runtime), cpu)
                var prof = q.profile(accelerator=runtime)
                _same(prof[0], cpu)
                var completed = Int64(0)
                for i in range(prof[1].height()):
                    var launched = prof[1].item(i, "gpu_launches").int64()
                    assert_equal(
                        launched,
                        prof[1].item(i, "gpu_completed_launches").int64(),
                    )
                    if launched:
                        assert_equal(
                            prof[1].item(i, "result_device").string(),
                            String("metal"),
                        )
                    completed += launched
                assert_true(completed > 0)


# requires: metal
def test_metal_float64_selection_filtered_tuple_spans_preserve_group_ranks() raises:
    var runtime = require_metal()
    var n = 1031
    var k = List[Int32]()
    var j = List[Int64]()
    var flag = List[Int32]()
    var v = List[Float64]()
    var s = List[Int64]()
    var valid = List[Bool]()
    var kvalid = List[Bool]()
    var all_valid = List[Bool](length=n, fill=True)
    var words: List[UInt64] = [
        0x3FF0_0000_0000_0001,
        0x7FF0_0000_0000_0031,
        0x8000_0000_0000_0000,
        0,
        0x3FF0_0000_0000_0000,
        1,
        0x4000_0000_0000_0000,
    ]
    for i in range(n):
        k.append(Int32(i % 7))
        j.append((Int64(i % 3) << 37) + 11)
        flag.append(Int32(i % 4))
        v.append(bitcast[DType.float64](words[(i // 3) % len(words)]))
        s.append(Int64(i % 9) - 4)
        valid.append(i % 5 != 1)
        kvalid.append(i % 11 != 0)
    var f = DataFrame(
        [
            _chunks[DType.int32]("k", k, kvalid, 193),
            _chunks[DType.int64]("j", j, all_valid, 517),
            _chunks[DType.int32]("keep", flag, all_valid, 481),
            _chunks[DType.float64]("v", v, valid, 715),
            _chunks[DType.int64]("s", s, valid, 249),
        ]
    )
    for grouped in [False, True]:
        for classes in [False, True]:
            var outs = List[Expr]()
            if classes:
                outs.extend(
                    [
                        col("v").n_unique().alias("classes"),
                        col("v").n_unique(ignore_nulls=True).alias("non_null"),
                        col("s").n_unique().alias("s_classes"),
                    ]
                )
                if grouped:
                    outs.extend(
                        [
                            col("s").sum().alias("net"),
                            col("s").len().alias("rows"),
                        ]
                    )
            else:
                outs.extend(
                    [
                        col("v").min().alias("min"),
                        col("v").last().alias("last"),
                        col("v").arg_max().alias("idx"),
                        col("v").drop_nulls().arg_min().alias("idx_nonnull"),
                        col("s").max().alias("max_s"),
                    ]
                )
            var selected = f.lazy().filter(col("keep") > 1)
            var query = selected.group_by(["k", "j"], maintain_order=True).agg(
                outs
            ) if grouped else selected.select_exprs(outs)
            var cpu = query.collect(engine="cpu")
            var measured = query.profile(accelerator=runtime)
            _same(measured[0], cpu)
            var completed = Int64(0)
            for row in range(measured[1].height()):
                var launches = (
                    measured[1].item(row, "gpu_completed_launches").int64()
                )
                if launches:
                    assert_equal(
                        measured[1].item(row, "result_device").string(),
                        String("metal"),
                    )
                    assert_equal(
                        measured[1].item(row, "upload_bytes").int64(), Int64(0)
                    )
                completed += launches
            assert_true(completed > 0)


# requires: metal
def test_metal_float64_distinct_retries_without_losing_high_word_classes() raises:
    from std.random.philox import Random

    var runtime = require_metal()
    var n = 30_019
    var sampled = List[Bool](length=n, fill=False)
    var rng = Random(seed=0x9E3779B97F4A7C15)
    for i in range(4096):
        var pair = rng.step()
        var draw = (UInt64(pair[0]) << 32) | UInt64(pair[1])
        var lo = i * n // 4096
        var hi = (i + 1) * n // 4096
        sampled[lo + Int(draw % UInt64(hi - lo))] = True
    var values = List[Float64]()
    for i in range(n):
        var word = UInt64(0x3FF0_0000_0000_0055)
        if not sampled[i]:
            word += UInt64(i + 1) << 32
        values.append(bitcast[DType.float64](word))
    var valid = List[Bool](length=n, fill=True)
    var frame = DataFrame([_chunks[DType.float64]("v", values, valid, 15503)])
    var query = frame.lazy().select(col("v").n_unique().alias("classes"))
    var prof = query.profile(accelerator=runtime)
    assert_equal(prof[0].item(0, "classes").int64(), Int64(1 + n - 4096))
    var completed = Int64(0)
    for row in range(prof[1].height()):
        var launches = prof[1].item(row, "gpu_completed_launches").int64()
        if launches:
            assert_equal(
                prof[1].item(row, "result_device").string(), String("metal")
            )
            assert_equal(prof[1].item(row, "upload_bytes").int64(), Int64(0))
        completed += launches
    assert_equal(completed, Int64(4))
