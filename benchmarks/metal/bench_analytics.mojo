"""Explicit packed Float32 analytics experiments. Run --check on CPU."""
from std.math import sqrt, isfinite, isnan, nan
from std.memory import Pointer
from std.sys import argv
from std.time import perf_counter_ns
from max.gpu import global_idx
from dataframe.aggregation.scalar_states import CoMomentState
from dataframe_metal.accelerator.gpu.target import METAL_TARGET, MetalContext

comptime TILE = 256
comptime BLOCK = 128


# Deliberately narrow exact paired-moment eligibility. Every tile adds
# integer-valued Float32 inputs in Int32; the final numerator fits Int64.
def pair_eligible(
    x: List[Float32], y: List[Float32], keep: List[UInt8]
) -> Bool:
    if len(x) != len(y) or len(x) != len(keep) or len(x) > 8388608:
        return False
    for i in range(len(x)):
        if keep[i] != 0:
            var a = x[i]
            var b = y[i]
            if (
                not isfinite(a)
                or not isfinite(b)
                or abs(a) > 128
                or abs(b) > 128
            ):
                return False
            if Float32(Int32(a)) != a or Float32(Int32(b)) != b:
                return False
    return True


def pair_tile(
    x: Pointer[Float32, UntrackedOrigin[mut=False]],
    y: Pointer[Float32, UntrackedOrigin[mut=False]],
    keep: Pointer[UInt8, UntrackedOrigin[mut=False]],
    output: Pointer[Int32, MutUntrackedOrigin],
    length: Int,
    tile: Int,
):
    var count = Int32(0)
    var sx = Int32(0)
    var sy = Int32(0)
    var xx = Int32(0)
    var yy = Int32(0)
    var xy = Int32(0)
    for i in range(tile * TILE, min(length, (tile + 1) * TILE)):
        if keep[unsafe_offset=i] != 0:
            var a = Int32(x[unsafe_offset=i])
            var b = Int32(y[unsafe_offset=i])
            count += 1
            sx += a
            sy += b
            xx += a * a
            yy += b * b
            xy += a * b
    output[unsafe_offset=tile * 6] = count
    output[unsafe_offset=tile * 6 + 1] = sx
    output[unsafe_offset=tile * 6 + 2] = sy
    output[unsafe_offset=tile * 6 + 3] = xx
    output[unsafe_offset=tile * 6 + 4] = yy
    output[unsafe_offset=tile * 6 + 5] = xy


def pair_kernel(
    x: Pointer[Float32, UntrackedOrigin[mut=False]],
    y: Pointer[Float32, UntrackedOrigin[mut=False]],
    keep: Pointer[UInt8, UntrackedOrigin[mut=False]],
    output: Pointer[Int32, MutUntrackedOrigin],
    length: Int32,
):
    var tile = global_idx.x
    if tile < (Int(length) + TILE - 1) // TILE:
        pair_tile(x, y, keep, output, Int(length), Int(tile))


def pair_finish(parts: List[Int32], ddof: Int) -> Tuple[Float64, Float64]:
    var sums = SIMD[DType.int64, 8](0)
    for i in range(len(parts) // 6):
        for j in range(6):
            sums[j] += Int64(parts[i * 6 + j])
    var n = sums[0]
    var nx = n * sums[3] - sums[1] * sums[1]
    var ny = n * sums[4] - sums[2] * sums[2]
    var nxy = n * sums[5] - sums[1] * sums[2]
    var corr = nan[DType.float64]()
    var cov = nan[DType.float64]()
    if n >= 2 and nx > 0 and ny > 0:
        corr = Float64(nxy) / sqrt(Float64(nx) * Float64(ny))
    if n > 0 and n > Int64(ddof):
        cov = Float64(nxy) / (Float64(n) * Float64(n - Int64(ddof)))
    return (corr, cov)


def pair_cpu(
    x: List[Float32], y: List[Float32], keep: List[UInt8], ddof: Int
) raises -> Tuple[Float64, Float64]:
    if len(x) != len(y) or len(x) != len(keep) or ddof < 0:
        raise Error("invalid pair shape or ddof")
    var state = CoMomentState()
    for i in range(len(x)):
        if keep[i] != 0:
            state.add(Float64(x[i]), Float64(y[i]))
    var cov = nan[DType.float64]()
    if state.count > Int64(ddof):
        cov = state.covariance_over(Float64(state.count - Int64(ddof)))
    return (state.correlation(), cov)


def pair_reference(
    x: List[Float32], y: List[Float32], keep: List[UInt8], ddof: Int
) -> Tuple[Float64, Float64]:
    var n = 0
    var mx = Float64(0)
    var my = Float64(0)
    for i in range(len(x)):
        if keep[i]:
            n += 1
            mx += Float64(x[i])
            my += Float64(y[i])
    if n == 0:
        return (nan[DType.float64](), nan[DType.float64]())
    mx /= Float64(n)
    my /= Float64(n)
    var xx = Float64(0)
    var xy = Float64(0)
    var yy = Float64(0)
    for i in range(len(x)):
        if keep[i]:
            var dx = Float64(x[i]) - mx
            var dy = Float64(y[i]) - my
            xx += dx * dx
            yy += dy * dy
            xy += dx * dy
    var corr = nan[DType.float64]()
    var cov = nan[DType.float64]()
    if n >= 2 and xx > 0 and yy > 0:
        corr = xy / sqrt(xx * yy)
    if n > ddof:
        cov = xy / Float64(n - ddof)
    return (corr, cov)


def near(a: Float64, b: Float64, tol: Float64 = 1e-6) raises:
    if isnan(a) and isnan(b):
        return
    if (
        not isfinite(a)
        or not isfinite(b)
        or abs(a - b) > tol * max(abs(b), Float64(1e-30))
    ):
        raise Error("answer mismatch " + String(a) + " vs " + String(b))


def check_pair(a: Tuple[Float64, Float64], b: Tuple[Float64, Float64]) raises:
    near(a[0], b[0])
    near(a[1], b[1])


# The packed-vector path takes a single shared query. GPU accepts bounded
# finite values; other input can use the Float64 direction calculation
# while retaining Float32 dot and distance semantics.
def vector_row(
    values: Pointer[Float32, UntrackedOrigin[mut=False]],
    query: Pointer[Float32, UntrackedOrigin[mut=False]],
    output: Pointer[Float32, MutUntrackedOrigin],
    width: Int,
    row: Int,
):
    var dot = Float32(0)
    var xx = Float32(0)
    var yy = Float32(0)
    var distance = Float32(0)
    for k in range(width):
        var x = values[unsafe_offset=row * width + k]
        var y = query[unsafe_offset=k]
        var d = x - y
        dot += x * y
        xx += x * x
        yy += y * y
        distance += d * d
    output[unsafe_offset=row * 3] = dot
    output[unsafe_offset=row * 3 + 1] = nan[
        DType.float32
    ]() if xx == 0 or yy == 0 else max(
        Float32(-1), min(Float32(1), dot / sqrt(xx * yy))
    )
    output[unsafe_offset=row * 3 + 2] = sqrt(distance)


def vector_kernel(
    values: Pointer[Float32, UntrackedOrigin[mut=False]],
    query: Pointer[Float32, UntrackedOrigin[mut=False]],
    output: Pointer[Float32, MutUntrackedOrigin],
    width: Int32,
    rows: Int32,
):
    var row = global_idx.x
    if row < Int(rows):
        vector_row(values, query, output, Int(width), Int(row))


def vector_eligible(
    values: List[Float32], query: List[Float32], width: Int
) -> Bool:
    if (
        width <= 0
        or width > 4096
        or len(query) != width
        or len(values) % width != 0
    ):
        return False
    for v in values:
        if not isfinite(v) or abs(v) > 1e6 or (v != 0 and abs(v) < 1e-6):
            return False
    for v in query:
        if not isfinite(v) or abs(v) > 1e6 or (v != 0 and abs(v) < 1e-6):
            return False
    return True


def vector_reference(
    values: List[Float32], query: List[Float32], width: Int
) raises -> List[Float32]:
    if width <= 0 or len(query) != width or len(values) % width != 0:
        raise Error("invalid fixed-width vector input")
    var rows = len(values) // width
    var result = List[Float32](length=rows * 3, fill=0)
    for row in range(rows):
        var dot = Float32(0)
        var dist = Float32(0)
        var xy = Float64(0)
        var xx = Float64(0)
        var yy = Float64(0)
        for k in range(width):
            var x = values[row * width + k]
            var y = query[k]
            dot += x * y
            var d = x - y
            dist += d * d
            xy += Float64(x) * Float64(y)
            xx += Float64(x) * Float64(x)
            yy += Float64(y) * Float64(y)
        result[row * 3] = dot
        var cosine = xy / sqrt(xx * yy)
        result[row * 3 + 1] = Float32(cosine) if isnan(cosine) else Float32(
            max(Float64(-1), min(Float64(1), cosine))
        )
        result[row * 3 + 2] = sqrt(dist)
    return result^


def vector_cpu(
    values: List[Float32], query: List[Float32], width: Int
) raises -> List[Float32]:
    if width <= 0 or len(query) != width or len(values) % width != 0:
        raise Error("invalid fixed-width vector input")
    var rows = len(values) // width
    var result = List[Float32](length=rows * 3, fill=0)
    # Reuse query norm; compute the three results in one scan per row.
    var yy = Float32(0)
    for y in query:
        yy += y * y
    for row in range(rows):
        var dot = Float32(0)
        var xx = Float32(0)
        var dist = Float32(0)
        for k in range(width):
            var x = values[row * width + k]
            var y = query[k]
            var d = x - y
            dot += x * y
            xx += x * x
            dist += d * d
        var norms = xx * yy
        var cosine = nan[DType.float32]()
        if (
            isfinite(dot)
            and isfinite(norms)
            and norms >= 1.1754943508222875e-38
        ):
            cosine = max(Float32(-1), min(Float32(1), dot / sqrt(norms)))
        else:
            # Float32 inputs fit safely in Float64 squared products.
            var dx = Float64(0)
            var dy = Float64(0)
            var dxy = Float64(0)
            for k in range(width):
                var x = Float64(values[row * width + k])
                var y = Float64(query[k])
                dx += x * x
                dy += y * y
                dxy += x * y
            var c = dxy / sqrt(dx * dy)
            if isfinite(c):
                cosine = Float32(max(Float64(-1), min(Float64(1), c)))
        result[row * 3] = dot
        result[row * 3 + 1] = cosine
        result[row * 3 + 2] = sqrt(dist)
    return result^


def check_vectors(a: List[Float32], b: List[Float32]) raises:
    if len(a) != len(b):
        raise Error("vector output length")
    for i in range(len(a)):
        if isnan(a[i]) and isnan(b[i]):
            continue
        # Distances/dot products have an absolute tolerance for near zero;
        # cosine tolerances include cancellation around orthogonal vectors.
        if (
            abs(Float64(a[i]) - Float64(b[i]))
            > 2e-4 * max(Float64(1), abs(Float64(b[i])))
            or not isfinite(a[i])
            or not isfinite(b[i])
        ):
            raise Error("vector answer mismatch at " + String(i))


def checks() raises:
    var x = List[Float32](length=513, fill=0)
    var y = List[Float32](length=513, fill=0)
    var keep = List[UInt8](length=513, fill=1)
    for i in range(len(x)):
        x[i] = Float32(i % 37 - 18)
        y[i] = Float32(i % 19 - 9)
        keep[i] = UInt8(i % 7 != 0 and i % 11 != 0)
    for scenario in range(6):
        if scenario == 1:
            for i in range(len(x)):
                x[i] = 128
        if scenario == 2:
            for i in range(len(x)):
                keep[i] = UInt8(i == 0)
        if scenario == 3:
            keep[0] = 0
        if scenario == 4:
            for i in range(len(x)):
                keep[i] = 1
                x[i] = Float32(1e30) * Float32(i % 9 + 1)
                y[i] = Float32(1e-30) * Float32(i % 9 + 1)
        if scenario == 5:
            x[4] = nan[DType.float32]()
        for ddof in range(3):
            var expected = pair_reference(x, y, keep, ddof)
            check_pair(pair_cpu(x, y, keep, ddof), expected)
            if pair_eligible(x, y, keep):
                var tiles = (len(x) + TILE - 1) // TILE
                var parts = List[Int32](length=6 * tiles, fill=0)
                for tile in range(tiles):
                    pair_tile(
                        x.unsafe_ptr()
                        .unsafe_mut_cast[False]()
                        .unsafe_origin_cast[ImmUntrackedOrigin](),
                        y.unsafe_ptr()
                        .unsafe_mut_cast[False]()
                        .unsafe_origin_cast[ImmUntrackedOrigin](),
                        keep.unsafe_ptr()
                        .unsafe_mut_cast[False]()
                        .unsafe_origin_cast[ImmUntrackedOrigin](),
                        parts.unsafe_ptr().unsafe_origin_cast[
                            MutUntrackedOrigin
                        ](),
                        len(x),
                        tile,
                    )
                check_pair(pair_finish(parts, ddof), expected)
    for width in [1, 31, 32, 33, 63, 64, 65, 127, 128, 129]:
        var query = List[Float32](length=width, fill=1)
        var values = List[Float32](length=3 * width, fill=0)
        for k in range(width):
            values[k] = 2
            values[k + width] = -3
        var result = vector_reference(values, query, width)
        check_vectors(vector_cpu(values, query, width), result)
        near(Float64(result[0]), Float64(2 * width))
        near(Float64(result[1]), 1)
        near(Float64(result[2]), sqrt(Float64(width)))
        near(Float64(result[4]), -1)
        if not isnan(result[7]):
            raise Error("zero direction")
        var partial = List[Float32](length=9, fill=0)
        for row in range(3):
            vector_row(
                values.unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
                query.unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUntrackedOrigin](),
                partial.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                width,
                row,
            )
        check_vectors(partial, result)

    # Unsupported magnitudes and non-finite query vectors are CPU-only.
    for scale in [Float32(1e-30), Float32(1e30)]:
        var values = List[Float32](length=3, fill=scale)
        var query = List[Float32](length=3, fill=-scale)
        if vector_eligible(values, query, 3):
            raise Error("extreme vector accepted")
        var result = vector_cpu(values, query, 3)
        near(Float64(result[1]), -1)
        query[0] = nan[DType.float32]()
        result = vector_cpu(values, query, 3)
        if not isnan(result[1]) or vector_eligible(values, query, 3):
            raise Error("non-finite direction")
        if vector_eligible(values, query, 2):
            raise Error("invalid query length accepted")
        var rejected = False
        try:
            _ = vector_cpu(values, query, 2)
        except:
            rejected = True
        if not rejected:
            raise Error("invalid query length accepted on CPU")
    print("analytics CPU correctness passed")


def bench_pair(ctx: MetalContext, rows: Int, filtered: Bool, reps: Int) raises:
    comptime if METAL_TARGET:
        var x = List[Float32](length=rows, fill=0)
        var y = List[Float32](length=rows, fill=0)
        var keep = List[UInt8](length=rows, fill=1)
        for i in range(rows):
            x[i] = Float32(i % 251 - 125)
            y[i] = Float32((i * 31) % 241 - 120)
            keep[i] = UInt8(not filtered or (i % 5 != 0 and i % 7 != 0))
        var tiles = (rows + TILE - 1) // TILE
        var expected = pair_reference(x, y, keep, 1)
        var start = perf_counter_ns()
        if not pair_eligible(x, y, keep):
            raise Error("unexpected pair eligibility")
        var eligibility = perf_counter_ns() - start
        start = perf_counter_ns()
        var dx = ctx.enqueue_create_buffer[DType.float32](rows)
        var dy = ctx.enqueue_create_buffer[DType.float32](rows)
        var dk = ctx.enqueue_create_buffer[DType.uint8](rows)
        var dp = ctx.enqueue_create_buffer[DType.int32](tiles * 6)
        ctx.enqueue_copy(dx, x.unsafe_ptr())
        ctx.enqueue_copy(dy, y.unsafe_ptr())
        ctx.enqueue_copy(dk, keep.unsafe_ptr())
        ctx.synchronize()
        var upload = perf_counter_ns() - start
        for rep in range(reps):
            start = perf_counter_ns()
            var cpu = pair_cpu(x, y, keep, 1)
            var cpu_ns = perf_counter_ns() - start
            check_pair(cpu, expected)
            start = perf_counter_ns()
            ctx.enqueue_function[pair_kernel](
                dx,
                dy,
                dk,
                dp,
                Int32(rows),
                grid_dim=(tiles + BLOCK - 1) // BLOCK,
                block_dim=BLOCK,
            )
            ctx.synchronize()
            var kernel = perf_counter_ns() - start
            start = perf_counter_ns()
            var parts = List[Int32](length=tiles * 6, fill=0)
            ctx.enqueue_copy(parts.unsafe_ptr(), dp)
            ctx.synchronize()
            var readback = perf_counter_ns() - start
            start = perf_counter_ns()
            var answer = pair_finish(parts, 1)
            var finish = perf_counter_ns() - start
            check_pair(answer, expected)
            print(
                "SAMPLE pair rows",
                rows,
                "filtered",
                filtered,
                "rep",
                rep,
                "cpu_ns",
                cpu_ns,
                "eligibility_ns",
                eligibility,
                "upload_ns",
                upload,
                "kernel_ns",
                kernel,
                "readback_ns",
                readback,
                "finish_ns",
                finish,
                "resident_ns",
                kernel + readback + finish,
                "full_ns",
                eligibility + upload + kernel + readback + finish,
            )


def bench_vectors(ctx: MetalContext, rows: Int, width: Int, reps: Int) raises:
    comptime if METAL_TARGET:
        var values = List[Float32](length=rows * width, fill=0)
        var query = List[Float32](length=width, fill=0)
        for k in range(width):
            query[k] = Float32(k % 23 - 11) / 8
        for i in range(len(values)):
            values[i] = Float32((i * 17) % 251 - 125) / 32
        var expected = vector_reference(values, query, width)
        var start = perf_counter_ns()
        if not vector_eligible(values, query, width):
            raise Error("unexpected vector eligibility")
        var eligibility = perf_counter_ns() - start
        start = perf_counter_ns()
        var dv = ctx.enqueue_create_buffer[DType.float32](len(values))
        var dq = ctx.enqueue_create_buffer[DType.float32](width)
        var dr = ctx.enqueue_create_buffer[DType.float32](rows * 3)
        ctx.enqueue_copy(dv, values.unsafe_ptr())
        ctx.enqueue_copy(dq, query.unsafe_ptr())
        ctx.synchronize()
        var upload = perf_counter_ns() - start
        for rep in range(reps):
            start = perf_counter_ns()
            var cpu = vector_cpu(values, query, width)
            var cpu_ns = perf_counter_ns() - start
            check_vectors(cpu, expected)
            start = perf_counter_ns()
            ctx.enqueue_function[vector_kernel](
                dv,
                dq,
                dr,
                Int32(width),
                Int32(rows),
                grid_dim=(rows + BLOCK - 1) // BLOCK,
                block_dim=BLOCK,
            )
            ctx.synchronize()
            var kernel = perf_counter_ns() - start
            start = perf_counter_ns()
            var result = List[Float32](length=rows * 3, fill=0)
            ctx.enqueue_copy(result.unsafe_ptr(), dr)
            ctx.synchronize()
            var readback = perf_counter_ns() - start
            check_vectors(result, expected)
            print(
                "SAMPLE embedding rows",
                rows,
                "width",
                width,
                "rep",
                rep,
                "cpu_ns",
                cpu_ns,
                "eligibility_ns",
                eligibility,
                "upload_ns",
                upload,
                "kernel_ns",
                kernel,
                "readback_ns",
                readback,
                "resident_ns",
                kernel + readback,
                "full_ns",
                eligibility + upload + kernel + readback,
            )


def main() raises:
    var args = argv()
    checks()
    if len(args) == 2 and String(args[1]) == "--check":
        return
    comptime if METAL_TARGET:
        var reps = 5
        if len(args) == 2:
            reps = Int(String(args[1]))
        if reps <= 0:
            raise Error("expected positive repetitions")
        var ctx = MetalContext(api="metal")
        for rows in [4097, 65536, 1048576]:
            bench_pair(ctx, rows, False, reps)
            bench_pair(ctx, rows, True, reps)
        for rows in [1024, 16384, 65536]:
            for width in [31, 32, 33, 128, 768]:
                bench_vectors(ctx, rows, width, reps)
    else:
        raise Error("Metal target required; use --check for CPU correctness")
