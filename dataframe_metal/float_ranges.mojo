"""Bounded device reductions for variable-width floating-point windows."""
from std.memory import bitcast
from std.time import perf_counter_ns
from dataframe import Column, DataType, Series
from .accelerator.gpu.float_ranges import (
    FANOUT,
    build_float_nodes,
    float_ranges,
)
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.typed_storage import _NativeReservation


# A row limit bounds all intermediate lengths, including the flattened tree.
comptime MAX_FLOAT_RANGE_ROWS = 2147483647
comptime _OUTPUT_TILE = 65536
comptime FLOAT_RANGE_TYPES: Array[DType, 3] = [
    DType.float16,
    DType.float32,
    DType.float64,
]


def _nodes(base: Int, limit: Int) -> Int:
    var first = base
    var last = limit
    var nodes = 0
    while first < last:
        nodes += last - first
        first = (first + FANOUT - 1) // FANOUT
        last = last // FANOUT
    return max(1, nodes)


def _bytes(base: Int, limit: Int, rows: Int) -> Int:
    # Host leaf staging, device tree, and matching host/device copies
    # of each packed range and its sum/count pair.
    return 16 * (limit - base + _nodes(base, limit)) + 48 * rows


def _pack[D: DType](source: Series, mut samples: List[UInt64]) raises:
    for chunk in source.chunks():
        if len(chunk):
            ref values = chunk._data[Column[Scalar[D]]]
            for i in range(len(chunk)):
                var valid = values._valid(i)
                var x = Float64(values._get(i)) if valid else Float64(0)
                samples.append(bitcast[DType.uint64](x))
                samples.append(UInt64(valid))


def _run_tile(
    source: Series,
    begins: List[Int],
    ends: List[Int],
    first: Int,
    n: Int,
    base: Int,
    limit: Int,
    scope: Scope,
    mut times: HandoffTimings,
    mut totals: List[Float64],
    mut counts: List[Int],
) raises:
    var started = Int(perf_counter_ns())
    var reservation = _NativeReservation(scope, _bytes(base, limit, n))
    var ctx = scope.context()
    var tree = ctx.enqueue_create_buffer[DType.uint64](2 * _nodes(base, limit))
    var ranges = ctx.enqueue_create_buffer[DType.uint64](n)
    var output = ctx.enqueue_create_buffer[DType.uint64](2 * n)
    var readback = List[UInt64](unsafe_uninit_length=2 * n)
    var bounds = List[UInt64](capacity=n)
    for i in range(first, first + n):
        bounds.append(UInt64(begins[i]) | (UInt64(ends[i]) << 32))
    var samples = List[UInt64](capacity=2 * (limit - base))
    if limit > base:
        var tile = source.slice(base, limit - base)
        comptime for k in range(len(FLOAT_RANGE_TYPES)):
            comptime dtype = FLOAT_RANGE_TYPES[k]
            if source.dtype() == DataType.of(dtype):
                _pack[dtype](tile, samples)
    if len(samples) != 2 * (limit - base):
        raise Error("Metal floating window input does not cover its bounds")
    try:
        if samples:
            var leaves = tree.create_sub_buffer[DType.uint64](0, len(samples))
            scope.enqueue_upload(ctx, leaves, samples.unsafe_ptr())
        scope.enqueue_upload(ctx, ranges, bounds.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var lo = base
        var hi = limit
        var offset = 0
        while lo < hi:
            var left = (lo + FANOUT - 1) // FANOUT
            var right = hi // FANOUT
            if left >= right:
                break
            var dest = offset + hi - lo
            ctx.enqueue_function[build_float_nodes](
                tree,
                UInt32(offset + left * FANOUT - lo),
                UInt32(dest),
                UInt32(right - left),
                grid_dim=(right - left + 127) // 128,
                block_dim=128,
            )
            scope.record_launches(1)
            offset = dest
            lo = left
            hi = right
        ctx.enqueue_function[float_ranges](
            tree,
            ranges,
            output,
            UInt32(base),
            UInt32(limit),
            UInt32(n),
            grid_dim=(n + 127) // 128,
            block_dim=128,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, output, readback.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            reservation^,
            tree^,
            ranges^,
            output^,
            samples^,
            bounds^,
            readback^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    for i in range(n):
        totals.append(bitcast[DType.float64](readback[2 * i]))
        counts.append(Int(readback[2 * i + 1]))
    _ = (reservation^, tree^, ranges^, output^, samples^, bounds^, readback^)
    times.finish_ns += Int(perf_counter_ns()) - started


def floating_ranges(
    source: Series,
    begins: List[Int],
    ends: List[Int],
    scope: Scope,
    mut times: HandoffTimings,
) raises -> Tuple[List[Float64], List[Int]]:
    """Share sums and counts for a family of outputs with the same bounds."""
    var rows = len(source)
    var budget = scope.info()[2]
    var required = 0
    # Check the largest individual frame before submitting even the first
    # tile. Empty frames can use a dummy pair without reading any leaves.
    for i in range(rows):
        if begins[i] < 0 or ends[i] < begins[i] or ends[i] > rows:
            raise Error("Invalid floating window bounds")
        required = max(required, _bytes(begins[i], ends[i], 1))
    _ = scope.check(required)
    var totals = List[Float64](capacity=rows)
    var counts = List[Int](capacity=rows)
    var first = 0
    while first < rows:
        var base = begins[first]
        var limit = ends[first]
        var stop = first + 1
        while stop < min(first + _OUTPUT_TILE, rows):
            var left = min(base, begins[stop])
            var right = max(limit, ends[stop])
            if budget >= 0 and _bytes(left, right, stop + 1 - first) > budget:
                break
            base = left
            limit = right
            stop += 1
        _run_tile(
            source,
            begins,
            ends,
            first,
            stop - first,
            base,
            limit,
            scope,
            times,
            totals,
            counts,
        )
        first = stop
    return (totals^, counts^)
