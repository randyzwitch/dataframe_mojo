"""Compare two 128-lane sorting networks on identical encoded keys."""
from max.gpu.globals import WARP_SIZE
from max.gpu.host import DeviceBuffer
from std.time import perf_counter_ns
from std.testing import assert_equal, assert_false, assert_true
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.lexicographic_sort import (
    SORT_TILE,
    merge_ticket_runs,
)
from dataframe_metal.ticket_sort import sort_tickets, ticket_capacity
from dataframe_metal.accelerator.gpu.target import MetalContext


from bench_tile_exchange import sort_ticket_tiles_simd


def sort_tickets_shuffle(
    ctx: MetalContext,
    scope: Scope,
    codes: DeviceBuffer[DType.uint64],
    rows: Int,
    planes: Int,
    limit: Int,
    first: DeviceBuffer[DType.uint32],
    second: DeviceBuffer[DType.uint32],
) raises -> DeviceBuffer[DType.uint32]:
    var width = SORT_TILE
    var current = first.copy()
    var next = second.copy()
    ctx.enqueue_function[sort_ticket_tiles_simd](
        codes,
        UInt32(rows),
        UInt32(planes),
        UInt32(min(width, limit)),
        current,
        grid_dim=(rows + width - 1) // width,
        block_dim=SORT_TILE,
    )
    scope.record_launches(1)
    while width < rows:
        var count = (rows // (2 * width)) * min(2 * width, limit) + min(
            rows % (2 * width), limit
        )
        var stride = min(2 * width, limit)
        var workers = (count // stride) * ((stride + 7) // 8) + (
            count % stride + 7
        ) // 8
        ctx.enqueue_function[merge_ticket_runs[8, DType.uint64]](
            codes,
            current,
            UInt32(rows),
            UInt32(planes),
            UInt32(width),
            UInt32(limit),
            UInt32(count),
            next,
            grid_dim=(workers + SORT_TILE - 1) // SORT_TILE,
            block_dim=SORT_TILE,
        )
        scope.record_launches(1)
        swap(current, next)
        width *= 2
    return current^


def verify(
    codes: List[UInt64],
    tickets: List[UInt32],
    rows: Int,
    planes: Int,
    limit: Int,
) raises:
    var seen = List[Bool](length=rows, fill=False)
    assert_equal(len(tickets), limit)
    for i in range(limit):
        var ticket = Int(tickets[i])
        assert_true(ticket < rows)
        assert_false(seen[ticket])
        seen[ticket] = True
        if i:
            var prev = Int(tickets[i - 1])
            var ordered = False
            for p in range(planes):
                var a = codes[p * rows + prev]
                var b = codes[p * rows + ticket]
                if a != b:
                    ordered = a < b
                    break
                if p == planes - 1:
                    ordered = prev < ticket
            assert_true(ordered)
    if limit < rows:
        # Sortedness and uniqueness alone cannot validate a prefix. No
        # omitted row may precede the final returned ticket.
        var last = Int(tickets[limit - 1])
        for t in range(rows):
            if seen[t]:
                continue
            var later = t > last
            for p in range(planes):
                var prior = codes[p * rows + last]
                var other = codes[p * rows + t]
                if prior != other:
                    later = other > prior
                    break
            assert_true(later)


def run_case(rows: Int, planes: Int, limit: Int, timed: Bool) raises:
    var scope = Scope()
    var ctx = scope.context()
    var host = List[UInt64](capacity=rows * planes)
    for p in range(planes):
        for i in range(rows):
            # Deliberate ties, multi-plane ordering and a deterministic tail.
            var value = UInt64((i * (48271 + p * 97)) % (37 + 2 * p))
            # Plane zero is ascending; plane one is inverted to model a
            # descending secondary key in the lexicographic sort encoding.
            if planes == 3:
                # Nullable high-skew key with a separate null class,
                # followed by a descending secondary key.
                if p == 0:
                    value = UInt64(i % 13 == 0)
                elif p == 1:
                    value = value if i % 13 != 0 and i % 10 == 1 else UInt64(0)
                else:
                    value = UInt64.max - value
            elif p == 1:
                value = UInt64.max - value
            host.append(value)
    var codes = ctx.enqueue_create_buffer[DType.uint64](len(host))
    ctx.enqueue_copy(codes, host.unsafe_ptr())
    var capacity = ticket_capacity(rows, limit)
    var first = ctx.enqueue_create_buffer[DType.uint32](capacity)
    var second = ctx.enqueue_create_buffer[DType.uint32](capacity)
    var a = List[UInt32](length=limit, fill=0)
    var b = List[UInt32](length=limit, fill=0)
    var baseline = sort_tickets(
        ctx, scope, codes, rows, planes, limit, first, second
    )
    ctx.enqueue_copy(
        a.unsafe_ptr(), baseline.create_sub_buffer[DType.uint32](0, limit)
    )
    var candidate = sort_tickets_shuffle(
        ctx, scope, codes, rows, planes, limit, first, second
    )
    ctx.enqueue_copy(
        b.unsafe_ptr(), candidate.create_sub_buffer[DType.uint32](0, limit)
    )
    scope.synchronize()
    verify(host, a, rows, planes, limit)
    verify(host, b, rows, planes, limit)
    for i in range(limit):
        assert_equal(a[i], b[i])
    if timed:
        for rep in range(10):
            var elapsed = List[Int]([0, 0])
            for turn in range(2):
                var which = (rep + turn) % 2
                var start = Int(perf_counter_ns())
                ctx.enqueue_copy(codes, host.unsafe_ptr())
                if which == 0:
                    var result = sort_tickets(
                        ctx, scope, codes, rows, planes, limit, first, second
                    )
                    ctx.enqueue_copy(
                        a.unsafe_ptr(),
                        result.create_sub_buffer[DType.uint32](0, limit),
                    )
                else:
                    var result = sort_tickets_shuffle(
                        ctx, scope, codes, rows, planes, limit, first, second
                    )
                    ctx.enqueue_copy(
                        b.unsafe_ptr(),
                        result.create_sub_buffer[DType.uint32](0, limit),
                    )
                scope.synchronize()
                elapsed[which] = Int(perf_counter_ns()) - start
            assert_equal(a, b)
            print(
                "rows",
                rows,
                "planes",
                planes,
                "limit",
                limit,
                "shared_ns",
                elapsed[0],
                "shuffle_ns",
                elapsed[1],
            )
    else:
        print("verified rows", rows, "planes", planes, "limit", limit)
    scope.mark_success()


def main() raises:
    comptime assert WARP_SIZE == 32
    for rows in [1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 777]:
        run_case(rows, 2, rows, False)
        run_case(rows, 3, min(10, rows), False)
    run_case(1_000_003, 1, 1_000_003, True)
    run_case(1_000_003, 2, 1_000_003, True)
    run_case(1_000_003, 1, 10, True)
    run_case(1_000_003, 3, 10, True)
