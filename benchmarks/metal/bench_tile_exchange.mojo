"""Compare SIMD shuffles with shared-memory exchanges on Apple silicon.

Run after building with --target-accelerator=metal:1. Timings include one
kernel and a wait. Input preparation, download and validation are separate.
"""
from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.sync import barrier
from max.gpu.globals import WARP_SIZE
from max.gpu.primitives import warp
from std.memory import Pointer, unsafe_stack_allocation
from std.time import perf_counter_ns
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.row_rolling import (
    ROW_BLOCK,
    Words,
    State,
    plus,
    scan_row_tiles,
    HIGH_INPUT,
)
from dataframe_metal.accelerator.gpu.lexicographic_sort import (
    SORT_TILE,
    _before,
    WriteTickets,
    sort_ticket_tiles,
)

comptime Codes = Pointer[UInt64, UntrackedOrigin[mut=False]]


@always_inline
def _group_prefix(mut value: State, lane: Int) -> State:
    comptime for step in range(5):
        comptime distance = 1 << step
        var previous = State(0)
        comptime for word in range(4):
            previous[word] = warp.shuffle_up(value[word], UInt32(distance))
        if lane >= distance:
            value = plus(value, previous)
    return value


def scan_row_groups(states: Words, totals: Words, rows: UInt32):
    comptime if WARP_SIZE != 32:
        scan_row_tiles(states, totals, rows)
    else:
        comptime groups = ROW_BLOCK // 32
        var shared = unsafe_stack_allocation[
            groups, State, address_space=.shared
        ]()
        var i = global_idx.x
        var lane = thread_idx.x % 32
        var group = thread_idx.x // 32
        var result = State(0)
        if i < Int(rows):
            result = states.unsafe_bitcast[State]()[unsafe_offset=i]
        result = _group_prefix(result, lane)
        if lane == 31:
            shared[unsafe_offset=group] = result
        barrier()
        # Read only earlier groups. No lane overwrites a published total.
        var carry = State(0)
        comptime for prior in range(groups - 1):
            if group > prior:
                carry = plus(carry, shared[unsafe_offset=prior])
        result = plus(result, carry)
        if i < Int(rows):
            states.unsafe_bitcast[State]()[unsafe_offset=i] = result
        if thread_idx.x == ROW_BLOCK - 1:
            totals.unsafe_bitcast[State]()[unsafe_offset=block_idx.x] = result


def sort_ticket_tiles_simd(
    codes: Codes,
    rows: UInt32,
    planes: UInt32,
    keep: UInt32,
    output: WriteTickets,
):
    var lane = thread_idx.x
    var base = block_idx.x * SORT_TILE
    var tile = unsafe_stack_allocation[
        SORT_TILE, UInt32, address_space=.shared
    ]()
    var ticket = UInt32(base + lane) if base + lane < Int(rows) else UInt32.max
    # A Metal SIMD group owns 32 adjacent tickets. Only distances 32
    # and 64 cross groups. Every lane participates, including padding.
    comptime for level in range(1, 8):
        comptime for step in range(level):
            comptime stride = 1 << (level - step - 1)
            var peer: UInt32
            comptime if stride < 32:
                peer = warp.shuffle_xor(ticket, UInt32(stride))
            else:
                tile[unsafe_offset=lane] = ticket
                barrier()
                peer = tile[unsafe_offset=lane ^ stride]
                # Complete all reads before the next cross-group exchange.
                barrier()
            var ascending = (lane & (1 << level)) == 0
            var keep_min = ascending == ((lane & stride) == 0)
            if _before[DType.uint64](
                codes, Int(rows), Int(planes), peer, ticket
            ) if keep_min else _before[DType.uint64](
                codes, Int(rows), Int(planes), ticket, peer
            ):
                ticket = peer
    if lane < Int(keep) and base + lane < Int(rows):
        output[unsafe_offset=block_idx.x * Int(keep) + lane] = ticket


def compare_prefix(scope: Scope, n: Int) raises:
    var ctx = scope.context()
    var data = List[UInt32]()
    var expected = List[UInt32]()
    var totals = List[UInt32]()
    var total = State(0)
    for i in range(n):
        # Include nulls, high unsigned inputs and both carry boundaries.
        var value = State(UInt32.max, UInt32.max, 0, UInt32(1) | HIGH_INPUT)
        if i % 3 == 0:
            value = State(1, 0, 0, 1)
        elif i % 3 == 1:
            value = State(UInt32.max, UInt32.max, UInt32.max, 1)
        if i % 17 == 0:
            value = State(0)
        total = plus(total, value)
        for word in range(4):
            data.append(value[word])
            expected.append(total[word])
        if (i + 1) % ROW_BLOCK == 0 or i + 1 == n:
            for word in range(4):
                totals.append(total[word])
            total = State(0)
    var blocks = len(totals) // 4
    var device = ctx.enqueue_create_buffer[DType.uint32](len(data))
    var carry = ctx.enqueue_create_buffer[DType.uint32](len(totals))
    var host = List[UInt32](length=len(data), fill=0)
    var tails = List[UInt32](length=len(totals), fill=0)
    for run in range(8 if n > 100000 else 1):
        for turn in range(2):
            var grouped = Bool((turn + run) % 2)
            ctx.enqueue_copy(device, data.unsafe_ptr())
            scope.synchronize()
            var start = perf_counter_ns()
            if grouped:
                ctx.enqueue_function[scan_row_groups](
                    device,
                    carry,
                    UInt32(n),
                    grid_dim=blocks,
                    block_dim=ROW_BLOCK,
                )
            else:
                ctx.enqueue_function[scan_row_tiles](
                    device,
                    carry,
                    UInt32(n),
                    grid_dim=blocks,
                    block_dim=ROW_BLOCK,
                )
            scope.synchronize()
            var elapsed = perf_counter_ns() - start
            ctx.enqueue_copy(host.unsafe_ptr(), device)
            ctx.enqueue_copy(tails.unsafe_ptr(), carry)
            scope.synchronize()
            if host != expected or tails != totals:
                raise Error("Incorrect rolling tile prefix or carry")
            print("prefix", n, 0, run, grouped, elapsed)


def compare_sort(scope: Scope, n: Int, keep: Int) raises:
    var ctx = scope.context()
    var values = List[UInt64]()
    # A class plane followed by a descending, deliberately tied key.
    for i in range(n):
        values.append(UInt64(i % 7 == 0))
    for i in range(n):
        values.append(UInt64(37 - (i * 17) % 37))
    var codes = ctx.enqueue_create_buffer[DType.uint64](len(values))
    ctx.enqueue_copy(codes, values.unsafe_ptr())
    scope.synchronize()
    var groups = (n + SORT_TILE - 1) // SORT_TILE
    var count = n // SORT_TILE * keep + min(n % SORT_TILE, keep)
    var out = ctx.enqueue_create_buffer[DType.uint32](count)
    var reference = List[UInt32](length=count, fill=0)
    var host = List[UInt32](length=count, fill=0)
    for run in range(8 if n > 100000 else 1):
        for turn in range(2):
            var grouped = Bool((turn + run) % 2)
            ctx.enqueue_memset(out, UInt32.max)
            scope.synchronize()
            var start = perf_counter_ns()
            if grouped:
                ctx.enqueue_function[sort_ticket_tiles_simd](
                    codes,
                    UInt32(n),
                    UInt32(2),
                    UInt32(keep),
                    out,
                    grid_dim=groups,
                    block_dim=SORT_TILE,
                )
            else:
                ctx.enqueue_function[sort_ticket_tiles[DType.uint64]](
                    codes,
                    UInt32(n),
                    UInt32(2),
                    UInt32(keep),
                    out,
                    grid_dim=groups,
                    block_dim=SORT_TILE,
                )
            scope.synchronize()
            var elapsed = perf_counter_ns() - start
            ctx.enqueue_copy(host.unsafe_ptr(), out)
            scope.synchronize()
            if not run and not turn:
                reference = host.copy()
            if host != reference:
                raise Error("SIMD and shared ticket orders differ")
            print("sort", n, keep, run, grouped, elapsed)


def main() raises:
    comptime if WARP_SIZE != 32:
        raise Error("This comparison requires a 32-lane SIMD group")
    else:
        var scope = Scope()
        print("operation rows keep run grouped nanoseconds")
        for n in [1, 31, 32, 33, 127, 128, 129, 16385, 65539, 1048577]:
            compare_prefix(scope, n)
            compare_sort(scope, n, SORT_TILE)
            compare_sort(scope, n, 10)
