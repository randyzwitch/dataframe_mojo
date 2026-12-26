"""Compare SIMD shuffles with shared-memory exchanges on Apple silicon.

Run after building with --target-accelerator=metal:1. Timings include one
kernel and a wait. Input preparation, download and validation are separate.
Pass --check to skip the million-row timed trials.
"""
from max.gpu import global_idx, thread_idx, block_idx
from max.gpu.sync import barrier
from max.gpu.host import DeviceBuffer
from max.gpu.globals import WARP_SIZE
from max.gpu.primitives import warp
from std.memory import Pointer, unsafe_stack_allocation
from std.time import perf_counter_ns
from std.sys import argv
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.row_rolling import (
    ROW_BLOCK,
    Words,
    State,
    plus,
    load_row_integer,
    scan_row_tiles,
    carry_row_tiles,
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


def propagate_prefix(
    scope: Scope,
    states: DeviceBuffer[DType.uint32],
    totals: DeviceBuffer[DType.uint32],
    grouped: Bool,
) raises:
    # The first scan already published one total per tile. Scan those
    # recursively, then apply the production carry kernel on the way down.
    var rows = len(totals) // 4
    if rows <= 1:
        return
    var ctx = scope.context()
    var blocks = (rows + ROW_BLOCK - 1) // ROW_BLOCK
    var upper = ctx.enqueue_create_buffer[DType.uint32](4 * blocks)
    if grouped:
        ctx.enqueue_function[scan_row_groups](
            totals,
            upper,
            UInt32(rows),
            grid_dim=blocks,
            block_dim=ROW_BLOCK,
        )
    else:
        ctx.enqueue_function[scan_row_tiles](
            totals,
            upper,
            UInt32(rows),
            grid_dim=blocks,
            block_dim=ROW_BLOCK,
        )
    propagate_prefix(scope, totals, upper, grouped)
    ctx.enqueue_function[carry_row_tiles](
        states,
        totals,
        UInt32(len(states) // 4),
        grid_dim=rows,
        block_dim=ROW_BLOCK,
    )
    # Validation is outside the timing interval. Retain upper until completion.
    scope.synchronize()
    _ = upper^


def compare_prefix(
    scope: Scope, n: Int, signed: Bool = False, recursive: Bool = False
) raises:
    var ctx = scope.context()
    # Slice both the value buffer and a non-byte-aligned validity bitmap.
    comptime offset = 3
    comptime bit_offset = 5
    var data = List[UInt64](length=n + offset, fill=17)
    var bits = List[UInt8](length=(n + bit_offset + 7) // 8, fill=0)
    var expected = List[UInt32]()
    var totals = List[UInt32]()
    var total = Int128(0)
    var count = UInt32(0)
    var flags = UInt32(0)
    for i in range(n):
        var lane = i % ROW_BLOCK
        var value = UInt64.max
        if signed:
            # Negative overflow of the low 64 bits followed by cancellation.
            value = UInt64(1) << 63 if lane < 64 else UInt64(Int64.max)
        elif lane < 31:
            value = UInt64(UInt32.max) if lane % 2 == 0 else UInt64(1)
        data[offset + i] = value
        # All-null tiles and null runs spanning group boundaries.
        if i // ROW_BLOCK % 5 != 1 and (lane == 0 or lane % 37 > 2):
            var bit = bit_offset + i
            bits[bit >> 3] |= UInt8(1) << UInt8(bit & 7)
            total += Int128(value)
            count += 1
            if value >> 63:
                if signed:
                    total -= Int128(1) << 64
                else:
                    flags = HIGH_INPUT
        var state = State(
            UInt32(total),
            UInt32(total >> 32),
            UInt32(total >> 64),
            count | flags,
        )
        for word in range(4):
            expected.append(state[word])
        if lane == ROW_BLOCK - 1 or i + 1 == n:
            for word in range(4):
                totals.append(state[word])
            if not recursive:
                total = 0
                count = 0
                flags = 0
    var blocks = len(totals) // 4
    var raw = ctx.enqueue_create_buffer[DType.uint64](len(data))
    var valid = ctx.enqueue_create_buffer[DType.uint8](len(bits))
    var device = ctx.enqueue_create_buffer[DType.uint32](len(expected))
    ctx.enqueue_copy(raw, data.unsafe_ptr())
    ctx.enqueue_copy(valid, bits.unsafe_ptr())
    var carry = ctx.enqueue_create_buffer[DType.uint32](len(totals))
    var host = List[UInt32](length=len(expected), fill=0)
    var tails = List[UInt32](length=len(totals), fill=0)
    for run in range(8 if n > 100000 else 1):
        for turn in range(2):
            var grouped = Bool((turn + run) % 2)
            if signed:
                ctx.enqueue_function[load_row_integer[DType.int64]](
                    raw.create_sub_buffer[DType.int64](0, len(data)),
                    valid,
                    device,
                    UInt32(n),
                    UInt32(0),
                    UInt64(offset),
                    UInt64(bit_offset),
                    UInt32(1),
                    grid_dim=blocks,
                    block_dim=ROW_BLOCK,
                )
            else:
                ctx.enqueue_function[load_row_integer[DType.uint64]](
                    raw,
                    valid,
                    device,
                    UInt32(n),
                    UInt32(0),
                    UInt64(offset),
                    UInt64(bit_offset),
                    UInt32(1),
                    grid_dim=blocks,
                    block_dim=ROW_BLOCK,
                )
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
            if recursive:
                propagate_prefix(scope, device, carry, grouped)
            ctx.enqueue_copy(host.unsafe_ptr(), device)
            ctx.enqueue_copy(tails.unsafe_ptr(), carry)
            scope.synchronize()
            if host != expected or tails != totals:
                raise Error("Incorrect rolling tile prefix or carry")
            if not recursive:
                print(
                    "signed" if signed else "unsigned",
                    n,
                    0,
                    run,
                    grouped,
                    elapsed,
                )


def stable_tiles(
    values: List[UInt64], n: Int, planes: Int, keep: Int
) -> List[UInt32]:
    # Stable insertion in input order, independently of the device comparator.
    var result = List[UInt32]()
    for base in range(0, n, SORT_TILE):
        var start = len(result)
        for i in range(base, min(base + SORT_TILE, n)):
            var at = len(result)
            while at > start:
                var previous = Int(result[at - 1])
                var smaller = False
                for p in range(planes):
                    var x = values[p * n + i]
                    var y = values[p * n + previous]
                    if x != y:
                        smaller = x < y
                        break
                if not smaller:
                    break
                at -= 1
            if at < start + keep:
                if len(result) < start + keep:
                    result.append(UInt32(i))
                for j in range(len(result) - 1, at, -1):
                    result[j] = result[j - 1]
                result[at] = UInt32(i)
    return result^


def compare_sort(
    scope: Scope, n: Int, keep: Int, skew: Bool = False, mixed: Bool = False
) raises:
    var ctx = scope.context()
    var values = List[UInt64]()
    var planes = 2
    if not skew and not mixed:
        # Retain the original timing workload.
        for i in range(n):
            values.append(UInt64(i % 7 == 0))
        for i in range(n):
            values.append(UInt64(37 - (i * 17) % 37))
    else:
        planes = 4
        # First key ascending with nulls last, second descending with nulls
        # first. The skewed case includes a whole tile of identical keys.
        for i in range(n):
            var tied = skew and (i < SORT_TILE or i % 97 != 0)
            values.append(UInt64(1) if tied or i % 7 else UInt64(2))
        for i in range(n):
            values.append(0 if skew or i % 7 == 0 else UInt64(i % 3))
        for i in range(n):
            var tied = skew and (i < SORT_TILE or i % 97 != 0)
            values.append(UInt64(tied or i % 11 != 0))
        for i in range(n):
            if skew:
                values.append(
                    UInt64.max if i < SORT_TILE or i % 97 != 0 else UInt64(0)
                )
            else:
                values.append(~UInt64((i * 17) % 5) if i % 11 else UInt64(0))
    var codes = ctx.enqueue_create_buffer[DType.uint64](len(values))
    ctx.enqueue_copy(codes, values.unsafe_ptr())
    scope.synchronize()
    var groups = (n + SORT_TILE - 1) // SORT_TILE
    var count = n // SORT_TILE * keep + min(n % SORT_TILE, keep)
    var out = ctx.enqueue_create_buffer[DType.uint32](count)
    var reference = stable_tiles(values, n, planes, keep)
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
                    UInt32(planes),
                    UInt32(keep),
                    out,
                    grid_dim=groups,
                    block_dim=SORT_TILE,
                )
            else:
                ctx.enqueue_function[sort_ticket_tiles[DType.uint64]](
                    codes,
                    UInt32(n),
                    UInt32(planes),
                    UInt32(keep),
                    out,
                    grid_dim=groups,
                    block_dim=SORT_TILE,
                )
            scope.synchronize()
            var elapsed = perf_counter_ns() - start
            ctx.enqueue_copy(host.unsafe_ptr(), out)
            scope.synchronize()
            if host != reference:
                raise Error("Ticket order differs from stable CPU reference")
            var label = "skew" if skew else "mixed" if mixed else "sort"
            print(label, n, keep, run, grouped, elapsed)


def profile_tiles[sorting: Bool, grouped: Bool]() raises:
    """Dispatch one kernel repeatedly for a GPU counter trace.

    Import this function from a small main program with constant arguments
    to measure one specialization at a time. Run the correctness checks first.
    """
    comptime assert WARP_SIZE == 32
    comptime n = 1048576
    var scope = Scope()
    var ctx = scope.context()
    comptime if sorting:
        var values = List[UInt64](capacity=2 * n)
        for i in range(n):
            values.append(UInt64(i % 7 == 0))
        for i in range(n):
            values.append(UInt64(37 - (i * 17) % 37))
        var codes = ctx.enqueue_create_buffer[DType.uint64](2 * n)
        var output = ctx.enqueue_create_buffer[DType.uint32](n)
        ctx.enqueue_copy(codes, values.unsafe_ptr())
        scope.synchronize()
        for _ in range(64):
            comptime if grouped:
                ctx.enqueue_function[sort_ticket_tiles_simd](
                    codes,
                    UInt32(n),
                    UInt32(2),
                    UInt32(SORT_TILE),
                    output,
                    grid_dim=n // SORT_TILE,
                    block_dim=SORT_TILE,
                )
            else:
                ctx.enqueue_function[sort_ticket_tiles[DType.uint64]](
                    codes,
                    UInt32(n),
                    UInt32(2),
                    UInt32(SORT_TILE),
                    output,
                    grid_dim=n // SORT_TILE,
                    block_dim=SORT_TILE,
                )
        scope.synchronize()
        _ = (codes^, output^)
    else:
        # All-zero prefixes are invariant under repeated inclusive scans.
        # The same two buffers are reused with no extra compute dispatch.
        var states = ctx.enqueue_create_buffer[DType.uint32](4 * n)
        var totals = ctx.enqueue_create_buffer[DType.uint32](
            4 * (n // ROW_BLOCK)
        )
        ctx.enqueue_memset(states, UInt32(0))
        scope.synchronize()
        for _ in range(512):
            comptime if grouped:
                ctx.enqueue_function[scan_row_groups](
                    states,
                    totals,
                    UInt32(n),
                    grid_dim=n // ROW_BLOCK,
                    block_dim=ROW_BLOCK,
                )
            else:
                ctx.enqueue_function[scan_row_tiles](
                    states,
                    totals,
                    UInt32(n),
                    grid_dim=n // ROW_BLOCK,
                    block_dim=ROW_BLOCK,
                )
        scope.synchronize()
        _ = (states^, totals^)
    scope.mark_success()


def main() raises:
    comptime if WARP_SIZE != 32:
        raise Error("This comparison requires a 32-lane SIMD group")
    else:
        var scope = Scope()
        var check_only = len(argv()) > 1 and String(argv()[1]) == "--check"
        print("operation rows keep run grouped nanoseconds")
        for n in [1, 31, 32, 33, 127, 128, 129, 16385, 65539, 1048577]:
            if check_only and n > 100000:
                continue
            compare_prefix(scope, n)
            compare_sort(scope, n, SORT_TILE)
            compare_sort(scope, n, 10)
        for n in [63, 64, 65, 95, 96, 97, 255, 256, 257, 16383, 16384, 16385]:
            compare_prefix(scope, n, signed=True)
        # The 129th tile needs a carry from a separate scan of tile totals.
        compare_prefix(
            scope, ROW_BLOCK * ROW_BLOCK + 1, signed=True, recursive=True
        )
        compare_prefix(scope, 2 * ROW_BLOCK * ROW_BLOCK + 33, recursive=True)
        for keep in [1, 31, 32, 33, 127, SORT_TILE]:
            compare_sort(scope, 289, keep, skew=True)
            compare_sort(scope, 289, keep, mixed=True)
        compare_sort(scope, 257, 1)
        compare_sort(scope, 255, 127)
        compare_sort(scope, 65539, SORT_TILE, skew=True)
