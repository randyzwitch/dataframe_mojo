"""Indirect stable sort over unsigned, most-significant-first comparison planes."""

from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import Pointer, unsafe_stack_allocation

comptime SORT_TILE = 128
comptime ReadTickets = Pointer[UInt32, UntrackedOrigin[mut=False]]
comptime WriteTickets = Pointer[UInt32, MutUntrackedOrigin]


@always_inline
def compare_codes[
    C: DType
](
    left: Pointer[Scalar[C], UntrackedOrigin[mut=False]],
    right: Pointer[Scalar[C], UntrackedOrigin[mut=False]],
    left_rows: Int,
    right_rows: Int,
    planes: Int,
    a: Int,
    b: Int,
) -> Int:
    """Compare two encoded rows, with no ticket tie-breaker."""
    for p in range(planes):
        var x = left[unsafe_offset=p * left_rows + a]
        var y = right[unsafe_offset=p * right_rows + b]
        if x != y:
            return -1 if x < y else 1
    return 0


@always_inline
def _before[
    C: DType
](
    codes: Pointer[Scalar[C], UntrackedOrigin[mut=False]],
    rows: Int,
    planes: Int,
    a: UInt32,
    b: UInt32,
) -> Bool:
    if a == UInt32.max or b == UInt32.max:
        return a < b
    var order = compare_codes[C](
        codes, codes, rows, rows, planes, Int(a), Int(b)
    )
    return a < b if order == 0 else order < 0


def sort_ticket_tiles[
    C: DType
](
    codes: Pointer[Scalar[C], UntrackedOrigin[mut=False]],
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
    tile[unsafe_offset=lane] = (
        UInt32(base + lane) if base + lane < Int(rows) else UInt32.max
    )
    barrier()
    comptime for level in range(1, 8):
        comptime for step in range(level):
            comptime stride = 1 << (level - step - 1)
            var peer = lane ^ stride
            if lane < peer:
                var a = tile[unsafe_offset=lane]
                var b = tile[unsafe_offset=peer]
                var ascending = (lane & (1 << level)) == 0
                if _before[C](
                    codes, Int(rows), Int(planes), b, a
                ) if ascending else _before[C](
                    codes, Int(rows), Int(planes), a, b
                ):
                    tile[unsafe_offset=lane] = b
                    tile[unsafe_offset=peer] = a
            barrier()
    if lane < Int(keep) and base + lane < Int(rows):
        output[unsafe_offset=block_idx.x * Int(keep) + lane] = tile[
            unsafe_offset=lane
        ]


def merge_ticket_runs[
    tickets_per_thread: Int, C: DType
](
    codes: Pointer[Scalar[C], UntrackedOrigin[mut=False]],
    source: ReadTickets,
    rows: UInt32,
    planes: UInt32,
    run_width: UInt32,
    limit: UInt32,
    output_rows: UInt32,
    output: WriteTickets,
):
    # Partition the output by rank. Each thread finds the start of its
    # interval once, then merges the remaining tickets in that interval.
    var n = Int(rows)
    var width = Int(run_width)
    var stride = min(width, Int(limit))
    var next_stride = min(2 * width, Int(limit))
    var intervals = (next_stride + tickets_per_thread - 1) // tickets_per_thread
    var pair = global_idx.x // intervals
    var rank = (global_idx.x % intervals) * tickets_per_thread
    var pair_start = pair * next_stride
    var pair_end = min(pair_start + next_stride, Int(output_rows))
    if pair_start + rank >= pair_end:
        return
    var remaining = n - pair * 2 * width
    var left_len = min(remaining, stride)
    var right_len = min(max(0, remaining - width), stride)
    var left = pair * 2 * stride
    var right = left + stride
    var lo = max(0, rank - right_len)
    var hi = min(rank, left_len)
    while lo < hi:
        var l = (lo + hi) // 2
        var r = rank - l
        if _before[C](
            codes,
            n,
            Int(planes),
            source[unsafe_offset=left + l],
            source[unsafe_offset=right + r - 1],
        ):
            lo = l + 1
        else:
            hi = l
    var l = lo
    var r = rank - l
    var end = min(pair_start + rank + tickets_per_thread, pair_end)
    for i in range(pair_start + rank, end):
        if l < left_len and (
            r == right_len
            or _before[C](
                codes,
                n,
                Int(planes),
                source[unsafe_offset=left + l],
                source[unsafe_offset=right + r],
            )
        ):
            output[unsafe_offset=i] = source[unsafe_offset=left + l]
            l += 1
        else:
            output[unsafe_offset=i] = source[unsafe_offset=right + r]
            r += 1
