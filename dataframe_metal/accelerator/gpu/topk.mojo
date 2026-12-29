"""Stable bounded selection over one native numeric or temporal key."""

from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.sync import barrier
from std.sys import size_of
from std.memory import Pointer, bitcast, unsafe_stack_allocation
from .filter_sum import _valid
from ...group_key_format import float_key_word

comptime TOPK_LANES = 128
comptime TOPK_GROUPS = 128
comptime CLASS_BIT = UInt32(1) << 31
comptime NO_TICKET = UInt32.max

comptime ReadKeys = Pointer[UInt64, UntrackedOrigin[mut=False]]
comptime ReadTickets = Pointer[UInt32, UntrackedOrigin[mut=False]]
comptime Keys = Pointer[UInt64, MutUntrackedOrigin]
comptime Tickets = Pointer[UInt32, MutUntrackedOrigin]


@always_inline
def _before(a: UInt64, ar: UInt32, b: UInt64, br: UInt32) -> Bool:
    if ar == NO_TICKET or br == NO_TICKET:
        return ar < br
    if (ar ^ br) & CLASS_BIT:
        return ar < br
    return a < b or (a == b and ar < br)


@always_inline
def _entry[
    D: DType
](
    values: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    selected: ReadTickets,
    row: Int,
    value_offset: Int,
    bit_offset: UInt32,
    base: UInt32,
    flags: UInt32,
) -> Tuple[UInt64, UInt32]:
    # Filter masks index logical rows even for a broadcast key. Excluded
    # rows rank after both valid and null keys, just like padding lanes.
    if flags & 16 and not selected[unsafe_offset=Int(base) + row]:
        return (UInt64(0), NO_TICKET)
    # Bit 3 broadcasts a physical constant. The logical ticket still advances.
    var physical = 0 if flags & 8 else row
    var valid = (flags & 4) == 0 or _valid(bits, bit_offset, physical)
    var key = UInt64(0)
    if valid:
        var at = value_offset + physical
        comptime if D.is_floating_point():
            # Load every float as bits, including binary64 on Apple GPU.
            # Normalize NaNs and zero signs for comparison only.
            comptime width = 8 * size_of[Scalar[D]]()
            comptime U = DType.uint16 if width == 16 else DType.uint32 if width == 32 else DType.uint64
            var raw = values.unsafe_bitcast[Scalar[U]]()[unsafe_offset=at]
            var word = float_key_word[width](UInt64(raw))
            comptime SIGN = UInt64(1) << UInt64(width - 1)
            key = (
                ~word & UInt64(Scalar[U].max)
            ) if word & SIGN else word ^ SIGN
        elif D.is_unsigned():
            key = UInt64(values.unsafe_bitcast[Scalar[D]]()[unsafe_offset=at])
        else:
            # Embedding scores also rely on this sign-extended Int32 encoding.
            key = bitcast[DType.uint64](
                Int64(values.unsafe_bitcast[Scalar[D]]()[unsafe_offset=at])
            ) ^ (UInt64(1) << 63)
        if flags & 1:
            key = ~key
    var late_class = valid != Bool(flags & 2)
    return (
        key,
        (base + UInt32(row)) | (CLASS_BIT if late_class else UInt32(0)),
    )


@always_inline
def _exchange(
    keys: Pointer[UInt64, MutUntrackedOrigin, address_space=.shared],
    tickets: Pointer[UInt32, MutUntrackedOrigin, address_space=.shared],
    left: Int,
    right: Int,
    ascending: Bool,
):
    var a = keys[unsafe_offset=left]
    var ar = tickets[unsafe_offset=left]
    var b = keys[unsafe_offset=right]
    var br = tickets[unsafe_offset=right]
    if _before(b, br, a, ar) if ascending else _before(a, ar, b, br):
        keys[unsafe_offset=left] = b
        keys[unsafe_offset=right] = a
        tickets[unsafe_offset=left] = br
        tickets[unsafe_offset=right] = ar


def select_topk_runs[
    D: DType, width: Int
](
    values: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    selected: ReadTickets,
    value_offset_arg: UInt64,
    bit_offset: UInt32,
    base: UInt32,
    rows_arg: UInt32,
    flags: UInt32,
    groups_arg: UInt32,
    k_arg: UInt32,
    first_run_arg: UInt32,
    out_keys: Keys,
    out_rows: Tickets,
):
    var value_offset = Int(value_offset_arg)
    var rows = Int(rows_arg)
    var groups = Int(groups_arg)
    var k = Int(k_arg)
    var first_run = Int(first_run_arg)
    var lane = thread_idx.x
    var group = block_idx.x
    var output = (first_run + group) * k
    comptime if width == 1:
        var keys = unsafe_stack_allocation[
            TOPK_LANES, UInt64, address_space=.shared
        ]()
        var tickets = unsafe_stack_allocation[
            TOPK_LANES, UInt32, address_space=.shared
        ]()
        var best = UInt64(0)
        var ticket = NO_TICKET
        var row = group * TOPK_LANES + lane
        while row < rows:
            var entry = _entry[D](
                values,
                bits,
                selected,
                row,
                value_offset,
                bit_offset,
                base,
                flags,
            )
            if _before(entry[0], entry[1], best, ticket):
                best = entry[0]
                ticket = entry[1]
            row += TOPK_LANES * groups
        keys[unsafe_offset=lane] = best
        tickets[unsafe_offset=lane] = ticket
        barrier()
        var stride = TOPK_LANES // 2
        while stride > 0:
            if lane < stride:
                _exchange(keys, tickets, lane, lane + stride, True)
            barrier()
            stride //= 2
        if lane == 0:
            out_keys[unsafe_offset=output] = keys[]
            out_rows[unsafe_offset=output] = tickets[]
    else:
        comptime assert width >= TOPK_LANES and width <= 1024
        var keys = unsafe_stack_allocation[
            2 * width, UInt64, address_space=.shared
        ]()
        var tickets = unsafe_stack_allocation[
            2 * width, UInt32, address_space=.shared
        ]()
        for i in range(lane, width, TOPK_LANES):
            keys[unsafe_offset=i] = 0
            tickets[unsafe_offset=i] = NO_TICKET
        var tile = group * width
        while tile < rows:
            for i in range(lane, width, TOPK_LANES):
                var row = tile + i
                var key = UInt64(0)
                var ticket = NO_TICKET
                if row < rows:
                    var entry = _entry[D](
                        values,
                        bits,
                        selected,
                        row,
                        value_offset,
                        bit_offset,
                        base,
                        flags,
                    )
                    key = entry[0]
                    ticket = entry[1]
                keys[unsafe_offset=width + i] = key
                tickets[unsafe_offset=width + i] = ticket
            barrier()
            # Sort the new tile descending. With the ascending retained half
            # these form one bitonic sequence, including all padded lanes.
            var span = 2
            while span <= width:
                var stride = span // 2
                while stride > 0:
                    for p in range(lane, width // 2, TOPK_LANES):
                        var i = 2 * p - (p & (stride - 1))
                        _exchange(
                            keys,
                            tickets,
                            width + i,
                            width + i + stride,
                            Bool(i & span),
                        )
                    barrier()
                    stride //= 2
                span *= 2
            var stride = width
            while stride > 0:
                for p in range(lane, width, TOPK_LANES):
                    var i = 2 * p - (p & (stride - 1))
                    _exchange(keys, tickets, i, i + stride, True)
                barrier()
                stride //= 2
            tile += groups * width
        for i in range(lane, k, TOPK_LANES):
            out_keys[unsafe_offset=output + i] = keys[unsafe_offset=i]
            out_rows[unsafe_offset=output + i] = tickets[unsafe_offset=i]


def merge_topk_runs(
    keys: ReadKeys,
    tickets: ReadTickets,
    runs_arg: UInt32,
    k_arg: UInt32,
    out_keys: Keys,
    out_rows: Tickets,
):
    var runs = Int(runs_arg)
    var k = Int(k_arg)
    var index = global_idx.x
    var pair = index // k
    if 2 * pair >= runs:
        return
    var rank = index % k
    var left = 2 * pair * k
    var right = left + k
    var src = left + rank
    if 2 * pair + 1 < runs:
        # Partition the first 'rank' entries between two sorted runs.
        var lo = 0
        var hi = rank
        while lo < hi:
            var i = (lo + hi) // 2
            var j = rank - i
            if _before(
                keys[unsafe_offset=left + i],
                tickets[unsafe_offset=left + i],
                keys[unsafe_offset=right + j - 1],
                tickets[unsafe_offset=right + j - 1],
            ):
                lo = i + 1
            else:
                hi = i
        var a = left + lo
        var b = right + rank - lo
        src = a if _before(
            keys[unsafe_offset=a],
            tickets[unsafe_offset=a],
            keys[unsafe_offset=b],
            tickets[unsafe_offset=b],
        ) else b
    out_keys[unsafe_offset=index] = keys[unsafe_offset=src]
    out_rows[unsafe_offset=index] = tickets[unsafe_offset=src]
