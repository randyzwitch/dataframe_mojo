"""Metal update microbenchmark on pre-resolved, non-null group IDs.

Build with mojo build -O2 -I . --target-accelerator=metal:1 on Apple silicon.
Both paths cache row counts and first positions per lane. As in
cached_grouped_partials, field counts and sums are updated per valid value.
A separate instrumented launch counts logical flushes, excluding carry atomics.
"""
from max.gpu import global_idx, thread_idx
from max.gpu.globals import WARP_SIZE
from max.gpu.host import DeviceContext, DeviceBuffer
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from std.atomic import Atomic
from std.bit import count_trailing_zeros, pop_count
from std.memory import Pointer, bitcast, unsafe_stack_allocation
from std.time import perf_counter_ns
from dataframe_metal.group_layout import (
    GroupLayout,
    GROUP_VALUE_WORDS,
    GENERAL_GROUP_LIMIT,
)
from dataframe_metal.accelerator.gpu.group_cached import flush_rows
from dataframe_metal.accelerator.gpu.group_hash import (
    NO_GROUP,
    atomic_add_96_words,
)
from dataframe_metal.accelerator.gpu.group_state import add_integer_sum

comptime THREADS = 256
comptime BLOCKS = 128
comptime STRIDE = THREADS * BLOCKS
comptime Read = Pointer[UInt32, UntrackedOrigin[mut=False]]
comptime Write = Pointer[UInt32, MutUntrackedOrigin]


@always_inline
def update[
    combine: Bool, field: Bool
](
    slot: UInt32,
    amount: UInt32,
    first: UInt32,
    value: Int64,
    layout: GroupLayout,
    output: Write,
    tile: Pointer[UInt32, MutUntrackedOrigin, address_space=.shared],
) -> UInt32:
    var state = output.unsafe_offset(
        layout.states_offset()
        + (0 if slot == NO_GROUP else Int(slot)) * GROUP_VALUE_WORDS
    )
    comptime if not combine:
        if slot == NO_GROUP:
            return 0
        comptime if field:
            _ = Atomic[UInt32].fetch_add(state, UInt32(1))
            add_integer_sum(state, value)
        else:
            flush_rows[True](slot, amount, first, layout, output)
        return 1
    else:
        var tid = thread_idx.x
        var lane = tid % 32
        var base = tid - lane
        var raw = bitcast[DType.uint64](value)
        tile[unsafe_offset=tid] = slot
        tile[unsafe_offset=THREADS + tid] = UInt32(raw) if field else amount
        tile[unsafe_offset=2 * THREADS + tid] = UInt32(
            raw >> 32
        ) if field else first
        barrier()
        var pending = warp.vote[DType.uint32](slot != NO_GROUP)
        var emitted = UInt32(0)
        while pending != 0:
            var leader = Int(count_trailing_zeros(pending))
            var key = tile[unsafe_offset=base + leader]
            var peers = warp.vote[DType.uint32](slot == key)
            if lane == leader:
                emitted = 1
                var low = UInt64(0)
                var high = UInt64(0)
                var earliest = UInt32.max
                var bits = peers
                while bits != 0:
                    var i = base + Int(count_trailing_zeros(bits))
                    low += UInt64(tile[unsafe_offset=THREADS + i])
                    var upper = tile[unsafe_offset=2 * THREADS + i]
                    comptime if field:
                        # At most 32 signed high limbs or unsigned low limbs.
                        high += bitcast[DType.uint64](
                            Int64(bitcast[DType.int32](upper))
                        )
                    else:
                        earliest = min(earliest, upper)
                    bits &= bits - 1
                comptime if field:
                    high += low >> 32
                    _ = Atomic[UInt32].fetch_add(
                        state, UInt32(pop_count(peers))
                    )
                    atomic_add_96_words(
                        state.unsafe_offset(1),
                        UInt32(low),
                        UInt32(high),
                        UInt32(high >> 32),
                    )
                else:
                    flush_rows[True](
                        slot, UInt32(low), earliest, layout, output
                    )
            pending &= ~peers
        barrier()
        return emitted


def grouped[
    combine: Bool, instrument: Bool
](
    ids: Read,
    values: Pointer[Int64, UntrackedOrigin[mut=False]],
    output: Write,
    traffic: Write,
    rows: UInt32,
    capacity: UInt32,
):
    var tile = unsafe_stack_allocation[
        3 * THREADS if combine else 1, UInt32, address_space=.shared
    ]()
    var layout = GroupLayout(Int(capacity), 1, BLOCKS, True)
    var cached = NO_GROUP
    var first = UInt32.max
    var count = UInt32(0)
    var row_updates = UInt32(0)
    var field_updates = UInt32(0)
    for base in range(0, Int(rows), STRIDE):
        var row = base + global_idx.x
        var slot = NO_GROUP
        var value = Int64(0)
        if row < Int(rows):
            slot = ids[unsafe_offset=row]
            value = values[unsafe_offset=row]
        var change = slot != cached
        row_updates += update[combine, False](
            cached if change else NO_GROUP,
            count,
            first,
            value,
            layout,
            output,
            tile,
        )
        if change:
            first = UInt32(row)
            count = 0
            cached = slot
        count += 1
        # An invalid field still contributes to row count and first position.
        field_updates += update[combine, True](
            slot if row % 13 != 0 else NO_GROUP,
            1,
            0,
            value,
            layout,
            output,
            tile,
        )
    row_updates += update[combine, False](
        cached, count, first, 0, layout, output, tile
    )
    comptime if instrument:
        traffic[unsafe_offset=global_idx.x] = row_updates
        traffic[unsafe_offset=STRIDE + global_idx.x] = field_updates


def measure[
    combine: Bool
](
    ctx: DeviceContext,
    ids: DeviceBuffer[DType.uint32],
    values: DeviceBuffer[DType.int64],
    expected: List[UInt32],
    capacity: Int,
    shape: String,
) raises:
    var layout = GroupLayout(capacity, 1, BLOCKS, True)
    var output = ctx.enqueue_create_buffer[DType.uint32](layout.words())
    var traffic = ctx.enqueue_create_buffer[DType.uint32](2 * STRIDE)
    var actual = List[UInt32](length=layout.words(), fill=0)
    var updates = List[UInt32](length=2 * STRIDE, fill=0)
    var row_updates = 0
    var field_updates = 0
    for trial in range(4):
        var start = Int(perf_counter_ns())
        ctx.enqueue_memset(output, UInt32(0))
        ctx.enqueue_memset(
            output.create_sub_buffer[DType.uint32](
                layout.first_offset(), capacity
            ),
            UInt32.max,
        )
        if trial == 0:
            ctx.enqueue_function[grouped[combine, True]](
                ids,
                values,
                output,
                traffic,
                UInt32(len(ids)),
                UInt32(capacity),
                grid_dim=BLOCKS,
                block_dim=THREADS,
            )
            ctx.enqueue_copy(updates.unsafe_ptr(), traffic)
        else:
            ctx.enqueue_function[grouped[combine, False]](
                ids,
                values,
                output,
                traffic,
                UInt32(len(ids)),
                UInt32(capacity),
                grid_dim=BLOCKS,
                block_dim=THREADS,
            )
        ctx.enqueue_copy(actual.unsafe_ptr(), output)
        ctx.synchronize()
        var elapsed = Int(perf_counter_ns()) - start
        for i in range(layout.words()):
            if actual[i] != expected[i]:
                print(shape, capacity, combine, i, actual[i], expected[i])
                raise Error("Metal group state mismatch")
        if trial == 0:
            for i in range(STRIDE):
                row_updates += Int(updates[i])
                field_updates += Int(updates[i + STRIDE])
        else:
            print(
                shape,
                len(ids),
                capacity,
                combine,
                trial,
                elapsed,
                row_updates,
                field_updates,
                layout.words() * 4,
                12 * THREADS if combine else 0,
            )


def run(ctx: DeviceContext, capacity: Int, shape: String) raises:
    var n = 524301
    var layout = GroupLayout(capacity, 1, BLOCKS, True)
    var expected = List[UInt32](length=layout.words(), fill=0)
    var sums = List[Int128](length=capacity, fill=0)
    var keys = List[UInt32](length=n, fill=0)
    var numbers = List[Int64](length=n, fill=0)
    var seed = UInt32(713)
    for i in range(n):
        keys[i] = UInt32(i % capacity)
        if shape == "sorted":
            keys[i] = UInt32(i * capacity // n)
        elif shape == "skew" and i >= capacity and i % 10 != 0:
            keys[i] = 0
    if shape == "shuffled" or shape == "skew":
        for i in range(n - 1, 0, -1):
            seed = seed * UInt32(1664525) + UInt32(1013904223)
            var j = Int(seed) % (i + 1)
            var tmp = keys[i]
            keys[i] = keys[j]
            keys[j] = tmp
    for i in range(n):
        var k = Int(keys[i])
        var value = Int64.max if i % 5 < 3 else Int64.min
        numbers[i] = value
        if expected[layout.rows_offset() + k] == 0:
            expected[layout.first_offset() + k] = UInt32(i)
        expected[layout.rows_offset() + k] += 1
        if i % 13 != 0:
            expected[layout.states_offset() + k * GROUP_VALUE_WORDS] += 1
            sums[k] += Int128(value)
    for k in range(capacity):
        var state = layout.states_offset() + k * GROUP_VALUE_WORDS
        for limb in range(3):
            expected[state + 1 + limb] = UInt32(
                (sums[k] >> Int128(32 * limb)) & Int128(UInt32.max)
            )
    var ids = ctx.enqueue_create_buffer[DType.uint32](n)
    var values = ctx.enqueue_create_buffer[DType.int64](n)
    ctx.enqueue_copy(ids, keys.unsafe_ptr())
    ctx.enqueue_copy(values, numbers.unsafe_ptr())
    ctx.synchronize()
    measure[False](ctx, ids, values, expected, capacity, shape)
    measure[True](ctx, ids, values, expected, capacity, shape)


def main() raises:
    if WARP_SIZE != 32:
        raise Error("This comparison requires 32 lanes")
    var ctx = DeviceContext(api="metal")
    print(
        "shape rows capacity combine trial reset_update_readback_ns row_flushes field_flushes scratch_bytes shared_bytes_per_block"
    )
    for capacity in [
        1,
        8,
        256,
        4096,
        GENERAL_GROUP_LIMIT - 1,
        GENERAL_GROUP_LIMIT,
    ]:
        for shape in ["uniform", "sorted", "shuffled", "skew"]:
            run(ctx, capacity, String(shape))
