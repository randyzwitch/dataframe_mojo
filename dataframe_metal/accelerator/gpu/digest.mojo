"""Cooperatively sort each t-digest buffer without changing batch order."""
from max.gpu import block_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import Pointer, unsafe_stack_allocation
from dataframe.kernels.tdigest import _BUFFER


def sort_digest_buffers(
    data: Pointer[Int32, UntrackedOrigin[mut=False]],
    rows: UInt32,
    output: Pointer[Int32, MutUntrackedOrigin],
):
    comptime assert _BUFFER <= 1024
    var keys = unsafe_stack_allocation[1024, Int32, address_space=.shared]()
    var lane = thread_idx.x
    var first = block_idx.x * _BUFFER
    var count = min(_BUFFER, Int(rows) - first)
    for i in range(lane, 1024, 256):
        var v = Int32.max
        if i < count:
            v = data[unsafe_offset=first + i]
        keys[unsafe_offset=i] = v
    barrier()
    # Each lane owns two disjoint compare/exchanges per stage. Padding
    # uses the largest key, interchangeable with any real copy of it.
    var width = 2
    while width <= 1024:
        var step = width // 2
        while step:
            for pair in range(lane, 512, 256):
                var left = 2 * pair - (pair & (step - 1))
                var right = left + step
                var a = keys[unsafe_offset=left]
                var b = keys[unsafe_offset=right]
                var ascending = (left & width) == 0
                keys[unsafe_offset=left] = min(a, b) if ascending else max(a, b)
                keys[unsafe_offset=right] = max(a, b) if ascending else min(
                    a, b
                )
            barrier()
            step //= 2
        width *= 2
    for i in range(lane, count, 256):
        output[unsafe_offset=first + i] = keys[unsafe_offset=i]
