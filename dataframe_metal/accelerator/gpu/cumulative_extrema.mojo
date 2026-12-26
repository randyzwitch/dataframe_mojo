"""Inclusive integer extrema using a hierarchy of 128-row tiles."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import Pointer, unsafe_stack_allocation
from .row_rolling import ROW_BLOCK


@always_inline
def _combine[
    D: DType
](a: Scalar[D], b: Scalar[D], minimum: UInt32) -> Scalar[D]:
    return min(a, b) if minimum != 0 else max(a, b)


def load_extreme_rows[
    D: DType
](
    values: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    output: Pointer[Scalar[D], MutUntrackedOrigin],
    length: UInt32,
    base: UInt32,
    value_offset: UInt64,
    bit_offset: UInt64,
    nullable: UInt32,
    rows: UInt32,
    reverse: UInt32,
    minimum: UInt32,
):
    var i = global_idx.x
    if i >= Int(length):
        return
    var pos = Int(base) + i
    var bit = bit_offset + UInt64(i)
    # Nulls contribute the identity. Restore their original validity on
    # the host, so an entire empty tile need not carry a validity array.
    var value = Scalar[D].max if minimum != 0 else Scalar[D].min
    if (
        nullable == 0
        or ((bits[unsafe_offset=Int(bit >> 3)] >> UInt8(bit & 7)) & 1) != 0
    ):
        value = values[unsafe_offset=Int(value_offset) + i]
    output[unsafe_offset=pos if reverse == 0 else Int(rows) - 1 - pos] = value


def scan_extreme_tiles[
    D: DType
](
    values: Pointer[Scalar[D], MutUntrackedOrigin],
    totals: Pointer[Scalar[D], MutUntrackedOrigin],
    rows: UInt32,
    minimum: UInt32,
):
    var shared = unsafe_stack_allocation[
        ROW_BLOCK, Scalar[D], address_space=.shared
    ]()
    var lane = thread_idx.x
    var i = global_idx.x
    var value = Scalar[D].max if minimum != 0 else Scalar[D].min
    if i < Int(rows):
        value = values[unsafe_offset=i]
    shared[unsafe_offset=lane] = value
    comptime for step in range(7):
        comptime distance = 1 << step
        barrier()
        if lane >= distance:
            value = _combine[D](
                value, shared[unsafe_offset=lane - distance], minimum
            )
        barrier()
        shared[unsafe_offset=lane] = value
    if i < Int(rows):
        values[unsafe_offset=i] = value
    if lane == ROW_BLOCK - 1:
        totals[unsafe_offset=block_idx.x] = value


def apply_extreme_carries[
    D: DType
](
    values: Pointer[Scalar[D], MutUntrackedOrigin],
    totals: Pointer[Scalar[D], UntrackedOrigin[mut=False]],
    rows: UInt32,
    minimum: UInt32,
):
    var i = global_idx.x
    var tile = i // ROW_BLOCK
    if i < Int(rows) and tile != 0:
        values[unsafe_offset=i] = _combine[D](
            values[unsafe_offset=i], totals[unsafe_offset=tile - 1], minimum
        )


def load_valid_positions(
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    positions: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
    reverse: UInt32,
):
    var i = global_idx.x
    if i < Int(rows):
        var row = i if reverse == 0 else Int(rows) - 1 - i
        var valid = (bits[unsafe_offset=row // 8] >> UInt8(row % 8)) & 1
        # Reserve zero for an empty prefix.
        positions[unsafe_offset=i] = UInt32(i + 1) if valid != 0 else 0


def finish_fill_positions(
    positions: Pointer[UInt32, MutUntrackedOrigin],
    rows: UInt32,
    reverse: UInt32,
    limit: UInt32,
):
    var i = global_idx.x
    if i < Int(rows):
        var pos = positions[unsafe_offset=i]
        # Preserve the original null where no eligible neighbour exists.
        var index = UInt32(i)
        if pos != 0 and UInt32(i + 1) - pos <= limit:
            index = pos - 1
        positions[unsafe_offset=i] = index if reverse == 0 else rows - 1 - index
