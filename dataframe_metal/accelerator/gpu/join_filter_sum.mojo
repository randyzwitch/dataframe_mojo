"""Read retained join tickets and reduce filtered native payloads on Metal."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.primitives import block
from std.memory import Pointer
from .equijoin import JOIN_INVALID_RANGE, ReadRows, WriteRows
from .filter_sum import BLOCK_SIZE
from .group_state import atomic_or
from .group_tuple_hash import _key_valid
from .multi_reduce import Bytes

comptime Partials = Pointer[Int64, UntrackedOrigin[mut=False]]
comptime WritePartials = Pointer[Int64, MutUntrackedOrigin]


def filtered_join_partials(
    tickets: ReadRows,
    probes: UInt32,
    builds: UInt32,
    predicate: Bytes,
    predicate_bits: Bytes,
    predicate_descriptor: UInt64,
    filter_build: UInt32,
    values: Bytes,
    value_bits: Bytes,
    value_descriptor: UInt64,
    sum_build: UInt32,
    low: Int64,
    high: Int64,
    partials: WritePartials,
    fault: WriteRows,
):
    var row = global_idx.x
    var total = Int64(0)
    var count = Int64(0)
    if row < Int(probes):
        var other = tickets[unsafe_offset=row]
        if other != UInt32.max and other >= builds:
            atomic_or(fault, JOIN_INVALID_RANGE)
        elif other != UInt32.max:
            var test_row = Int(other) if filter_build else row
            var test = Int64(
                predicate.unsafe_bitcast[Int32]()[unsafe_offset=test_row]
            )
            var at = Int(other) if sum_build else row
            if (
                _key_valid(predicate_bits, predicate_descriptor, test_row)
                and test >= low
                and test <= high
                and _key_valid(value_bits, value_descriptor, at)
            ):
                total = Int64(values.unsafe_bitcast[Int32]()[unsafe_offset=at])
                count = 1
    var subtotal = block.sum[block_size=BLOCK_SIZE](total)
    var matched = block.sum[block_size=BLOCK_SIZE](count)
    if thread_idx.x == 0:
        var offset = 2 * Int(block_idx.x)
        partials[unsafe_offset=offset] = subtotal
        partials[unsafe_offset=offset + 1] = matched


def finish_join_partials(
    partials: Partials, blocks: UInt32, result: WritePartials
):
    var subtotal = Int64(0)
    var count = Int64(0)
    var part = thread_idx.x
    while part < Int(blocks):
        subtotal += partials[unsafe_offset=2 * part]
        count += partials[unsafe_offset=2 * part + 1]
        part += BLOCK_SIZE
    var total = block.sum[block_size=BLOCK_SIZE](subtotal)
    var rows = block.sum[block_size=BLOCK_SIZE](count)
    if thread_idx.x == 0:
        result[unsafe_offset=0] = total
        result[unsafe_offset=1] = rows
