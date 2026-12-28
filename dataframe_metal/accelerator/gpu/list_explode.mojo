"""Ordered parent spans and nullable child tickets for list explode."""
from max.gpu import global_idx
from std.memory import Pointer
from .equijoin import _find_probe, ReadRows, WriteRows


def explode_spans(
    offsets: Pointer[Int64, UntrackedOrigin[mut=False]],
    bits: Pointer[UInt8, UntrackedOrigin[mut=False]],
    bit_offset: UInt32,
    nullable: UInt32,
    rows: UInt32,
    children: UInt32,
    flags: UInt32,
    starts: WriteRows,
    counts: WriteRows,
):
    var row = global_idx.x
    if row >= Int(rows):
        return
    var valid = True
    if nullable != 0:
        var bit = Int(bit_offset) + row
        valid = ((bits[unsafe_offset=bit >> 3] >> UInt8(bit & 7)) & 1) != 0
    var first = offsets[]
    var start = offsets[unsafe_offset=row] - first
    var stop = offsets[unsafe_offset=row + 1] - first
    # A single virtual child just after the physical span represents a
    # synthetic null. Hidden values under invalid parents are never tickets.
    if valid and stop > start:
        starts[unsafe_offset=row] = UInt32(start)
        counts[unsafe_offset=row] = UInt32(stop - start)
    elif (flags & (UInt32(1) if valid else UInt32(2))) != 0:
        starts[unsafe_offset=row] = children
        counts[unsafe_offset=row] = 1
    else:
        starts[unsafe_offset=row] = UInt32.max
        counts[unsafe_offset=row] = 0


def explode_tickets(
    starts: ReadRows,
    ends: ReadRows,
    rows: UInt32,
    children: UInt32,
    total: UInt32,
    tickets: WriteRows,
    valid: Pointer[UInt8, MutUntrackedOrigin],
    parents: WriteRows,
    emit_parents: UInt32,
):
    # One thread owns a complete validity byte. The device scan provides
    # inclusive ends, so upper_bound skips any run of zero-length parents.
    var byte = global_idx.x
    var first = byte * 8
    if first >= Int(total):
        return
    var parent = _find_probe(ends, 0, Int(rows), first)
    var before = UInt32(0)
    if parent > 0:
        before = ends[unsafe_offset=parent - 1]
    var mask = UInt8(0)
    for output in range(first, min(first + 8, Int(total))):
        if output >= Int(ends[unsafe_offset=parent]):
            before = UInt32(output)
            parent = _find_probe(ends, parent + 1, Int(rows), output)
        # Even virtual null children belong to a real payload row.
        if emit_parents:
            parents[unsafe_offset=output] = UInt32(parent)
        var start = starts[unsafe_offset=parent]
        var ticket = UInt32(0)
        if start != children:
            ticket = start + (UInt32(output) - before)
            mask |= UInt8(1) << UInt8(output - first)
        tickets[unsafe_offset=output] = ticket
    valid[unsafe_offset=byte] = mask
