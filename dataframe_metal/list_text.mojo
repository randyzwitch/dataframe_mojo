from std.time import perf_counter_ns
from dataframe import Series, ListColumn, StringColumn, Column
from .accelerator.gpu.list_text import list_text
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.reduction_inputs import HandoffTimings


def text_rows(
    lists: ListColumn, start: Int, budget: Int, probe: String
) raises -> Int:
    var child = lists.child()
    var chunks = child.chunks()
    ref text = chunks[0]._data[StringColumn]
    var offsets = text.unsafe_offsets().unsafe_offset(text.validity_offset())
    var first = lists._start(start)
    var rows = 0
    for row in range(start, min(len(lists), start + 65536)):
        var end = lists._end(row)
        var size = Int(
            offsets[unsafe_offset=end] - offsets[unsafe_offset=first]
        )
        var count = end - first
        if size > 8388608 or count > 1048576:
            break
        var peak = 16 * (rows + 1) + 18 + 8 * count + (count + 14) // 8
        peak += max(1, size) + max(1, probe.byte_length())
        if budget >= 0 and peak > budget:
            break
        rows += 1
    if not rows:
        raise Error("Metal memory limit cannot fit a list of strings")
    return rows


def text_window(
    scope: Scope,
    lists: ListColumn,
    name: String,
    probe: String,
    contains: Bool,
    start: Int,
    rows: Int,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var child = lists.child()
    var chunks = child.chunks()
    ref text = chunks[0]._data[StringColumn]
    var first = lists._start(start)
    var count = lists._end(start + rows - 1) - first
    var offset = text.validity_offset() + first
    var starts = text.unsafe_offsets().unsafe_offset(offset)
    var base = Int(starts[])
    var size = Int(starts[unsafe_offset=count]) - base
    var bitmap = (count + offset % 8 + 7) // 8 if len(
        text._bits
    ) and count else 0
    var literal = List[UInt8]()
    literal.extend(probe.as_bytes())
    var owned = 12 * rows + 16 + 8 * count + max(1, size)
    owned += max(1, bitmap) + max(1, len(literal))
    var reservation = _NativeReservation(
        scope, owned + rows * 4, owned=owned, staging=rows * 4
    )
    var ctx = scope.context()
    var parents = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var positions = ctx.enqueue_create_buffer[DType.int64](count + 1)
    var data = ctx.enqueue_create_buffer[DType.uint8](max(1, size))
    var bits = ctx.enqueue_create_buffer[DType.uint8](max(1, bitmap))
    var needle = ctx.enqueue_create_buffer[DType.uint8](max(1, len(literal)))
    var output = ctx.enqueue_create_buffer[DType.uint32](rows)
    var host = List[UInt32](length=rows, fill=0)
    try:
        scope.enqueue_upload(
            ctx,
            parents,
            lists._offsets[]
            .span()
            .unsafe_ptr()
            .unsafe_offset(lists._offset + start),
        )
        scope.enqueue_upload(ctx, positions, starts)
        if size:
            scope.enqueue_upload(
                ctx, data, text.unsafe_bytes().unsafe_offset(base)
            )
        if bitmap:
            scope.enqueue_upload(
                ctx, bits, text.unsafe_validity().unsafe_offset(offset // 8)
            )
        if len(literal):
            scope.enqueue_upload(ctx, needle, literal.unsafe_ptr())
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[list_text](
            parents,
            positions,
            data,
            bits,
            UInt32(rows),
            UInt32(count),
            Int64(first),
            Int64(base),
            UInt64(offset % 8),
            UInt32(bitmap != 0),
            needle,
            UInt32(len(literal)),
            UInt32(not contains),
            output,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            chunks^,
            child^,
            literal^,
            host^,
            reservation^,
            parents^,
            positions^,
            data^,
            bits^,
            needle^,
            output^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    _ = (
        chunks^,
        child^,
        literal^,
        reservation^,
        parents^,
        positions^,
        data^,
        bits^,
        needle^,
        output^,
    )
    var valid = List[Bool]()
    for row in range(rows):
        if host[row] == UInt32.max:
            raise Error("Invalid Metal list membership offsets")
        valid.append(lists._valid(start + row))
    if contains:
        var found = List[Bool]()
        for row in range(rows):
            found.append(host[row] != 0)
        return Series(name.copy(), Column[Bool](found^, valid^))
    return Series(name.copy(), Column[UInt32](host^, valid^))
