"""Byte-packed, query-owned String and Binary snapshot fields."""
from max.gpu.host import DeviceBuffer
from dataframe import DataType, Series, StringColumn
from .accelerator.gpu.query_scope import Scope, checked_add, checked_mul
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.row_selection import TICKET_BLOCK
from .accelerator.gpu.resident_text import (
    text_selection_offsets,
    copy_selected_text,
    BYTE_POSITION,
    MISSING_BYTE_RANGE,
)


struct ResidentText(Movable):
    var directory: DeviceBuffer[DType.uint32]
    var payload: DeviceBuffer[DType.uint8]
    var length: Int
    var max_width: Int
    var reservation: _NativeReservation

    def __init__(out self, scope: Scope, source: Series) raises:
        # Canonicalize only valid rows, including slices, view storage and
        # multiple chunks. No host payload owner survives the upload.
        var total = 0
        var widest = 0
        for part in source.chunks():
            ref column = part._data[StringColumn]
            for i in range(len(column)):
                if column.is_valid(i):
                    var width = column._byte_length(i)
                    widest = max(widest, width)
                    total = checked_add(total, width)
        if total > Int(BYTE_POSITION):
            raise Error("Resident variable-width payload exceeds 2 GiB limit")
        var size = checked_add(checked_mul(len(source) + 1, 4), max(total, 1))
        var hold = _NativeReservation(scope, size, owned=size)
        var scratch = _NativeReservation(scope, size, staging=size)
        var starts = List[UInt32](capacity=len(source) + 1)
        var raw = List[UInt8](capacity=max(total, 1))
        for part in source.chunks():
            ref column = part._data[StringColumn]
            for i in range(len(column)):
                if column.is_valid(i):
                    starts.append(UInt32(len(raw)))
                    raw.extend(column._row_bytes(i))
                else:
                    starts.append(UInt32(len(raw)) | MISSING_BYTE_RANGE)
        starts.append(UInt32(len(raw)))
        if len(raw) != total or len(starts) != len(source) + 1:
            raise Error("Invalid resident text layout")
        var ctx = scope.context()
        var directory = ctx.enqueue_create_buffer[DType.uint32](len(starts))
        var data = ctx.enqueue_create_buffer[DType.uint8](max(total, 1))
        try:
            scope.enqueue_upload(ctx, directory, starts.unsafe_ptr())
            if total:
                scope.enqueue_upload(ctx, data, raw.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (directory^, data^, starts^, raw^, hold^, scratch^)
            raise error^
        _ = (starts^, raw^, scratch^)
        self.directory = directory^
        self.payload = data^
        self.length = len(source)
        self.max_width = widest
        self.reservation = hold^

    def read(
        self,
        scope: Scope,
        field: Series,
        start: Int,
        rows: Int,
        count: Int,
        ids: Optional[DeviceBuffer[DType.uint32]] = None,
    ) raises -> Series:
        if count == 0:
            return field.copy()
        if (
            start < 0
            or count < 0
            or count > 65536
            or count > rows
            or start + rows > self.length
            or (ids and count > len(ids.value()))
            or (not ids and count != rows)
        ):
            raise Error("Invalid resident text selection")
        var ctx = scope.context()
        var staging = 4 * (count + 1)
        var device = staging if ids else 0
        var hold = _NativeReservation(scope, device, owned=device)
        var host_offsets = _NativeReservation(scope, staging, staging=staging)
        var offsets = List[UInt32](length=count + 1, fill=0)
        var selected = ctx.enqueue_create_buffer[DType.uint32](
            count + 1
        ) if ids else self.directory.create_sub_buffer[DType.uint32](
            start, count + 1
        )
        try:
            if ids:
                ctx.enqueue_function[text_selection_offsets](
                    self.directory,
                    ids.value(),
                    UInt32(start),
                    UInt32(rows),
                    UInt32(count),
                    UInt32(len(self.payload)),
                    selected,
                    grid_dim=1,
                    block_dim=TICKET_BLOCK,
                )
                scope.record_launches()
            scope.enqueue_download(ctx, selected, offsets.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (hold^, host_offsets^, selected^, offsets^)
            raise error^
        if ids and offsets[count] & MISSING_BYTE_RANGE:
            raise Error("Invalid resident text ticket or length")
        var origin = Int(offsets[0] & BYTE_POSITION)
        var limit = Int(offsets[count] & BYTE_POSITION)
        if limit < origin or limit > len(self.payload) or (ids and origin != 0):
            raise Error("Invalid resident text byte range")
        var total = limit - origin
        var spans = List[Int64](capacity=count + 1)
        var bits = List[UInt8](length=(count + 7) // 8, fill=0)
        for i in range(count):
            var pos = Int(offsets[i] & BYTE_POSITION)
            var stop = Int(offsets[i + 1] & BYTE_POSITION)
            if pos > stop or stop > limit:
                raise Error("Invalid resident text offsets")
            spans.append(Int64(pos - origin))
            if (offsets[i] & MISSING_BYTE_RANGE) == 0:
                bits[i // 8] |= UInt8(1) << UInt8(i % 8)
        spans.append(Int64(total))
        _ = (offsets^, host_offsets^)
        # The completed column owns its output. Limit the outstanding
        # transfer and gather scratch even when a single string is large.
        var size = min(total, 1048576)
        var live, _, budget = scope.info()
        if budget >= 0:
            size = min(size, max(1, (budget - live) // (2 if ids else 1)))
        var data = List[UInt8](length=total, fill=0)
        if size:
            var owned = size if ids else 0
            var scratch = _NativeReservation(
                scope, size + owned, owned=owned, staging=size
            )
            var buffer = Optional[DeviceBuffer[DType.uint8]]()
            if ids:
                buffer = ctx.enqueue_create_buffer[DType.uint8](size)
            try:
                for begin in range(0, total, size):
                    var end = min(total, begin + size)
                    if ids:
                        ctx.enqueue_function[copy_selected_text](
                            self.directory,
                            self.payload,
                            ids.value(),
                            UInt32(start),
                            selected,
                            UInt32(count),
                            UInt32(begin),
                            UInt32(end),
                            buffer.value(),
                            grid_dim=(count + 7) // 8,
                            block_dim=256,
                        )
                        scope.record_launches()
                    var view = buffer.value().create_sub_buffer[DType.uint8](
                        0, end - begin
                    ) if ids else self.payload.create_sub_buffer[DType.uint8](
                        origin + begin, end - begin
                    )
                    scope.enqueue_download(
                        ctx, view, data.unsafe_ptr().unsafe_offset(begin)
                    )
                    scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (hold^, selected^, scratch^, buffer^, data^)
                raise error^
            _ = (buffer^, scratch^)
        _ = (selected^, hold^)
        var result = Series(
            field.name(),
            StringColumn(bytes=data^, offsets=spans^, bits=bits^, length=count),
        )
        if field.dtype() == DataType.BINARY:
            result = result.with_dtype(DataType.BINARY)
        result._field_metadata = field._field_metadata.copy()
        return result^
