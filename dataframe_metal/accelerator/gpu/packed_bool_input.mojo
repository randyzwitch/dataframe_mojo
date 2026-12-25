"""Map or upload CPU Boolean bitmaps without expanding their values."""
from std.ffi import external_call
from std.memory import Pointer
from max.gpu.host import DeviceBuffer
from dataframe import DataType, Series
from dataframe.storage.boolean import BoolColumn
from .query_scope import Scope, checked_add
from .typed_storage import (
    NativeColumn,
    NativeColumnAny,
    _NativeReservation,
    _append_native_bits,
)
from .numeric_view import NumericView


def coalesced_bool_chunks(series: Series) raises -> List[Series]:
    var result = List[Series]()
    for part in series.chunks():
        if len(part) == 0:
            continue
        if not part._data.isa[BoolColumn]():
            raise Error("Metal Boolean input requires packed Bool storage")
        ref current = part._data[BoolColumn]
        if result:
            var last = len(result) - 1
            ref previous = result[last]._data[BoolColumn]
            if (
                previous._shares_buffers_with(current)
                and previous._offset + len(previous) == current._offset
            ):
                var joined = BoolColumn._from_buffers(
                    previous._data,
                    previous._bits,
                    previous._offset,
                    checked_add(len(previous), len(current)),
                )
                var merged = Series(part.name(), joined^)
                merged._field_metadata = part._field_metadata
                result[last] = merged^
                continue
        result.append(part.copy())
    return result^


def _bitmap_page_span(
    source: Pointer[UInt8, MutAnyOrigin], count: Int
) raises -> Tuple[Int, Int, Int]:
    var page = Int(external_call["getpagesize", Int32]())
    var address = Int(source)
    var base = address - address % page
    var length = (
        checked_add(checked_add(address - base, count), page - 1) // page * page
    )
    return (base, length, address - base)


def _map_bitmap(
    scope: Scope, source: Pointer[UInt8, MutAnyOrigin], count: Int
) raises -> Tuple[DeviceBuffer[DType.uint8], Int]:
    var layout = _bitmap_page_span(source, count)
    _ = scope.check(layout[1])
    return (
        scope.context().wrap_host_memory[DType.uint8](
            Pointer[UInt8, MutAnyOrigin](unsafe_from_address=layout[0]),
            layout[1],
        ),
        layout[2],
    )


def _mapped_bool(
    part: Series, scope: Scope, mut owners: List[NativeColumnAny]
) raises -> NumericView:
    ref column = part._data[BoolColumn]
    var bit = column.validity_offset() % 8
    var byte = column.validity_offset() // 8
    var count = (bit + len(column) + 7) // 8
    var layout = _bitmap_page_span(
        column.unsafe_values().unsafe_offset(byte), count
    )
    var validity_layout = (0, 0, 0)
    var validity_offset = 0
    var nullable = column.null_count() > 0
    if nullable:
        validity_layout = _bitmap_page_span(
            column.unsafe_validity().unsafe_offset(byte), count
        )
        validity_offset = validity_layout[2] * 8 + bit
    var mapped_bytes = checked_add(layout[1], validity_layout[1])
    var reservation = _NativeReservation(
        scope, mapped_bytes, mapped=mapped_bytes
    )
    var ctx = scope.context()
    var mapped = ctx.wrap_host_memory[DType.uint8](
        Pointer[UInt8, MutAnyOrigin](unsafe_from_address=layout[0]),
        layout[1],
    )
    var validity = Optional[DeviceBuffer[DType.uint8]]()
    if nullable:
        validity = ctx.wrap_host_memory[DType.uint8](
            Pointer[UInt8, MutAnyOrigin](
                unsafe_from_address=validity_layout[0]
            ),
            validity_layout[1],
        )
    var values = mapped.create_sub_buffer[DType.uint8](layout[2], count)
    var bits = validity.value().copy() if validity else values.copy()
    var owner = NativeColumn[DType.uint8](
        scope,
        DataType.UINT8,
        count,
        mapped^,
        validity^,
        value_offset=layout[2],
        validity_bit_offset=validity_offset,
        reservation=reservation^,
    )
    owners.append(NativeColumnAny(owner))
    return NumericView(
        values^, bits^, validity_offset, len(column), 3, nullable, bit
    )


def _append_uniform(mut bits: List[UInt8], rows: Int, count: Int, fill: UInt8):
    if count == 0:
        return
    bits.resize((rows + count + 7) // 8, fill)
    if rows % 8:
        var mask = (UInt8(1) << UInt8(rows % 8)) - 1
        bits[rows // 8] = (bits[rows // 8] & mask) | (fill & ~mask)


def upload_resident_bitmap(
    scope: Scope, series: Series
) raises -> NativeColumnAny:
    """Keep the allocation in bytes and the logical view in bits."""
    var owners = List[NativeColumnAny]()
    if len(series):
        _ = _uploaded_bool(series, scope, owners)
    else:
        owners.append(
            NativeColumnAny(NativeColumn[DType.uint8](scope, DataType.UINT8, 0))
        )
    var owner = owners.pop()
    owner.logical = DataType.BOOL
    owner.length = len(series)
    return owner^


def _uploaded_bool(
    series: Series, scope: Scope, mut owners: List[NativeColumnAny]
) raises -> NumericView:
    var count = checked_add(len(series), 7) // 8
    _ = scope.check(count * 4)
    var host_reservation = _NativeReservation(
        scope, count * 2, staging=count * 2
    )
    var reservation = _NativeReservation(scope, count * 2, owned=count * 2)
    var values = List[UInt8](capacity=count)
    var validity = List[UInt8](capacity=count)
    var rows = 0
    for part in series.chunks():
        ref column = part._data[BoolColumn]
        if column._data.repeats():
            _append_uniform(values, rows, len(column), column._data.repeated())
        else:
            _append_native_bits(
                values, rows, column._data[].span(), column._offset, len(column)
            )
        if column._bits.repeats():
            _append_uniform(
                validity, rows, len(column), column._bits.repeated()
            )
        elif len(column._bits[]):
            _append_native_bits(
                validity,
                rows,
                column._bits[].span(),
                column._offset,
                len(column),
            )
        else:
            _append_uniform(validity, rows, len(column), 255)
        rows = checked_add(rows, len(column))
    var ctx = scope.context()
    var data = ctx.enqueue_create_buffer[DType.uint8](count)
    var bits = ctx.enqueue_create_buffer[DType.uint8](count)
    try:
        ctx.enqueue_copy(data, values.unsafe_ptr())
        ctx.enqueue_copy(bits, validity.unsafe_ptr())
        scope.record_upload(count * 2)
        scope.synchronize()
    except error:
        scope.synchronize()
        raise error
    var owner = NativeColumn[DType.uint8](
        scope,
        DataType.UINT8,
        count,
        data.copy(),
        bits.copy(),
        reservation=reservation^,
    )
    owners.append(NativeColumnAny(owner))
    return NumericView(data^, bits^, 0, rows, 3, True)


def place_packed_bool(
    series: Series,
    scope: Scope,
    zero_copy: Bool,
    mut owners: List[NativeColumnAny],
    coalesce: Bool,
) raises -> List[NumericView]:
    var result = List[NumericView]()
    if len(series) == 0:
        return result^
    if not zero_copy:
        result.append(_uploaded_bool(series, scope, owners))
        return result^
    var chunks = coalesced_bool_chunks(series) if coalesce else series.chunks()
    for part in chunks:
        if len(part):
            result.append(_mapped_bool(part, scope, owners))
    return result^
