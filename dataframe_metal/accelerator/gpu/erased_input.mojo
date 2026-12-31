"""Native byte views for heterogeneous fused kernels; no payload conversion."""
from max.gpu.host import DeviceBuffer
from std.sys import size_of
from std.memory import Pointer
from dataframe.storage.boolean import BoolColumn
from dataframe import Column, DataFrame, DataType, Series
from .query_scope import Scope
from .reduction_inputs import _place_chunks
from .typed_storage import (
    NativeColumn,
    NativeColumnAny,
    coalesced_native_chunks,
)


from ...group_key_format import KEY_TYPES
from .numeric_view import NumericView
from .packed_bool_input import (
    place_packed_bool,
    coalesced_bool_chunks,
    _map_bitmap,
)


def _native_view[
    D: DType
](
    chunk: NativeColumn[D], empty: DeviceBuffer[DType.uint8], tag: Int
) raises -> NumericView:
    var values = chunk.values().create_sub_buffer[DType.uint8](
        chunk.value_offset * size_of[Scalar[D]](),
        chunk.length * size_of[Scalar[D]](),
    )
    var bits = (
        chunk.validity()
        .value()
        .copy() if chunk.has_validity() else empty.copy()
    )
    return NumericView(
        values^,
        bits^,
        chunk.validity_bit_offset,
        chunk.length,
        tag,
        chunk.has_validity(),
    )


def resident_view(
    owner: NativeColumnAny, empty: DeviceBuffer[DType.uint8]
) raises -> NumericView:
    """Borrow the snapshot's native values and validity without placement."""
    if owner.is_packed_bool():
        ref column = owner._storage[NativeColumn[DType.uint8]]
        var start = owner.value_offset
        var size = (start % 8 + owner.length + 7) // 8
        return NumericView(
            column.values().create_sub_buffer[DType.uint8](start // 8, size),
            column.validity().value().copy(),
            owner.validity_bit_offset,
            owner.length,
            3,
            True,
            start % 8,
        )
    # Exact logical literal matching is performed by the row filter.
    # Compare temporal ticks using their Int64 storage tag.
    var dtype = (
        owner.logical.physical() if owner.logical.is_temporal() else owner.logical
    )
    comptime for tag in range(3):
        comptime D = KEY_TYPES[tag]
        if dtype == DataType.of(D):
            return _native_view[D](owner._storage[NativeColumn[D]], empty, tag)
    raise Error("Unsupported resident column type")


def selection_view(
    flags: DeviceBuffer[DType.uint32],
    empty: DeviceBuffer[DType.uint8],
    dtype: DataType,
    rows: Int,
) raises -> NumericView:
    """Borrow the entire selection as a Bool bitmap or Int32 zero/one words."""
    var packed = dtype == DataType.BOOL
    var words = (rows + 31) // 32 if packed else rows
    if (
        (not packed and dtype != DataType.INT32)
        or rows <= 0
        or len(flags) != words
    ):
        raise Error("Invalid resident summary selection")
    var payload = flags.create_sub_buffer[DType.uint8](0, 4 * words)
    return NumericView(
        payload^, empty.copy(), 0, rows, 3 if packed else 0, False
    )


def resident_group_view(
    owner: NativeColumnAny, empty: DeviceBuffer[DType.uint8]
) raises -> NumericView:
    """Bind a retained group key with its exact storage tag and bit offsets."""
    if owner.is_packed_bool():
        return resident_view(owner, empty)
    var dtype = owner.logical.physical()
    comptime for tag in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[tag]
        comptime if D != DType.bool:
            if dtype == DataType.of(D):
                return _native_view[D](
                    owner._storage[NativeColumn[D]], empty, tag
                )
    raise Error("Unsupported resident group input")


def _place[
    D: DType
](
    frame: DataFrame,
    name: String,
    scope: Scope,
    zero_copy: Bool,
    empty: DeviceBuffer[DType.uint8],
    tag: Int,
    mut owners: List[NativeColumnAny],
    coalesce: Bool,
) raises -> List[NumericView]:
    var source = frame.column(name)
    var chunks = _place_chunks[D](scope, source, zero_copy, coalesce=coalesce)
    var views = List[NumericView]()
    for chunk in chunks:
        if chunk.length == 0:
            continue
        owners.append(NativeColumnAny(chunk))
        views.append(_native_view[D](chunk, empty, tag))
    return views^


def numeric_views(
    frame: DataFrame,
    name: String,
    scope: Scope,
    zero_copy: Bool,
    empty: DeviceBuffer[DType.uint8],
    mut owners: List[NativeColumnAny],
    *,
    coalesce: Bool = False,
) raises -> List[NumericView]:
    var dtype = frame.column(name).dtype()
    # The row filter has already checked the exact temporal literal type.
    # Use the storage tag for the device comparison and retain the logical
    # dtype on the owner and the eventual gathered output.
    if dtype.is_temporal():
        dtype = dtype.physical()
    if dtype == DataType.BOOL:
        return place_packed_bool(
            frame.column(name), scope, zero_copy, owners, coalesce
        )
    comptime for tag in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[tag]
        comptime if D != DType.bool:
            if dtype == DataType.of(D):
                return _place[D](
                    frame, name, scope, zero_copy, empty, tag, owners, coalesce
                )
    raise Error("Metal numeric input has unsupported physical storage")


def single_native_span(series: Series) raises -> Bool:
    """Whether all logical chunks can share one native value/bitmap mapping."""
    if series.dtype() == DataType.BOOL:
        return len(coalesced_bool_chunks(series)) == 1
    comptime for i in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[i]
        comptime if D != DType.bool:
            if series.dtype() == DataType.of(D):
                var groups = coalesced_native_chunks[D](series)
                return (
                    len(groups) == 1
                    and groups[0]._data.isa[Column[Scalar[D]]]()
                )
    return False


def _validity_view(
    scope: Scope,
    empty: DeviceBuffer[DType.uint8],
    rows: Int,
    bits: Pointer[UInt8, MutAnyOrigin],
    offset: Int,
    nullable: Bool,
) raises -> NumericView:
    if not nullable:
        return NumericView(empty.copy(), empty.copy(), 0, rows, 0, False)
    var bit = offset % 8
    var mapped = _map_bitmap(
        scope, bits.unsafe_offset(offset // 8), (bit + rows + 7) // 8
    )
    return NumericView(
        empty.copy(), mapped[0].copy(), mapped[1] * 8 + bit, rows, 0, True
    )


def _numeric_validity_views[
    D: DType
](
    series: Series, scope: Scope, empty: DeviceBuffer[DType.uint8]
) raises -> List[NumericView]:
    var result = List[NumericView]()
    for part in coalesced_native_chunks[D](series):
        if not part._data.isa[Column[Scalar[D]]]():
            raise Error("Metal count input requires native primitive storage")
        ref column = part._data[Column[Scalar[D]]]
        result.append(
            _validity_view(
                scope,
                empty,
                len(part),
                column.unsafe_validity(),
                column.validity_offset(),
                len(column._bits[]) != 0,
            )
        )
    return result^


def validity_views(
    series: Series, scope: Scope, empty: DeviceBuffer[DType.uint8]
) raises -> List[NumericView]:
    """Map only validity; the caller retains the source through the GPU drain."""
    if series.dtype() == DataType.BOOL:
        var result = List[NumericView]()
        for part in coalesced_bool_chunks(series):
            ref column = part._data[BoolColumn]
            result.append(
                _validity_view(
                    scope,
                    empty,
                    len(part),
                    column.unsafe_validity(),
                    column.validity_offset(),
                    len(column._bits[]) != 0,
                )
            )
        return result^
    comptime for i in range(3):
        comptime D = DType.int32 if i == 0 else DType.int64 if i == 1 else DType.float32
        if series.dtype() == DataType.of(D):
            return _numeric_validity_views[D](series, scope, empty)
    raise Error("Metal count input requires a native dtype")
